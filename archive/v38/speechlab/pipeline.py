from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .boundary import Boundary, TurnState, endpoint
from .common import (
    PREDICTIONS,
    RATE,
    SEC,
    SESSIONS,
    hardware,
    limit_cpu,
    quantiles,
    save_json,
    write_rows,
)
from .duplex import Consensus, Duplex, combine
from .evidence import Evidence
from .features import BANDS
from .focus import Focus, Tracking, protected_command
from .frontend import FrontEnd, VoiceDetector, blocks
from .fusion import SentenceBuffer, ShortClassifier
from .interrupt import Interrupt, Pulse
from .nearfield import enhance
from .prefill import Prefill
from .recognition import Recognizer, stops
from .recovery import (
    Agreement,
    clean,
    queue_stats,
    recovered_audio,
    retain_playback,
    supported,
)
from .release import Release


@dataclass
class Turn:
    start_s: float
    end_s: float
    text: str
    lang: str
    eos_s: float
    text_s: float
    keywords: list[str]
    keyword_s: float | None
    address_score: float | None = None

    human_text: str | None = None

    @property
    def transcript(self):
        return self.text if self.human_text is None else self.human_text

    def live(self):
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "text": self.transcript,
        }


class Segmenter:
    def __init__(self, endpoint_ms=280):
        self.pause = endpoint_ms / 1000
        self.history = deque(maxlen=12)
        self.frames = []
        self.evidence = deque(maxlen=5)
        self.start = self.last = self.opened_at = 0.0
        self.active = False

    def feed(self, audio, prob, now):
        self.history.append(audio)
        self.evidence.append(prob > 0.76)
        if not self.active:
            if sum(self.evidence) < 3:
                return None
            self.start = max(0, now - (len(self.evidence) + 1) * SEC)
            self.active = True
            self.opened_at = now
            self.frames = list(self.history)
            new = np.concatenate(self.frames)
            self.last = now
        else:
            self.frames.append(audio)
            new = audio
        if prob > 0.64:
            self.last = now
        return new

    def complete(self, now):
        return self.active and (
            now - self.last >= self.pause - 1e-6 or now - self.start >= 10.0
        )


def prediction(key, turns, *, address=False, gate=False):
    texts = [turn for turn in turns if turn.text]
    votes = Counter()
    for turn in texts:
        votes[turn.lang] += len(turn.text)
    events = [t for t in turns if t.keywords]
    row = {
        "id": key,
        "text": " ".join(t.text for t in texts),
        "keywords": ";".join(dict.fromkeys(w for t in events for w in t.keywords)),
        "keyword_s": round(min(t.keyword_s for t in events), 5) if events else "",
        "lang": votes.most_common(1)[0][0] if votes else "none",
        "eos_s": round((texts or turns)[-1].eos_s, 5) if turns else "",
        "text_s": round(texts[-1].text_s, 5) if texts else "",
    }
    if address:
        row["addressed"] = (
            "yes"
            if any(
                t.keywords or (t.text and (gate or (t.address_score or 0) >= 0.5))
                for t in turns
            )
            else "no"
        )
    return row


class Pipeline:
    def __init__(
        self,
        models,
        recognizer=None,
        profile="legacy",
        quantized=False,
        adaptive=False,
        early_check=False,
        interrupt="off",
        sentence_models=None,
        sensitive=False,
        aligned=False,
        short_model=None,
        endpoint_ms=280,
        language_head=None,
        en_context="original",
        residual_echo=False,
        sentence_echo=False,
        short_language=False,
        english_model=None,
        english_large=None,
        intent_model=None,
        boundary_model=None,
        timing="fixed",
        gate=False,
        playback_guard=False,
        ru_adapter=None,
        ru_mode="adapt",
        presence_model=None,
        presence_mode="joint",
        preview_model=None,
        preview_mode="route",
        duplex_model=None,
        duplex_mode="joint",
        recovery="off",
        cleanup="off",
        fast_route=False,
        prefill="off",
        nearfield=False,
        pulse=False,
        consensus_pulse=False,
        scene="off",
        enhance19="off",
        context20="off",
        opening22="off",
        rescue18="off",
        focus="off",
        release_model=None,
        release_policy="safe",
    ):
        with np.load(models / "frontend.npz", allow_pickle=False) as state:
            self.weights = state["echo"]
            if profile == "legacy":
                self.vad = VoiceDetector(state)
        if timing not in ("fixed", "brief", "adaptive", "joint") or (
            timing != "fixed" and not boundary_model
        ):
            raise ValueError("Invalid boundary mode or missing model")
        if boundary_model and not sentence_models:
            raise ValueError("Boundary requires dual recognition")
        self.boundary = Boundary(boundary_model) if boundary_model else None
        if gate and not boundary_model:
            raise ValueError("Address gate needs the boundary model")
        self.gate = gate
        if playback_guard and not (gate and sentence_models):
            raise ValueError("Playback guard needs address gate and dual recognizer")
        if duplex_model and not (
            sentence_models and boundary_model and profile == "balanced"
        ):
            raise ValueError("Duplex requires dual streams and boundary")
        if duplex_mode not in (
            "mask",
            "joint",
            "focus",
            "rescue",
            "fast",
            "beam",
            "beam_all",
            "reference",
            "array",
        ):
            raise ValueError("Invalid duplex mode")
        self.duplex = Duplex(duplex_model) if duplex_model else None
        self.duplex_mode = duplex_mode
        self.spatial_hash = None
        if duplex_mode in ("beam", "beam_all", "array"):
            from .router import digest

            if not self.duplex:
                raise ValueError("Beam requires Duplex")
            self.spatial = np.load(models / "spatial.npy", allow_pickle=False)
            self.spatial_hash = digest(models / "spatial.npy")
        self.playback_guard = playback_guard
        self.reference_changes = 0
        self.echo_rejections = 0
        self.timing = timing
        self.language = None
        self.short_language = short_language
        if short_language and not language_head:
            raise ValueError("Short routing needs a language head")
        self.sentence_echo = sentence_echo
        if sentence_echo and (not sentence_models or residual_echo or adaptive):
            raise ValueError("Choose only one echo method with dual GRUs")
        self.residual_echo = residual_echo
        if residual_echo and (not sentence_models or adaptive):
            raise ValueError("Residual echo mode needs dual GRUs without adaptive mode")
        if english_model and profile != "balanced":
            raise ValueError("CTC adapter requires balanced")
        self.english_hash = None
        self.intent_head = None
        if intent_model and profile != "balanced":
            raise ValueError("Intent classifier requires balanced")
        self.large_hash = None
        if english_large and profile != "balanced":
            raise ValueError("Long English recognizer requires balanced")
        self.en_context = en_context
        if en_context not in ("original", "pad", "trim", "guarded"):
            raise ValueError("Unknown English context")
        if (en_context != "original" or language_head) and profile != "balanced":
            raise ValueError("ASR refinements require balanced")
        if early_check and profile != "balanced":
            raise ValueError("Early checks require balanced")
        if (sentence_models or short_model) and profile != "balanced":
            raise ValueError("Dual recognition requires balanced")
        if not 120 <= endpoint_ms <= 600 or endpoint_ms % 20:
            raise ValueError("Endpoint must be 120..600 ms in 20 ms frames")
        if sensitive and not sentence_models:
            raise ValueError("Sensitive onset needs a sentence model")
        if aligned and not sensitive:
            raise ValueError("Aligned onset requires sensitive mode")
        self.aligned = aligned
        self.sensitive = sensitive
        self.endpoint_ms = endpoint_ms
        self.sentence = None
        self.short = None
        self.early_check = early_check
        self.profile = profile
        self.adaptive = adaptive
        self.detector = None
        if profile != "legacy":
            from .bilingual import Bilingual
            from .runtime import Detector

            self.detector = Detector(models, self.weights, quantized)
            self.asr = recognizer or Bilingual(
                models, profile, english_model=english_model
            )
            if intent_model:
                from .intents import IntentHead

                self.intent_head = IntentHead(intent_model)
                self.asr.router.intents = self.intent_head
            if english_large:
                from . import english, multilingual

                self.asr.multilingual = english_large.name == multilingual.NAME
                provider = multilingual if self.asr.multilingual else english
                create_large = provider.recognizer

                self.asr.large = create_large(english_large)
                self.asr.large_calls = 0
                self.large_hash = provider.ARCHIVE_SHA
            if english_model:
                from .router import digest

                self.english_hash = digest(english_model)
            if en_context != "original":
                self.asr.en_context = en_context
            if language_head:
                from .language import LanguageHead

                self.language = LanguageHead(language_head)
                self.asr.router.language_head = self.language
                self.asr.router.short_language = short_language
            if sentence_models:
                self.sentence = Detector(sentence_models, self.weights, quantized)
                if any(
                    self.sentence.data[k] != self.detector.data[k]
                    for k in ("seed", "validation")
                ):
                    raise ValueError("Detectors trained on different splits")
            if short_model:
                self.short = ShortClassifier(short_model)
                self.asr.router.short = self.short
        else:
            self.asr = recognizer or Recognizer(models)
        self.ru_adapter = None
        self.ru_mode = None
        if ru_adapter:
            from .router import GRAPH, digest
            from .russian import RussianAdapter

            if profile != "balanced" or ru_mode not in {
                "adapt",
                "checked",
                "penalty",
                "boost",
                "guarded",
                "beam",
            }:
                raise ValueError("Invalid Russian CTC profile")
            if ru_mode == "checked" and not preview_model:
                raise ValueError("Russian verification requires a preview model")
            self.ru_mode = ru_mode
            self.ru_adapter = RussianAdapter(ru_adapter, digest(models / GRAPH))
            self.asr.router.adapter = self.ru_adapter
            self.asr.router.ru_mode = ru_mode
        self.presence = None
        self.presence_mode = None
        self.presence_counts = Counter()
        if presence_model:
            from .presence import Presence

            if not (
                self.boundary and self.ru_adapter and ru_mode == "boost" and self.gate
            ):
                raise ValueError(
                    "Speech verification needs boundary, gate and Russian boost"
                )
            if presence_mode not in {
                "joint",
                "soft",
                "strict",
                "compact",
                "density",
                "steady",
                "peak",
            }:
                raise ValueError("Unknown verification mode")
            self.presence = Presence(presence_model)
            self.presence_mode = presence_mode
            self.asr.track_presence = True
        self.preview = None
        if preview_model:
            from .preview import Preview

            if (
                profile != "balanced"
                or not self.duplex
                or not english_large
                or preview_mode
                not in {
                    "route",
                    "assist",
                    "cascade",
                    "stream",
                    "stream_brief",
                    "quick",
                    "compact",
                    "swift",
                }
            ):
                raise ValueError(
                    "Preview requires balanced duplex and the English sentence model"
                )
            self.preview = Preview(models, preview_model)
            self.asr.preview = self.preview
            self.asr.preview_mode = preview_mode
        if (
            interrupt not in ("off", "shadow", "active", "isolated")
            or interrupt != "off"
            and not (self.preview and self.duplex and duplex_mode == "array")
        ):
            raise ValueError("Interrupts require array mode with preview")
        if interrupt != "off" and early_check:
            raise ValueError("Select one early interrupt policy")
        if timing == "joint" and (
            not self.duplex
            or duplex_mode not in ("array", "reference", "fast", "beam", "beam_all")
        ):
            raise ValueError("Joint timing needs duplex consensus")
        if recovery not in (
            "off",
            "agreement",
            "verified",
            "supported",
        ) or cleanup not in (
            "off",
            "segment",
            "prior",
        ):
            raise ValueError("Unknown speech recovery or cleanup policy")
        if (recovery != "off" or cleanup != "off") and not (
            self.duplex
            and duplex_mode == "array"
            and self.sensitive
            and self.presence
            and self.sentence_echo
            and self.boundary
        ):
            raise ValueError(
                "Recovery requires the array pipeline and speech verification"
            )
        self.recovery = recovery
        self.cleanup = cleanup
        self.recovery_counts = Counter()
        self.waiting_ms = []
        if fast_route and not (self.preview and preview_mode == "cascade"):
            raise ValueError("Fast routing requires cascade preview")
        if (nearfield or prefill != "off") and not (
            self.preview
            and self.duplex
            and duplex_mode == "array"
            and self.sensitive
            and self.aligned
            and interrupt == "isolated"
            and cleanup == "off"
        ):
            raise ValueError("Nearfield and prefill require the isolated dual pipeline")
        if prefill not in ("off", "early", "deferred", "guarded"):
            raise ValueError("Unknown prefill mode")
        self.prefill = prefill
        self.nearfield = nearfield
        self.prefill_counts = Counter()
        self.fast_route = fast_route
        if fast_route:
            self.asr.fast_route = True
        if release_model and not (
            self.boundary
            and self.duplex
            and duplex_mode == "array"
            and timing == "fixed"
        ):
            raise ValueError("Release requires fixed array endpointing")
        if release_policy not in ("safe", "rapid", "guarded") or (
            not release_model and release_policy != "safe"
        ):
            raise ValueError("Invalid release policy or missing model")
        self.release_model = Boundary(release_model) if release_model else None
        self.release_policy = release_policy if release_model else None
        self.release_counts = Counter()
        if focus not in (
            "off",
            "joint",
            "beam",
            "mask",
            "edge",
            "direct",
            "independent",
        ):
            raise ValueError("Invalid focus mode")
        if focus != "off" and not (
            self.boundary
            and self.duplex
            and self.sentence
            and self.duplex_mode == "array"
            and self.sensitive
            and self.gate
            and self.prefill == "off"
            and not self.release_model
        ):
            raise ValueError("Focus requires array routing without prefill or release")
        if pulse and interrupt != "isolated":
            raise ValueError("Pulse requires isolated keyword decisions")
        if consensus_pulse and not pulse:
            raise ValueError("Consensus requires Pulse")
        self.consensus_pulse = consensus_pulse
        self.pulse = pulse
        self.scene = None
        self.context20 = None
        if context20 != "off":
            from .context20 import Selector

            if (
                scene != "both"
                or enhance19 != "off"
                or rescue18 != "off"
                or cleanup != "off"
                or interrupt != "isolated"
                or recovery != "supported"
            ):
                raise ValueError("Context experiment requires the control profile")
            self.context20 = Selector(models / "context20.npz", context20)
        self.enhance19 = enhance19
        self.enhancer = None
        self.rescue18 = rescue18
        if scene != "off":
            from .scene import Scene

            if duplex_mode != "array" or not self.sentence_echo or focus != "off":
                raise ValueError("Scene requires the two-stream array")
            self.scene = Scene(models / "scene.npz", scene)
        if enhance19 != "off":
            from .enhance19 import Enhancer

            if (
                scene != "both"
                or rescue18 != "off"
                or interrupt != "isolated"
                or recovery != "supported"
            ):
                raise ValueError("Enhancement requires the isolated v17 both profile")
            self.enhancer = Enhancer(models / "enhance19.npz", enhance19)
        self.opening22 = opening22
        if opening22 != "off" and (
            opening22 not in {"spatial", "dual"}
            or context20 != "ambient"
            or rescue18 != "off"
            or not self.presence
            or not self.sensitive
            or self.early_check
        ):
            raise ValueError("Opening requires ambient with isolated decisions")
        self.rescue_detector = None
        if rescue18 != "off" or opening22 != "off":
            from .rescue18 import Detector

            if (
                (opening22 == "off" and rescue18 not in ("safe", "full", "echo"))
                or scene != "both"
                or interrupt != "isolated"
                or recovery != "supported"
                or not self.presence
            ):
                raise ValueError("Rescue requires the v17 isolated two-stream profile")
            self.rescue_detector = Detector(models / "rescue18.npz", self.scene.echo)
        self.focus_mode = focus
        self.focus_model = Focus(models / "focus.onnx") if focus != "off" else None
        self.focus_counts = Counter()
        self.interrupt = interrupt
        self.total = 0.0
        self.wall = self.cpu = self.front_cpu = 0.0
        self.front_ms = []
        self.backlog = []

    def process(
        self, path: Path, *, emit=None, realtime: bool = False, observe_segment=None
    ) -> list[Turn]:
        return self._process(
            path,
            emit=emit,
            realtime=realtime,
            observe_segment=observe_segment,
            lane=None,
        )

    def process_background(
        self, path: Path, *, emit=None, capacity=2, listener=None
    ) -> list[Turn]:
        from .lane23 import Lane

        with Lane(self, emit, capacity) as lane:
            result = self._process(
                path,
                emit=emit,
                realtime=True,
                observe_segment=None,
                lane=lane,
                listener=listener,
            )
            self.background_stats = {"peak": lane.peak, "completed": lane.completed}
            return result

    def process_hold(
        self,
        path,
        *,
        emit=None,
        trim_pause=False,
        pace=False,
        carry=False,
        brief_carry=False,
        listener=None,
        speculation=None,
    ):
        if not (
            self.opening22 == "dual"
            and self.boundary
            and self.duplex_mode == "array"
            and self.interrupt == "isolated"
        ):
            raise ValueError("Expected dual24 with array routing")
        return self._process(
            path,
            emit=emit,
            realtime=True,
            observe_segment=None,
            lane=None,
            hold=True,
            listener=listener,
            trim_pause=trim_pause,
            pace=pace,
            carry=carry,
            brief_carry=brief_carry,
            speculation=speculation,
        )

    def process_overlap(self, path, *, emit=None, early=True):
        from concurrent.futures import ThreadPoolExecutor

        from .overlap25 import Forecast

        if not (
            self.opening22 == "dual"
            and self.context20
            and self.prefill == "guarded"
            and self.interrupt == "isolated"
            and self.asr.preview_mode == "cascade"
            and getattr(self.asr, "large", None) is not None
        ):
            raise ValueError("Expected dual24 with guarded prefill and English TDT")
        with ThreadPoolExecutor(max_workers=1) as worker:
            return self._process(
                path,
                emit=emit,
                realtime=True,
                observe_segment=None,
                lane=None,
                forecast_factory=lambda start: Forecast(
                    worker if early else None, start
                ),
            )

    def _process(
        self,
        path,
        *,
        emit,
        realtime,
        observe_segment,
        lane,
        listener=None,
        forecast_factory=None,
        speculation=None,
        hold=False,
        trim_pause=False,
        pace=False,
        carry=False,
        gaps=False,
        brief_carry=False,
    ):
        from contextlib import nullcontext

        from .hold25 import confirmed_audio, unsettled
        from .pace26 import adjust_pause, allow_extension, retain

        if brief_carry and not carry:
            raise ValueError("Command context requires carry")
        if carry and not (
            hold and trim_pause and pace and self.context20 and lane is None
        ):
            raise ValueError("Expected synchronous pace26 with paired context")

        alignment = getattr(self, "input_alignment", None)
        if alignment is not None:
            alignment.reset()
        previous_end = None
        recent_raw = deque(maxlen=5) if carry else None

        front = (
            self.detector.stream(self.adaptive)
            if self.detector
            else FrontEnd(self.weights)
        )
        companion = self.sentence.stream(False) if self.sentence else None
        if self.residual_echo or self.sentence_echo:
            from .echo import ResidualEcho

            if self.cleanup == "prior":
                from .echo import PriorEcho

                echo = PriorEcho()
            else:
                echo = ResidualEcho()
        from .echo import PlaybackGuard

        duplex = self.duplex.stream() if self.duplex else None
        resolve = bool(
            duplex
            and self.duplex_mode
            in ("rescue", "fast", "beam", "beam_all", "reference", "array")
        )
        from .loopback import ReferenceStream

        use_ref = resolve and self.duplex_mode in ("reference", "array")
        reference = ReferenceStream(self.asr.online["ru"]) if use_ref else None
        consensus = Consensus()
        agreement = Agreement()
        playback_frames = deque(maxlen=520)
        guard = PlaybackGuard() if self.playback_guard else None
        if self.context20:
            from .context20 import ContextBuffer

            buffer = ContextBuffer(self.sensitive, self.context20)
        else:
            buffer = SentenceBuffer(self.sensitive) if companion else None
        draft = Prefill(self.prefill) if self.prefill != "off" else None
        release_net = self.release_model.stream() if self.release_model else None
        release = Release(self.release_policy) if release_net else None
        focus = self.focus_model.stream() if self.focus_model else None
        from .rescue18 import Activity

        if self.opening22 != "off":
            from .opening22 import Opening, reserved

            activity = Opening(
                self.rescue_detector,
                self.presence.engine if self.opening22 == "dual" else None,
            )
        else:
            activity = Activity(self.rescue_detector) if self.rescue_detector else None
        enhancer = self.enhancer.stream() if self.enhancer else None
        scene = self.scene.stream() if self.scene else None
        end_gate = None
        if getattr(self, "end_model", None) is not None:
            from .gate30 import EndGate

            if not (scene and companion and hold and resolve and not lane and realtime):
                raise ValueError("Expected paced Scene with hold")
            end_gate = EndGate(self.end_model)
        track = Tracking(self.focus_mode) if focus else None
        boundary = self.boundary.stream() if self.boundary else None
        turn_state = TurnState()
        seg = Segmenter(self.endpoint_ms)
        probe = (
            Pulse(require_consensus=self.consensus_pulse) if self.pulse else Interrupt()
        )
        evidence = Evidence()
        confirm = self.profile == "balanced"
        self.asr.reset()
        early_text = getattr(self, "early_text", None)
        if early_text is not None:
            if not (realtime and hold and not lane and self.preview):
                raise ValueError("Early text requires paced hold with Preview")
            early_text.reset()
        stream_final = getattr(self, "streaming_final", None)
        if stream_final is not None:
            stream_final.reset()
        turns = []
        samples = 0
        ready = now = 0.0
        self.trace = []
        start_wall, start_cpu = time.perf_counter(), time.process_time()

        if speculation and (not hold or forecast_factory or not draft or lane):
            raise ValueError("Speculation needs a separate hold pipeline")
        ahead = speculation(start_wall) if speculation else None
        forecast = forecast_factory(start_wall) if forecast_factory else None
        if lane:
            lane.start(start_wall, turns, self.context20)
        if listener is not None:
            if not (
                (lane or hold) and realtime and scene and companion and self.detector
            ):
                raise ValueError("A causal listener requires a paced Scene pipeline")
            listener.start(start_wall)

        held_at = None
        held_frames = 0

        def finalize(eos, base, tic, at_end=False):
            params = {
                "eos": eos,
                "base": base,
                "tic": tic,
                "at_end": at_end,
                "seg": seg,
                "now": now,
                "evidence": evidence,
                "buffer": buffer,
                "consensus": consensus,
                "turn_state": turn_state,
                "agreement": agreement,
                "probe": probe,
                "draft": draft,
                "guard": guard,
                "reference": reference,
                "samples": samples,
                "complete": complete,
            }
            if lane:
                lane.submit(finish, params, self.trace)
            else:
                finish(**params, asr=self.asr, turns=turns, trace=self.trace, emit=emit)
                if early_text is not None:
                    early_text.close(self.trace[-1], emit)

        def finish(
            *,
            eos,
            base,
            tic,
            at_end,
            seg,
            now,
            evidence,
            buffer,
            consensus,
            turn_state,
            agreement,
            probe,
            draft,
            guard,
            reference,
            samples,
            complete,
            asr,
            turns,
            trace,
            emit,
        ):
            clock = {
                "opened_s": seg.opened_at,
                "last_active_s": seg.last,
                "input_s": now,
                "processing_start_s": base,
                "decision_s": eos,
                "decode_started_s": None,
                "decode_finished_s": None,
            }
            if not at_end and complete == "learned30":
                clock["end30"] = end_proof
            if hold and held_at is not None:
                clock["held_at_s"] = held_at
                clock["resumed_after_hold"] = seg.last > held_at
            independent = self.interrupt == "isolated"
            shared = evidence.accepted if not independent else {}
            other = (
                buffer.select(
                    seg.frames, evidence, seg.last - seg.start, detached=independent
                )
                if buffer
                else None
            )
            if self.context20 and other is not None and buffer.choice:
                clock["context20"] = buffer.choice
            fresh = (
                self.opening22 != "off"
                and activity.opened
                and not activity.regular
                and activity.admit()
            )
            admission = (
                activity
                and self.opening22 == "off"
                and activity.admit()
                and (self.rescue18 != "echo" or consensus.playback >= 5)
            )
            rescue_action = (
                "opened"
                if activity and activity.opened and not activity.regular
                else ""
            )
            if activity:
                clock["rescue_evidence"] = activity.trace()
            independent_voice = bool(track and track.rescue(consensus, turn_state))
            if independent_voice and not buffer.confirmed and other is None:
                other = np.concatenate(list(buffer.frames)[-len(seg.frames) :])
                self.focus_counts["voice_admitted"] += 1
            rescued = False
            if (
                self.recovery != "off"
                and not buffer.confirmed
                and other is None
                and not evidence.neural
                and not shared
            ):
                other = recovered_audio(buffer, len(seg.frames), agreement, consensus)
                rescued = other is not None
                self.recovery_counts["admitted" if rescued else "refused"] += 1
            if (
                (admission or fresh)
                and not buffer.confirmed
                and other is None
                and not evidence.neural
                and not shared
            ):
                other = np.concatenate(list(buffer.frames)[-len(seg.frames) :])
                rescue_action = rescue_action or "unconfirmed"
            if (
                self.sensitive
                and not buffer.confirmed
                and other is None
                and not evidence.neural
                and not shared
            ):
                asr.reset()
                if evidence.accepted:
                    turns.append(
                        Turn(
                            seg.start,
                            seg.last,
                            "",
                            "none",
                            eos,
                            base + time.perf_counter() - tic,
                            list(evidence.accepted),
                            evidence.at,
                        )
                    )
                trace.append(
                    {
                        **clock,
                        "branch": "unconfirmed",
                        "agreement": agreement.best,
                        "duplex_speech": round(consensus.speech, 5),
                        "duplex_address": round(consensus.address, 5),
                        "duplex_playback": consensus.playback,
                        **(
                            {"eos_s": eos, "text_s": turns[-1].text_s}
                            if evidence.accepted
                            else {}
                        ),
                        "discarded": "unconfirmed",
                        "probes": probe.history,
                        "start_s": seg.start,
                        "end_s": seg.last,
                        **evidence.trace(),
                    }
                )
                return
            if other is None:
                trim = buffer.trim(len(seg.frames)) if self.aligned else 0
                audio = np.concatenate(seg.frames[trim:])
                if trim:
                    asr.votes = buffer.primary_votes.copy()
                    seg.start = min(seg.last, seg.start + trim * SEC)
            else:
                audio = other
                asr.votes = buffer.votes.copy()
            if (
                enhancer
                and self.enhance19 != "mask"
                and other is None
                and consensus.playback >= 5
                and consensus.stop < 0.33
                and not (evidence.neural or evidence.partial or evidence.accepted)
            ):
                from .recovery import suffix

                audio = suffix(buffer.frames, len(seg.frames) - trim)
                clock["short_enhanced"] = True
            if self.cleanup == "segment":
                audio = clean(audio, playback_frames)
            if trim_pause and held_at is not None:
                prefix = confirmed_audio(audio, held_frames, seg, held_at, evidence)
                clock["omitted_pause_samples"] = len(audio) - len(prefix)
                audio = prefix
            if alignment is not None:
                alignment.omitted = clock.get("omitted_pause_samples", 0)
            candidate = draft and draft.matches(seg, audio, other, evidence)
            if candidate:
                asr.router.prepared = (audio, draft.outputs, draft.audio)
                asr.router.used_prefill = False
            clock["decode_started_s"] = base + time.perf_counter() - tic
            try:
                with (
                    (ahead or forecast).bind(asr, seg, audio, other, evidence, clock)
                    if ahead or forecast
                    else nullcontext()
                ):
                    final_audio = audio
                    if "end30" in clock and getattr(self, "end_padding", None):
                        final_audio = self.end_padding(audio, now - seg.last)
                        clock["pad30"] = len(final_audio) - len(audio)
                    text, lang = (
                        asr.finish(final_audio, acoustic=evidence.neural)
                        if confirm
                        else asr.finish(final_audio)
                    )
            finally:
                if candidate:
                    asr.router.prepared = None
            if stream_final is not None:
                clock["stream27"] = dict(stream_final.stats)
            if draft and draft.audio is not None:
                used = bool(candidate and asr.router.used_prefill)
                clock["prefill"] = {
                    **draft.trace(used),
                    "capture_input_s": draft.input_s,
                    "prefix_samples": len(draft.audio),
                    "total_samples": len(audio),
                    "reason": "used"
                    if used
                    else "activity"
                    if draft.invalid
                    else "route"
                    if candidate
                    else "changed",
                }
                self.prefill_counts["used" if used else "discarded"] += 1
            clock["decode_finished_s"] = base + time.perf_counter() - tic
            route = getattr(asr, "decision", {})
            extra = route.get("event_words", [])
            if rescue_action:
                extra = []
                if (
                    stops(text)
                    or not (admission or fresh)
                    or (fresh and reserved(text))
                ):
                    text, lang = "", "none"
            protected = shared or extra
            discarded = "" if text else "empty_decode"
            score = turn_state.score() if boundary else None
            if resolve:
                before = (text, lang, route.get("source"))
                text, lang = consensus.resolve(
                    text, lang, asr.decision, len(audio) / RATE, protected
                )
                if admission and before[0] and not text and not stops(before[0]):
                    text, lang, route["source"] = before
                    rescue_action = rescue_action or "duplex"
                if (
                    self.recovery == "verified"
                    and before[0]
                    and not text
                    and turn_state.present >= 4
                    and consensus.speech >= 0.4
                ):
                    from .presence import evidence as voice_evidence

                    peak, voiced = voice_evidence(self.presence.probabilities(audio)[0])
                    if peak >= 0.90 and voiced >= 4:
                        text, lang, route["source"] = before
                        route["duplex_override"] = True
                        self.recovery_counts["override"] += 1
                if text:
                    discarded = ""
                elif not discarded:
                    discarded = "duplex"
            if (
                rescued
                and admission
                and text
                and not stops(text)
                and not supported(text, route)
            ):
                rescue_action = rescue_action or "unsupported"
            elif (
                rescued and self.recovery == "supported" and not supported(text, route)
            ):
                self.recovery_counts["unverified"] += 1
                discarded = "unsupported" if text else discarded
                text, lang, extra = "", "none", []
            if rescued and self.recovery == "supported":
                extra = [word for word in extra if supported(word, route)]
                protected = shared or extra
            if rescue_action:
                extra = []
                protected = shared
                if stops(text):
                    discarded = "unsupported"
                    text, lang = "", "none"
            final_words = stops(text) or extra
            if (
                guard
                and text
                and not (final_words or shared)
                and not (
                    independent_voice
                    and consensus.speech > 0.96
                    and agreement.best >= 4
                )
                and guard.reject(now, seg.start, seg.last, score)
            ):
                if admission:
                    rescue_action = rescue_action or "playback"
                elif self.recovery == "supported" and retain_playback(
                    text, route, consensus, agreement, score
                ):
                    self.recovery_counts["playback_review"] += 1
                    route["playback_review"] = True
                else:
                    discarded = "playback"
                    self.echo_rejections += 1
                    text, lang = "", "none"
            if self.presence:
                from .presence import verify

                route = asr.decision
                text, lang, stats = verify(
                    self.presence,
                    self.presence_mode,
                    audio,
                    text,
                    lang,
                    route,
                    score,
                    protected,
                )
                if not text and not discarded:
                    discarded = "presence"
                self.presence_counts[stats["action"]] += 1
                route.pop("base_ru", None)
                route["presence"] = stats
            if reference and text and lang == "ru":
                filtered = reference.filter(text)
                if filtered != text:
                    self.reference_changes += 1
                    text = filtered
                    if not text:
                        discarded = "reference"
                        lang = "none"
            if fresh and reserved(text):
                discarded = "reserved"
                text, lang, final_words = "", "none", []
            if rescued and text:
                self.recovery_counts["retained"] += 1
            human_text = text
            if self.gate and score < 0.05 and not (final_words or shared):
                text, lang = "", "none"
            if observe_segment is not None:
                observe_segment(
                    samples,
                    audio,
                    text,
                    lang,
                    getattr(asr, "decision", {}),
                    score,
                    bool(protected),
                )
            finish = base + time.perf_counter() - tic
            route = getattr(asr, "decision", {})
            evidence.accept(final_words, route.get("source", "final_asr"), finish, emit)
            end = seg.last if at_end else max(seg.start, seg.last - SEC)
            turn = Turn(
                seg.start,
                end,
                text,
                lang,
                eos,
                finish,
                list(evidence.accepted),
                evidence.at,
                score,
                human_text,
            )
            turns.append(turn)
            trace.append(
                {
                    **clock,
                    "start_s": seg.start,
                    "end_s": end,
                    "lang": lang,
                    "probes": probe.history,
                    "endpoint": "eof" if at_end else complete,
                    "eos_s": eos,
                    "text_s": finish,
                    "route": route,
                    "discarded": discarded,
                    "human_text": human_text,
                    "rescue_action": rescue_action,
                    "address_hidden": bool(human_text and not text),
                    "duplex_stop": round(consensus.stop, 5),
                    "duplex_speech": round(consensus.speech, 5),
                    "address_score": turn.address_score,
                    "branch": "recovered"
                    if rescued
                    else "sentence"
                    if other is not None
                    else "primary",
                    "agreement": agreement.best,
                    "duplex_address": round(consensus.address, 5),
                    "duplex_playback": consensus.playback,
                    **evidence.trace(),
                }
            )
            if emit:
                emit({"type": "final", **asdict(turn)})

        for x, n in blocks(path):
            samples += n
            now = samples / RATE
            if realtime:
                time.sleep(max(0, start_wall + now - time.perf_counter()))
            if lane:
                lane.poll()
            base = max(
                now, ready, time.perf_counter() - start_wall if realtime else 0.0
            )
            tic = time.perf_counter()
            cpu = time.process_time()
            if alignment is not None:
                alignment.push(x)
            self.waiting_ms.append(max(0.0, base - now) * 1000)
            if self.cleanup == "segment":
                playback_frames.append(x[:, 5].copy())
            neural = ""
            if self.detector:
                if companion:
                    if self.spatial_hash:
                        history = front.front.history
                    features, residual = front.front.analyse(x)
                    if focus:
                        mask16, prob16, end16 = focus.push(
                            features, front.front.spectra[0], residual
                        )
                        if not seg.active and prob16 < 0.65:
                            track = Tracking(self.focus_mode)
                        track.observe(prob16, end16)
                    if guard:
                        guard.update(front.front.spectra[0])
                    if boundary:
                        boundary_scores = boundary.push(
                            features, front.front.spectra[0]
                        )
                    if release_net:
                        release_scores = release_net.push(
                            features, front.front.spectra[0]
                        )
                    if self.residual_echo:
                        residual = echo.filter(residual, front.front.history[-1])
                    enhancement = None
                    if duplex:
                        scores, active = duplex.push(features, front.front.spectra[0])
                        if active and not resolve:
                            enhancement = scores[:BANDS]
                    spatial = None
                    if self.spatial_hash and active:
                        from .spatial import suppress

                        spatial = suppress(
                            front.front.spectra[0], history, self.spatial
                        )
                        if self.duplex_mode == "beam_all":
                            residual = spatial
                    cleaned = focus and self.focus_mode in {"mask", "beam", "direct"}
                    primary_mask = (
                        mask16 if cleaned and self.focus_mode == "direct" else None
                    )
                    frame = front.advance(features, residual, primary_mask)
                    if spatial is not None:
                        residual = (
                            enhance(front.front.spectra[0], spatial, residual, scores)
                            if self.nearfield
                            else 0.5 * (spatial + residual)
                            if self.duplex_mode == "array"
                            else spatial
                        )
                    if cleaned:
                        enhancement = mask16
                    if self.sentence_echo and not cleaned:
                        residual = echo.filter(residual, front.front.history[-1])
                    if scene:
                        residual = scene.push(front.front.spectra[0], residual)
                        if end_gate is not None:
                            end_gate.push(residual)
                        if listener is not None:
                            listener.push(residual, now)
                    if enhancer:
                        residual = enhancer.push(
                            front.front.spectra[0], x[:, 5], residual
                        )
                        if enhancer.active and self.enhance19 == "neural":
                            enhancement = np.ones(BANDS, "f")
                    if enhancement is not None:
                        secondary = companion.advance(features, residual, enhancement)
                    else:
                        secondary = companion.advance(features, residual)
                    if resolve:
                        if (
                            active
                            and scores[BANDS] > 0.82
                            and (not activity or activity.can_extend_duplex())
                            and seg.active
                            and seg.last - seg.start >= 1.12
                        ):
                            secondary.human = max(secondary.human, float(scores[BANDS]))
                    elif duplex:
                        frame.human, secondary.human = combine(
                            frame.human,
                            secondary.human,
                            scores,
                            active,
                            self.duplex_mode,
                        )
                    combined = track and self.focus_mode in {"joint", "beam"}
                    if combined:
                        frame.human = track.probability(frame.human, prob16, seg.active)
                        secondary.human = track.probability(
                            secondary.human, prob16, seg.active
                        )
                    if self.context20:
                        if carry and held_at is not None:
                            recent_raw.append(x[:, 1:].copy())
                        buffer.capture(x, seg.active)
                    frame.human = buffer.observe(
                        secondary, frame.human, seg.active, seg.last - seg.start
                    )
                    if track and not combined:
                        frame.human = track.probability(frame.human, prob16, seg.active)
                else:
                    frame = front.push(x)
                audio, probability, neural = frame.audio, frame.human, frame.keyword
            else:
                audio, features = front.push(x)
                probability = self.vad(features)
            if self.opening22 != "off":
                probability = activity.step(x, front.front.spectra[0], probability, seg)
            elif activity:
                probability = activity.observe(
                    front.front.spectra[0],
                    probability,
                    seg.active,
                    self.rescue18 == "full",
                )
            self.front_cpu += time.process_time() - cpu
            self.front_ms.append((time.perf_counter() - tic + SEC) * 1000)
            if neural and not confirm:
                evidence.accept(
                    [neural], "acoustic", base + time.perf_counter() - tic, emit
                )
            new = seg.feed(audio, probability, now)
            if gaps:
                adjust_pause(seg, previous_end)
            if activity and seg.active and not activity.regular:
                activity.opened = True
            if reference:
                reference.observe(x[:, 5], seg.active)
            if resolve and seg.active:
                consensus.observe(scores, active)
                agreement.observe(boundary_scores[0], float(scores[BANDS]))
            if boundary and seg.active:
                turn_state.update(*boundary_scores)
            if draft:
                draft.observe(seg, turn_state, consensus)
            if forecast:
                forecast.observe(seg, turn_state, consensus)
            complete = endpoint(
                seg,
                now,
                turn_state if boundary else None,
                self.timing,
                consensus if resolve and self.duplex_mode != "rescue" else None,
                bool(
                    self.preview and self.asr.preview_mode in ("swift", "stream_brief")
                ),
            )
            if release:
                release.observe(seg.active, *release_scores)
                eligible_release = not release.guarded or not (
                    evidence.neural or evidence.partial or evidence.accepted or neural
                )
                if (
                    not complete
                    and eligible_release
                    and release.close(seg, now, turn_state, consensus)
                ):
                    complete = "release"
                if complete and not hold:
                    self.release_counts[complete] += 1
                    release = Release(self.release_policy)
            if (
                track
                and not complete
                and track.close(seg, now, turn_state, consensus)
                and (
                    self.focus_mode in {"joint", "beam"}
                    or not protected_command(seg, consensus, probe, evidence, neural)
                )
            ):
                complete = "focus"
            if track and complete:
                self.focus_counts[complete] += 1
            if end_gate is not None:
                end_proof = end_gate.decision(
                    seg, now, turn_state, consensus, buffer.confirmed
                )
                if not complete and end_proof is not None:
                    complete = "learned30"
            consider_hold = (
                hold
                and complete == "pause"
                and (not pace or allow_extension(previous_end, seg.start))
                and not neural
                and unsettled(seg, now, turn_state, consensus, evidence)
            )
            decision_time = base + time.perf_counter() - tic if complete else None
            partial = []
            if new is not None:
                if self.detector:
                    self.asr.observe(frame.votes)
                    if buffer:
                        buffer.votes += secondary.votes
                        if buffer.confirmed:
                            buffer.primary_votes += frame.votes
                partial = stops(self.asr.push(new) or "")
            if consider_hold:
                if partial:
                    decision_time = base + time.perf_counter() - tic
                else:
                    complete = ""
                    if held_at is None:
                        held_at = now
                        held_frames = len(seg.frames)
            if hold and release and complete:
                self.release_counts[complete] += 1
                release = Release(self.release_policy)
            hits = evidence.observe(now, neural, partial, confirm)
            if seg.active and self.interrupt not in {"active", "isolated"}:
                evidence.accept(
                    hits,
                    "joint" if confirm else "partial",
                    base + time.perf_counter() - tic,
                    emit,
                )
            if (
                self.interrupt != "off"
                and seg.active
                and (not activity or activity.regular)
                and not complete
                and evidence.at is None
            ):
                detected = probe.probe(
                    len(seg.frames),
                    self.asr,
                    consensus,
                    shadow=self.interrupt == "shadow",
                )
                if self.interrupt in {"active", "isolated"}:
                    evidence.accept(
                        detected, "stream_kws", base + time.perf_counter() - tic, emit
                    )
            if (
                self.early_check
                and seg.active
                and not complete
                and evidence.needs_check(now)
            ):
                evidence.checked = True
                candidates = {w for w, t in evidence.neural.items() if now - t <= 0.30}
                if candidates:
                    hits = self.asr.check_prefix(
                        np.concatenate(seg.frames[-65:]), candidates
                    )
                    evidence.accept(
                        hits, "prefix", base + time.perf_counter() - tic, emit
                    )
            if early_text is not None and not complete and seg.active:
                early_text.observe(
                    seg,
                    now,
                    self.asr,
                    consensus,
                    turn_state,
                    buffer.confirmed,
                    start_wall,
                    emit,
                )
            if stream_final is not None and (not complete or stream_final.streams):
                stream_final.observe(seg, buffer, evidence)
            if (
                forecast
                and not complete
                and draft.audio is None
                and min(turn_state.quiet, consensus.silence) >= 1
            ):
                forecast.attempt(seg, now, buffer, evidence, self.asr)
            if ahead and not complete and draft.audio is None:
                ahead.schedule(seg, now, held_at, buffer, evidence, self.asr)
            if (
                draft
                and (not ahead or ahead.audio is None)
                and (not forecast or forecast.audio is None)
                and not complete
                and draft.eligible(seg, now, buffer, turn_state, consensus, evidence)
            ):
                draft.input_s = now
                draft.capture(
                    seg,
                    buffer,
                    evidence,
                    self.asr,
                    lambda base=base, tic=tic: base + time.perf_counter() - tic,
                )
            if complete:
                if pace or gaps:
                    previous_end = seg.last
                before = len(self.trace)
                finalize(decision_time, base, tic)
                if end_gate is not None:
                    end_gate.scores.clear()
                if stream_final is not None:
                    stream_final.reset()
                preserved = None
                if carry and held_at is not None and len(self.trace) > before:
                    omitted = self.trace[-1].get("omitted_pause_samples", 0)
                    if omitted:
                        preserved = retain(seg, buffer, omitted)
                        self.trace[-1]["carried_frames"] = len(preserved[0])
                held_at = None
                if ahead:
                    ahead = speculation(start_wall)
                if forecast:
                    forecast = forecast_factory(start_wall)
                if activity:
                    activity.reset_turn()
                if track:
                    track = Tracking(self.focus_mode)
                if draft:
                    draft = Prefill(self.prefill)
                if reference:
                    reference = ReferenceStream(self.asr.online["ru"])
                consensus = Consensus()
                agreement = Agreement()
                turn_state = TurnState()
                probe = (
                    Pulse(require_consensus=self.consensus_pulse)
                    if self.pulse
                    else Interrupt()
                )
                seg = Segmenter(self.endpoint_ms)
                if lane:
                    buffer = ContextBuffer(self.sensitive, self.context20)
                elif buffer:
                    buffer.reset()
                if preserved:
                    seg.history.extend(preserved[0])
                    buffer.frames.extend(preserved[1])
                    buffer.count = len(preserved[1])
                    if brief_carry:
                        buffer.command_prefix = buffer.count
                    buffer.raw.extend(list(recent_raw)[-buffer.count :])
                if carry:
                    recent_raw.clear()
                evidence = Evidence()
            elif (
                not seg.active
                and evidence.neural
                and now - max(evidence.neural.values()) > 0.30
            ):
                self.trace.append(evidence.trace())
                if evidence.at is not None:
                    turns.append(
                        Turn(
                            min(evidence.neural.values()),
                            now,
                            "",
                            "none",
                            base,
                            base,
                            list(evidence.accepted),
                            evidence.at,
                        )
                    )
                evidence = Evidence()
            ready = base + time.perf_counter() - tic
            self.backlog.append(ready - now)
        if seg.active:
            if track:
                self.focus_counts["eof"] += 1
            if release:
                self.release_counts["eof"] += 1
            finalize(ready, ready, time.perf_counter(), True)
        elif evidence.neural:
            self.trace.append(evidence.trace())
            if evidence.at is not None:
                turns.append(
                    Turn(
                        min(evidence.neural.values()),
                        now,
                        "",
                        "none",
                        ready,
                        ready,
                        list(evidence.accepted),
                        evidence.at,
                    )
                )
        if lane:
            lane.poll(drain=True)
        self.total += samples / RATE
        self.wall += time.perf_counter() - start_wall
        self.cpu += time.process_time() - start_cpu
        return turns

    def stats(self):
        contextual = {}
        if self.context20:
            contextual = {
                **({"opening22": self.opening22} if self.opening22 != "off" else {}),
                "context20": self.context20.mode,
                "context20_counts": dict(self.context20.counts),
                "context20_model": self.context20.fingerprint,
            }
        return {
            **contextual,
            "profile": self.profile,
            "separate_address": True,
            "recovery": self.recovery,
            "cleanup": self.cleanup,
            "recovery_counts": dict(self.recovery_counts),
            **queue_stats(self.front_ms, self.waiting_ms),
            "timing": self.timing,
            "interrupt": self.interrupt,
            "fast_route": self.fast_route,
            "pulse": self.pulse,
            "consensus_pulse": self.consensus_pulse,
            "rescue18": self.rescue18,
            "rescue18_model": self.rescue_detector.fingerprint
            if self.rescue_detector
            else None,
            "enhance19": self.enhance19,
            "enhance19_model": self.enhancer.fingerprint if self.enhancer else None,
            "scene_mode": self.scene.mode if self.scene else "off",
            "scene_model": self.scene.fingerprint if self.scene else None,
            "focus_mode": self.focus_mode,
            "focus_model": self.focus_model.fingerprint if self.focus_model else None,
            "focus_counts": dict(self.focus_counts),
            "prefill": self.prefill,
            "nearfield": self.nearfield,
            "prefill_counts": dict(self.prefill_counts),
            "release_model": self.release_model.fingerprint
            if self.release_model
            else None,
            "release_policy": self.release_policy,
            "release_counts": dict(self.release_counts),
            "gate": self.gate,
            "playback_guard": self.playback_guard,
            "duplex": self.duplex.fingerprint if self.duplex else None,
            "spatial_hash": self.spatial_hash,
            "ru_adapter": self.ru_adapter.fingerprint if self.ru_adapter else None,
            "ru_mode": self.ru_mode,
            "presence_model": self.presence.fingerprint if self.presence else None,
            "presence_mode": self.presence_mode,
            "presence_counts": dict(self.presence_counts),
            "ru_counts": dict(self.asr.ru_counts) if self.ru_adapter else {},
            "preview_model": self.preview.fingerprint if self.preview else None,
            "preview_mode": self.asr.preview_mode if self.preview else None,
            "preview_counts": dict(self.asr.preview_counts) if self.preview else {},
            "duplex_mode": self.duplex_mode if self.duplex else None,
            "reference_changes": self.reference_changes,
            "echo_rejections": self.echo_rejections,
            "boundary": self.boundary.fingerprint if self.boundary else None,
            "en_context": self.en_context,
            "residual_echo": self.residual_echo,
            "sentence_echo": self.sentence_echo,
            "short_language": self.short_language,
            "english_model": self.english_hash,
            "english_large": self.large_hash,
            "intent_model": self.intent_head.fingerprint if self.intent_head else None,
            "large_calls": getattr(self.asr, "large_calls", 0),
            "language_head": self.language.fingerprint if self.language else None,
            "sentence_detector": self.sentence.fingerprint if self.sentence else None,
            "short_model": self.short.fingerprint if self.short else None,
            "endpoint_ms": self.endpoint_ms,
            "sensitive": self.sensitive,
            "aligned": self.aligned,
            "router": getattr(getattr(self.asr, "router", None), "fingerprint", None),
            "adaptive": self.adaptive,
            "early_check": self.early_check,
            "detector": self.detector.fingerprint if self.detector else None,
            "hardware": hardware(),
            "audio_s": self.total,
            "wall_s": self.wall,
            "cpu_s": self.cpu,
            "rtf": self.wall / self.total,
            "cores_realtime": self.cpu / self.total,
            "cores_busy": self.cpu / self.wall,
            "front_cores": self.front_cpu / self.total,
            "front_ms": quantiles(self.front_ms),
            "ready_after_input_s": quantiles(self.backlog),
        }


def run(task, models, out, part, **options):
    limit_cpu()
    pipe = Pipeline(models, **options)
    out.mkdir(exist_ok=True, parents=True)
    traces = {}
    if part in ("test", "dev"):
        paths = sorted((task / "data" / part / "mic").glob("*.wav"))
        expected = 698 if part == "test" else 1661
        if len(paths) != expected:
            raise ValueError(f"{expected} WAV expected, got {len(paths)}")
        target = "pi" if hardware()["machine"] in {"aarch64", "arm64"} else "x86"
        name = target if part == "test" else "dev"

        def rows():
            for i, path in enumerate(paths):
                turns = pipe.process(path)
                traces[path.stem] = pipe.trace
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(paths)}", flush=True)
                yield prediction(
                    path.stem, turns, address=bool(pipe.boundary), gate=pipe.gate
                )

        write_rows(out / f"predictions_{name}.csv", PREDICTIONS, rows())
    else:
        for i in (1, 2):
            turns = pipe.process(task / "live" / f"session_{i}" / "mic6.flac")
            write_rows(
                out / f"my_session_{i}.csv",
                SESSIONS,
                (t.live() for t in turns if t.transcript),
            )
            traces[str(i)] = pipe.trace
            print("session", i, len(turns), flush=True)
    save_json(out / f"{part}_profile.json", pipe.stats())
    save_json(out / f"{part}_events.json", traces)


def demo(models, path, **options):
    limit_cpu()

    def emit(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)

    Pipeline(models, **options).process(path, emit=emit, realtime=True)
