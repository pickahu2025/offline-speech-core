import time
from dataclasses import asdict, dataclass

import numpy as np

from speechlab.core.common import RATE, SEC
from speechlab.detection.presence import verify
from speechlab.detection.speech_onset import reserved
from speechlab.recognition.ctc import stops
from speechlab.streaming.pause_confirmation import confirmed_audio
from speechlab.streaming.recovery import recovered_audio, retain_playback, supported
from speechlab.streaming.segment import Turn


@dataclass(slots=True)
class Selection:
    audio: np.ndarray
    secondary: np.ndarray | None
    recovered: bool
    fresh: bool
    rescue_action: str


class TurnFinalizer:
    def __init__(self, models, front, metrics, emit):
        self.models = models
        self.front = front
        self.asr = models.asr
        self.metrics = metrics
        self.emit = emit

    def select(self, t, clock):
        seg, buffer, evidence = t.segment, t.buffer, t.evidence
        activity = self.front.activity
        other = buffer.select(seg.frames, evidence, seg.last - seg.start, detached=True)
        if other is not None and buffer.choice:
            clock["context"] = buffer.choice
        fresh = activity.opened and not activity.regular and activity.admit()
        rescue_action = "opened" if activity.opened and not activity.regular else ""
        clock["rescue_evidence"] = activity.trace()
        rescued = False
        if not buffer.confirmed and other is None and not evidence.neural:
            other = recovered_audio(buffer, len(seg.frames), t.agreement, t.consensus)
            rescued = other is not None
            self.metrics.recovery_counts["admitted" if rescued else "refused"] += 1
            if fresh and other is None:
                other = np.concatenate(list(buffer.frames)[-len(seg.frames) :])
                rescue_action = rescue_action or "unconfirmed"
            if other is None:
                return None
        asr = self.asr
        if other is None:
            trim = buffer.trim(len(seg.frames))
            audio = np.concatenate(seg.frames[trim:])
            if trim:
                asr.votes = buffer.primary_votes.copy()
                seg.start = min(seg.last, seg.start + trim * SEC)
        else:
            audio = other
            asr.votes = buffer.votes.copy()

        if self.models.config.segmentation.trim_pause and t.held_at is not None:
            prefix = confirmed_audio(audio, t.held_frames, seg, t.held_at, evidence)
            clock["omitted_pause_samples"] = len(audio) - len(prefix)
            audio = prefix
        return Selection(audio, other, rescued, fresh, rescue_action)

    def decode(self, t, selection, clock, base, tic):
        asr, draft, seg, evidence = self.asr, t.draft, t.segment, t.evidence
        audio, other = selection.audio, selection.secondary
        candidate = draft and draft.matches(seg, audio, other, evidence)
        if candidate:
            asr.router.prepared = (audio, draft.outputs, draft.audio)
            asr.router.used_prefill = False
        clock["decode_started_s"] = base + time.perf_counter() - tic
        try:
            text, lang = asr.finish(audio, acoustic=evidence.neural)
        finally:
            if candidate:
                asr.router.prepared = None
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
            self.metrics.prefill_counts["used" if used else "discarded"] += 1
        clock["decode_finished_s"] = base + time.perf_counter() - tic

        return text, lang

    def review(self, state, selection, text, lang):
        t = state.turn
        seg, consensus, agreement = t.segment, t.consensus, t.agreement
        audio, fresh, rescued = selection.audio, selection.fresh, selection.recovered
        action = selection.rescue_action
        route = self.asr.decision
        extra = route.get("event_words", [])
        if action:
            extra = []
            if stops(text) or not fresh or reserved(text):
                text, lang = "", "none"
        protected = extra
        discarded = "" if text else "empty_decode"
        score = t.boundary.score()
        text, lang = consensus.resolve(text, lang, route, len(audio) / RATE, protected)
        if text:
            discarded = ""
        elif not discarded:
            discarded = "duplex"
        if rescued:
            if not supported(text, route):
                self.metrics.recovery_counts["unverified"] += 1
                discarded = "unsupported" if text else discarded
                text, lang, extra = "", "none", []
            extra = [word for word in extra if supported(word, route)]
            protected = extra
        if action:
            extra, protected = [], {}
            if stops(text):
                discarded = "unsupported"
                text, lang = "", "none"
        final_words = stops(text) or extra
        if (
            text
            and not final_words
            and self.front.guard.reject(state.now, seg.start, seg.last, score)
        ):
            if retain_playback(text, route, consensus, agreement, score):
                self.metrics.recovery_counts["playback_review"] += 1
                route["playback_review"] = True
            else:
                self.metrics.echo_rejections += 1
                discarded = "playback"
                text, lang = "", "none"
        text, lang, stats = verify(
            self.models.presence,
            self.models.config.addressing.presence_mode,
            audio,
            text,
            lang,
            route,
            score,
            protected,
        )
        if not text and not discarded:
            discarded = "presence"
        self.metrics.presence_counts[stats["action"]] += 1
        route.pop("base_ru", None)
        route["presence"] = stats
        reference = t.reference
        if reference and text and lang == "ru":
            filtered = reference.filter(text)
            if filtered != text:
                self.metrics.reference_changes += 1
                text = filtered
                if not text:
                    discarded = "reference"
                    lang = "none"
        if fresh and reserved(text):
            discarded = "reserved"
            text, lang, final_words = "", "none", []
        if rescued and text:
            self.metrics.recovery_counts["retained"] += 1
        human_text = text

        if score < 0.05 and not final_words:
            text, lang = "", "none"
        return text, lang, human_text, score, final_words, discarded

    def finish(self, state, eos, base, tic, at_end=False):
        t = state.turn
        seg, evidence, turns = t.segment, t.evidence, state.turns
        asr, trace, emit = self.asr, state.trace, self.emit
        now, held_at = state.now, t.held_at
        agreement, consensus, probe = t.agreement, t.consensus, t.probe
        complete = t.endpoint
        clock = {
            "opened_s": seg.opened_at,
            "last_active_s": seg.last,
            "input_s": now,
            "processing_start_s": base,
            "decision_s": eos,
            "decode_started_s": None,
            "decode_finished_s": None,
        }
        if held_at is not None:
            clock["held_at_s"] = held_at
            clock["resumed_after_hold"] = seg.last > held_at

        selected = self.select(t, clock)
        if selected is None:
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

        other, rescued, rescue_action = (
            selected.secondary,
            selected.recovered,
            selected.rescue_action,
        )
        text, lang = self.decode(t, selected, clock, base, tic)
        text, lang, human_text, score, final_words, discarded = self.review(
            state, selected, text, lang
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
