from collections import Counter

import numpy as np

from .common import RATE
from .decision import command_text, confirmed_command, preserve_phrase, route
from .evidence import matches
from .fusion import accepts_short
from .recognition import ZIPFORMER, RussianCTC, stops, words
from .router import Router

STREAM_EN = "sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8"
PARAKEET = "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"


def ctc(factory, folder, threads, model=None):
    return factory.from_nemo_ctc(
        model=str(model or folder / "model.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        num_threads=threads,
    )


def fast_choice(
    direct, seconds, english, prior, acoustic, partial, phrase, family, binary
):
    if acoustic or seconds < 1.65:
        return "default"
    if stops(partial):
        return "check_stop" if direct else "default"
    if direct:
        if prior < 0.35 and len(words(partial)) >= 2:
            return "check_ru"
    elif (
        seconds >= 1.9
        and english >= 0.55
        and prior >= 0.85
        and len(words(partial)) < 2
        and not stops(phrase)
        and max(family, binary) < 0.5
    ):
        return "try_en"
    return "default"


class Bilingual:
    fast_route = False

    def __init__(self, models, profile, english_model=None):
        import sherpa_onnx as sherpa

        self.preview = None
        self.ru_counts = Counter()
        self.preview_counts = Counter()
        self.profile = profile
        self.en_context = "original"
        ru = models / ZIPFORMER
        self.online = {
            "ru": sherpa.OnlineRecognizer.from_transducer(
                tokens=str(ru / "tokens.txt"),
                encoder=str(ru / "encoder.int8.onnx"),
                decoder=str(ru / "decoder.onnx"),
                joiner=str(ru / "joiner.int8.onnx"),
                num_threads=1,
                enable_endpoint_detection=False,
            )
        }
        self.decision = {}
        if profile == "balanced":
            self.router = Router(models)
            self.en = ctc(sherpa.OfflineRecognizer, models / PARAKEET, 2, english_model)
        elif profile == "fast":
            self.online["en"] = ctc(sherpa.OnlineRecognizer, models / STREAM_EN, 1)
        elif profile == "quality":
            self.ru = RussianCTC(models / "v3_ctc.int8.onnx")
            self.en = ctc(sherpa.OfflineRecognizer, models / PARAKEET, 2)
        else:
            raise ValueError(profile)
        self.reset()

    def reset(self):
        self.multi_cache = None
        if getattr(self, "preview", None):
            self.prefix = self.preview.encoder.stream()
        self.streams = {k: m.create_stream() for k, m in self.online.items()}
        self.votes = np.zeros(2, dtype="f")
        self.partial = {}
        self.last = {}

    def observe(self, votes):
        self.votes += votes

    def push(self, audio, finish=False):
        if getattr(self, "preview", None):
            self.prefix.push(audio)
        keywords = []
        for lang, model in self.online.items():
            stream = self.streams[lang]
            stream.accept_waveform(RATE, audio)
            if finish:
                stream.input_finished()
            updated = False
            while model.is_ready(stream):
                model.decode_stream(stream)
                updated = True
            if updated or finish:
                text = model.get_result(stream).strip()
                self.partial[lang] = text
                hits = stops(text)
                if hits and (finish or hits == self.last.get(lang)):
                    keywords.extend(hits)
                self.last[lang] = hits
        return " ".join(keywords)

    def sentence(self, audio, confidence, prior, ru, cached_large=None):
        from .english import use_large

        original = None
        if getattr(self, "large", None) is not None and use_large(
            len(audio) / RATE, confidence, prior
        ):
            if len(ru.strip()) < 3:
                original = self.english(audio)
                if not words(original) or stops(original):
                    return original
            if cached_large is None:
                hypothesis = self.decode_large(audio)
            else:
                hypothesis = cached_large
                self.preview_counts["fast_large_reused"] += 1
            if words(hypothesis):
                return hypothesis
        return original if original is not None else self.english(audio)

    def raw_transcript(self, audio):
        draft = getattr(self, "english_draft", None)
        if draft is not None and draft[0] is audio:
            draft[2]["used"] = True
            return draft[1]
        multi = getattr(self, "multilingual", False)
        cached = getattr(self, "multi_cache", None)
        if multi and cached is not None and cached[0] is audio:
            return cached[1]
        self.large_calls += 1
        stream = self.large.create_stream()
        stream.accept_waveform(RATE, audio)
        self.large.decode_stream(stream)
        text = stream.result.text.strip()
        if multi:
            self.multi_cache = (audio, text)
        return text

    def decode_large(self, audio):
        text = self.raw_transcript(audio)
        if getattr(self, "multilingual", False):
            from .multilingual import language

            if language(text) != "en":
                return ""
        return text

    def english(self, audio):
        if len(audio) < 1.6 * RATE or self.en_context == "original":
            return self._english(audio)
        if self.en_context == "pad":
            return self._english(np.pad(audio, RATE // 5))
        text = self._english(audio[3 * RATE // 50 :])
        if self.en_context == "guarded" and len(words(text)) == 1 and not stops(text):
            full = self._english(audio)
            if not words(full):
                return ""
        return text

    def _english(self, audio):
        stream = self.en.create_stream()
        stream.accept_waveform(RATE, audio)
        self.en.decode_stream(stream)
        return stream.result.text.strip()

    def check_prefix(self, audio, candidates):
        ru, _, _, command, probability = self.router.predict(audio)
        hits = [word for word in stops(ru) if matches(word, candidates)]
        if not hits and matches(command, candidates) and probability >= 0.60:
            hits = [command]
        return hits

    def verified(self, audio, prior, acoustic, prediction=None, *, cached_large=None):
        ru, confidence, p_en, command, probability = (
            prediction if prediction is not None else self.router.predict(audio)
        )
        seconds = len(audio) / RATE
        text, lang, source = route(
            ru,
            confidence,
            p_en,
            command,
            probability,
            prior,
            seconds,
            lambda: self.sentence(audio, p_en, prior, ru, cached_large),
        )
        original = text, lang
        if not stops(text) and confirmed_command(
            command, probability, seconds, acoustic
        ):
            text, lang = command_text(command, p_en, prior)
            source = "joint_command" if matches(command, acoustic) else "command"
        vote = getattr(self.router, "short_vote", None)
        if vote and 0.30 <= seconds <= 1.85 and len(words(text)) <= 2:
            if vote.noise >= 0.7 and not stops(text) and not acoustic:
                text, lang, source = "", "none", "rejected_noise"
            elif not stops(text) and accepts_short(
                vote, command, acoustic, bool(words(text))
            ):
                text, lang = command_text(vote.word, p_en, prior)
                source = "short_classifier"
        intent = getattr(self.router, "intent", None)
        if intent and intent.accept(text, acoustic):
            text = intent.phrase
            lang = "en" if text.isascii() else "ru"
            source = "intent"
        if (
            getattr(self.router, "adapter", None) is not None
            and lang == "ru"
            and text == ru
            and source == "final_asr"
        ):
            from .russian import close_hypothesis, use_correction

            self.ru_counts["eligible"] += 1
            approved = use_correction(ru, self.router.refined, acoustic)
            if (
                approved
                and getattr(self.router, "ru_mode", None) == "guarded"
                and not close_hypothesis(ru, self.router.refined)
            ):
                self.ru_counts["rejected"] += 1
                approved = False
            if approved:
                text = self.router.refined
                source = "adapted_ctc"
                self.ru_counts["updated"] += 1
        self.decision = {
            "intent": intent.phrase if intent else None,
            "intent_score": round(intent.confidence, 4) if intent else None,
            "short_word": vote.word if vote else None,
            "short_score": round(vote.confidence, 4) if vote else None,
            "source": source,
            "command": command,
            "p_command": round(probability, 4),
            "encoder_en": round(p_en, 4),
            "acoustic_en": round(prior, 4),
        }
        if getattr(self, "track_presence", False) is True:
            self.decision["confidence"] = float(confidence)
            if source == "adapted_ctc":
                self.decision["base_ru"] = ru
        if getattr(self.router, "frame_en", None) is not None:
            self.decision.update(
                original_en=round(self.router.original_en, 4),
                frame_en=round(self.router.frame_en, 4),
            )
        return preserve_phrase(self.decision, original, (text, lang))

    def decode(self, audio, p_en):
        if self.profile == "fast":
            self.push(np.zeros(6400, "f"), True)
            ru = self.partial["ru"]
            en = self.partial["en"]
            use_en = p_en > 0.5
        else:
            ru, score = self.ru(audio)
            if ru in ("кхватит", "хватить"):
                ru = "хватит"
            if ru and (
                stops(ru)
                or p_en < 0.30
                or (score > -0.08 and p_en < 0.6 and len(ru) > 4)
            ):
                return ru, "ru"
            en = self.english(audio)
            use_en = p_en > 0.53 or (p_en > 0.35 and score < -0.16)
        if stops(ru) and not stops(en):
            use_en = False
        if stops(en) and not stops(ru):
            use_en = True
        if words(en) and (use_en or not words(ru)):
            return en, "en"
        return (ru, "ru") if words(ru) else ("", "none")

    def guided(self, audio, prior, acoustic):
        from .preview import direct_command, direct_english, reconcile

        phrase, confidence, english, family, binary = self.preview.predict(
            self.prefix.finish()
        )
        seconds = len(audio) / RATE
        meta = {
            "preview_family": round(family, 4),
            "preview_binary": round(binary, 4),
            "preview_label": phrase,
            "preview_confidence": round(confidence, 4),
            "preview_en": round(english, 4),
        }
        if self.preview_mode in (
            "cascade",
            "stream",
            "stream_brief",
            "quick",
            "swift",
            "compact",
        ) and direct_command(phrase, confidence, seconds, acoustic):
            self.decision = {**meta, "source": "early_command"}
            self.preview_counts["early_command"] += 1
            return phrase, "en" if phrase.isascii() else "ru"
        online_final = getattr(self, "streaming_final", None)
        if online_final is not None:
            result = online_final.choose(self, audio, acoustic, phrase, english)
            if result is not None:
                self.decision = {**meta, "source": "stream27"}
                return result
        if (
            self.preview_mode in ("stream", "stream_brief")
            and seconds >= 1.65
            and english <= 0.25
            and not acoustic
        ):
            model = self.online["ru"]
            stream = self.streams["ru"]
            stream.accept_waveform(RATE, np.zeros(6400, "f"))
            stream.input_finished()
            while model.is_ready(stream):
                model.decode_stream(stream)
            candidate = model.get_result(stream).strip()
            if words(candidate) and not stops(candidate):
                self.preview_counts["direct_ru"] += 1
                self.decision = {**meta, "source": "direct_ru"}
                return candidate, "ru"
        if (
            getattr(self, "multi_direct", False)
            and seconds >= 1.65
            and not acoustic
            and not stops(self.partial.get("ru", ""))
        ):
            from .multilingual import accept

            text = self.raw_transcript(audio)
            lang = accept(text)
            if lang:
                self.decision = {**meta, "source": "multilingual"}
                self.preview_counts["multilingual"] += 1
                return text, lang
        prediction = None
        direct = self.preview_mode != "assist" and direct_english(
            seconds, english, prior, acoustic, self.preview_mode
        )
        fast = self.fast_route and self.preview_mode == "cascade"
        plan = "default"
        if fast:
            plan = fast_choice(
                direct,
                seconds,
                english,
                prior,
                acoustic,
                self.partial.get("ru", ""),
                phrase,
                family,
                binary,
            )
            self.preview_counts["fast_" + plan] += 1
            meta["fast_plan"] = plan
            if plan == "check_stop":
                direct = False
            elif plan == "try_en":
                direct = True
        checked = (
            direct
            and getattr(self.router, "ru_mode", None) == "checked"
            and (prior < 0.50 or english < 0.95)
        )
        if checked or plan == "check_ru":
            from .russian import prefer_russian

            prediction = self.router.predict(audio)
            self.ru_counts["checked"] += 1
            if prefer_russian(*prediction[:3]):
                direct = False
                self.ru_counts["redirected"] += 1
                if fast:
                    self.preview_counts["fast_ru_redirect"] += 1
        cached_large = None
        if direct:
            text = (
                self.english(audio)
                if self.preview_mode == "compact"
                else self.decode_large(audio)
            )
            if (
                words(text)
                and not stops(text)
                and (plan != "try_en" or len(words(text)) >= 2)
            ):
                self.preview_counts["direct_en"] += 1
                if plan == "try_en":
                    self.preview_counts["fast_en_bypass"] += 1
                self.decision = {**meta, "source": "direct_en"}
                return text, "en"
            if fast:
                cached_large = text
                self.preview_counts["fast_large_fallback"] += 1
        self.preview_counts["verified"] += 1
        text, lang = self.verified(
            audio, prior, acoustic, prediction, cached_large=cached_large
        )
        self.decision.update(meta)
        if self.decision.get("event_words"):
            return text, lang
        updated = reconcile(
            text,
            lang,
            self.decision,
            phrase,
            confidence,
            seconds,
            acoustic,
            english,
            self.preview_mode,
            family,
            binary,
        )
        if updated != (text, lang):
            self.preview_counts["amended"] += 1
        return preserve_phrase(self.decision, (text, lang), updated)

    def finish(self, audio, acoustic=()):
        p_en = float((self.votes[1] + 0.05) / (self.votes.sum() + 0.1))
        result = (
            self.guided(audio, p_en, acoustic)
            if getattr(self, "preview", None)
            else self.verified(audio, p_en, acoustic)
            if self.profile == "balanced"
            else self.decode(audio, p_en)
        )
        self.reset()
        return result
