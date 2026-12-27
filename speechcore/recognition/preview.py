from __future__ import annotations

import numpy as np
from scipy.special import softmax

from speechcore.common import RATE
from speechcore.recognition.evidence import matches
from speechcore.recognition.ctc import ZIPFORMER, stops, words
from speechcore.recognition.router import digest
from speechcore.recognition.runtime import session

WIDTH = 512
WINDOW = 77
STEP = 64


class PreviewEncoder:
    def __init__(self, models):
        path = models / ZIPFORMER / "encoder.int8.onnx"
        self.fingerprint = digest(path)
        self.net = session(path, 1)
        inputs = self.net.get_inputs()
        if inputs[0].shape[1:] != [WINDOW, 80] or len(inputs) != 75:
            raise ValueError("Unexpected Zipformer streaming interface")
        self.names = tuple(i.name for i in inputs)
        self.zero = [
            np.zeros(
                [v if isinstance(v, int) else 1 for v in i.shape],
                dtype="i8" if i.type == "tensor(int64)" else "f",
            )
            for i in inputs[1:]
        ]

    def stream(self):
        return PreviewStream(self)


class PreviewStream:
    def __init__(self, encoder):
        import kaldi_native_fbank as knf

        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        self.mel = knf.OnlineFbank(opts)
        self.model = encoder
        self.cache = encoder.zero
        self.blocks = []
        self.index = 0
        self.closed = False

    def push(self, audio):
        if self.closed:
            raise RuntimeError("Stream was already finalized")
        self.mel.accept_waveform(RATE, audio.tolist())
        while self.mel.num_frames_ready - self.index >= WINDOW:
            self._advance()

    def _advance(self):
        n = min(WINDOW, self.mel.num_frames_ready - self.index)
        x = np.full((1, WINDOW, 80), -23.02585, "f")
        for j in range(n):
            x[0, j] = self.mel.get_frame(self.index + j)
        feed = dict(zip(self.model.names, [x, *self.cache], strict=True))
        z, *self.cache = self.model.net.run(None, feed)
        self.blocks.append(z[0, : (n + 3) // 4])
        self.index += STEP

    def finish(self):
        if self.closed:
            raise RuntimeError("Stream was already finalized")
        self.closed = True
        self.mel.input_finished()
        while self.index < self.mel.num_frames_ready:
            self._advance()
        if not self.blocks:
            raise ValueError("Empty audio")
        return statistics(np.concatenate(self.blocks, axis=0))


def statistics(z):
    if z.ndim != 2 or z.shape[1] != WIDTH or not len(z):
        raise ValueError("Bad encoder output")
    t = np.linspace(-1, 1, len(z), dtype="f")
    return np.concatenate((z.mean(0), z.std(0), z.max(0), z.min(0), t @ z / len(z)))


class Preview:
    def __init__(self, models, path):
        self.encoder = PreviewEncoder(models)
        self.fingerprint = digest(path)
        with np.load(path, allow_pickle=False) as d:
            if str(d["encoder"]) != self.encoder.fingerprint:
                raise ValueError("Mismatched preview encoder")
            self.labels = tuple(d["labels"].tolist())
            self.binary = d["binary"]
            self.stop_mask = np.array([bool(stops(k)) for k in self.labels])
            self.mean, self.scale, self.command, self.language = (
                d[k] for k in ("mean", "scale", "command", "language")
            )
            for value, shape in [
                (self.binary, (5 * WIDTH + 1, 2)),
                (self.mean, (5 * WIDTH,)),
                (self.scale, (5 * WIDTH,)),
                (self.command, (5 * WIDTH + 1, len(self.labels))),
                (self.language, (5 * WIDTH + 1, 2)),
            ]:
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Malformed classifier")
            if (self.scale <= 0).any() or self.labels[0] != "other":
                raise ValueError("Invalid scaling or labels")

    def predict(self, vector):
        x = np.append(
            np.clip((vector - self.mean) / self.scale, -6, 6), np.float32(1.0)
        )
        p = softmax(x @ self.command)
        i = int(p.argmax())
        return (
            self.labels[i],
            float(p[i]),
            float(softmax(x @ self.language)[1]),
            float(p[self.stop_mask].sum()),
            float(softmax(x @ self.binary)[1]),
        )


def direct_english(seconds, english, prior, acoustic, mode):
    if mode in ("cascade", "stream", "stream_brief", "quick", "swift", "compact"):
        return seconds >= 1.65 and english >= 0.75 and not acoustic
    return seconds >= 1.85 and english >= 0.94 and prior >= 0.40 and not acoustic


def direct_command(phrase, confidence, seconds, acoustic):
    if phrase == "other" or not 0.35 <= seconds <= 1.65:
        return False
    hits = stops(phrase)
    if hits:
        return (
            confidence >= 0.995
            and len(words(phrase)) == 1
            and matches(hits[0], acoustic)
        )
    return confidence >= 0.985 and not acoustic


def reconcile(
    text,
    lang,
    route,
    phrase,
    confidence,
    duration,
    acoustic,
    english,
    mode,
    family=0.0,
    binary=0.0,
):
    if phrase == "other" or not 0.35 <= duration <= 1.9 or len(words(text)) > 2:
        return text, lang
    before = stops(text)
    after = stops(phrase)
    if (
        text == "стоп"
        and phrase in {"стой", "хватит", "stop"}
        and route.get("intent") == route.get("command")
        and route.get("command") in {"стой", "хватит", "stop"}
        and route.get("intent_score", 0) >= 0.70
        and route.get("p_command", 0) >= 0.75
        and (
            route["command"] != "stop"
            or (
                phrase == "stop"
                and english >= 0.75
                and route.get("encoder_en", 0) >= 0.25
            )
        )
    ):
        route["source"] = "command_consensus"
        return route["command"], "en" if route["command"] == "stop" else "ru"
    if before and before != after:
        return text, lang
    if (
        mode in ("cascade", "stream", "stream_brief")
        and not before
        and after == ["stop"]
        and len(words(phrase)) > 1
        and len(words(text)) == 1
        and duration <= 1.65
        and english >= 0.90
        and family >= 0.60
        and binary >= 0.95
        and not acoustic
    ):
        route["source"] = "dual_stop"
        return "stop", "en"
    agree = (
        route.get("intent") == phrase and route.get("intent_score", 0) >= 0.35
    ) or (route.get("command") == phrase and route.get("p_command", 0) >= 0.35)
    polarity = phrase in {"да", "нет", "yes", "no"} and (
        english > 0.8 if phrase.isascii() else english < 0.2
    )
    if (
        mode in ("cascade", "stream", "stream_brief", "quick", "swift", "compact")
        and polarity
        and confidence >= 0.7
        and not before
        and not acoustic
        and len(words(text)) == 1
    ):
        agree = True
    if after and not before:
        if confidence < 0.94 or not (agree or matches(after[0], acoustic)):
            return text, lang
    elif before:
        if confidence < 0.85 or len(words(text)) > 1:
            return text, lang
    elif (
        acoustic
        or not text
        or not (confidence >= 0.95 or (confidence >= 0.60 and agree))
    ):
        return text, lang
    if phrase == text.casefold():
        return text, lang
    route["source"] = "preview_agreement" if agree else "preview_command"
    return phrase, "en" if phrase.isascii() else "ru"
