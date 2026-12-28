from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from .common import RATE, SEC
from .frontend import blocks
from .offline import session
from .runtime import Detector


def fbank(audio):
    import kaldi_native_fbank as knf

    cfg = knf.FbankOptions()
    cfg.frame_opts.dither = 0
    cfg.frame_opts.snip_edges = False
    cfg.frame_opts.window_type = "hann"
    cfg.frame_opts.remove_dc_offset = False
    cfg.mel_opts.low_freq = 0
    cfg.mel_opts.high_freq = 0
    cfg.mel_opts.num_bins = 80
    cfg.mel_opts.is_librosa = True
    cfg.use_log_floor = False
    cfg.eps = 2.0**-24
    bank = knf.OnlineFbank(cfg)
    bank.accept_waveform(RATE, audio.tolist())
    bank.input_finished()
    x = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    return ((x - x.mean(0)) / (x.std(0, ddof=1) + 1e-5)).T[None].astype("f")


def encode(model, audio):
    x = fbank(audio)
    logits, h = model.run(
        None, {"audio_signal": x, "length": np.array([x.shape[2]], np.int64)}
    )
    return logits[0], h[0]


def init(models, secondary, folder, graph):
    global recognizer, primary, sentence, mic
    mic = folder / "mic"
    with np.load(models / "frontend.npz", allow_pickle=False) as f:
        w = f["echo"]
    primary = Detector(models, w)
    sentence = Detector(secondary, w)
    for det in [primary, sentence]:
        if (det.data["seed"], det.data["validation"]) != (51, 0.15):
            raise ValueError("Wrong validation split")
    recognizer = session(graph, 1)


def record(item):
    seed, r = item
    rng = np.random.default_rng(seed)
    start = max(0, int(float(r["speech_start_s"]) / SEC) - 10)
    end = int(float(r["speech_end_s"]) / SEC) + 14
    stream = (sentence if end - start >= 75 else primary).stream()
    chunks = []
    for i, (block, _) in enumerate(blocks(mic / (r["id"] + ".wav"))):
        if i >= end:
            break
        frame = stream.push(block)
        if i >= start:
            chunks.append(frame.audio)
    audio = np.concatenate(chunks)
    views = [audio]
    for speed in [int(rng.integers(93, 100)), int(rng.integers(101, 108))]:
        shift = int(rng.integers(0, min(len(audio) // 6, 1920)))
        views.append(resample_poly(audio[shift:], 100, speed).astype("f"))
    return [encode(recognizer, a) for a in views]
