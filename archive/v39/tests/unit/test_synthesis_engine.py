from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from speechlab.synthesis import SpeechSynthesizer, SynthesisCancelled, normalize
from speechlab.synthesis.audio_trim import HOP, RATE, convert, trim_prefix
from speechlab.synthesis.chunking import clauses, stream
from speechlab.synthesis.piper import parameters

pytestmark = pytest.mark.unit


def packet(x):
    return SimpleNamespace(audio_float_array=np.array(x, dtype="f"), sample_rate=RATE)


@pytest.fixture()
def tts(monkeypatch):
    from speechlab.runtime import resources
    from speechlab.synthesis import engine

    voice = SimpleNamespace(
        synthesize=lambda text, syn_config: [
            packet(np.r_[np.zeros(3000), np.ones(400) * 0.25])
        ],
        phonemize=lambda text: [[text]],
    )
    monkeypatch.setattr(engine, "load_voices", lambda cfg: {"ru": voice, "en": voice})
    monkeypatch.setattr(resources, "configure", lambda cores: None)
    monkeypatch.setattr(resources, "check_memory", lambda limit: 32)
    config = SimpleNamespace(
        synthesis=SimpleNamespace(engine="piper", profile="precise_trim"),
        resources=SimpleNamespace(tts_cpu_cores=2, tts_memory_mb=1000),
    )
    return SpeechSynthesizer(config)


@pytest.mark.parametrize(
    ("lang", "text", "part"),
    [
        ("ru", "старинный замок", "zˈɑ"),
        ("ru", "старый замок", "ˈok"),
        ("ru", "1 сентября", "первого сентября"),
        ("en", "3:45 PM", "three forty five"),
        ("en", "Let's wind", "wˈaɪnd"),
        ("ru", "Сегодня 23 апреля, в 9:05.", "23 апреля, в 9:05"),
        ("en", "It was 10:21 AM.", "10:21 AM"),
    ],
)
def test_reference_pronunciation(lang, text, part):
    assert part in normalize(text, lang)


@pytest.mark.parametrize(("letter", "ipa"), [("К", "kˈɑ"), ("Ж", "ʒˈɛ"), ("Н", "ˈɛn")])
def test_isolated_letters(letter, ipa):
    assert ipa in normalize(f"Начнем на «{letter}».", "ru")


@pytest.mark.parametrize(
    ("text", "lang"), [("", "ru"), (" \n\t ", "en"), ("«»", "ru"), ("One", "de")]
)
def test_invalid_request(tts, tmp_path, text, lang):
    with pytest.raises(ValueError):
        tts.say(text, lang, tmp_path / "voice.wav")
    assert not list(tmp_path.iterdir())


def test_trim_preserves_quiet_onset_and_remainder():
    pcm = np.full(RATE, 10, dtype="<i2")
    pcm[2100:2200] = -16
    pcm[3000:3200] = 17
    pcm[3600] = -32768
    result = trim_prefix(pcm)
    assert np.array_equal(result, pcm[3000 - 640 :])
    assert np.shares_memory(result, pcm)
    assert np.max(np.abs(pcm[: len(pcm) - len(result)])) <= 16


@pytest.mark.parametrize("onset", [None, 0, 400, RATE // 2 + 1])
def test_silent_short_and_delayed_packets_are_unchanged(onset):
    pcm = np.zeros(RATE, dtype="<i2")
    if onset is not None:
        pcm[onset] = -32768
    assert np.array_equal(trim_prefix(pcm), pcm)


def test_trim_applies_to_first_packet_only():
    original = np.concatenate([np.zeros(5000), np.full(500, 0.2)]).astype("f")
    block = packet(original)
    voice = SimpleNamespace(synthesize=lambda text, syn_config: [block, block])
    actual = np.concatenate(list(stream(voice, "Давай.", "ru")))
    reference = (original * 32767).astype("<i2")
    assert np.array_equal(actual, np.concatenate([reference[5000 - 640 :], reference]))


def test_precise_trim_keeps_pronunciation_and_parameters():
    text = "В коробке 4 книги. Что дальше?"
    original = np.concatenate([np.zeros(2400), np.full(200, 0.2)])
    calls = []

    def synthesize(text, syn_config):
        calls.append((text, syn_config))
        return [packet(original)]

    voice = SimpleNamespace(synthesize=synthesize)
    raw = np.concatenate(list(stream(voice, text, "ru", trim=False)))
    trimmed = np.concatenate(list(stream(voice, text, "ru")))
    assert len(calls) == 4 and calls[:2] == calls[2:]
    assert np.array_equal(trimmed, raw[2400 - 640 :])
    assert not trimmed[840 : 840 + 1920].any()


def test_signal_and_packet_timestamps_are_separate(tts, tmp_path):
    path = tmp_path / "nested" / "example.wav"
    stats = tts.say("Пример.", "ru", path)
    pcm, rate = sf.read(path, dtype="int16")
    assert rate == RATE and pcm.ndim == 1 and sf.info(path).subtype == "PCM_16"
    assert len(pcm) == 1040 and stats["leading_s"] == 0.04
    assert stats["duration_s"] == len(pcm) / RATE
    assert stats["first_packet_s"] <= stats["first_s"] <= stats["wall_s"]
    assert stats["rtf"] == stats["wall_s"] / stats["duration_s"]
    assert stats["audible_estimate_s"] == stats["first_s"] + 0.04


def test_cancel_between_blocks_and_reuse(tts):
    it = tts.stream("Two words", "en")
    assert next(it).shape == (HOP,)
    with pytest.raises(RuntimeError, match="Another"):
        next(tts.stream("Other", "en"))
    tts.cancel()
    with pytest.raises(SynthesisCancelled):
        next(it)
    assert sum(len(x) for x in tts.stream("Again", "en")) == 1040


@pytest.mark.parametrize("mode", ["silent", "empty", "cancel", "nan"])
def test_failed_request_keeps_original(tts, tmp_path, mode):
    output = tmp_path / "original.wav"
    output.write_bytes(b"keep")

    def generate(text, syn_config):
        if mode == "cancel":
            yield packet([0.8])
            tts.cancel()
        if mode == "silent":
            yield packet([100 / 32767] * HOP)
        if mode == "nan":
            yield packet([np.nan])

    tts._voices["en"].synthesize = generate
    with pytest.raises(SynthesisCancelled if mode == "cancel" else ValueError):
        tts.say("Hello", "en", output)
    assert output.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [output]


def test_chunking_and_phoneme_trace(tts):
    assert list(clauses("First: second, and third! Other.")) == [
        "First:",
        "second,",
        "and third!",
        "Other.",
    ]
    assert tts.phoneme_trace("Let's wind", "en") == normalize("Let's wind", "en")
    assert sum(1 for _ in clauses("Next. " * 1000 + "End.")) == 1001


@pytest.mark.parametrize(
    ("text", "lang", "factor"),
    [
        ("Hello!", "en", 0.96),
        ("медленнее!", "ru", 1.13 * 1.13),
        ("старый замок", "ru", 1.13 * 1.06),
    ],
)
def test_length_scale(text, lang, factor):
    settings = parameters(text, lang, normalize(text, lang))
    assert settings.length_scale == factor
    assert (settings.noise_scale, settings.noise_w_scale, settings.volume) == (
        0.42,
        0.25,
        0.91,
    )


def test_audio_format_and_saturation():
    assert convert(np.array([-3, 0, 3], dtype="f"), RATE).tolist() == [-32768, 0, 32767]
    assert convert(np.ones(480, dtype="f"), 24000).size == 320
