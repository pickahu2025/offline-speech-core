from pathlib import Path

import numpy as np
import pytest

from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual
from speechlab.recognition.language import WIDTH, LanguageHead, features

ROOT = Path(__file__).resolve().parents[2]


def inputs():
    generator = np.random.default_rng(51)
    return tuple(
        (generator.normal(0, 0.2, (1, 11, c)).astype("f") for c in (34, 768, 768))
    )


def test_real_head():
    head = LanguageHead(ROOT / "models/lid_06.npz")
    assert 0 <= head(inputs()) <= 1
    assert len(head.fingerprint) == 64


def test_corrupt_features():
    outputs = inputs()
    outputs[1][0, 2, 1] = np.nan
    with pytest.raises(ValueError):
        features(outputs)


def test_bad_matrix(tmp_path):
    path = tmp_path / "broken.npz"
    np.savez(path, mean=np.zeros(WIDTH - 1))
    with pytest.raises(ValueError):
        LanguageHead(path)


@pytest.mark.parametrize(
    "setting,length,expected",
    [
        ("trim", 25599, 25599),
        ("trim", 25600, 24640),
        ("original", 30000, 30000),
        ("pad", 25600, 32000),
    ],
)
def test_context(setting, length, expected):

    class Mock:
        def create_stream(self):
            return self

        def accept_waveform(self, rate, audio):
            assert len(audio) == expected

        def decode_stream(self, stream):
            self.result = self
            self.text = "ok"

    asr = Bilingual.__new__(Bilingual)
    asr.en = Mock()
    asr.en_context = setting
    assert asr.english(np.zeros(length, "f")) == "ok"


@pytest.mark.parametrize(
    "first,full,expected,n",
    [
        ("okay", "", "", 2),
        ("hello", "hello", "hello", 2),
        ("stop", "", "stop", 1),
        ("good night", "", "good night", 1),
        ("", "", "", 1),
        ("OK", "...", "", 2),
    ],
)
def test_guarded_fallback(first, full, expected, n):
    asr = Bilingual.__new__(Bilingual)
    asr.en_context = "guarded"
    sizes = []

    def decode(audio):
        sizes.append(len(audio))
        return first if len(sizes) == 1 else full

    asr._english = decode
    assert asr.english(np.zeros(32000, "f")) == expected
    assert sizes == [31040, 32000][:n]
