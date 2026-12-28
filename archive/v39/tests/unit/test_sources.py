from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from speechlab.audio import AudioBlock, PcmSource, WavSource


class Fragmented(BytesIO):
    def read(self, n=-1):
        return super().read(min(37, n))


@pytest.mark.parametrize("n", [1, 319, 320, 321, 652])
@pytest.mark.parametrize("extension", ["wav", "flac"])
def test_sources_agree(tmp_path, n, extension):
    raw = np.random.default_rng(190).integers(-32768, 32768, size=(n, 6), dtype="<i2")
    raw[0, 0:2] = (-32768, 32767)
    path = tmp_path / f"input.{extension}"
    sf.write(path, raw, 16000, subtype="PCM_16")
    blocks = list(PcmSource(Fragmented(raw.tobytes())))
    assert len(blocks) == (n + 319) // 320
    for index, (pcm, file) in enumerate(zip(blocks, WavSource(path), strict=True)):
        assert pcm.valid_samples == file.valid_samples == min(320, n - index * 320)
        assert file.sample_offset == index * 320 == pcm.sample_offset
        assert pcm.timestamp == pytest.approx(0.02 * index)
        assert pcm.samples.dtype == np.float32
        np.testing.assert_array_equal(file.samples, pcm.samples)
        assert not file.samples[file.valid_samples :].any()
    reconstructed = np.concatenate([x.samples[: x.valid_samples] for x in blocks])
    np.testing.assert_array_equal(reconstructed * 32768, raw)


@pytest.mark.parametrize(
    "n,rate,channels", [(0, 16000, 6), (10, 8000, 6), (10, 16000, 1), (10, 16000, 5)]
)
def test_wrong_input(tmp_path, n, rate, channels):
    file = tmp_path / "x.wav"
    sf.write(file, np.zeros((n, channels)), rate, subtype="PCM_16")
    with pytest.raises(ValueError):
        list(WavSource(file))


@pytest.mark.parametrize("extra", range(1, 12))
def test_truncated(extra):
    with pytest.raises(ValueError, match="Incomplete"):
        list(PcmSource(Fragmented(bytes(3840 + extra))))
    assert list(PcmSource(BytesIO())) == []


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_finite(bad):
    x = np.zeros((320, 6), "f")
    x[0, 3] = bad
    with pytest.raises(ValueError):
        AudioBlock(x, 0, 320)
    x[0, 3] = 0
    x[-1, :] = 1
    with pytest.raises(ValueError):
        AudioBlock(x, 0, 319)
