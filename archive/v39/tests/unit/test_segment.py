import numpy as np
import pytest

from speechlab.core.common import HOP, SEC, read_rows, write_rows
from speechlab.recognition.ctc import mel_filters, stops
from speechlab.streaming.segment import Segmenter, Turn, prediction


def test_no_impulse_trigger_and_hangover():
    seg = Segmenter()
    zero = np.zeros(HOP, "f")
    for i, p in enumerate([1, 0, 0, 0, 0, 0, 1, 1], start=1):
        assert seg.feed(zero, p, i * SEC) is None
    assert seg.feed(zero, 1, 9 * SEC).size == 9 * HOP
    assert not seg.complete(9 * SEC + 0.26)
    assert seg.complete(9 * SEC + 0.28)


def test_keywords():
    assert stops("Стоп! Стоп. Стой, хватит. Stop!") == [
        "стоп",
        "стой",
        "хватит",
        "stop",
    ]
    assert not stops("Стопка, постой, nonstop, хватитли.")


def test_language_and_keyword_time():
    a = Turn(0.1, 0.9, "стоп", "ru", 1.13, 1.21, ["стоп"], 0.81)
    b = Turn(1.4, 2.2, "stop please", "en", 2.5, 2.7, ["stop"], 2.0)
    row = prediction("id", [a, b])
    assert row["lang"] == "en" and row["text_s"] == 2.7
    assert row["keyword_s"] == 0.81 and row["keywords"] == "стоп;stop"
    assert prediction("id", [])["lang"] == "none"


def test_ctc_bank():
    filters = mel_filters()
    assert filters.shape == (64, 161)
    assert np.all((filters >= 0) & (filters <= 1))


def test_csv_not_committed_on_error(tmp_path):
    dest = tmp_path / "output.csv"
    write_rows(dest, ["text"], [{"text": "да, нет"}])

    def invalid():
        yield {"text": "test"}
        raise ValueError

    with pytest.raises(ValueError):
        write_rows(dest, ["text"], invalid())
    assert read_rows(dest) == [{"text": "да, нет"}]
