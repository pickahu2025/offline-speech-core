from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from speechlab.recognition.bilingual import BilingualRecognizer as Bilingual
from speechlab.recognition.ctc import ALPHABET, RussianCTC
from speechlab.recognition.router import GRAPH
from speechlab.recognition.russian import (
    BLANK,
    RussianAdapter,
    beam_search,
    prefer_russian,
    use_correction,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/russian.npz"
MANIFEST = {
    r["path"]: r["sha256"]
    for r in json.loads((ROOT / "models/manifest.json").read_text())["models"].values()
}


def test_bad_encoder():
    with pytest.raises(ValueError, match="Wrong encoder"):
        RussianAdapter(MODEL, "wrong")


def test_correction_matches_direct_numpy():
    rng = np.random.default_rng(42)
    model = RussianAdapter(MODEL, MANIFEST[GRAPH])
    features = rng.normal(size=(5, 1536)).astype("f")
    with np.load(MODEL, allow_pickle=False) as d:
        hidden = np.tanh(
            np.clip((features - d["center"]) / d["scale"], -6, 6) @ d["w1"] + d["b1"]
        )
        np.testing.assert_allclose(
            model.correction(features), hidden @ d["w2"] + d["b2"], atol=2e-05
        )


def test_ctc_model_does_not_mutate_frame_scores():
    rng = np.random.default_rng(1)
    model = RussianAdapter(MODEL, MANIFEST[GRAPH])
    scores = rng.normal(size=(1, 12, 34)).astype("f")
    saved = scores.copy()
    outputs = (scores, np.zeros((1, 12, 768), "f"), np.ones((1, 12, 768), "f"))
    assert model.decode(outputs, 0, 0, 1) == RussianCTC.decode(saved[0])[0]
    model.decode(outputs, 0.5, 0.5, 1)
    model.decode(outputs, 0.5, 0.5, 6)
    np.testing.assert_array_equal(scores, saved)


@pytest.mark.parametrize("seed", range(4))
def test_prefix_search_matches_exhaustive_alignment(seed):
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0.1, 0.8, (4, 3))
    scores /= scores.sum(1, keepdims=True)
    symbols = [1, 2, BLANK]
    total = defaultdict(float)
    for path in product(range(3), repeat=4):
        word = "".join(
            (
                ALPHABET[symbols[k]]
                for i, k in enumerate(path)
                if k != 2 and (not i or path[i - 1] != k)
            )
        )
        total[word] += np.prod([scores[i, j] for i, j in enumerate(path)])
    logits = np.full((4, 34), -100.0)
    logits[:, symbols] = np.log(scores)
    assert beam_search(logits, 100) == max(total, key=total.get)


@pytest.mark.parametrize(
    "old,new,events",
    [
        ("стой", "стол", []),
        ("стол", "стой", []),
        ("жду", "иду", ["хватит"]),
        ("мир", "", []),
        ("а", "а", []),
    ],
)
def test_stop_boundaries(old, new, events):
    assert not use_correction(old, new, events)


def test_safe_ctc_replacement():
    assert use_correction("стоят", "стоит", [])
    assert prefer_russian("подожди минуту", -0.2, 0.09)
    assert not prefer_russian("подожди минуту", -0.2, 0.6)
    assert not prefer_russian("да", -0.12, 0.2)
    assert prefer_russian("стой", -0.41, 0.7)


def test_precomputed_path_reuses_encoder():
    net = object.__new__(Bilingual)
    net.router = Mock(
        intent=None, short_vote=None, frame_en=None, refined="стоит", adapter=True
    )
    net.ru_counts = Counter()
    result = net.verified(
        np.zeros(32000), 0.15, [], ("стоят", -0.25, 0.2, "other", 0.1)
    )
    net.router.predict.assert_not_called()
    assert result == ("стоит", "ru")
    assert net.decision["source"] == "adapted_ctc"
    assert net.ru_counts["updated"] == 1


def test_guard_rejects_spurious_word():
    net = object.__new__(Bilingual)
    net.router = Mock(
        intent=None,
        short_vote=None,
        frame_en=None,
        refined="стоит в углу",
        adapter=True,
        ru_mode="guarded",
    )
    net.ru_counts = Counter()
    result = net.verified(
        np.zeros(32000), 0.15, [], ("стоит", -0.25, 0.2, "other", 0.1)
    )
    assert result == ("стоит", "ru")
    assert net.ru_counts["rejected"] == 1
    assert not net.ru_counts["updated"]
