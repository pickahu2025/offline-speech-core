"""Opt-in tests for the closed fixture, never downloaded from CI."""

import os
from pathlib import Path

import pytest

from speechlab.core.config import load_config
from evaluation.data import partitions
from evaluation.quality import official
from evaluation.regression import paired

pytestmark = [pytest.mark.dataset, pytest.mark.regression]


def private_folder(key: str) -> Path:
    value = os.environ.get(key)
    if not value:
        pytest.skip(f"{key} is not set")
    return Path(value)


def test_closed_reference(tmp_path):
    task = private_folder("SPEECHLAB_TASK")
    baseline = private_folder("SPEECHLAB_BASELINE")
    config = load_config(os.environ.get("SPEECHLAB_CONFIG", "configs/default.toml"))
    train, valid = partitions(task, config.models)
    assert len(train) == 1210 and len(valid) == 214
    report = paired(baseline, baseline)
    assert report["equivalent"] and report["segments_before"] == 237
    result, local = official(task, tmp_path, baseline / "predictions.csv", valid)
    assert local["errors"] == 135 and local["words"] == 725
    assert (
        result["addressed"]["f1"] == 0.9547 and result["language"]["accuracy"] == 0.9534
    )
    assert result["endpoint"]["eos_n"] == 161
    assert result["endpoint"]["cut_early_over_0.1s"] == 5


def test_matching_development_output():
    baseline = private_folder("SPEECHLAB_BASELINE")
    result = paired(baseline, private_folder("SPEECHLAB_RUN"))
    assert result["items"] == 214
    assert result["equivalent"]
