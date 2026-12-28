import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from speechlab.core.config import ConfigurationError, load_config, validate_config
from speechlab.core.events import SpeechEvent
from speechlab.detection.evidence import Evidence
from speechlab.runtime.engine import Recording, SpeechEngine
from speechlab.streaming.turn_context import retain

ROOT = Path(__file__).resolve().parents[2]


def test_runtime_dependency_direction():
    root = ROOT / "src/speechlab"
    for file in root.rglob("*.py"):
        for n in ast.walk(ast.parse(file.read_text())):
            if isinstance(n, ast.ImportFrom) and not n.level:
                assert n.module.split(".")[0] not in {
                    "research",
                    "training",
                    "evaluation",
                    "qa",
                    "benchmark",
                    "torch",
                    "scripts",
                }
            if isinstance(n, ast.Import):
                assert all(
                    a.name.split(".")[0]
                    not in {
                        "torch",
                        "evaluation",
                        "research",
                        "training",
                        "qa",
                        "scripts",
                    }
                    for a in n.names
                )


def test_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = [
        load_config(ROOT / "configs" / f"{p}.toml") for p in ("default", "raspberry_pi")
    ]
    assert a == b and a.models == ROOT / "models"


@pytest.mark.parametrize(
    "name,value",
    [
        ("aligned", False),
        ("endpoint_ms", 259),
        ("carry", False),
        ("context_mode", "off"),
        ("sensitive", False),
    ],
)
def test_incompatible(name, value):
    c = load_config(ROOT / "configs/default.toml")
    with pytest.raises(ConfigurationError):
        validate_config(
            replace(c, segmentation=replace(c.segmentation, **{name: value}))
        )


@pytest.mark.parametrize(
    "old,new",
    [
        ("16000", "8000"),
        ("channels = 6", "channels = true"),
        ('profile = "balanced"', 'unknown = "balanced"'),
        ("offline = true", "offline = false"),
        ("ctc_rescoring = false", "ctc_rescoring = true"),
    ],
)
def test_bad_config(tmp_path, old, new):
    file = tmp_path / "default.toml"
    file.write_text((ROOT / "configs/default.toml").read_text().replace(old, new))
    with pytest.raises(ConfigurationError):
        load_config(file)


def test_language_history_is_bound_to_recording():
    engine = object.__new__(SpeechEngine)
    engine.config = load_config(ROOT / "configs/default.toml")

    def recorded(p):
        return [{"discarded": "presence", "route": {"original_en": p}}]

    a = Recording([], recorded(0.8))
    engine.pipe = SimpleNamespace(trace=recorded(0.2))
    assert engine.row("example", a)["lang"] == "en"
    assert engine.row("empty", [])["lang"] == "none"


def test_stop_issued_once_and_reset_for_next_turn():
    events = []
    for start in [1.0, 1.04]:
        record = Evidence()
        record.accept(["стоп", "stop"], "stream_kws", start, events.append)
        record.accept(["stop"], "final_asr", start + 0.02, events.append)
    parsed = list(map(SpeechEvent.from_result, events))
    assert [e.time for e in parsed] == [1.0, 1.04]
    assert all(
        e.type == "interrupt" and e.source == "stream_kws" and len(e.words) == 1
        for e in parsed
    )


@pytest.mark.parametrize("n", range(6))
def test_paired_history(n):
    data = range(11)
    a, b = retain(
        SimpleNamespace(history=data), SimpleNamespace(frames=range(10, 21)), n * 320
    )
    assert a == tuple(range(11 - n, 11))
    assert b == tuple(range(21 - n, 21))
