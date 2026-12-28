from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(slots=True, frozen=True)
class SpeechEvent:
    type: Literal["interrupt", "final"]
    time: float
    text: str = ""
    language: str = "none"
    addressed: bool = False
    words: tuple[str, ...] = ()
    source: str = ""
    start_s: float | None = None
    end_s: float | None = None
    eos_s: float | None = None
    address_score: float | None = None
    keyword_s: float | None = None

    @classmethod
    def from_result(cls, record: dict) -> SpeechEvent:
        if record["type"] == "interrupt":
            return cls(
                "interrupt",
                record["time"],
                addressed=True,
                words=tuple(record["words"]),
                source=record["source"],
            )
        if record["type"] != "final":
            raise ValueError("Unknown speech event")
        return cls(
            "final",
            record["text_s"],
            record["text"],
            record["lang"],
            bool(record["keywords"] or record["text"]),
            tuple(record["keywords"]),
            start_s=record["start_s"],
            end_s=record["end_s"],
            eos_s=record["eos_s"],
            address_score=record["address_score"],
            keyword_s=record["keyword_s"],
        )

    def as_dict(self) -> dict:
        return asdict(self)
