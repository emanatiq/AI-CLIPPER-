from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Sentence:
    start: float
    end: float
    text: str


@dataclass
class Clip:
    start: float
    end: float
    score: float = 0.0
    hook: float = 0.0
    complete: float = 0.0
    reason: str = ""
    method: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 2)
        return d
