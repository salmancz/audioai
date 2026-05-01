"""Core data model shared across all modules.

This is the SOURCE OF TRUTH for transcript and cut representations.
Every detect/* module produces CutDecision[]. The pipeline merges them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

CutReason = Literal["silence", "filler", "repeat", "restart", "manual"]


@dataclass
class Word:
    """A single word with timing in the source media."""

    text: str
    start: float
    end: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"Word end ({self.end}) before start ({self.start}): {self.text!r}"
            )


@dataclass
class Segment:
    """A transcribed segment, typically a sentence or phrase."""

    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"Segment end ({self.end}) before start ({self.start})"
            )


@dataclass
class CutDecision:
    """A single span of the source media to remove."""

    start: float
    end: float
    reason: CutReason
    detail: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(
                f"CutDecision end ({self.end}) must be > start ({self.start}); "
                f"reason={self.reason!r} detail={self.detail!r}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"CutDecision confidence ({self.confidence}) must be in [0, 1]"
            )

    @property
    def duration(self) -> float:
        return self.end - self.start
