"""Detect filler words and phrases in a transcript.

Supports single-word fillers ("umm") and multi-word fillers ("ennanu sollanum nu").
Tamil-aware: the default list includes common Tamil/Thanglish hesitation tokens.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from audioai.segments import CutDecision, Segment, Word

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

DEFAULT_FILLERS_TAMIL: list[str] = [
    "umm",
    "uh",
    "ah",
    "aana",
    "actually",
    "basically",
    "appo",
    "appuram",
    "ennada",
    "ennanu sollanum nu",
    "matter ena na",
]

# Characters stripped from each word before comparison.
_STRIP_CHARS = ".,?!:;"


def detect_fillers(
    segments: list[Segment],
    fillers: list[str] | None = None,
) -> list[CutDecision]:
    """Match filler words/phrases in a transcript and return cut ranges.

    Multi-word fillers are matched across consecutive Word entries.
    If a word position matches multiple fillers, the longest match wins
    (no overlapping cuts emitted for the same span).

    Args:
        segments: Transcript segments produced by transcribe().
        fillers: Custom filler list. Defaults to DEFAULT_FILLERS_TAMIL when None.

    Returns:
        List of CutDecision with reason="filler" and confidence=0.9,
        sorted by start time.  Empty list when no fillers found.
    """
    active_fillers = fillers if fillers is not None else DEFAULT_FILLERS_TAMIL

    if not segments or not active_fillers:
        return []

    # Pre-process filler list: split multi-word fillers into token lists,
    # sort longest-first so longest match wins when positions overlap.
    filler_tokens: list[list[str]] = sorted(
        [f.lower().split() for f in active_fillers],
        key=lambda t: len(t),
        reverse=True,
    )

    # Flatten all words across segments into a single list.
    words: list[Word] = [w for seg in segments for w in seg.words]

    if not words:
        return []

    # Pre-normalise word texts once.
    normalised: list[str] = [w.text.lower().strip(_STRIP_CHARS) for w in words]

    cuts: list[CutDecision] = []
    # Track which word indices have already been claimed by a cut so we do
    # not emit overlapping decisions.
    claimed: set[int] = set()

    for i in range(len(words)):
        if i in claimed:
            continue

        best_tokens: list[str] | None = None
        best_length = 0

        for tokens in filler_tokens:
            n = len(tokens)
            if i + n > len(words):
                continue
            # Check every token in the candidate phrase.
            if all(normalised[i + j] == tokens[j] for j in range(n)):
                if n > best_length:
                    best_length = n
                    best_tokens = tokens

        if best_tokens is None:
            continue

        n = best_length
        # Ensure none of the matched positions are already claimed.
        span_indices = range(i, i + n)
        if any(idx in claimed for idx in span_indices):
            continue

        first_word = words[i]
        last_word = words[i + n - 1]
        matched_phrase = " ".join(best_tokens)

        cuts.append(
            CutDecision(
                start=first_word.start,
                end=last_word.end,
                reason="filler",
                detail=matched_phrase,
                confidence=0.9,
            )
        )
        logger.debug(
            "Filler detected: %r at %.3f–%.3f",
            matched_phrase,
            first_word.start,
            last_word.end,
        )
        claimed.update(span_indices)

    cuts.sort(key=lambda c: c.start)
    return cuts
