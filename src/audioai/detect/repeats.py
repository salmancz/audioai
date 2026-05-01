"""Detect repeated words within a sliding time window and cut the earlier instance.

Language-agnostic text comparison (lowercased, stripped) — works for Tamil,
English, and Thanglish transcripts alike.
"""

from __future__ import annotations

import logging
from itertools import chain

from audioai.segments import CutDecision, Segment

logger = logging.getLogger(__name__)


def detect_repeats(
    segments: list[Segment],
    window_seconds: float = 2.0,
    min_word_length: int = 2,
) -> list[CutDecision]:
    """Detect same word repeated within a time window and flag the earlier instance.

    For each word at index *i*, the function looks back through all preceding
    words whose start time falls within ``window_seconds`` of ``words[i].start``.
    When a match is found the **earlier** occurrence is cut (we assume the
    speaker's second utterance is the intended one).

    Args:
        segments: Transcript segments produced by ``audioai.transcribe``.
        window_seconds: How far back (in seconds) to search for a duplicate.
        min_word_length: Minimum character length for a word to be considered.
            Prevents cutting short function words like "a" or "i".

    Returns:
        List of :class:`~audioai.segments.CutDecision` with ``reason="repeat"``
        and ``confidence=0.8``, sorted by start time.  Empty list when no
        repeats are found.
    """
    # Flatten all segments into a single word list sorted by start time.
    all_words = sorted(
        chain.from_iterable(seg.words for seg in segments),
        key=lambda w: w.start,
    )

    if not all_words:
        return []

    cuts: list[CutDecision] = []
    # Track which (start, end) spans have already been scheduled for cutting so
    # we never emit a duplicate CutDecision for the same earlier occurrence.
    already_cut: set[tuple[float, float]] = set()

    for i, word in enumerate(all_words):
        normalised = word.text.strip().lower().rstrip(".,!?;:'\"")
        if len(normalised) < min_word_length:
            continue

        # Look back through previous words within the time window.
        for j in range(i - 1, -1, -1):
            earlier = all_words[j]
            if word.start - earlier.start > window_seconds:
                # Words are sorted by start; anything further back is outside
                # the window too.
                break

            earlier_normalised = earlier.text.strip().lower().rstrip(".,!?;:'\"")
            if earlier_normalised != normalised:
                continue

            # Match found — cut the earlier instance unless already scheduled.
            span = (earlier.start, earlier.end)
            if span in already_cut:
                break  # earlier already flagged; nothing more to do for word i

            if earlier.end <= earlier.start:
                logger.warning(
                    "Skipping inverted word span: start=%.3f end=%.3f text=%r",
                    earlier.start,
                    earlier.end,
                    earlier.text,
                )
                break

            already_cut.add(span)
            cuts.append(
                CutDecision(
                    start=earlier.start,
                    end=earlier.end,
                    reason="repeat",
                    detail=f"{normalised!r} repeated",
                    confidence=0.8,
                )
            )
            logger.debug(
                "Repeat detected: %r at %.3f–%.3f (repeated at %.3f)",
                normalised,
                earlier.start,
                earlier.end,
                word.start,
            )
            break  # one cut per trigger word is sufficient

    cuts.sort(key=lambda c: c.start)
    return cuts
