"""Tests for audioai.detect.repeats."""

from __future__ import annotations

import pytest

from audioai.detect.repeats import detect_repeats
from audioai.segments import Segment, Word


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end, confidence=0.95)


def _seg(text: str, start: float, end: float, words: list[Word]) -> Segment:
    return Segment(text=text, start=start, end=end, words=words)


# ---------------------------------------------------------------------------
# Tests using the shared fixture
# ---------------------------------------------------------------------------


def test_detects_repeat_in_sample_segments(sample_segments: list[Segment]) -> None:
    """Segment 2 has 'naan naan vanthen' — the first 'naan' must be flagged."""
    cuts = detect_repeats(sample_segments)
    assert len(cuts) == 1
    cut = cuts[0]
    assert cut.reason == "repeat"
    assert cut.start == pytest.approx(2.0)
    assert cut.end == pytest.approx(2.4)
    assert "naan" in cut.detail
    assert cut.confidence == pytest.approx(0.8)


def test_clean_segment_produces_no_cuts(sample_segments: list[Segment]) -> None:
    """Segment 3 ('this is a clean sentence') has no repeats."""
    seg3 = sample_segments[2:]
    cuts = detect_repeats(seg3)
    assert cuts == []


# ---------------------------------------------------------------------------
# Standalone unit tests (no fixture dependency)
# ---------------------------------------------------------------------------


def test_short_word_not_flagged() -> None:
    """Words shorter than min_word_length should never be cut, even if repeated."""
    seg = _seg(
        "a a a",
        0.0,
        1.0,
        [_w("a", 0.0, 0.3), _w("a", 0.4, 0.6), _w("a", 0.7, 1.0)],
    )
    cuts = detect_repeats([seg])
    assert cuts == []


def test_tight_window_prevents_distant_match() -> None:
    """With window_seconds=0.1 words 1.5 s apart should NOT match."""
    seg = _seg(
        "hello world hello",
        0.0,
        4.0,
        [_w("hello", 0.0, 0.5), _w("world", 1.0, 1.5), _w("hello", 2.0, 2.5)],
    )
    cuts = detect_repeats([seg], window_seconds=0.1)
    assert cuts == []


def test_case_insensitivity() -> None:
    """'Hello' and 'hello' must be treated as the same word."""
    seg = _seg(
        "Hello hello",
        0.0,
        2.0,
        [_w("Hello", 0.0, 0.8), _w("hello", 1.0, 1.8)],
    )
    cuts = detect_repeats([seg])
    assert len(cuts) == 1
    assert cuts[0].start == pytest.approx(0.0)
    assert cuts[0].end == pytest.approx(0.8)


def test_empty_segments_returns_empty_list() -> None:
    cuts = detect_repeats([])
    assert cuts == []


def test_punctuation_stripped() -> None:
    """'naan,' and 'naan' must be treated as the same word."""
    seg = _seg(
        "naan, naan",
        0.0,
        2.0,
        [_w("naan,", 0.0, 0.8), _w("naan", 1.0, 1.8)],
    )
    cuts = detect_repeats([seg])
    assert len(cuts) == 1
    assert cuts[0].start == pytest.approx(0.0)


def test_no_duplicate_cuts_for_triple_repeat() -> None:
    """If word A is repeated by B and then by C, emit only ONE cut for A."""
    seg = _seg(
        "go go go",
        0.0,
        3.0,
        [_w("go", 0.0, 0.5), _w("go", 1.0, 1.5), _w("go", 2.0, 2.5)],
    )
    cuts = detect_repeats([seg])
    # The first "go" should be cut exactly once.
    starts = [c.start for c in cuts]
    assert starts.count(0.0) == 1


def test_window_seconds_respected() -> None:
    """Words within window should be caught; words outside should not."""
    seg = _seg(
        "word filler word",
        0.0,
        6.0,
        [
            _w("word", 0.0, 0.5),
            _w("filler", 1.0, 1.5),
            _w("word", 2.0, 2.5),  # 2.0 s after first — inside default 2 s window
        ],
    )
    cuts = detect_repeats([seg], window_seconds=2.0)
    assert len(cuts) == 1
    assert cuts[0].start == pytest.approx(0.0)


def test_sorted_output() -> None:
    """CutDecisions must be returned sorted by start time."""
    seg1 = _seg("aa aa", 0.0, 2.0, [_w("aa", 0.0, 0.8), _w("aa", 1.0, 1.8)])
    seg2 = _seg("bb bb", 3.0, 5.0, [_w("bb", 3.0, 3.8), _w("bb", 4.0, 4.8)])
    cuts = detect_repeats([seg2, seg1])  # intentionally reversed
    assert cuts[0].start < cuts[1].start
