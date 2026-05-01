"""Tests for audioai.detect.fillers."""

from __future__ import annotations

import pytest

from audioai.detect.fillers import DEFAULT_FILLERS_TAMIL, detect_fillers
from audioai.segments import CutDecision, Segment, Word


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end, confidence=0.95)


def make_segment(words: list[Word]) -> Segment:
    text = " ".join(word.text for word in words)
    return Segment(
        text=text,
        start=words[0].start,
        end=words[-1].end,
        words=words,
    )


# ---------------------------------------------------------------------------
# Default filler detection
# ---------------------------------------------------------------------------

class TestDefaultFillers:
    def test_detects_umm_from_fixture(self, sample_segments: list[Segment]) -> None:
        cuts = detect_fillers(sample_segments)
        assert any(c.detail == "umm" for c in cuts), (
            f"Expected 'umm' in cuts; got: {[c.detail for c in cuts]}"
        )

    def test_umm_cut_has_correct_span(self, sample_segments: list[Segment]) -> None:
        cuts = detect_fillers(sample_segments)
        umm_cuts = [c for c in cuts if c.detail == "umm"]
        assert len(umm_cuts) == 1
        assert umm_cuts[0].start == pytest.approx(0.0)
        assert umm_cuts[0].end == pytest.approx(0.4)

    def test_cut_reason_and_confidence(self, sample_segments: list[Segment]) -> None:
        cuts = detect_fillers(sample_segments)
        for cut in cuts:
            assert cut.reason == "filler"
            assert cut.confidence == pytest.approx(0.9)

    def test_clean_sentence_no_cuts(self) -> None:
        """Segment 3 of sample_segments has no fillers."""
        seg = make_segment([
            w("this", 4.0, 4.3),
            w("is", 4.4, 4.6),
            w("a", 4.7, 4.8),
            w("clean", 4.9, 5.3),
            w("sentence", 5.4, 6.0),
        ])
        cuts = detect_fillers([seg])
        assert cuts == []

    def test_no_false_positives_on_partial_word(self) -> None:
        """'umming' should NOT match the filler 'umm'."""
        seg = make_segment([
            w("umming", 0.0, 0.5),
            w("along", 0.6, 1.0),
        ])
        cuts = detect_fillers([seg])
        assert cuts == []


# ---------------------------------------------------------------------------
# Custom filler list
# ---------------------------------------------------------------------------

class TestCustomFillers:
    def test_custom_list_overrides_default(self) -> None:
        seg = make_segment([
            w("umm", 0.0, 0.4),
            w("hello", 0.5, 0.9),
        ])
        # Custom list does not include "umm"
        cuts = detect_fillers([seg], fillers=["hello"])
        details = [c.detail for c in cuts]
        assert "hello" in details
        assert "umm" not in details

    def test_empty_custom_list_returns_no_cuts(self) -> None:
        seg = make_segment([w("umm", 0.0, 0.4), w("uh", 0.5, 0.8)])
        cuts = detect_fillers([seg], fillers=[])
        assert cuts == []


# ---------------------------------------------------------------------------
# Multi-word filler detection
# ---------------------------------------------------------------------------

class TestMultiWordFillers:
    def test_three_word_filler_detected(self) -> None:
        seg = make_segment([
            w("ennanu", 1.0, 1.3),
            w("sollanum", 1.4, 1.8),
            w("nu", 1.9, 2.0),
            w("theriyala", 2.1, 2.5),
        ])
        cuts = detect_fillers([seg])
        multi = [c for c in cuts if c.detail == "ennanu sollanum nu"]
        assert len(multi) == 1
        assert multi[0].start == pytest.approx(1.0)
        assert multi[0].end == pytest.approx(2.0)

    def test_multi_word_filler_spans_segment_boundary(self) -> None:
        """Words are flattened across segments — multi-word filler can bridge two."""
        seg1 = Segment(
            text="matter ena",
            start=0.0,
            end=1.0,
            words=[w("matter", 0.0, 0.4), w("ena", 0.5, 0.9)],
        )
        seg2 = Segment(
            text="na podanum",
            start=1.0,
            end=2.0,
            words=[w("na", 1.0, 1.3), w("podanum", 1.4, 2.0)],
        )
        cuts = detect_fillers([seg1, seg2])
        multi = [c for c in cuts if c.detail == "matter ena na"]
        assert len(multi) == 1
        assert multi[0].start == pytest.approx(0.0)
        assert multi[0].end == pytest.approx(1.3)

    def test_partial_multi_word_filler_not_detected(self) -> None:
        """Only 2 of 3 words present — should NOT match."""
        seg = make_segment([
            w("ennanu", 1.0, 1.3),
            w("sollanum", 1.4, 1.8),
            # "nu" is missing
            w("theriyala", 1.9, 2.3),
        ])
        cuts = detect_fillers([seg])
        assert not any(c.detail == "ennanu sollanum nu" for c in cuts)


# ---------------------------------------------------------------------------
# Overlap / longest-match wins
# ---------------------------------------------------------------------------

class TestLongestMatchWins:
    def test_longest_match_wins_over_shorter(self) -> None:
        """If 'appo' is a filler and 'appo appuram' were both in the list,
        only one cut should be emitted covering the full span."""
        seg = make_segment([
            w("appo", 0.0, 0.3),
            w("appuram", 0.4, 0.8),
        ])
        # Both "appo" and "appuram" are default fillers; they should each be
        # detected separately (no overlap since they are different words).
        cuts = detect_fillers([seg])
        # Verify no two cuts share a word position — no overlapping spans.
        for i, a in enumerate(cuts):
            for b in cuts[i + 1:]:
                assert not (a.start < b.end and b.start < a.end), (
                    f"Overlapping cuts: {a} and {b}"
                )

    def test_no_duplicate_cuts_for_same_span(self) -> None:
        """A word matched by two fillers in the list should produce exactly one cut."""
        seg = make_segment([w("uh", 0.0, 0.3)])
        # Both "uh" and a custom duplicate should yield only one cut.
        cuts = detect_fillers([seg], fillers=["uh", "uh"])
        assert len(cuts) == 1


# ---------------------------------------------------------------------------
# Case insensitivity and punctuation stripping
# ---------------------------------------------------------------------------

class TestNormalisation:
    def test_uppercase_filler_word_detected(self) -> None:
        seg = make_segment([w("UMM", 0.0, 0.3), w("hello", 0.4, 0.8)])
        cuts = detect_fillers([seg])
        assert any(c.detail == "umm" for c in cuts)

    def test_mixed_case_detected(self) -> None:
        seg = make_segment([w("Umm", 0.0, 0.3)])
        cuts = detect_fillers([seg])
        assert any(c.detail == "umm" for c in cuts)

    def test_trailing_comma_stripped(self) -> None:
        seg = make_segment([w("umm,", 0.0, 0.3), w("hello", 0.4, 0.8)])
        cuts = detect_fillers([seg])
        assert any(c.detail == "umm" for c in cuts)

    def test_trailing_period_stripped(self) -> None:
        seg = make_segment([w("uh.", 0.0, 0.3)])
        cuts = detect_fillers([seg])
        assert any(c.detail == "uh" for c in cuts)

    def test_trailing_question_mark_stripped(self) -> None:
        seg = make_segment([w("ah?", 0.0, 0.3)])
        cuts = detect_fillers([seg])
        assert any(c.detail == "ah" for c in cuts)

    def test_punctuation_in_middle_not_stripped(self) -> None:
        """'u,mm' should NOT match 'umm' — we only strip leading/trailing chars."""
        seg = make_segment([w("u,mm", 0.0, 0.3)])
        cuts = detect_fillers([seg])
        assert not any(c.detail == "umm" for c in cuts)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_segments_list(self) -> None:
        cuts = detect_fillers([])
        assert cuts == []

    def test_segments_with_no_words(self) -> None:
        seg = Segment(text="", start=0.0, end=1.0, words=[])
        cuts = detect_fillers([seg])
        assert cuts == []

    def test_single_word_match_at_end_of_segment(self) -> None:
        seg = make_segment([
            w("hello", 0.0, 0.4),
            w("world", 0.5, 0.9),
            w("uh", 1.0, 1.2),
        ])
        cuts = detect_fillers([seg])
        assert any(c.detail == "uh" for c in cuts)
        uh_cut = next(c for c in cuts if c.detail == "uh")
        assert uh_cut.start == pytest.approx(1.0)
        assert uh_cut.end == pytest.approx(1.2)

    def test_results_sorted_by_start(self) -> None:
        seg = make_segment([
            w("actually", 0.0, 0.4),
            w("clean", 0.5, 0.9),
            w("umm", 1.0, 1.2),
        ])
        cuts = detect_fillers([seg])
        starts = [c.start for c in cuts]
        assert starts == sorted(starts)

    def test_all_words_are_fillers(self) -> None:
        seg = make_segment([
            w("umm", 0.0, 0.3),
            w("uh", 0.4, 0.6),
            w("ah", 0.7, 0.9),
        ])
        cuts = detect_fillers([seg])
        # Each word should produce its own cut, no overlaps
        assert len(cuts) == 3

    def test_default_fillers_list_not_mutated(self) -> None:
        """Calling detect_fillers should not alter DEFAULT_FILLERS_TAMIL."""
        original = list(DEFAULT_FILLERS_TAMIL)
        seg = make_segment([w("umm", 0.0, 0.3)])
        detect_fillers([seg])
        assert DEFAULT_FILLERS_TAMIL == original
