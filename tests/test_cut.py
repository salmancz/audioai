"""Tests for audioai.cut — merge_cuts, invert_cuts, apply_cuts."""

from __future__ import annotations

from pathlib import Path

import pytest

from audioai.cut import apply_cuts, invert_cuts, merge_cuts
from audioai.segments import CutDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cut(start: float, end: float, reason: str = "silence") -> CutDecision:
    return CutDecision(start=start, end=end, reason=reason, detail="test")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# merge_cuts
# ---------------------------------------------------------------------------


class TestMergeCuts:
    def test_empty_list_returns_empty(self) -> None:
        assert merge_cuts([]) == []

    def test_single_cut_returns_single_tuple(self) -> None:
        result = merge_cuts([_cut(1.0, 2.0)])
        assert result == [(1.0, 2.0)]

    def test_two_non_overlapping_cuts_preserved(self) -> None:
        # Gap between 2.0 and 3.0 is 1.0 s — well beyond any buffer.
        result = merge_cuts([_cut(0.0, 1.0), _cut(3.0, 4.0)], buffer_ms=50)
        assert result == [(0.0, 1.0), (3.0, 4.0)]

    def test_overlapping_cuts_merged(self) -> None:
        result = merge_cuts([_cut(0.0, 2.0), _cut(1.5, 3.0)])
        assert result == [(0.0, 3.0)]

    def test_adjacent_within_buffer_merged(self) -> None:
        # Gap of 40 ms < buffer_ms=50 ms → should merge.
        result = merge_cuts([_cut(0.0, 1.0), _cut(1.04, 2.0)], buffer_ms=50)
        assert len(result) == 1
        assert result[0][0] == pytest.approx(0.0)
        assert result[0][1] == pytest.approx(2.0)

    def test_adjacent_beyond_buffer_kept_separate(self) -> None:
        # Gap of 200 ms > buffer_ms=50 ms → should stay separate.
        result = merge_cuts([_cut(0.0, 1.0), _cut(1.2, 2.0)], buffer_ms=50)
        assert len(result) == 2
        assert result[0] == (0.0, 1.0)
        assert result[1] == (1.2, 2.0)

    def test_unsorted_input_produces_sorted_output(self) -> None:
        result = merge_cuts([_cut(5.0, 6.0), _cut(1.0, 2.0), _cut(3.0, 4.0)])
        assert result == [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]

    def test_multiple_overlapping_all_merged(self) -> None:
        # Three overlapping cuts should collapse into one.
        result = merge_cuts([_cut(0.0, 3.0), _cut(1.0, 4.0), _cut(2.0, 5.0)])
        assert result == [(0.0, 5.0)]

    def test_output_range_never_narrower_than_input(self) -> None:
        cuts = [_cut(1.0, 3.0), _cut(2.5, 4.0)]
        result = merge_cuts(cuts)
        assert len(result) == 1
        start, end = result[0]
        assert start <= 1.0
        assert end >= 4.0


# ---------------------------------------------------------------------------
# invert_cuts
# ---------------------------------------------------------------------------


class TestInvertCuts:
    def test_no_cuts_returns_full_span(self) -> None:
        result = invert_cuts([], total_duration=10.0)
        assert result == [(0.0, 10.0)]

    def test_cuts_cover_everything_returns_empty(self) -> None:
        result = invert_cuts([(0.0, 5.0)], total_duration=5.0)
        assert result == []

    def test_cut_at_start(self) -> None:
        result = invert_cuts([(0.0, 1.0)], total_duration=5.0)
        assert result == [(1.0, 5.0)]

    def test_cut_at_end(self) -> None:
        result = invert_cuts([(4.0, 5.0)], total_duration=5.0)
        assert result == [(0.0, 4.0)]

    def test_cut_in_middle(self) -> None:
        result = invert_cuts([(2.0, 3.0)], total_duration=5.0)
        assert result == [(0.0, 2.0), (3.0, 5.0)]

    def test_multiple_cuts(self) -> None:
        result = invert_cuts([(1.0, 2.0), (3.0, 4.0)], total_duration=5.0)
        assert result == [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]

    def test_out_of_range_start_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            invert_cuts([(-0.5, 1.0)], total_duration=5.0)

    def test_out_of_range_end_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            invert_cuts([(3.0, 6.0)], total_duration=5.0)

    def test_unsorted_cuts_raise(self) -> None:
        with pytest.raises(ValueError, match="sorted and disjoint"):
            invert_cuts([(3.0, 4.0), (1.0, 2.0)], total_duration=5.0)

    def test_overlapping_cuts_raise(self) -> None:
        with pytest.raises(ValueError, match="sorted and disjoint"):
            invert_cuts([(0.0, 2.0), (1.0, 3.0)], total_duration=5.0)


# ---------------------------------------------------------------------------
# apply_cuts  (integration — requires ffmpeg)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestApplyCuts:
    def test_basic_cut_produces_output(self, tiny_video: Path, tmp_path: Path) -> None:
        out = tmp_path / "out.mp4"
        result = apply_cuts(tiny_video, [(0.0, 1.0)], out)
        assert result == out
        assert out.exists()
        assert out.stat().st_size > 0

    def test_empty_keep_intervals_raises_value_error(
        self, tiny_video: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="nothing to keep"):
            apply_cuts(tiny_video, [], tmp_path / "out.mp4")

    def test_missing_source_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.mp4"
        with pytest.raises(FileNotFoundError):
            apply_cuts(missing, [(0.0, 1.0)], tmp_path / "out.mp4")

    def test_too_many_intervals_raises_not_implemented(
        self, tiny_video: Path, tmp_path: Path
    ) -> None:
        # 51 intervals should hit the limit guard.
        intervals = [(float(i) * 0.01, float(i) * 0.01 + 0.005) for i in range(51)]
        with pytest.raises(NotImplementedError):
            apply_cuts(tiny_video, intervals, tmp_path / "out.mp4")
