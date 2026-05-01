"""Tests for audioai.pipeline.run.

All external I/O is mocked.  No ffmpeg, no Whisper, no filesystem writes are
needed.  Tests verify orchestration: correct arguments forwarded, correct
detectors called/skipped, correct PipelineResult fields computed.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import pytest

from audioai.pipeline import PipelineConfig, PipelineResult, run
from audioai.segments import CutDecision


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_cut(start: float, end: float, reason: str = "silence") -> CutDecision:  # type: ignore[type-arg]
    return CutDecision(
        start=start,
        end=end,
        reason=reason,  # type: ignore[arg-type]
        detail="test",
        confidence=1.0,
    )


@pytest.fixture()
def stub_video(tmp_path: Path) -> Path:
    """A stub video file that exists on disk (zero bytes is fine for path tests)."""
    p = tmp_path / "input.mp4"
    p.touch()
    return p


# ---------------------------------------------------------------------------
# Fully-qualified patch targets (all functions called inside pipeline.run)
# ---------------------------------------------------------------------------

FQ_DURATION = "audioai.pipeline.get_duration"
FQ_EXTRACT = "audioai.pipeline.extract_mod.extract_audio"
FQ_TRANSCRIBE = "audioai.pipeline.transcribe_mod.transcribe"
FQ_SILENCE = "audioai.pipeline.silence_mod.detect_silences"
FQ_FILLERS = "audioai.pipeline.fillers_mod.detect_fillers"
FQ_REPEATS = "audioai.pipeline.repeats_mod.detect_repeats"
FQ_RESTARTS = "audioai.pipeline.restarts_mod.detect_restarts"
FQ_MERGE = "audioai.pipeline.cut_mod.merge_cuts"
FQ_INVERT = "audioai.pipeline.cut_mod.invert_cuts"
FQ_APPLY = "audioai.pipeline.cut_mod.apply_cuts"
FQ_REVIEW = "audioai.pipeline.review_mod.generate_review"


class _Mocks:
    """Bundle of mock objects for all pipeline dependencies."""

    def __init__(
        self,
        duration: float = 60.0,
        silence_cuts: list[CutDecision] | None = None,
        filler_cuts: list[CutDecision] | None = None,
        repeat_cuts: list[CutDecision] | None = None,
        restart_cuts: list[CutDecision] | None = None,
        merged: list[tuple[float, float]] | None = None,
        keep_intervals: list[tuple[float, float]] | None = None,
    ) -> None:
        wav = Path("/fake/input.audioai.wav")
        self.get_duration = MagicMock(return_value=duration)
        self.extract_audio = MagicMock(return_value=wav)
        self.transcribe = MagicMock(return_value=[])
        self.detect_silences = MagicMock(return_value=silence_cuts or [])
        self.detect_fillers = MagicMock(return_value=filler_cuts or [])
        self.detect_repeats = MagicMock(return_value=repeat_cuts or [])
        self.detect_restarts = MagicMock(return_value=restart_cuts or [])
        # Default merged is non-empty so the render branch is exercised.
        # Tests verifying the no-cuts early-return must pass merged=[] explicitly.
        default_merged: list[tuple[float, float]] = [(1.0, 2.0)]
        self.merge_cuts = MagicMock(
            return_value=default_merged if merged is None else merged
        )
        default_keep: list[tuple[float, float]] = [(0.0, 1.0), (2.0, duration)]
        self.invert_cuts = MagicMock(
            return_value=default_keep if keep_intervals is None else keep_intervals
        )
        self.apply_cuts = MagicMock(return_value=Path("/fake/output.mp4"))
        self.generate_review = MagicMock(return_value=None)


@contextmanager
def _patch_all(mocks: _Mocks) -> Generator[_Mocks, None, None]:
    """Context manager that patches all pipeline dependencies simultaneously."""
    with (
        patch(FQ_DURATION, mocks.get_duration),
        patch(FQ_EXTRACT, mocks.extract_audio),
        patch(FQ_TRANSCRIBE, mocks.transcribe),
        patch(FQ_SILENCE, mocks.detect_silences),
        patch(FQ_FILLERS, mocks.detect_fillers),
        patch(FQ_REPEATS, mocks.detect_repeats),
        patch(FQ_RESTARTS, mocks.detect_restarts),
        patch(FQ_MERGE, mocks.merge_cuts),
        patch(FQ_INVERT, mocks.invert_cuts),
        patch(FQ_APPLY, mocks.apply_cuts),
        patch(FQ_REVIEW, mocks.generate_review),
    ):
        yield mocks


# ---------------------------------------------------------------------------
# Basic orchestration
# ---------------------------------------------------------------------------


class TestRunOrchestration:
    def test_missing_input_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "no_such_video.mp4"
        with pytest.raises(FileNotFoundError, match="no_such_video.mp4"):
            run(missing)

    def test_returns_pipeline_result(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video)
        assert isinstance(result, PipelineResult)

    def test_extract_called_with_video_path(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video)
        m.extract_audio.assert_called_once_with(stub_video)

    def test_review_called_with_correct_source(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video)
        call_kwargs = m.generate_review.call_args
        source = call_kwargs.kwargs.get("source_video") or (
            call_kwargs.args[2] if len(call_kwargs.args) >= 3 else None
        )
        assert source == stub_video

    def test_apply_cuts_called_with_output_path(self, stub_video: Path, tmp_path: Path) -> None:
        out = tmp_path / "out.mp4"
        m = _Mocks(merged=[(5.0, 6.0)], keep_intervals=[(0.0, 55.0)])
        with _patch_all(m):
            run(stub_video, output_path=out)
        m.apply_cuts.assert_called_once()
        apply_args = m.apply_cuts.call_args
        passed_out = apply_args.args[2] if len(apply_args.args) >= 3 else apply_args.kwargs.get("out_path")
        assert passed_out == out


# ---------------------------------------------------------------------------
# review_only=True skips apply_cuts
# ---------------------------------------------------------------------------


class TestReviewOnly:
    def test_review_only_skips_apply_cuts(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, review_only=True)
        m.apply_cuts.assert_not_called()

    def test_review_only_output_video_is_input(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video, review_only=True)
        assert result.output_video == stub_video

    def test_review_only_final_duration_equals_original(self, stub_video: Path) -> None:
        m = _Mocks(duration=90.0)
        with _patch_all(m):
            result = run(stub_video, review_only=True)
        assert result.original_duration == pytest.approx(90.0)
        assert result.final_duration == pytest.approx(90.0)

    def test_review_only_cut_seconds_zero(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video, review_only=True)
        assert result.cut_seconds_removed == pytest.approx(0.0)

    def test_review_only_still_writes_review_json(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, review_only=True)
        m.generate_review.assert_called_once()


# ---------------------------------------------------------------------------
# enable_* flags independently control detectors
# ---------------------------------------------------------------------------


class TestEnableFlags:
    def test_disable_silence_skips_silence_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_silence=False))
        m.detect_silences.assert_not_called()

    def test_enable_silence_calls_silence_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_silence=True))
        m.detect_silences.assert_called_once()

    def test_disable_fillers_skips_filler_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_fillers=False))
        m.detect_fillers.assert_not_called()

    def test_enable_fillers_calls_filler_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_fillers=True))
        m.detect_fillers.assert_called_once()

    def test_disable_repeats_skips_repeat_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_repeats=False))
        m.detect_repeats.assert_not_called()

    def test_enable_repeats_calls_repeat_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_repeats=True))
        m.detect_repeats.assert_called_once()

    def test_disable_restarts_skips_restart_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_restarts=False))
        m.detect_restarts.assert_not_called()

    def test_enable_restarts_calls_restart_detector(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            run(stub_video, config=PipelineConfig(enable_restarts=True))
        m.detect_restarts.assert_called_once()

    def test_silence_only_mode_skips_transcription(self, stub_video: Path) -> None:
        """When only silence is enabled, transcription should be skipped."""
        m = _Mocks()
        config = PipelineConfig(
            enable_silence=True,
            enable_fillers=False,
            enable_repeats=False,
            enable_restarts=False,
        )
        with _patch_all(m):
            run(stub_video, config=config)
        m.transcribe.assert_not_called()

    def test_filler_mode_triggers_transcription(self, stub_video: Path) -> None:
        m = _Mocks()
        config = PipelineConfig(enable_silence=False, enable_fillers=True, enable_repeats=False)
        with _patch_all(m):
            run(stub_video, config=config)
        m.transcribe.assert_called_once()


# ---------------------------------------------------------------------------
# Detector argument forwarding
# ---------------------------------------------------------------------------


class TestArgForwarding:
    def test_silence_detector_receives_config_params(self, stub_video: Path) -> None:
        m = _Mocks()
        config = PipelineConfig(
            enable_silence=True,
            silence_min_ms=500,
            silence_threshold_db=-42.0,
        )
        with _patch_all(m):
            run(stub_video, config=config)
        m.detect_silences.assert_called_once_with(
            m.extract_audio.return_value,
            min_silence_ms=500,
            threshold_db=-42.0,
        )

    def test_repeat_detector_receives_window(self, stub_video: Path) -> None:
        m = _Mocks()
        config = PipelineConfig(enable_repeats=True, repeat_window_s=3.5)
        with _patch_all(m):
            run(stub_video, config=config)
        m.detect_repeats.assert_called_once()
        call_kwargs = m.detect_repeats.call_args
        window = call_kwargs.kwargs.get("window_seconds") or (
            call_kwargs.args[1] if len(call_kwargs.args) >= 2 else None
        )
        assert window == pytest.approx(3.5)

    def test_transcribe_receives_model_and_language(self, stub_video: Path) -> None:
        m = _Mocks()
        config = PipelineConfig(
            enable_fillers=True,
            whisper_model="tiny",
            language="en",
        )
        with _patch_all(m):
            run(stub_video, config=config)
        m.transcribe.assert_called_once_with(
            m.extract_audio.return_value,
            model_size="tiny",
            language="en",
        )

    def test_filler_detector_receives_custom_fillers(self, stub_video: Path) -> None:
        custom = ["umm", "uh"]
        m = _Mocks()
        config = PipelineConfig(enable_fillers=True, fillers=custom)
        with _patch_all(m):
            run(stub_video, config=config)
        call_kwargs = m.detect_fillers.call_args
        fillers_arg = call_kwargs.kwargs.get("fillers") or (
            call_kwargs.args[1] if len(call_kwargs.args) >= 2 else None
        )
        assert fillers_arg == custom

    def test_merge_cuts_receives_buffer_ms(self, stub_video: Path) -> None:
        m = _Mocks()
        config = PipelineConfig(cut_buffer_ms=120)
        with _patch_all(m):
            run(stub_video, config=config)
        m.merge_cuts.assert_called_once()
        call_kwargs = m.merge_cuts.call_args
        buf = call_kwargs.kwargs.get("buffer_ms") or (
            call_kwargs.args[1] if len(call_kwargs.args) >= 2 else None
        )
        assert buf == 120


# ---------------------------------------------------------------------------
# PipelineResult field values
# ---------------------------------------------------------------------------


class TestPipelineResultFields:
    def test_total_cuts_counts_all_raw_cuts(self, stub_video: Path) -> None:
        silence = [_make_cut(1.0, 2.0, "silence"), _make_cut(3.0, 4.0, "silence")]
        fillers = [_make_cut(5.0, 5.5, "filler")]
        m = _Mocks(silence_cuts=silence, filler_cuts=fillers)
        with _patch_all(m):
            result = run(stub_video)
        assert result.total_cuts == 3

    def test_cut_seconds_removed_derived_from_merged(self, stub_video: Path) -> None:
        # merged contains two ranges: 1s each → 2s removed
        m = _Mocks(duration=60.0, merged=[(1.0, 2.0), (5.0, 6.0)])
        with _patch_all(m):
            result = run(stub_video)
        assert result.cut_seconds_removed == pytest.approx(2.0)

    def test_final_duration_computed_correctly(self, stub_video: Path) -> None:
        m = _Mocks(
            duration=100.0,
            merged=[(10.0, 15.0), (20.0, 25.0)],  # 10s removed
        )
        with _patch_all(m):
            result = run(stub_video)
        assert result.original_duration == pytest.approx(100.0)
        assert result.final_duration == pytest.approx(90.0)

    def test_review_json_path_naming(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video)
        expected_name = stub_video.stem + ".audioai.cuts.json"
        assert result.review_json.name == expected_name
        assert result.review_json.parent == stub_video.parent

    def test_default_output_path_naming(self, stub_video: Path) -> None:
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video)
        expected_name = stub_video.stem + ".audioai.cut.mp4"
        assert result.output_video.name == expected_name

    def test_explicit_output_path_used(self, stub_video: Path, tmp_path: Path) -> None:
        out = tmp_path / "my_output.mp4"
        m = _Mocks()
        with _patch_all(m):
            result = run(stub_video, output_path=out)
        assert result.output_video == out

    def test_no_cuts_zero_seconds_removed(self, stub_video: Path) -> None:
        m = _Mocks(merged=[])
        with _patch_all(m):
            result = run(stub_video)
        assert result.cut_seconds_removed == pytest.approx(0.0)

    def test_original_duration_from_helper(self, stub_video: Path) -> None:
        m = _Mocks(duration=123.456)
        with _patch_all(m):
            result = run(stub_video)
        assert result.original_duration == pytest.approx(123.456)
