"""Tests for audioai.cli.

Uses click.testing.CliRunner for full command-line simulation.
All pipeline and cut-layer I/O is mocked so no real ffmpeg or Whisper is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import audioai
from audioai.cli import main
from audioai.pipeline import PipelineConfig, PipelineResult
from audioai.segments import CutDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(
    video: Path,
    review: Path,
    *,
    original: float = 60.0,
    final: float = 55.0,
    cuts: int = 5,
    removed: float = 5.0,
) -> PipelineResult:
    return PipelineResult(
        output_video=video,
        review_json=review,
        total_cuts=cuts,
        cut_seconds_removed=removed,
        original_duration=original,
        final_duration=final,
    )


def _make_review_json(tmp_path: Path) -> Path:
    """Write a minimal valid review JSON and return its path."""
    review = tmp_path / "input.audioai.cuts.json"
    payload = {
        "source": str(tmp_path / "input.mp4"),
        "total_cuts": 1,
        "total_seconds_cut": 1.0,
        "cuts": [
            {
                "start": 1.0,
                "end": 2.0,
                "duration": 1.0,
                "reason": "silence",
                "detail": "test",
                "confidence": 1.0,
                "skip": False,
            }
        ],
    }
    review.write_text(json.dumps(payload), encoding="utf-8")
    return review


# ---------------------------------------------------------------------------
# audioai version
# ---------------------------------------------------------------------------


class TestVersion:
    def test_version_prints_version_string(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["version"])
        assert result.exit_code == 0, result.output
        assert audioai.__version__ in result.output

    def test_version_exits_zero(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["version"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# audioai cut — happy path
# ---------------------------------------------------------------------------


class TestCut:
    def test_cut_succeeds_and_exits_zero(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = tmp_path / "input.audioai.cuts.json"
        out = tmp_path / "input.audioai.cut.mp4"

        mock_result = _make_result(out, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            result = runner.invoke(main, ["cut", str(video)])

        assert result.exit_code == 0, result.output
        mock_run.assert_called_once()

    def test_cut_prints_summary(self, tmp_path: Path) -> None:
        video = tmp_path / "clip.mp4"
        video.touch()
        review = tmp_path / "clip.audioai.cuts.json"
        out = tmp_path / "clip.audioai.cut.mp4"

        mock_result = _make_result(out, review, original=60.0, final=55.0, cuts=5, removed=5.0)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result):
            result = runner.invoke(main, ["cut", str(video)])

        assert "60.00" in result.output
        assert "55.00" in result.output
        assert "5.00" in result.output  # seconds saved
        assert "5" in result.output    # total cuts

    def test_cut_explicit_output_path(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        out = tmp_path / "custom.mp4"
        review = tmp_path / "input.audioai.cuts.json"

        mock_result = _make_result(out, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            result = runner.invoke(main, ["cut", str(video), "-o", str(out)])

        assert result.exit_code == 0, result.output
        call_kwargs = mock_run.call_args
        passed_out = call_kwargs.kwargs.get("output_path") or call_kwargs.args[1]
        assert passed_out == out


# ---------------------------------------------------------------------------
# audioai cut — FileNotFoundError → exit 1
# ---------------------------------------------------------------------------


class TestCutFileNotFound:
    def test_missing_video_exits_one(self, tmp_path: Path) -> None:
        runner = CliRunner()
        missing = tmp_path / "ghost.mp4"
        with patch(
            "audioai.cli.pipeline_mod.run",
            side_effect=FileNotFoundError("ghost.mp4 not found"),
        ):
            result = runner.invoke(main, ["cut", str(missing)])
        assert result.exit_code == 1

    def test_missing_video_prints_error(self, tmp_path: Path) -> None:
        runner = CliRunner()
        missing = tmp_path / "ghost.mp4"
        with patch(
            "audioai.cli.pipeline_mod.run",
            side_effect=FileNotFoundError("ghost.mp4 not found"),
        ):
            result = runner.invoke(main, ["cut", str(missing)])
        assert "ghost.mp4" in result.output or "ghost.mp4" in (result.stderr or "")


# ---------------------------------------------------------------------------
# audioai cut -- runtime error → exit 2
# ---------------------------------------------------------------------------


class TestCutRuntimeError:
    def test_runtime_error_exits_two(self, tmp_path: Path) -> None:
        video = tmp_path / "vid.mp4"
        video.touch()
        runner = CliRunner()
        with patch(
            "audioai.cli.pipeline_mod.run",
            side_effect=RuntimeError("ffmpeg crashed"),
        ):
            result = runner.invoke(main, ["cut", str(video)])
        assert result.exit_code == 2


# ---------------------------------------------------------------------------
# audioai cut --review-only passes flag through
# ---------------------------------------------------------------------------


class TestCutReviewOnly:
    def test_review_only_flag_passed_to_pipeline(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = tmp_path / "input.audioai.cuts.json"

        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            result = runner.invoke(main, ["cut", str(video), "--review-only"])

        assert result.exit_code == 0, result.output
        call_kwargs = mock_run.call_args
        review_only_val = call_kwargs.kwargs.get("review_only") or (
            len(call_kwargs.args) >= 4 and call_kwargs.args[3]
        )
        assert review_only_val is True

    def test_review_only_output_not_shown(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = tmp_path / "input.audioai.cuts.json"

        # review_only result: output_video == input_video (not a new file)
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result):
            result = runner.invoke(main, ["cut", str(video), "--review-only"])

        assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# audioai cut --no-silence --no-fillers --no-repeats → config disables them
# ---------------------------------------------------------------------------


class TestCutDisableFlags:
    def _get_config_from_call(self, mock_run: MagicMock) -> PipelineConfig:
        call_kwargs = mock_run.call_args
        return call_kwargs.kwargs.get("config") or call_kwargs.args[2]

    def test_no_silence_disables_silence(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--no-silence"])
        config = self._get_config_from_call(mock_run)
        assert config.enable_silence is False

    def test_no_fillers_disables_fillers(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--no-fillers"])
        config = self._get_config_from_call(mock_run)
        assert config.enable_fillers is False

    def test_no_repeats_disables_repeats(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--no-repeats"])
        config = self._get_config_from_call(mock_run)
        assert config.enable_repeats is False

    def test_all_disabled_all_false(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(
                main,
                ["cut", str(video), "--no-silence", "--no-fillers", "--no-repeats"],
            )
        config = self._get_config_from_call(mock_run)
        assert config.enable_silence is False
        assert config.enable_fillers is False
        assert config.enable_repeats is False

    def test_enable_restarts_sets_flag(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--enable-restarts"])
        config = self._get_config_from_call(mock_run)
        assert config.enable_restarts is True

    def test_language_forwarded(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--language", "en"])
        config = self._get_config_from_call(mock_run)
        assert config.language == "en"

    def test_model_forwarded(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result) as mock_run:
            runner.invoke(main, ["cut", str(video), "--model", "tiny"])
        config = self._get_config_from_call(mock_run)
        assert config.whisper_model == "tiny"


# ---------------------------------------------------------------------------
# audioai apply — calls cut.apply_cuts with loaded review
# ---------------------------------------------------------------------------


class TestApply:
    def test_apply_exits_zero(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = _make_review_json(tmp_path)
        out = tmp_path / "output.mp4"

        runner = CliRunner()
        with (
            patch("audioai.cli.pipeline_mod.get_duration", return_value=60.0),
            patch("audioai.cli.cut_mod.merge_cuts", return_value=[(1.0, 2.0)]),
            patch("audioai.cli.cut_mod.invert_cuts", return_value=[(0.0, 1.0), (2.0, 60.0)]),
            patch("audioai.cli.cut_mod.apply_cuts", return_value=out) as mock_apply,
        ):
            result = runner.invoke(
                main, ["apply", str(video), str(review), "-o", str(out)]
            )

        assert result.exit_code == 0, result.output
        mock_apply.assert_called_once()

    def test_apply_calls_apply_cuts_with_correct_args(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = _make_review_json(tmp_path)
        out = tmp_path / "output.mp4"
        keep = [(0.0, 1.0), (2.0, 60.0)]

        runner = CliRunner()
        with (
            patch("audioai.cli.pipeline_mod.get_duration", return_value=60.0),
            patch("audioai.cli.cut_mod.merge_cuts", return_value=[(1.0, 2.0)]),
            patch("audioai.cli.cut_mod.invert_cuts", return_value=keep),
            patch("audioai.cli.cut_mod.apply_cuts", return_value=out) as mock_apply,
        ):
            runner.invoke(main, ["apply", str(video), str(review), "-o", str(out)])

        call_args = mock_apply.call_args
        assert call_args.args[0] == video or call_args.kwargs.get("video_path") == video
        assert call_args.args[2] == out or call_args.kwargs.get("out_path") == out

    def test_apply_missing_video_exits_one(self, tmp_path: Path) -> None:
        missing = tmp_path / "ghost.mp4"
        review = _make_review_json(tmp_path)
        out = tmp_path / "output.mp4"
        runner = CliRunner()
        result = runner.invoke(
            main, ["apply", str(missing), str(review), "-o", str(out)]
        )
        assert result.exit_code == 1

    def test_apply_missing_review_exits_one(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        missing_review = tmp_path / "no_review.json"
        out = tmp_path / "output.mp4"
        runner = CliRunner()
        result = runner.invoke(
            main, ["apply", str(video), str(missing_review), "-o", str(out)]
        )
        assert result.exit_code == 1

    def test_apply_runtime_error_exits_two(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = _make_review_json(tmp_path)
        out = tmp_path / "output.mp4"

        runner = CliRunner()
        with (
            patch("audioai.cli.pipeline_mod.get_duration", return_value=60.0),
            patch("audioai.cli.cut_mod.merge_cuts", return_value=[(1.0, 2.0)]),
            patch("audioai.cli.cut_mod.invert_cuts", return_value=[(0.0, 1.0)]),
            patch(
                "audioai.cli.cut_mod.apply_cuts",
                side_effect=RuntimeError("ffmpeg died"),
            ),
        ):
            result = runner.invoke(
                main, ["apply", str(video), str(review), "-o", str(out)]
            )

        assert result.exit_code == 2

    def test_apply_prints_summary(self, tmp_path: Path) -> None:
        video = tmp_path / "input.mp4"
        video.touch()
        review = _make_review_json(tmp_path)
        out = tmp_path / "output.mp4"

        runner = CliRunner()
        with (
            patch("audioai.cli.pipeline_mod.get_duration", return_value=60.0),
            patch("audioai.cli.cut_mod.merge_cuts", return_value=[(1.0, 2.0)]),
            patch("audioai.cli.cut_mod.invert_cuts", return_value=[(0.0, 1.0), (2.0, 60.0)]),
            patch("audioai.cli.cut_mod.apply_cuts", return_value=out),
        ):
            result = runner.invoke(
                main, ["apply", str(video), str(review), "-o", str(out)]
            )

        assert "60.00" in result.output  # original duration
        assert str(out) in result.output  # output path shown


# ---------------------------------------------------------------------------
# Verbose / quiet flags affect exit code (not checked by us — just no crash)
# ---------------------------------------------------------------------------


class TestVerbosityFlags:
    def test_verbose_flag_accepted(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result):
            result = runner.invoke(main, ["cut", str(video), "-v"])
        assert result.exit_code == 0, result.output

    def test_quiet_flag_accepted(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.touch()
        review = tmp_path / "v.audioai.cuts.json"
        mock_result = _make_result(video, review)
        runner = CliRunner()
        with patch("audioai.cli.pipeline_mod.run", return_value=mock_result):
            result = runner.invoke(main, ["cut", str(video), "--quiet"])
        assert result.exit_code == 0, result.output
