"""Tests for audioai.detect.silence."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from audioai.detect.silence import _parse_stderr, detect_silences
from audioai.segments import CutDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_stderr(*silences: tuple[float, float, float]) -> str:
    """Build synthetic ffmpeg stderr with the given (start, end, duration) tuples."""
    lines: list[str] = []
    for start, end, duration in silences:
        lines.append(
            f"[silencedetect @ 0xdeadbeef] silence_start: {start}"
        )
        lines.append(
            f"[silencedetect @ 0xdeadbeef] silence_end: {end} | silence_duration: {duration}"
        )
    return "\n".join(lines)


def _mock_run(stderr: str, returncode: int = 0) -> MagicMock:
    """Return a mock subprocess.CompletedProcess with the given stderr."""
    mock = MagicMock()
    mock.returncode = returncode
    mock.stderr = stderr
    mock.stdout = ""
    return mock


# ---------------------------------------------------------------------------
# Parser unit tests (no subprocess, no audio file)
# ---------------------------------------------------------------------------

class TestParseStderr:
    def test_empty_stderr_returns_empty_list(self) -> None:
        assert _parse_stderr("", threshold_db=-35.0) == []

    def test_single_silence_parsed(self) -> None:
        stderr = _make_stderr((1.234, 2.456, 1.222))
        cuts = _parse_stderr(stderr, threshold_db=-35.0)
        assert len(cuts) == 1
        c = cuts[0]
        assert c.start == pytest.approx(1.234)
        assert c.end == pytest.approx(2.456)
        assert c.reason == "silence"
        assert c.confidence == pytest.approx(1.0)
        assert "1222ms" in c.detail
        assert "-35.0dB" in c.detail

    def test_multiple_silences_parsed(self) -> None:
        stderr = _make_stderr(
            (0.5, 1.0, 0.5),
            (3.0, 4.2, 1.2),
            (10.0, 10.3, 0.3),
        )
        cuts = _parse_stderr(stderr, threshold_db=-40.0)
        assert len(cuts) == 3
        assert cuts[0].start == pytest.approx(0.5)
        assert cuts[1].start == pytest.approx(3.0)
        assert cuts[2].start == pytest.approx(10.0)

    def test_results_sorted_by_start(self) -> None:
        # Build stderr out of order (shouldn't happen from ffmpeg, but defensive)
        stderr = (
            "[silencedetect @ 0x1] silence_start: 5.0\n"
            "[silencedetect @ 0x1] silence_end: 5.5 | silence_duration: 0.5\n"
            "[silencedetect @ 0x1] silence_start: 1.0\n"
            "[silencedetect @ 0x1] silence_end: 1.8 | silence_duration: 0.8\n"
        )
        cuts = _parse_stderr(stderr, threshold_db=-35.0)
        # Parsing pairs in order, so first pair is (5.0,5.5), second (1.0,1.8)
        # After sort: 1.0 comes before 5.0
        starts = [c.start for c in cuts]
        assert starts == sorted(starts)

    def test_malformed_lines_ignored(self) -> None:
        stderr = (
            "Not a silence line at all\n"
            "ffmpeg version 6.0 Copyright\n"
            "[silencedetect @ 0x1] silence_start: 2.0\n"
            "[silencedetect @ 0x1] silence_end: 2.5 | silence_duration: 0.5\n"
            "random garbage silence_start without bracket\n"
        )
        cuts = _parse_stderr(stderr, threshold_db=-35.0)
        assert len(cuts) == 1
        assert cuts[0].start == pytest.approx(2.0)

    def test_detail_format(self) -> None:
        stderr = _make_stderr((0.0, 0.5, 0.5))
        cuts = _parse_stderr(stderr, threshold_db=-42.5)
        assert cuts[0].detail == "500ms below -42.5dB"

    def test_duration_rounded_to_ms(self) -> None:
        # 0.3333... seconds → 333ms
        stderr = _make_stderr((1.0, 1.3333, 0.3333))
        cuts = _parse_stderr(stderr, threshold_db=-35.0)
        assert "333ms" in cuts[0].detail

    def test_cut_decision_invariant_honoured(self) -> None:
        """CutDecision.__post_init__ raises if end <= start; we must not emit those."""
        # Craft an inverted span — the parser should skip it.
        stderr = (
            "[silencedetect @ 0x1] silence_start: 3.0\n"
            "[silencedetect @ 0x1] silence_end: 1.0 | silence_duration: 0.0\n"
        )
        # Should not raise; should return empty (inverted span silently skipped).
        cuts = _parse_stderr(stderr, threshold_db=-35.0)
        assert cuts == []


# ---------------------------------------------------------------------------
# detect_silences() — mocked subprocess
# ---------------------------------------------------------------------------

class TestDetectSilences:
    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            detect_silences(tmp_path / "nonexistent.wav")

    def test_ffmpeg_nonzero_exit_raises_runtime_error(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run("some error output", returncode=1)
            with pytest.raises(RuntimeError, match="ffmpeg exited with code 1"):
                detect_silences(audio)

    def test_no_silences_returns_empty_list(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run(
                "ffmpeg version 6.0\nEncoding done.\n"
            )
            cuts = detect_silences(audio)
        assert cuts == []

    def test_single_silence_detected(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        stderr = _make_stderr((1.5, 2.0, 0.5))
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run(stderr)
            cuts = detect_silences(audio, min_silence_ms=300, threshold_db=-35.0)
        assert len(cuts) == 1
        assert cuts[0].start == pytest.approx(1.5)
        assert cuts[0].end == pytest.approx(2.0)

    def test_multiple_silences_detected(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        stderr = _make_stderr((0.1, 0.5, 0.4), (2.0, 3.0, 1.0), (5.5, 6.0, 0.5))
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run(stderr)
            cuts = detect_silences(audio)
        assert len(cuts) == 3

    def test_ffmpeg_command_uses_correct_params(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run("")
            detect_silences(audio, min_silence_ms=500, threshold_db=-40.0)
        call_args = mock_run.call_args
        cmd: list[str] = call_args[0][0]
        # The filter string must encode both params
        assert any("-40.0dB" in arg and "d=0.5" in arg for arg in cmd)

    def test_returns_correct_cut_reason_and_confidence(self, tmp_path: Path) -> None:
        audio = tmp_path / "audio.wav"
        audio.touch()
        stderr = _make_stderr((0.0, 0.4, 0.4))
        with patch("audioai.detect.silence.subprocess.run") as mock_run:
            mock_run.return_value = _mock_run(stderr)
            cuts = detect_silences(audio)
        assert cuts[0].reason == "silence"
        assert cuts[0].confidence == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Integration test — requires a real ffmpeg and generates a real audio file
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestDetectSilencesIntegration:
    def test_sine_wave_has_no_silence(self, tiny_video: Path, tmp_path: Path) -> None:
        """A continuous 440Hz sine wave should produce zero silence cuts."""
        import subprocess as sp

        audio = tmp_path / "sine.wav"
        sp.run(
            ["ffmpeg", "-y", "-i", str(tiny_video), "-vn", "-ac", "1",
             "-ar", "16000", "-c:a", "pcm_s16le", str(audio)],
            capture_output=True,
            check=True,
        )
        cuts = detect_silences(audio, min_silence_ms=300, threshold_db=-35.0)
        assert isinstance(cuts, list)
        # A sine wave at -35dB threshold should yield 0 cuts (it's always loud)
        assert len(cuts) == 0
