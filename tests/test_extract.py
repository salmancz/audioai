"""Tests for audioai.extract.extract_audio."""

from __future__ import annotations

from pathlib import Path

import pytest

from audioai.extract import extract_audio


# ---------------------------------------------------------------------------
# Unit tests (no ffmpeg needed)
# ---------------------------------------------------------------------------


def test_missing_file_raises(tmp_path: Path) -> None:
    """extract_audio raises FileNotFoundError for a nonexistent video."""
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError, match="does_not_exist.mp4"):
        extract_audio(missing)


# ---------------------------------------------------------------------------
# Integration tests (require ffmpeg)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_extraction_produces_wav(tiny_video: Path, ffmpeg_available: bool) -> None:
    """Happy path: output WAV exists and is non-empty."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not available")

    result = extract_audio(tiny_video)

    assert result.exists(), "Output WAV file does not exist"
    assert result.stat().st_size > 0, "Output WAV file is empty"


@pytest.mark.integration
def test_default_out_path_naming(tiny_video: Path, ffmpeg_available: bool) -> None:
    """Default out_path uses same directory with .audioai.wav suffix."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not available")

    result = extract_audio(tiny_video)

    expected = tiny_video.parent / (tiny_video.stem + ".audioai.wav")
    assert result == expected


@pytest.mark.integration
def test_explicit_out_path(tiny_video: Path, tmp_path: Path, ffmpeg_available: bool) -> None:
    """Explicit out_path is respected."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not available")

    custom_out = tmp_path / "custom_output.wav"
    result = extract_audio(tiny_video, out_path=custom_out)

    assert result == custom_out
    assert custom_out.exists()
    assert custom_out.stat().st_size > 0


@pytest.mark.integration
def test_idempotent(tiny_video: Path, ffmpeg_available: bool) -> None:
    """Calling extract_audio twice on the same input overwrites cleanly."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not available")

    first = extract_audio(tiny_video)
    first_size = first.stat().st_size

    second = extract_audio(tiny_video)
    second_size = second.stat().st_size

    assert first == second, "Second call should return the same path"
    assert second.exists()
    assert second_size == first_size, "File size should be identical on re-extraction"
