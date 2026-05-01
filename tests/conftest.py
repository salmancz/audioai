"""Shared pytest fixtures for audioai tests."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from audioai.segments import Segment, Word


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


@pytest.fixture(scope="session")
def ffmpeg_available() -> bool:
    return _has_ffmpeg()


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    """Generate a 2-second test video with a sine wave audio track via ffmpeg.

    Skips if ffmpeg unavailable.
    """
    if not _has_ffmpeg():
        pytest.skip("ffmpeg not available")
    out = tmp_path / "tiny.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=128x128:d=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"ffmpeg failed to produce test video: {result.stderr[:200]}")
    return out


@pytest.fixture
def sample_segments() -> list[Segment]:
    """Synthetic transcript with a deliberate filler, repeat, and clean sentence."""

    def w(text: str, start: float, end: float) -> Word:
        return Word(text=text, start=start, end=end, confidence=0.95)

    seg1 = Segment(
        text="umm hello world",
        start=0.0,
        end=1.5,
        words=[w("umm", 0.0, 0.4), w("hello", 0.5, 0.9), w("world", 1.0, 1.5)],
    )
    seg2 = Segment(
        text="naan naan vanthen",
        start=2.0,
        end=3.5,
        words=[w("naan", 2.0, 2.4), w("naan", 2.5, 2.9), w("vanthen", 3.0, 3.5)],
    )
    seg3 = Segment(
        text="this is a clean sentence",
        start=4.0,
        end=6.0,
        words=[
            w("this", 4.0, 4.3),
            w("is", 4.4, 4.6),
            w("a", 4.7, 4.8),
            w("clean", 4.9, 5.3),
            w("sentence", 5.4, 6.0),
        ],
    )
    return [seg1, seg2, seg3]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip model-marker tests unless AUDIOAI_RUN_MODEL_TESTS=1."""
    if os.environ.get("AUDIOAI_RUN_MODEL_TESTS") == "1":
        return
    skip_model = pytest.mark.skip(reason="set AUDIOAI_RUN_MODEL_TESTS=1 to enable")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip_model)
