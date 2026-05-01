"""Extract audio from video files as 16 kHz mono PCM WAV.

Public API:
    extract_audio(video_path, out_path=None) -> Path
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def extract_audio(video_path: Path, out_path: Path | None = None) -> Path:
    """Extract 16 kHz mono PCM WAV from video.

    Args:
        video_path: Path to the source video file.
        out_path: Destination WAV path. Defaults to same directory as
                  *video_path* with the extension replaced by
                  ``.audioai.wav``.

    Returns:
        Path to the extracted WAV file.

    Raises:
        FileNotFoundError: *video_path* does not exist.
        RuntimeError: ffmpeg exits with a non-zero return code.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if out_path is None:
        out_path = video_path.with_suffix("").with_suffix("") if video_path.suffix else video_path
        # Strip existing suffix and append .audioai.wav
        out_path = video_path.parent / (video_path.stem + ".audioai.wav")

    cmd: list[str] = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-y",
        "-loglevel", "error",
        str(out_path),
    ]

    logger.debug("Running ffmpeg: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        stderr_snippet = result.stderr[:500]
        raise RuntimeError(f"ffmpeg failed: {stderr_snippet}")

    logger.info("Extracted audio to %s", out_path)
    return out_path
