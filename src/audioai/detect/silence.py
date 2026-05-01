"""Detect silences in an audio file using ffmpeg's silencedetect filter.

Language-agnostic: works on any audio format ffmpeg can read.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from audioai.segments import CutDecision

logger = logging.getLogger(__name__)

# Matches: [silencedetect @ 0x...] silence_start: 1.234
_RE_START = re.compile(r"silence_start:\s*(\d+\.?\d*)")

# Matches: [silencedetect @ 0x...] silence_end: 2.456 | silence_duration: 1.222
_RE_END = re.compile(r"silence_end:\s*(\d+\.?\d*)\s*\|\s*silence_duration:\s*(\d+\.?\d*)")


def detect_silences(
    audio_path: Path,
    min_silence_ms: int = 300,
    threshold_db: float = -35.0,
) -> list[CutDecision]:
    """Run ffmpeg silencedetect and return a CutDecision for every silent span.

    Args:
        audio_path: Path to the audio file to analyse.
        min_silence_ms: Minimum silence length in milliseconds.
        threshold_db: Noise floor threshold in dB (negative float, e.g. -35.0).

    Returns:
        List of CutDecision with reason="silence" and confidence=1.0, sorted by
        start time.  Empty list when no silences are found.

    Raises:
        FileNotFoundError: audio_path does not exist.
        RuntimeError: ffmpeg exits with a non-zero return code.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    min_silence_s = min_silence_ms / 1000.0
    noise_filter = f"silencedetect=noise={threshold_db}dB:d={min_silence_s}"

    cmd = [
        "ffmpeg",
        "-i",
        str(audio_path),
        "-af",
        noise_filter,
        "-f",
        "null",
        "-",
    ]

    logger.debug("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    # ffmpeg writes progress/filter output to stderr even on success.
    # A non-zero exit is a genuine failure.
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg exited with code {result.returncode}.\n"
            f"stderr (last 500 chars): {result.stderr[-500:]}"
        )

    return _parse_stderr(result.stderr, threshold_db)


def _parse_stderr(stderr: str, threshold_db: float) -> list[CutDecision]:
    """Parse ffmpeg silencedetect output from stderr into CutDecision objects.

    Each silence produces two log lines:
        silence_start: <t>
        silence_end: <t> | silence_duration: <d>

    We collect starts and ends separately, then pair them up in order.
    """
    starts: list[float] = []
    ends: list[tuple[float, float]] = []  # (end_time, duration)

    for line in stderr.splitlines():
        start_match = _RE_START.search(line)
        if start_match:
            starts.append(float(start_match.group(1)))
            continue

        end_match = _RE_END.search(line)
        if end_match:
            ends.append((float(end_match.group(1)), float(end_match.group(2))))

    if len(starts) != len(ends):
        logger.warning(
            "Mismatched silence start/end count (%d starts, %d ends); "
            "dropping unpaired entries.",
            len(starts),
            len(ends),
        )

    cuts: list[CutDecision] = []
    for start, (end, duration) in zip(starts, ends):
        if end <= start:
            logger.warning(
                "Skipping inverted silence span: start=%.3f end=%.3f", start, end
            )
            continue
        detail = f"{duration * 1000:.0f}ms below {threshold_db}dB"
        cuts.append(
            CutDecision(
                start=start,
                end=end,
                reason="silence",
                detail=detail,
                confidence=1.0,
            )
        )
        logger.debug("Silence detected: %.3f–%.3f (%s)", start, end, detail)

    cuts.sort(key=lambda c: c.start)
    return cuts
