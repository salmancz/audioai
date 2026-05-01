"""Cut operations: merge, invert, and apply CutDecision ranges via ffmpeg.

NOTE on interval count: The select-filter approach used in apply_cuts handles
up to ~50 intervals cleanly. For more intervals a concat-demuxer approach
(writing a temp segment list file and using `ffmpeg -f concat`) would be
needed. That fallback is not implemented here; a NotImplementedError is raised
for len(keep_intervals) > 50 to make the limit explicit.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from audioai.segments import CutDecision

logger = logging.getLogger(__name__)


def merge_cuts(
    cuts: list[CutDecision],
    buffer_ms: int = 50,
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent CutDecisions into disjoint (start, end) ranges.

    Args:
        cuts: Unsorted list of CutDecision objects. May be empty.
        buffer_ms: Two ranges are merged if the gap between them is <= this
            many milliseconds. Defaults to 50 ms.

    Returns:
        Sorted list of disjoint (start, end) float tuples. Empty if input is
        empty. Each output range is >= any contributing input range in width.
    """
    if not cuts:
        return []

    buffer_s = buffer_ms / 1000.0
    sorted_cuts = sorted(cuts, key=lambda c: c.start)

    merged: list[tuple[float, float]] = []
    current_start, current_end = sorted_cuts[0].start, sorted_cuts[0].end

    for cut in sorted_cuts[1:]:
        if cut.start <= current_end + buffer_s:
            # Overlapping or within buffer — extend the current range.
            current_end = max(current_end, cut.end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = cut.start, cut.end

    merged.append((current_start, current_end))
    logger.debug(
        "merge_cuts: %d cuts → %d merged ranges (buffer=%d ms)",
        len(cuts),
        len(merged),
        buffer_ms,
    )
    return merged


def invert_cuts(
    cuts: list[tuple[float, float]],
    total_duration: float,
) -> list[tuple[float, float]]:
    """Convert cut (remove) ranges into keep ranges.

    Args:
        cuts: Sorted, disjoint list of (start, end) float tuples representing
            spans to REMOVE from the media. Must be sorted by start and
            non-overlapping.
        total_duration: Total length of the source media in seconds.

    Returns:
        Sorted list of (start, end) tuples representing spans to KEEP.
        Returns [] when cuts cover the entire media.

    Raises:
        ValueError: cuts are not sorted, are overlapping, or any range falls
            outside [0, total_duration].
    """
    # Validate ordering and bounds.
    prev_end = 0.0
    for i, (start, end) in enumerate(cuts):
        if start < 0.0 or end > total_duration:
            raise ValueError(
                f"Cut [{i}] ({start}, {end}) is out of range "
                f"[0, {total_duration}]"
            )
        if start >= end:
            raise ValueError(
                f"Cut [{i}] has start ({start}) >= end ({end})"
            )
        if start < prev_end:
            raise ValueError(
                f"Cut [{i}] start ({start}) is before previous end "
                f"({prev_end}); cuts must be sorted and disjoint"
            )
        prev_end = end

    keep: list[tuple[float, float]] = []
    cursor = 0.0

    for start, end in cuts:
        if cursor < start:
            keep.append((cursor, start))
        cursor = end

    if cursor < total_duration:
        keep.append((cursor, total_duration))

    logger.debug(
        "invert_cuts: %d cut ranges → %d keep ranges (duration=%.3fs)",
        len(cuts),
        len(keep),
        total_duration,
    )
    return keep


def apply_cuts(
    video_path: Path,
    keep_intervals: list[tuple[float, float]],
    out_path: Path,
) -> Path:
    """Render a new video file containing only the specified keep intervals.

    Uses ffmpeg select/aselect filters to concatenate the keep intervals into
    a single continuous output.

    Args:
        video_path: Path to the source video file. Must exist.
        keep_intervals: Sorted list of (start, end) tuples (seconds) to keep.
            Must not be empty. Maximum 50 intervals (see module docstring).
        out_path: Destination path for the rendered output.

    Returns:
        out_path on success.

    Raises:
        FileNotFoundError: video_path does not exist.
        ValueError: keep_intervals is empty.
        NotImplementedError: len(keep_intervals) > 50 (concat-demuxer fallback
            not implemented; see module docstring).
        RuntimeError: ffmpeg exits with a non-zero status code.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    if not keep_intervals:
        raise ValueError("nothing to keep")

    if len(keep_intervals) > 50:
        raise NotImplementedError(
            f"apply_cuts supports up to 50 keep intervals via the select filter; "
            f"got {len(keep_intervals)}. Implement the concat-demuxer fallback "
            f"for larger interval counts."
        )

    # Build the between(...) expression for each interval.
    between_parts = "+".join(
        f"between(t,{start},{end})" for start, end in keep_intervals
    )

    video_filter = (
        f"[0:v]select='{between_parts}',setpts=N/FRAME_RATE/TB[v];"
        f"[0:a]aselect='{between_parts}',asetpts=N/SR/TB[a]"
    )

    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-filter_complex",
        video_filter,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-y",
        "-loglevel",
        "error",
        str(out_path),
    ]

    logger.debug(
        "apply_cuts: running ffmpeg with %d keep intervals → %s",
        len(keep_intervals),
        out_path,
    )
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        stderr_snippet = result.stderr[:500]
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}): {stderr_snippet}"
        )

    logger.info("apply_cuts: wrote %s", out_path)
    return out_path
