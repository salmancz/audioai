"""End-to-end pipeline orchestrator for audioai.

Coordinates extract → transcribe → detect → review → cut steps into a
single callable that accepts a video file and returns a PipelineResult.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import audioai.cut as cut_mod
import audioai.extract as extract_mod
import audioai.review as review_mod
import audioai.transcribe as transcribe_mod
from audioai.detect import fillers as fillers_mod
from audioai.detect import repeats as repeats_mod
from audioai.detect import restarts as restarts_mod
from audioai.detect import silence as silence_mod
from audioai.segments import CutDecision, Segment

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public data classes
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """User-facing knobs for the auto-edit pipeline."""

    enable_silence: bool = True
    enable_fillers: bool = True
    enable_repeats: bool = True
    enable_restarts: bool = False  # off by default — needs ANTHROPIC_API_KEY
    silence_min_ms: int = 300
    silence_threshold_db: float = -35.0
    repeat_window_s: float = 2.0
    cut_buffer_ms: int = 50
    fillers: list[str] | None = None
    whisper_model: str = "large-v3"
    language: str = "ta"


@dataclass
class PipelineResult:
    """Outcome of a completed pipeline run."""

    output_video: Path
    review_json: Path
    total_cuts: int
    cut_seconds_removed: float
    original_duration: float
    final_duration: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def get_duration(video_path: Path) -> float:
    """Return the duration of *video_path* in seconds via ffprobe.

    Falls back to parsing ``ffmpeg -i`` stderr if ffprobe is unavailable.

    Raises:
        RuntimeError: Neither tool can determine the duration.
    """
    # Try ffprobe first (cleaner output).
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            stripped = result.stdout.strip()
            if stripped:
                return float(stripped)
    except FileNotFoundError:
        # ffprobe not on PATH; fall through to ffmpeg.
        pass

    # Fallback: parse "Duration: HH:MM:SS.ss" from ffmpeg -i stderr.
    result = subprocess.run(
        ["ffmpeg", "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    # ffmpeg exits non-zero when given -i with no output; that is expected.
    combined = result.stdout + result.stderr
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", combined)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600 + minutes * 60 + seconds

    raise RuntimeError(
        f"Could not determine duration of {video_path}. "
        "Ensure ffmpeg or ffprobe is installed and on PATH."
    )


def _clamp_cuts_to_duration(
    cuts: list[CutDecision], total_duration: float
) -> list[CutDecision]:
    """Clamp each cut's end to *total_duration*; drop cuts that start past it.

    ffmpeg's silencedetect operates on the WAV stream, which can be a few
    milliseconds longer than the container reports (codec priming samples).
    This helper makes downstream `invert_cuts` tolerant of that drift.
    """
    clamped: list[CutDecision] = []
    for c in cuts:
        if c.start >= total_duration:
            logger.debug(
                "Dropping cut starting past video duration: %.3f >= %.3f",
                c.start,
                total_duration,
            )
            continue
        end = min(c.end, total_duration)
        if end <= c.start:
            continue
        if end == c.end:
            clamped.append(c)
        else:
            clamped.append(
                CutDecision(
                    start=c.start,
                    end=end,
                    reason=c.reason,
                    detail=c.detail,
                    confidence=c.confidence,
                )
            )
    return clamped


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run(
    video_path: Path,
    output_path: Path | None = None,
    config: PipelineConfig | None = None,
    review_only: bool = False,
) -> PipelineResult:
    """Run the full auto-edit pipeline on *video_path*.

    Args:
        video_path: Source video file.  Must exist.
        output_path: Destination for the rendered video.  Defaults to the
            same directory as *video_path* with a ``.audioai.cut.mp4`` suffix,
            e.g. ``foo.mp4`` → ``foo.audioai.cut.mp4``.
        config: Pipeline tuning parameters.  A default :class:`PipelineConfig`
            is used when *None*.
        review_only: When *True*, write the review JSON but skip the ffmpeg
            render step.  ``PipelineResult.output_video`` will point to the
            unchanged *video_path*.

    Returns:
        A :class:`PipelineResult` describing what was produced.

    Raises:
        FileNotFoundError: *video_path* does not exist.
    """
    # --- 1. Validate input --------------------------------------------------
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # --- 2. Defaults --------------------------------------------------------
    if config is None:
        config = PipelineConfig()

    # --- 3. Default output path: foo.mp4 → foo.audioai.cut.mp4 -------------
    if output_path is None:
        stem = video_path.stem  # e.g. "foo" for "foo.mp4"
        output_path = video_path.parent / f"{stem}.audioai.cut.mp4"

    review_json_path = video_path.parent / f"{video_path.stem}.audioai.cuts.json"

    # --- 4. Get original duration -------------------------------------------
    logger.debug("Probing duration of %s", video_path)
    original_duration = get_duration(video_path)
    logger.info("Original duration: %.3f s", original_duration)

    # --- 5. Extract audio ---------------------------------------------------
    logger.info("Extracting audio from %s", video_path)
    wav_path = extract_mod.extract_audio(video_path)

    # --- 6. Transcribe (only when transcript-based detectors are active) ----
    need_transcript = (
        config.enable_fillers or config.enable_repeats or config.enable_restarts
    )

    segments: list[Segment] = []
    if need_transcript:
        logger.info(
            "Transcribing with model=%s language=%s",
            config.whisper_model,
            config.language,
        )
        segments = transcribe_mod.transcribe(
            wav_path,
            model_size=config.whisper_model,
            language=config.language,
        )
        logger.info("Transcription produced %d segment(s)", len(segments))

    # --- 7. Run enabled detectors -------------------------------------------
    all_cuts: list[CutDecision] = []

    if config.enable_silence:
        logger.info("Running silence detector")
        silence_cuts = silence_mod.detect_silences(
            wav_path,
            min_silence_ms=config.silence_min_ms,
            threshold_db=config.silence_threshold_db,
        )
        logger.info("Silence: %d cut(s)", len(silence_cuts))
        all_cuts.extend(silence_cuts)

    if config.enable_fillers:
        logger.info("Running filler detector")
        filler_cuts = fillers_mod.detect_fillers(
            segments,
            fillers=config.fillers,
        )
        logger.info("Fillers: %d cut(s)", len(filler_cuts))
        all_cuts.extend(filler_cuts)

    if config.enable_repeats:
        logger.info("Running repeat detector")
        repeat_cuts = repeats_mod.detect_repeats(
            segments,
            window_seconds=config.repeat_window_s,
        )
        logger.info("Repeats: %d cut(s)", len(repeat_cuts))
        all_cuts.extend(repeat_cuts)

    if config.enable_restarts:
        logger.info("Running restart detector")
        restart_cuts = restarts_mod.detect_restarts(segments)
        logger.info("Restarts: %d cut(s)", len(restart_cuts))
        all_cuts.extend(restart_cuts)

    logger.info("Total raw cuts before clamping: %d", len(all_cuts))

    # --- 7b. Clamp cuts to actual video duration (codec drift safety net) ---
    all_cuts = _clamp_cuts_to_duration(all_cuts, original_duration)
    logger.info("Cuts after clamping to duration: %d", len(all_cuts))

    # --- 8. Write review JSON -----------------------------------------------
    review_mod.generate_review(all_cuts, review_json_path, source_video=video_path)
    logger.info("Review JSON written to %s", review_json_path)

    # --- 9. review_only: return early without rendering ---------------------
    if review_only:
        logger.info("review_only=True — skipping render")
        return PipelineResult(
            output_video=video_path,
            review_json=review_json_path,
            total_cuts=len(all_cuts),
            cut_seconds_removed=0.0,
            original_duration=original_duration,
            final_duration=original_duration,
        )

    # --- 10. Merge, invert, apply -------------------------------------------
    merged = cut_mod.merge_cuts(all_cuts, buffer_ms=config.cut_buffer_ms)

    # No cuts at all → nothing to render. Return original video unchanged.
    if not merged:
        logger.info("No cuts produced — leaving %s untouched.", video_path)
        return PipelineResult(
            output_video=video_path,
            review_json=review_json_path,
            total_cuts=0,
            cut_seconds_removed=0.0,
            original_duration=original_duration,
            final_duration=original_duration,
        )

    keep_intervals = cut_mod.invert_cuts(merged, original_duration)
    logger.info(
        "Merged to %d range(s); %d keep interval(s)",
        len(merged),
        len(keep_intervals),
    )

    if not keep_intervals:
        raise ValueError(
            "Detected cuts cover the entire video — nothing left to keep. "
            "Loosen detector thresholds (e.g. --no-silence) or review the "
            "cuts JSON and re-run `audioai apply` after marking some as skip."
        )

    cut_mod.apply_cuts(video_path, keep_intervals, output_path)
    logger.info("Rendered output: %s", output_path)

    # --- 11. Compute statistics ---------------------------------------------
    cut_seconds_removed = sum(end - start for start, end in merged)
    final_duration = original_duration - cut_seconds_removed

    # --- 12. Return result --------------------------------------------------
    return PipelineResult(
        output_video=output_path,
        review_json=review_json_path,
        total_cuts=len(all_cuts),
        cut_seconds_removed=cut_seconds_removed,
        original_duration=original_duration,
        final_duration=final_duration,
    )
