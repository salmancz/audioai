"""Command-line interface for audioai.

Usage::

    audioai cut INPUT.mp4 [-o OUTPUT.mp4] [--review-only]
                          [--no-silence] [--no-fillers] [--no-repeats]
                          [--enable-restarts]
                          [--language ta] [--model large-v3]
                          [-v|--verbose] [--quiet]

    audioai apply INPUT.mp4 REVIEW.json -o OUTPUT.mp4

    audioai version

Exit codes:
    0 — success
    1 — user error (FileNotFoundError, ValueError)
    2 — runtime error (RuntimeError, NotImplementedError)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

import audioai
import audioai.cut as cut_mod
import audioai.pipeline as pipeline_mod
import audioai.review as review_mod
from audioai.pipeline import PipelineConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared verbose/quiet options
# ---------------------------------------------------------------------------

_verbosity_options = [
    click.option(
        "-v",
        "--verbose",
        is_flag=True,
        default=False,
        help="Enable DEBUG logging.",
    ),
    click.option(
        "--quiet",
        is_flag=True,
        default=False,
        help="Suppress INFO logging (WARNING and above only).",
    ),
]


def _add_verbosity(func: click.decorators.FC) -> click.decorators.FC:
    """Decorator that attaches --verbose / --quiet to a click command."""
    for option in reversed(_verbosity_options):
        func = option(func)
    return func


def _configure_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------


@click.group()
def main() -> None:
    """audioai — Tamil-aware video auto-editor."""


# ---------------------------------------------------------------------------
# audioai cut
# ---------------------------------------------------------------------------


@main.command("cut")
@click.argument("input_video", type=click.Path(exists=False), metavar="INPUT.mp4")
@click.option(
    "-o",
    "--output",
    "output_video",
    type=click.Path(),
    default=None,
    help="Output video path.  Defaults to INPUT.audioai.cut.mp4.",
)
@click.option("--review-only", is_flag=True, default=False, help="Write review JSON only; skip render.")
@click.option("--no-silence", is_flag=True, default=False, help="Disable silence detection.")
@click.option("--no-fillers", is_flag=True, default=False, help="Disable filler-word detection.")
@click.option("--no-repeats", is_flag=True, default=False, help="Disable repeated-word detection.")
@click.option("--enable-restarts", is_flag=True, default=False, help="Enable sentence-restart detection (requires ANTHROPIC_API_KEY).")
@click.option("--language", default="ta", show_default=True, help="Whisper language code.")
@click.option("--model", "whisper_model", default="large-v3", show_default=True, help="Whisper model size.")
@_add_verbosity
def cmd_cut(
    input_video: str,
    output_video: str | None,
    review_only: bool,
    no_silence: bool,
    no_fillers: bool,
    no_repeats: bool,
    enable_restarts: bool,
    language: str,
    whisper_model: str,
    verbose: bool,
    quiet: bool,
) -> None:
    """Auto-edit INPUT.mp4 by removing silences, fillers, and repetitions."""
    _configure_logging(verbose, quiet)

    video_path = Path(input_video)
    out_path = Path(output_video) if output_video else None

    config = PipelineConfig(
        enable_silence=not no_silence,
        enable_fillers=not no_fillers,
        enable_repeats=not no_repeats,
        enable_restarts=enable_restarts,
        language=language,
        whisper_model=whisper_model,
    )

    try:
        result = pipeline_mod.run(
            video_path=video_path,
            output_path=out_path,
            config=config,
            review_only=review_only,
        )
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except (RuntimeError, NotImplementedError) as exc:
        click.echo(f"Runtime error: {exc}", err=True)
        sys.exit(2)

    # Print summary.
    saved = result.cut_seconds_removed
    click.echo(f"Original duration : {result.original_duration:.2f}s")
    click.echo(f"Final duration    : {result.final_duration:.2f}s")
    click.echo(f"Seconds saved     : {saved:.2f}s")
    click.echo(f"Total cuts        : {result.total_cuts}")
    click.echo(f"Review JSON       : {result.review_json}")
    if not review_only:
        click.echo(f"Output video      : {result.output_video}")


# ---------------------------------------------------------------------------
# audioai apply
# ---------------------------------------------------------------------------


@main.command("apply")
@click.argument("input_video", type=click.Path(exists=False), metavar="INPUT.mp4")
@click.argument("review_json", type=click.Path(exists=False), metavar="REVIEW.json")
@click.option(
    "-o",
    "--output",
    "output_video",
    type=click.Path(),
    required=True,
    help="Output video path.",
)
@_add_verbosity
def cmd_apply(
    input_video: str,
    review_json: str,
    output_video: str,
    verbose: bool,
    quiet: bool,
) -> None:
    """Re-cut INPUT.mp4 using a (possibly hand-edited) REVIEW.json.

    Edit ``\"skip\": true`` on any entry in REVIEW.json to preserve that
    segment, then run this command to render the final video.
    """
    _configure_logging(verbose, quiet)

    video_path = Path(input_video)
    review_path = Path(review_json)
    out_path = Path(output_video)

    try:
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not review_path.exists():
            raise FileNotFoundError(f"Review JSON not found: {review_path}")

        cuts = review_mod.load_review(review_path)
        original_duration = pipeline_mod.get_duration(video_path)
        merged = cut_mod.merge_cuts(cuts)
        keep_intervals = cut_mod.invert_cuts(merged, original_duration)
        if not keep_intervals:
            raise ValueError(
                "All cuts cover the entire video — nothing to keep. "
                "Mark some entries as \"skip\": true in the review JSON."
            )
        cut_mod.apply_cuts(video_path, keep_intervals, out_path)

    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except (RuntimeError, NotImplementedError) as exc:
        click.echo(f"Runtime error: {exc}", err=True)
        sys.exit(2)

    cut_seconds = sum(end - start for start, end in merged)
    final_duration = original_duration - cut_seconds
    click.echo(f"Original duration : {original_duration:.2f}s")
    click.echo(f"Final duration    : {final_duration:.2f}s")
    click.echo(f"Seconds removed   : {cut_seconds:.2f}s")
    click.echo(f"Active cuts       : {len(cuts)}")
    click.echo(f"Output video      : {out_path}")


# ---------------------------------------------------------------------------
# audioai version
# ---------------------------------------------------------------------------


@main.command("version")
def cmd_version() -> None:
    """Print the audioai version and exit."""
    click.echo(audioai.__version__)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
