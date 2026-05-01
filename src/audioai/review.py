"""Review JSON generation and loading for manual cut overrides.

The review JSON lets a user inspect every proposed cut, set ``skip: true`` on
any entry they want to keep, then re-run ``audioai apply`` which calls
``load_review`` to honour those overrides.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from audioai.segments import CutDecision

logger = logging.getLogger(__name__)


def generate_review(
    cuts: list[CutDecision],
    out_path: Path,
    source_video: Path | None = None,
) -> None:
    """Write a review JSON file describing every proposed cut.

    The file can be hand-edited: set ``"skip": true`` on any entry to preserve
    that segment when re-running ``audioai apply``.

    Args:
        cuts: All CutDecisions produced by the detection pipeline.
        out_path: Destination path for the JSON file.
        source_video: Optional path to the original video, stored for
            reference in the JSON ``"source"`` field.
    """
    sorted_cuts = sorted(cuts, key=lambda c: c.start)

    total_seconds_cut = sum(c.duration for c in sorted_cuts)

    cut_entries = [
        {
            "start": c.start,
            "end": c.end,
            "duration": round(c.duration, 6),
            "reason": c.reason,
            "detail": c.detail,
            "confidence": c.confidence,
            "skip": False,
        }
        for c in sorted_cuts
    ]

    payload: dict[str, object] = {
        "source": str(source_video) if source_video is not None else None,
        "total_cuts": len(sorted_cuts),
        "total_seconds_cut": round(total_seconds_cut, 6),
        "cuts": cut_entries,
    }

    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "generate_review: wrote %d cuts (%.3f s) to %s",
        len(sorted_cuts),
        total_seconds_cut,
        out_path,
    )


def load_review(in_path: Path) -> list[CutDecision]:
    """Load a review JSON file and return cuts that are NOT marked to skip.

    Entries where ``"skip": true`` have been flagged by the user to be
    preserved; they are excluded from the returned list.

    Args:
        in_path: Path to a review JSON file previously written by
            ``generate_review``.

    Returns:
        List of CutDecision objects for every entry where ``skip`` is False,
        preserving the order from the file.
    """
    raw = json.loads(in_path.read_text(encoding="utf-8"))

    decisions: list[CutDecision] = []
    for entry in raw.get("cuts", []):
        if entry.get("skip", False):
            logger.debug(
                "load_review: skipping entry start=%.3f (%s)",
                entry["start"],
                entry.get("detail", ""),
            )
            continue
        decisions.append(
            CutDecision(
                start=float(entry["start"]),
                end=float(entry["end"]),
                reason=entry["reason"],
                detail=entry["detail"],
                confidence=float(entry.get("confidence", 1.0)),
            )
        )

    logger.debug(
        "load_review: loaded %d active cuts from %s", len(decisions), in_path
    )
    return decisions
