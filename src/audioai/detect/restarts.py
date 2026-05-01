"""Detect sentence restarts using Claude as a language model oracle.

A sentence restart is when a speaker begins a sentence, abandons it mid-way,
and begins a clean reformulation.  These are hard to catch with simple pattern
matching but Claude handles Tamil/Thanglish mixed speech reliably.

Graceful degradation: if no API key is available the function returns [] and
logs an INFO message so the rest of the pipeline continues unaffected.
"""

from __future__ import annotations

import json
import logging
import os

import anthropic

from audioai.segments import CutDecision, Segment

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You analyze Tamil/English/Thanglish video transcripts and identify sentence
restarts — moments where a speaker begins a sentence, abandons it, and starts
over. Common patterns: "I was going to... actually let me", "naan vanthen...
ille ille ippa solren", incomplete fragments followed by a clean restart.

Return ONLY valid JSON: a list of objects with keys "start_seconds",
"end_seconds", "snippet" (the abandoned fragment, ≤80 chars). Empty list if
no restarts found. No prose, no markdown fences.\
"""

# Chunk thresholds — stay well within context limits.
_MAX_SEGMENTS_PER_CHUNK = 500
_MAX_CHARS_PER_CHUNK = 3000


def detect_restarts(
    segments: list[Segment],
    api_key: str | None = None,
    model: str = "claude-haiku-4-5-20251001",
) -> list[CutDecision]:
    """Use Claude to identify sentence restarts in the transcript.

    Chunks the transcript into blocks of up to ``_MAX_SEGMENTS_PER_CHUNK``
    segments (or ``_MAX_CHARS_PER_CHUNK`` characters, whichever limit is hit
    first) and calls the Claude API for each chunk.  Results from all chunks
    are merged and returned.

    Args:
        segments: Transcript segments produced by ``audioai.transcribe``.
        api_key: Anthropic API key.  Falls back to the ``ANTHROPIC_API_KEY``
            environment variable when *None*.
        model: Claude model identifier to use for inference.

    Returns:
        List of :class:`~audioai.segments.CutDecision` with
        ``reason="restart"`` and ``confidence=0.7``.  Returns an empty list
        (without raising) when no API key is available or the transcript is
        empty.
    """
    resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not resolved_key:
        logger.info(
            "No Anthropic API key found (api_key=None, ANTHROPIC_API_KEY unset). "
            "Skipping restart detection."
        )
        return []

    if not segments:
        return []

    client = anthropic.Anthropic(api_key=resolved_key)
    cuts: list[CutDecision] = []

    # Compute the overall time bounds for validation later.
    transcript_start = segments[0].start
    transcript_end = segments[-1].end

    for chunk in _chunk_segments(segments):
        transcript_block = _build_transcript_block(chunk)
        chunk_cuts = _call_api(
            client=client,
            model=model,
            transcript_block=transcript_block,
            transcript_start=transcript_start,
            transcript_end=transcript_end,
        )
        cuts.extend(chunk_cuts)

    cuts.sort(key=lambda c: c.start)
    return cuts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _chunk_segments(segments: list[Segment]) -> list[list[Segment]]:
    """Split segments into chunks respecting both count and character limits."""
    chunks: list[list[Segment]] = []
    current: list[Segment] = []
    current_chars = 0

    for seg in segments:
        line = f"[{seg.start:.3f}] {seg.text}\n"
        if current and (
            len(current) >= _MAX_SEGMENTS_PER_CHUNK
            or current_chars + len(line) > _MAX_CHARS_PER_CHUNK
        ):
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(seg)
        current_chars += len(line)

    if current:
        chunks.append(current)

    return chunks


def _build_transcript_block(segments: list[Segment]) -> str:
    """Format segments as timestamped lines for the Claude prompt."""
    return "".join(f"[{seg.start:.3f}] {seg.text}\n" for seg in segments)


def _call_api(
    *,
    client: anthropic.Anthropic,
    model: str,
    transcript_block: str,
    transcript_start: float,
    transcript_end: float,
) -> list[CutDecision]:
    """Call the Claude API for one transcript chunk and parse the response.

    Returns an empty list (without raising) on API errors or malformed JSON.
    """
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Transcript with timestamps:\n{transcript_block}",
                }
            ],
        )
    except anthropic.APIError as exc:
        logger.warning("Anthropic API error during restart detection: %s", exc)
        return []

    first_block = response.content[0] if response.content else None
    raw_text: str = getattr(first_block, "text", "") or ""

    try:
        entries = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Failed to parse Claude restart JSON (%s). Raw response: %.200s",
            exc,
            raw_text,
        )
        return []

    if not isinstance(entries, list):
        logger.warning(
            "Expected a JSON list from Claude, got %s. Skipping chunk.",
            type(entries).__name__,
        )
        return []

    cuts: list[CutDecision] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            start = float(entry["start_seconds"])
            end = float(entry["end_seconds"])
            snippet = str(entry.get("snippet", "restart"))[:80]
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Skipping malformed restart entry %r: %s", entry, exc)
            continue

        # Validate invariants before constructing CutDecision.
        if start >= end:
            logger.warning(
                "Skipping restart entry with start >= end: start=%.3f end=%.3f",
                start,
                end,
            )
            continue

        if start < transcript_start or end > transcript_end:
            logger.warning(
                "Skipping out-of-range restart: %.3f–%.3f (transcript %.3f–%.3f)",
                start,
                end,
                transcript_start,
                transcript_end,
            )
            continue

        cuts.append(
            CutDecision(
                start=start,
                end=end,
                reason="restart",
                detail=snippet,
                confidence=0.7,
            )
        )
        logger.debug("Restart detected: %.3f–%.3f %r", start, end, snippet)

    return cuts
