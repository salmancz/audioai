"""faster-whisper transcription with word-level timestamps.

Loads the model once per (model_size, device) pair and caches it at module
level to avoid re-downloading or re-initialising on repeated calls.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from audioai.segments import Segment, Word

logger = logging.getLogger(__name__)

# Module-level cache: (model_size, device) → WhisperModel instance.
# Stored as Any because faster_whisper.WhisperModel has no public type stub
# and the rest of the module only accesses it via duck-typed attributes.
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _get_model(model_size: str, device: str) -> Any:
    """Return a cached WhisperModel, loading it on first use."""
    key = (model_size, device)
    if key not in _MODEL_CACHE:
        # Import deferred so the rest of the module is importable even when
        # faster_whisper is not installed (e.g. in doc-only environments).
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]

        logger.info("Loading WhisperModel size=%r device=%r", model_size, device)
        _MODEL_CACHE[key] = WhisperModel(
            model_size, device=device, compute_type="auto"
        )
        logger.info("WhisperModel loaded (size=%r, device=%r)", model_size, device)
    return _MODEL_CACHE[key]


def transcribe(
    audio_path: Path,
    model_size: str = "large-v3",
    language: Optional[str] = "ta",
    device: str = "auto",
) -> list[Segment]:
    """Transcribe *audio_path* with faster-whisper and return word-level segments.

    Args:
        audio_path: Path to a WAV (or any ffmpeg-readable) audio file.
        model_size: Whisper model variant, e.g. ``"large-v3"`` or ``"tiny"``.
        language: BCP-47 language code (``"ta"`` for Tamil).
            Pass ``None`` to let Whisper auto-detect the language (slower).
        device: ``"auto"`` lets faster-whisper pick CUDA or CPU automatically.

    Returns:
        A list of :class:`~audioai.segments.Segment` objects with per-word
        timing and confidence values.

    Raises:
        FileNotFoundError: If *audio_path* does not exist.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_model(model_size, device)

    # faster-whisper's transcribe() returns a lazy generator; we must iterate it.
    segments_iter, _info = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
    )

    result: list[Segment] = []
    for raw_seg in segments_iter:
        words: list[Word] = []
        if raw_seg.words:
            for w in raw_seg.words:
                # faster-whisper prefixes each word with a leading space — strip it.
                words.append(
                    Word(
                        text=w.word.strip(),
                        start=w.start,
                        end=w.end,
                        confidence=w.probability,
                    )
                )
        result.append(
            Segment(
                text=raw_seg.text.strip(),
                start=raw_seg.start,
                end=raw_seg.end,
                words=words,
            )
        )

    logger.info(
        "Transcription complete: %d segment(s) from %s", len(result), audio_path.name
    )
    return result
