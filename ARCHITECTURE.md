# audioai — Architecture & Module Contracts

**Purpose:** CLI tool that takes a video file with Tamil/Thanglish speech and outputs an auto-edited video with silences, filler words, repeated words, and sentence restarts removed.

**Owner:** Salman (@salmanczai)
**Language:** Python 3.14
**License:** MIT

---

## Pipeline

```
video.mp4
   │
   ├─► [extract.py]      ffmpeg → 16kHz mono WAV
   │
   ├─► [transcribe.py]   faster-whisper Tamil → list[Segment] with word-level timestamps
   │
   ├─► [detect/silence.py]   ffmpeg silencedetect → list[CutDecision]
   ├─► [detect/fillers.py]   pattern match filler words → list[CutDecision]
   ├─► [detect/repeats.py]   sliding window repeated phrases → list[CutDecision]
   └─► [detect/restarts.py]  Claude API sentence restart detection → list[CutDecision]
                                              │
                                              ▼
                                    [cut.py] merge + invert
                                              │
                              ┌───────────────┼───────────────┐
                              ▼                               ▼
                  [cut.py] apply_cuts                  [review.py] cuts.json
                  → output.mp4                         → for manual review
```

---

## Core data model — `segments.py`

Single source of truth used by every downstream module.

```python
from dataclasses import dataclass, field
from typing import Literal

@dataclass
class Word:
    text: str
    start: float          # seconds
    end: float            # seconds
    confidence: float = 1.0

@dataclass
class Segment:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)

CutReason = Literal["silence", "filler", "repeat", "restart", "manual"]

@dataclass
class CutDecision:
    start: float          # seconds in source video
    end: float            # seconds in source video
    reason: CutReason
    detail: str           # human-readable explanation
    confidence: float = 1.0  # 0..1
```

**Invariant:** every `CutDecision.start < CutDecision.end`. Negative or inverted ranges are bugs.

---

## Module contracts

### `audioai.extract`

```python
def extract_audio(video_path: Path, out_path: Path | None = None) -> Path:
    """Extract 16 kHz mono PCM WAV from video.

    Raises:
        FileNotFoundError: video_path missing.
        RuntimeError: ffmpeg failure (non-zero exit).
    """
```

- ffmpeg flags: `-vn -ac 1 -ar 16000 -c:a pcm_s16le -y`
- Default `out_path`: same dir as video, `.audioai.wav` suffix.

### `audioai.transcribe`

```python
def transcribe(
    audio_path: Path,
    model_size: str = "large-v3",
    language: str = "ta",
    device: str = "auto",
) -> list[Segment]:
    """faster-whisper transcription with word-level timestamps.

    `language="ta"` for Tamil. `language=None` enables auto-detect (slower).
    """
```

- Loads model on first call, caches at module level.
- `word_timestamps=True` always.
- Returns `Segment[]` matching the data model exactly.

### `audioai.detect.silence`

```python
def detect_silences(
    audio_path: Path,
    min_silence_ms: int = 300,
    threshold_db: float = -35.0,
) -> list[CutDecision]:
    """ffmpeg silencedetect filter. Language-agnostic."""
```

- `reason="silence"`, `confidence=1.0`.
- `detail` includes `"{duration_ms}ms below {threshold_db}dB"`.

### `audioai.detect.fillers`

```python
DEFAULT_FILLERS_TAMIL = [
    "umm", "uh", "ah", "aana", "actually", "basically", "appo", "appuram",
    "ennanu sollanum nu", "matter ena na", "ennada"
]

def detect_fillers(
    segments: list[Segment],
    fillers: list[str] | None = None,
) -> list[CutDecision]:
    """Match exact filler words/phrases in transcript, return cut ranges."""
```

- Case-insensitive whole-word match on `Word.text`.
- Multi-word fillers match across consecutive `Word` entries.
- `reason="filler"`, `confidence=0.9`.

### `audioai.detect.repeats`

```python
def detect_repeats(
    segments: list[Segment],
    window_seconds: float = 2.0,
    min_word_length: int = 2,
) -> list[CutDecision]:
    """Detect same word/short phrase repeated within window. Cut earlier instance."""
```

- For each word, look back `window_seconds`. If same `text` (lowercased) appears, emit cut for the earlier one.
- Skip words shorter than `min_word_length` chars (avoid cutting "a", "i").
- `reason="repeat"`, `confidence=0.8`.

### `audioai.detect.restarts`

```python
def detect_restarts(
    segments: list[Segment],
    api_key: str | None = None,
    model: str = "claude-haiku-4-5-20251001",
) -> list[CutDecision]:
    """Use Claude to flag sentence restarts ('I was going to... actually let me start over').

    Returns [] if api_key is None or env ANTHROPIC_API_KEY unset (graceful degradation).
    """
```

- Chunk transcript into ~500-word blocks.
- Prompt asks Claude to return JSON `[{start, end, detail}]` of restart spans.
- `reason="restart"`, `confidence=0.7`.

### `audioai.cut`

```python
def merge_cuts(
    cuts: list[CutDecision],
    buffer_ms: int = 50,
) -> list[tuple[float, float]]:
    """Merge overlapping cuts, add buffer, return sorted disjoint ranges."""

def invert_cuts(
    cuts: list[tuple[float, float]],
    total_duration: float,
) -> list[tuple[float, float]]:
    """Convert cut ranges → keep ranges (intervals to KEEP)."""

def apply_cuts(
    video_path: Path,
    keep_intervals: list[tuple[float, float]],
    out_path: Path,
) -> Path:
    """ffmpeg concat filter to extract & join keep intervals into a single video.

    Raises:
        ValueError: keep_intervals empty or invalid.
        RuntimeError: ffmpeg failure.
    """
```

### `audioai.review`

```python
def generate_review(
    cuts: list[CutDecision],
    out_path: Path,
    source_video: Path | None = None,
) -> None:
    """Write JSON of every cut for manual override before render.

    Schema:
        {
          "source": "path/to/video.mp4",
          "total_cuts": 47,
          "cuts": [
            {"start": 12.34, "end": 12.89, "reason": "filler",
             "detail": "umm", "confidence": 0.9, "skip": false},
            ...
          ]
        }

    User edits `skip: true` to keep that segment, then re-runs `audioai apply`.
    """
```

### `audioai.pipeline`

```python
@dataclass
class PipelineConfig:
    enable_silence: bool = True
    enable_fillers: bool = True
    enable_repeats: bool = True
    enable_restarts: bool = False  # off by default (needs API key)
    silence_min_ms: int = 300
    silence_threshold_db: float = -35.0
    repeat_window_s: float = 2.0
    cut_buffer_ms: int = 50
    fillers: list[str] | None = None
    whisper_model: str = "large-v3"
    language: str = "ta"

@dataclass
class PipelineResult:
    output_video: Path
    review_json: Path
    total_cuts: int
    cut_seconds_removed: float
    original_duration: float
    final_duration: float

def run(
    video_path: Path,
    output_path: Path | None = None,
    config: PipelineConfig | None = None,
    review_only: bool = False,
) -> PipelineResult:
    """End-to-end pipeline. If review_only=True, skip apply_cuts."""
```

### `audioai.cli`

```bash
audioai cut INPUT.mp4 [-o OUTPUT.mp4] [--review-only]
                      [--no-silence] [--no-fillers] [--no-repeats]
                      [--enable-restarts] [--config PATH]
                      [--language ta] [--model large-v3]
audioai apply INPUT.mp4 REVIEW.json -o OUTPUT.mp4   # re-cut after manual edits
audioai version
```

- Uses `click` (already a transitive dep via faster-whisper).
- Exit codes: 0 ok, 1 user error (missing file, bad args), 2 runtime error (ffmpeg/whisper failure).

---

## Cross-module rules

1. **No module imports another detect/* module.** All detectors operate on `Segment[]` (or audio for silence). Cross-module composition happens only in `pipeline.py`.
2. **All paths are `pathlib.Path`.** Never raw strings.
3. **Logging via stdlib `logging`.** Module-level `logger = logging.getLogger(__name__)`. CLI configures root logger.
4. **No print statements outside `cli.py`.**
5. **All public functions have type hints.** `mypy --strict` should pass for `src/audioai/`.
6. **Tests in `tests/` mirror `src/audioai/` structure.** Every public function has at least one test.

---

## Test strategy

- Unit tests for each detector with synthetic `Segment[]` fixtures (no real audio, no real Whisper).
- Unit tests for `merge_cuts`, `invert_cuts` with exhaustive edge cases.
- Integration test for `extract_audio` using a tiny generated test video (1 sec sine wave via ffmpeg).
- Skip-marked test for `transcribe()` (requires model download — opt-in via env).
- Skip-marked test for `apply_cuts()` (requires real video).
- CLI smoke tests via `click.testing.CliRunner`.

---

## Out of scope (v1)

- GUI
- Real-time preview
- IndicWhisper backend (placeholder for v2)
- Premiere/DaVinci XML export
- Speaker diarization
- Subtitle generation (separate concern)
