# audioai

Tamil-aware video auto-editor. Drops a video in, gets a cleaner video out — silences, filler words ("umm", "appo", "actually"), repeated words, and sentence restarts removed automatically.

Built for Tamil/Thanglish creators who speak fast, fumble often, and want to skip the 3-hour edit grind.

---

## What it does

```
input.mp4
   │
   ├─► extract audio (ffmpeg → 16 kHz mono WAV)
   ├─► transcribe  (faster-whisper, language="ta" default)
   ├─► detect      (silence + fillers + repeats + restarts)
   ├─► review      (cuts.json — review/override before render)
   └─► cut         (ffmpeg select-filter → output.mp4)
```

| Detector | Catches | Needs |
|---|---|---|
| Silence | Pauses ≥ 300 ms below −35 dB | ffmpeg only |
| Fillers | "umm", "uh", "appo", "actually", multi-word phrases | Whisper transcript |
| Repeats | Same word repeated within 2 s ("naan naan") — keeps the cleaner second one | Whisper transcript |
| Restarts | Abandoned sentences ("naan vanthen... ille ille ippa solren") | Claude API (`ANTHROPIC_API_KEY`) |

---

## Install

Requires **Python 3.11+** and **ffmpeg** on PATH.

```bash
cd audioai
python -m venv .venv
.venv/Scripts/python -m pip install -e .[dev]   # Windows
# or: source .venv/bin/activate && pip install -e .[dev]   # macOS/Linux
```

First run downloads the Whisper model (~1.5 GB for `large-v3`, ~75 MB for `tiny`) into `~/.cache/huggingface/`.

---

## Usage

### Auto-edit a video

```bash
audioai cut path/to/raw.mp4
# → raw.audioai.cut.mp4   (rendered output)
# → raw.audioai.cuts.json (review file)
```

### Review-only (don't render yet)

```bash
audioai cut raw.mp4 --review-only
# Inspect raw.audioai.cuts.json. Toggle "skip": true on any cut to keep it.
audioai apply raw.mp4 raw.audioai.cuts.json -o final.mp4
```

### Faster (no transcription, silence-only)

```bash
audioai cut raw.mp4 --no-fillers --no-repeats
# Skips Whisper entirely. Useful for quick first pass.
```

### Tighter silence threshold

```bash
audioai cut raw.mp4 --no-fillers --no-repeats   # default: -35 dB, 300 ms min
# (silence config is in PipelineConfig — adjust via the Python API for now)
```

### Enable restart detection (uses Claude API)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
audioai cut raw.mp4 --enable-restarts
```

### Full flag list

```bash
audioai cut --help
audioai apply --help
audioai version
```

---

## How the cuts JSON works

```json
{
  "source": "raw.mp4",
  "total_cuts": 47,
  "total_seconds_cut": 23.5,
  "cuts": [
    {
      "start": 12.34,
      "end": 12.89,
      "duration": 0.55,
      "reason": "filler",
      "detail": "umm",
      "confidence": 0.9,
      "skip": false
    }
  ]
}
```

Edit any entry's `"skip"` to `true` to keep that segment in the final video. Re-run `audioai apply` to render.

---

## Tamil quality notes

- **Whisper accuracy on Tamil:** ~75-80% with `large-v3`. Words you mumble or say very fast may be miscaptured.
- **Thanglish (Tamil + English):** Whisper handles code-switching with ~10-15% accuracy drop. Acceptable for filler/repeat detection but expect occasional missed cuts.
- **Default fillers** include both English ("umm", "uh", "actually") and Tamil ("appo", "appuram", "ennada"). Override via the Python API:

  ```python
  from audioai.pipeline import PipelineConfig, run
  cfg = PipelineConfig(fillers=["umm", "appo", "matter na", "ennanu sollanum nu"])
  run(Path("video.mp4"), config=cfg)
  ```

- **Always review the cuts JSON before rendering** until you trust the defaults on your voice. Set `skip: true` on false positives.

---

## Architecture

See [ARCHITECTURE.md](./ARCHITECTURE.md) for module contracts, data model, and pipeline diagram.

```
src/audioai/
├── segments.py         # Word, Segment, CutDecision data model
├── extract.py          # ffmpeg audio extraction
├── transcribe.py       # faster-whisper wrapper (cached model)
├── detect/
│   ├── silence.py      # ffmpeg silencedetect
│   ├── fillers.py      # filler-word matching
│   ├── repeats.py      # repeated-word detection
│   └── restarts.py     # Claude-API sentence-restart detection
├── cut.py              # merge/invert intervals + ffmpeg apply
├── review.py           # cuts.json read/write
├── pipeline.py         # orchestrator (PipelineConfig, run)
└── cli.py              # click-based CLI
```

---

## Tests

```bash
.venv/Scripts/python -m pytest -v          # 174 unit + integration tests
.venv/Scripts/python -m mypy --strict src/audioai
```

- Unit tests use mocked transcripts and synthetic ffmpeg output — no real audio needed.
- Integration tests (marked `@pytest.mark.integration`) generate tiny test videos via ffmpeg lavfi.
- Real Whisper model tests (`@pytest.mark.model`) skipped unless `AUDIOAI_RUN_MODEL_TESTS=1`.
- Claude API tests (`@pytest.mark.api`) skipped unless `ANTHROPIC_API_KEY` set.

---

## Roadmap (v0.2+)

- **IndicWhisper backend** — AI4Bharat's fine-tune for better Tamil accuracy
- **--config flag** — load PipelineConfig from JSON/TOML
- **DaVinci Resolve / Premiere XML export** — instead of ffmpeg-rendered output
- **GUI** — for non-CLI users
- **Multi-speaker awareness** — diarization to keep one speaker's fumbles intact

---

## License

MIT
