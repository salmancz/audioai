"""Tests for audioai.review — generate_review and load_review."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audioai.review import generate_review, load_review
from audioai.segments import CutDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cut(
    start: float,
    end: float,
    reason: str = "filler",
    detail: str = "umm",
    confidence: float = 0.9,
) -> CutDecision:
    return CutDecision(  # type: ignore[arg-type]
        start=start,
        end=end,
        reason=reason,
        detail=detail,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# generate_review
# ---------------------------------------------------------------------------


class TestGenerateReview:
    def test_writes_valid_json(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        cuts = [_cut(1.0, 1.5)]
        generate_review(cuts, out)
        assert out.exists()
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)

    def test_schema_top_level_fields(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        source = Path("/some/video.mp4")
        cuts = [_cut(1.0, 1.5), _cut(2.0, 2.3)]
        generate_review(cuts, out, source_video=source)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["source"] == str(source)
        assert payload["total_cuts"] == 2
        assert "total_seconds_cut" in payload
        assert pytest.approx(payload["total_seconds_cut"], abs=1e-4) == 0.5 + 0.3

    def test_source_null_when_not_provided(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        generate_review([], out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["source"] is None

    def test_cut_entry_schema(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        cut = _cut(12.34, 12.89, reason="filler", detail="umm", confidence=0.9)
        generate_review([cut], out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        entry = payload["cuts"][0]
        assert entry["start"] == pytest.approx(12.34)
        assert entry["end"] == pytest.approx(12.89)
        assert "duration" in entry
        assert entry["reason"] == "filler"
        assert entry["detail"] == "umm"
        assert entry["confidence"] == pytest.approx(0.9)
        assert entry["skip"] is False

    def test_skip_defaults_to_false(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        cuts = [_cut(0.0, 0.5), _cut(1.0, 1.5), _cut(2.0, 2.5)]
        generate_review(cuts, out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        for entry in payload["cuts"]:
            assert entry["skip"] is False

    def test_cuts_sorted_by_start(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        cuts = [_cut(3.0, 3.5), _cut(0.5, 1.0), _cut(1.5, 2.0)]
        generate_review(cuts, out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        starts = [e["start"] for e in payload["cuts"]]
        assert starts == sorted(starts)

    def test_tamil_unicode_survives_round_trip(self, tmp_path: Path) -> None:
        """Tamil characters in detail must not be escaped — ensure_ascii=False."""
        out = tmp_path / "review.json"
        tamil_detail = "வணக்கம்"
        cut = _cut(0.0, 0.5, detail=tamil_detail)
        generate_review([cut], out)

        # Raw text should contain the Tamil characters, not escape sequences.
        raw_text = out.read_text(encoding="utf-8")
        assert tamil_detail in raw_text

        payload = json.loads(raw_text)
        assert payload["cuts"][0]["detail"] == tamil_detail

    def test_ascii_detail_survives_round_trip(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        cut = _cut(0.0, 0.5, detail="umm")
        generate_review([cut], out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["cuts"][0]["detail"] == "umm"

    def test_empty_cuts_list(self, tmp_path: Path) -> None:
        out = tmp_path / "review.json"
        generate_review([], out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["total_cuts"] == 0
        assert payload["cuts"] == []


# ---------------------------------------------------------------------------
# load_review
# ---------------------------------------------------------------------------


class TestLoadReview:
    def _write_review(
        self,
        tmp_path: Path,
        entries: list[dict[str, object]],
    ) -> Path:
        path = tmp_path / "review.json"
        payload = {
            "source": None,
            "total_cuts": len(entries),
            "total_seconds_cut": 0.0,
            "cuts": entries,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def test_returns_all_when_none_skipped(self, tmp_path: Path) -> None:
        entries = [
            {
                "start": 1.0,
                "end": 1.5,
                "duration": 0.5,
                "reason": "filler",
                "detail": "umm",
                "confidence": 0.9,
                "skip": False,
            },
            {
                "start": 2.0,
                "end": 2.3,
                "duration": 0.3,
                "reason": "silence",
                "detail": "300ms silence",
                "confidence": 1.0,
                "skip": False,
            },
        ]
        path = self._write_review(tmp_path, entries)
        result = load_review(path)
        assert len(result) == 2

    def test_filters_out_skip_true_entries(self, tmp_path: Path) -> None:
        entries = [
            {
                "start": 1.0,
                "end": 1.5,
                "duration": 0.5,
                "reason": "filler",
                "detail": "umm",
                "confidence": 0.9,
                "skip": False,
            },
            {
                "start": 2.0,
                "end": 2.3,
                "duration": 0.3,
                "reason": "silence",
                "detail": "long pause",
                "confidence": 1.0,
                "skip": True,
            },
        ]
        path = self._write_review(tmp_path, entries)
        result = load_review(path)
        assert len(result) == 1
        assert result[0].start == pytest.approx(1.0)
        assert result[0].end == pytest.approx(1.5)

    def test_all_skipped_returns_empty(self, tmp_path: Path) -> None:
        entries = [
            {
                "start": 0.5,
                "end": 1.0,
                "duration": 0.5,
                "reason": "repeat",
                "detail": "naan naan",
                "confidence": 0.8,
                "skip": True,
            }
        ]
        path = self._write_review(tmp_path, entries)
        result = load_review(path)
        assert result == []

    def test_empty_cuts_list_returns_empty(self, tmp_path: Path) -> None:
        path = self._write_review(tmp_path, [])
        result = load_review(path)
        assert result == []

    def test_returns_cut_decision_instances(self, tmp_path: Path) -> None:
        entries = [
            {
                "start": 0.0,
                "end": 0.4,
                "duration": 0.4,
                "reason": "filler",
                "detail": "uh",
                "confidence": 0.85,
                "skip": False,
            }
        ]
        path = self._write_review(tmp_path, entries)
        result = load_review(path)
        assert len(result) == 1
        cd = result[0]
        assert isinstance(cd, CutDecision)
        assert cd.reason == "filler"
        assert cd.detail == "uh"
        assert cd.confidence == pytest.approx(0.85)

    def test_round_trip_generate_then_load(self, tmp_path: Path) -> None:
        """generate_review then load_review with no modifications returns all cuts."""
        cuts = [
            _cut(0.5, 1.0, detail="umm"),
            _cut(2.0, 2.5, detail="silence"),
        ]
        review_path = tmp_path / "review.json"
        generate_review(cuts, review_path)
        loaded = load_review(review_path)
        assert len(loaded) == 2
        assert loaded[0].start == pytest.approx(0.5)
        assert loaded[1].start == pytest.approx(2.0)

    def test_round_trip_with_skip_override(self, tmp_path: Path) -> None:
        """After generate, manually set skip=true and reload — entry excluded."""
        cuts = [
            _cut(0.5, 1.0, detail="umm"),
            _cut(2.0, 2.5, detail="ah"),
        ]
        review_path = tmp_path / "review.json"
        generate_review(cuts, review_path)

        # Simulate user editing the file to skip the second cut.
        payload = json.loads(review_path.read_text(encoding="utf-8"))
        payload["cuts"][1]["skip"] = True
        review_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        loaded = load_review(review_path)
        assert len(loaded) == 1
        assert loaded[0].detail == "umm"
