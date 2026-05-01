"""Tests for audioai.detect.restarts."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from audioai.detect.restarts import detect_restarts
from audioai.segments import Segment, Word


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end, confidence=0.95)


def _seg(text: str, start: float, end: float) -> Segment:
    return Segment(text=text, start=start, end=end, words=[])


def _make_mock_client(json_text: str) -> MagicMock:
    """Return a mock ``anthropic.Anthropic`` instance whose first message
    returns *json_text* as the response body."""
    instance = MagicMock()
    instance.messages.create.return_value = MagicMock(
        content=[MagicMock(text=json_text)]
    )
    return instance


# ---------------------------------------------------------------------------
# Graceful-degradation tests (no API key)
# ---------------------------------------------------------------------------


def test_no_api_key_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """With api_key=None and ANTHROPIC_API_KEY unset the function returns []."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    segs = [_seg("hello world", 0.0, 2.0)]
    result = detect_restarts(segs, api_key=None)
    assert result == []


def test_no_api_key_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure no exception is raised when the API key is absent."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    segs = [_seg("naan vanthen", 0.0, 1.5)]
    # Should complete without raising regardless of content.
    detect_restarts(segs, api_key=None)


# ---------------------------------------------------------------------------
# Mocked client — happy path
# ---------------------------------------------------------------------------


def test_mocked_client_returns_correct_cut_decisions() -> None:
    """When Claude returns valid JSON the function wraps entries in CutDecisions."""
    segs = [_seg("I was going to say something actually let me restart", 0.0, 5.0)]
    json_payload = (
        '[{"start_seconds": 1.0, "end_seconds": 2.0, "snippet": "abandoned fragment"}]'
    )

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        MockClient.return_value = _make_mock_client(json_payload)
        cuts = detect_restarts(segs, api_key="fake-key")

    assert len(cuts) == 1
    cut = cuts[0]
    assert cut.reason == "restart"
    assert cut.start == pytest.approx(1.0)
    assert cut.end == pytest.approx(2.0)
    assert cut.detail == "abandoned fragment"
    assert cut.confidence == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Mocked client — malformed JSON
# ---------------------------------------------------------------------------


def test_malformed_json_returns_empty() -> None:
    """A non-JSON response from Claude should yield [] without raising."""
    segs = [_seg("some sentence", 0.0, 3.0)]

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        MockClient.return_value = _make_mock_client("this is not json at all!!!")
        cuts = detect_restarts(segs, api_key="fake-key")

    assert cuts == []


def test_json_non_list_returns_empty() -> None:
    """A valid JSON object (not a list) should yield [] without raising."""
    segs = [_seg("some sentence", 0.0, 3.0)]

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        MockClient.return_value = _make_mock_client('{"error": "unexpected"}')
        cuts = detect_restarts(segs, api_key="fake-key")

    assert cuts == []


# ---------------------------------------------------------------------------
# Mocked client — APIError mid-loop
# ---------------------------------------------------------------------------


def test_api_error_returns_partial_results() -> None:
    """An APIError on the second chunk should not crash — return what was collected."""
    import anthropic as _anthropic

    # Two segments far enough apart that they'll form two chunks if we lower
    # the character limit.  We patch _MAX_CHARS_PER_CHUNK to force chunking.
    segs = [
        _seg("first chunk sentence", 0.0, 2.0),
        _seg("second chunk sentence", 10.0, 12.0),
    ]

    first_json = '[{"start_seconds": 0.5, "end_seconds": 1.5, "snippet": "first"}]'

    call_count = 0

    def _side_effect(**_kwargs: object) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return MagicMock(content=[MagicMock(text=first_json)])
        raise _anthropic.APIError(  # type: ignore[call-arg]
            message="rate limited", request=MagicMock(), body=None
        )

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create.side_effect = _side_effect
        # Force two chunks by shrinking the char limit.
        with patch("audioai.detect.restarts._MAX_CHARS_PER_CHUNK", 50):
            cuts = detect_restarts(segs, api_key="fake-key")

    # At least the first chunk's result should be present.
    assert any(c.start == pytest.approx(0.5) for c in cuts)


# ---------------------------------------------------------------------------
# Out-of-range validation
# ---------------------------------------------------------------------------


def test_out_of_range_entries_dropped() -> None:
    """Entries whose start/end fall outside the transcript range are discarded."""
    segs = [_seg("something", 5.0, 10.0)]
    # start_seconds=1.0 is before transcript_start=5.0 → should be dropped.
    json_payload = (
        '[{"start_seconds": 1.0, "end_seconds": 2.0, "snippet": "before range"},'
        ' {"start_seconds": 6.0, "end_seconds": 8.0, "snippet": "in range"}]'
    )

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        MockClient.return_value = _make_mock_client(json_payload)
        cuts = detect_restarts(segs, api_key="fake-key")

    assert len(cuts) == 1
    assert cuts[0].detail == "in range"


def test_inverted_range_entries_dropped() -> None:
    """Entries where start >= end must be silently discarded."""
    segs = [_seg("something", 0.0, 10.0)]
    json_payload = (
        '[{"start_seconds": 5.0, "end_seconds": 3.0, "snippet": "inverted"},'
        ' {"start_seconds": 1.0, "end_seconds": 2.0, "snippet": "valid"}]'
    )

    with patch("audioai.detect.restarts.anthropic.Anthropic") as MockClient:
        MockClient.return_value = _make_mock_client(json_payload)
        cuts = detect_restarts(segs, api_key="fake-key")

    assert len(cuts) == 1
    assert cuts[0].detail == "valid"


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------


def test_empty_segments_returns_empty() -> None:
    with patch("audioai.detect.restarts.anthropic.Anthropic"):
        cuts = detect_restarts([], api_key="fake-key")
    assert cuts == []


# ---------------------------------------------------------------------------
# Live API test (skipped unless ANTHROPIC_API_KEY set)
# ---------------------------------------------------------------------------


@pytest.mark.api
def test_live_api_returns_list() -> None:
    """Actually call Claude and verify we get back a list (possibly empty).

    Skipped unless ANTHROPIC_API_KEY is set in the environment.
    This test is marked @pytest.mark.api and requires ``AUDIOAI_RUN_MODEL_TESTS=1``
    (see conftest.py) *and* a real ``ANTHROPIC_API_KEY`` to run.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("ANTHROPIC_API_KEY not set")

    segs = [
        Segment(
            text="I was going to explain this but actually let me start over.",
            start=0.0,
            end=5.0,
            words=[],
        )
    ]
    cuts = detect_restarts(segs, api_key=api_key)
    assert isinstance(cuts, list)
    for cut in cuts:
        assert cut.reason == "restart"
        assert 0.0 <= cut.start < cut.end <= 5.0
