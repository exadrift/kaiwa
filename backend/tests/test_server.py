"""Tests for the signaling server's request validation and context endpoint."""

import pytest
from fastapi import HTTPException
from pipecat.processors.aggregators.llm_context import LLMContext

from backend.config import Settings
from backend.server import (
    SPEED_MAX,
    SPEED_MIN,
    _context_response,
    _require_speed,
    _require_voice,
    create_app,
)
from backend.session import Session
from backend.voices import list_voices


def test_require_voice_accepts_none_and_known_ids():
    assert _require_voice(None) is None
    voice = list_voices()[0]
    assert _require_voice(voice.id) == voice


def test_require_voice_rejects_unknown():
    with pytest.raises(HTTPException) as exc_info:
        _require_voice("does-not-exist")
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("speed", [SPEED_MIN, 1.0, 1.5, SPEED_MAX])
def test_require_speed_accepts_valid(speed):
    assert _require_speed(speed) == speed


def test_require_speed_accepts_none():
    assert _require_speed(None) is None


@pytest.mark.parametrize("speed", [-1.0, 0.0, 0.1, 5.0])
def test_require_speed_rejects_out_of_range(speed):
    with pytest.raises(HTTPException) as exc_info:
        _require_speed(speed)
    assert exc_info.value.status_code == 400


def _session() -> Session:
    """A session stand-in: the worker is irrelevant to the context payload."""
    return Session(
        worker=None,
        context=LLMContext(messages=[{"role": "user", "content": "x" * 400}]),
    )


def test_context_response_reports_usage():
    usage = _context_response({"pc-1": _session()}, 65536, "pc-1")
    assert usage["messages"] == 1
    assert usage["summarize_at_tokens"] == 12288
    assert usage["fraction"] == pytest.approx(usage["estimated_tokens"] / 12288)


def test_context_response_without_window():
    usage = _context_response({"pc-1": _session()}, None, "pc-1")
    assert usage["context_window_tokens"] is None
    assert usage["summarize_at_tokens"] is None
    assert usage["fraction"] is None


def test_context_response_404_for_unknown_session():
    with pytest.raises(HTTPException) as exc_info:
        _context_response({}, 65536, "gone")
    assert exc_info.value.status_code == 404


def test_context_endpoint_is_registered():
    app = create_app(Settings(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/context" in routes
    assert "GET" in routes["/context"].methods
