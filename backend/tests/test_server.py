"""Tests for the signaling server's request validation and context endpoint."""

import asyncio

import pytest
from fastapi import HTTPException
from pipecat.processors.aggregators.llm_context import LLMContext

from backend.app_config import AppConfig, Scenario
from backend.config import Settings
from backend.languages import DEFAULT_LANGUAGE, LANGUAGES
from backend.server import (
    SPEED_MAX,
    SPEED_MIN,
    _context_response,
    _greeting_response,
    _require_language,
    _require_scenario,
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


def test_require_language_accepts_none_and_known():
    config = AppConfig()
    assert _require_language(config, None) is None
    for language in config.languages:
        assert _require_language(config, language) == language


def test_require_language_rejects_unknown():
    with pytest.raises(HTTPException) as exc_info:
        _require_language(AppConfig(), "Klingon")
    assert exc_info.value.status_code == 400


def test_require_scenario_accepts_none_and_known_names():
    config = AppConfig(scenarios=(Scenario(name="Cafe", value="Talk over coffee in <lang>."),))
    assert _require_scenario(config, None) is None
    assert _require_scenario(config, "Cafe") == Scenario(
        name="Cafe", value="Talk over coffee in <lang>."
    )


def test_require_scenario_rejects_unknown():
    config = AppConfig(scenarios=(Scenario(name="Cafe", value="x"),))
    with pytest.raises(HTTPException) as exc_info:
        _require_scenario(config, "Park")
    assert exc_info.value.status_code == 400
    assert "Cafe" in exc_info.value.detail


def test_require_scenario_rejects_when_none_configured():
    with pytest.raises(HTTPException) as exc_info:
        _require_scenario(AppConfig(), "Cafe")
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
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/context" in routes
    assert "GET" in routes["/context"].methods


def test_greeting_response_tracks_the_gate():
    session = _session()
    sessions = {"pc-1": session}
    assert _greeting_response(sessions, "pc-1") == {"greeting_done": False}
    session.greeting_done.set()
    assert _greeting_response(sessions, "pc-1") == {"greeting_done": True}


def test_greeting_response_404_for_unknown_session():
    with pytest.raises(HTTPException) as exc_info:
        _greeting_response({}, "gone")
    assert exc_info.value.status_code == 404


def test_greeting_endpoint_is_registered():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/greeting" in routes
    assert "GET" in routes["/greeting"].methods


def test_languages_endpoint_lists_languages_and_default():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/languages" in routes
    assert "GET" in routes["/languages"].methods
    payload = asyncio.run(routes["/languages"].endpoint())
    assert payload == {"default_language": DEFAULT_LANGUAGE, "languages": list(LANGUAGES)}


def test_languages_endpoint_reflects_the_config():
    config = AppConfig(languages=("Klingon", "Ferengi"), default_language="Ferengi")
    app = create_app(Settings(), config, runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    payload = asyncio.run(routes["/languages"].endpoint())
    assert payload == {"default_language": "Ferengi", "languages": ["Klingon", "Ferengi"]}


def test_scenarios_endpoint_lists_scenarios():
    config = AppConfig(
        scenarios=(
            Scenario(name="Cafe", value="Talk over coffee in <lang>."),
            Scenario(name="Park", value="Take a walk in <lang>."),
        )
    )
    app = create_app(Settings(), config, runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/scenarios" in routes
    assert "GET" in routes["/scenarios"].methods
    payload = asyncio.run(routes["/scenarios"].endpoint())
    assert payload == {
        "scenarios": [
            {"name": "Cafe", "value": "Talk over coffee in <lang>."},
            {"name": "Park", "value": "Take a walk in <lang>."},
        ]
    }


def test_scenarios_endpoint_empty_when_none_configured():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    payload = asyncio.run(routes["/scenarios"].endpoint())
    assert payload == {"scenarios": []}
