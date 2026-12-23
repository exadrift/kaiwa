"""Tests for the signaling server's request validation and context endpoint."""

import asyncio

import pytest
from fastapi import HTTPException, WebSocketDisconnect
from pipecat.frames.frames import LLMMessagesAppendFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from backend.app_config import AppConfig, Level, ModelConfig, ModelsConfig, Scenario
from backend.chat_events import ChatEventBus, assistant_event, user_event
from backend.config import Settings
from backend.languages import DEFAULT_LANGUAGE, LANGUAGES
from backend.server import (
    SPEED_MAX,
    SPEED_MIN,
    VAD_STOP_MS_MAX,
    VAD_STOP_MS_MIN,
    _context_response,
    _greeting_response,
    _prompt_response,
    _require_language,
    _require_level,
    _require_scenario,
    _require_speed,
    _require_vad_stop_ms,
    _require_voice,
    create_app,
    settings_with_models,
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


@pytest.mark.parametrize("vad_stop_ms", [VAD_STOP_MS_MIN, 200, 1000, VAD_STOP_MS_MAX])
def test_require_vad_stop_ms_accepts_valid(vad_stop_ms):
    assert _require_vad_stop_ms(vad_stop_ms) == vad_stop_ms


def test_require_vad_stop_ms_accepts_none():
    assert _require_vad_stop_ms(None) is None


@pytest.mark.parametrize("vad_stop_ms", [0, 50, 99, 2001, 5000])
def test_require_vad_stop_ms_rejects_out_of_range(vad_stop_ms):
    with pytest.raises(HTTPException) as exc_info:
        _require_vad_stop_ms(vad_stop_ms)
    assert exc_info.value.status_code == 400


def test_settings_with_models_applies_the_config_selection():
    """run_server folds the config file's models section into the settings."""
    models = ModelsConfig(
        stt=ModelConfig(module="openai", model="qwen3-asr", language_prompt=True),
        llm=ModelConfig(module="openai", model="qwen3-conversation"),
        tts=ModelConfig(module="openai_voice_ref", model="qwen3-tts", voice="nova"),
    )
    settings = settings_with_models(Settings(), models)
    assert settings.stt_module == "openai"
    assert settings.stt_model == "qwen3-asr"
    assert settings.stt_language_prompt is True
    assert settings.llm_model == "qwen3-conversation"
    assert settings.tts_module == "openai_voice_ref"
    assert settings.tts_model == "qwen3-tts"
    assert settings.tts_voice == "nova"
    # Everything outside the model selection is untouched.
    assert settings.openai_base_url == Settings().openai_base_url
    assert settings.host == "0.0.0.0"


def test_settings_with_models_tts_without_voice_keeps_default():
    """A tts stage without a voice keeps the built-in default voice."""
    models = ModelsConfig(
        stt=ModelConfig(module="openai", model="s1"),
        llm=ModelConfig(module="openai", model="gpt"),
        tts=ModelConfig(module="openai", model="tts-1"),
    )
    settings = settings_with_models(Settings(), models)
    assert settings.tts_model == "tts-1"
    assert settings.tts_voice == "alloy"
    # The stt stage omits languagePrompt: the built-in default (off) applies.
    assert settings.stt_language_prompt is False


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


def test_require_level_accepts_none_and_known_names():
    config = AppConfig(levels=(Level(name="Beginner", value="Speak slowly in <lang>."),))
    assert _require_level(config, None) is None
    assert _require_level(config, "Beginner") == Level(
        name="Beginner", value="Speak slowly in <lang>."
    )


def test_require_level_rejects_unknown():
    config = AppConfig(levels=(Level(name="Beginner", value="x"),))
    with pytest.raises(HTTPException) as exc_info:
        _require_level(config, "Intermediate")
    assert exc_info.value.status_code == 400
    assert "Beginner" in exc_info.value.detail


def test_require_level_rejects_when_none_configured():
    with pytest.raises(HTTPException) as exc_info:
        _require_level(AppConfig(), "Beginner")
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


def test_prompt_response_returns_the_rendered_prompt():
    prompt = "You are a kind tutor. Speak Japanese with the learner."
    session = Session(worker=None, context=LLMContext(messages=[]), system_prompt=prompt)
    assert _prompt_response({"pc-1": session}, "pc-1") == {"system_prompt": prompt}


def test_prompt_response_404_for_unknown_session():
    with pytest.raises(HTTPException) as exc_info:
        _prompt_response({}, "gone")
    assert exc_info.value.status_code == 404


def test_prompt_endpoint_is_registered():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/prompt" in routes
    assert "GET" in routes["/prompt"].methods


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


def test_levels_endpoint_lists_levels():
    config = AppConfig(
        levels=(
            Level(name="Beginner", value="Speak slowly in <lang>."),
            Level(name="Intermediate", value="Speak naturally in <lang>."),
        )
    )
    app = create_app(Settings(), config, runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/levels" in routes
    assert "GET" in routes["/levels"].methods
    payload = asyncio.run(routes["/levels"].endpoint())
    assert payload == {
        "levels": [
            {"name": "Beginner", "value": "Speak slowly in <lang>."},
            {"name": "Intermediate", "value": "Speak naturally in <lang>."},
        ]
    }


def test_levels_endpoint_empty_when_none_configured():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    payload = asyncio.run(routes["/levels"].endpoint())
    assert payload == {"levels": []}


class _StubWorker:
    """Worker stand-in: the chat socket queues command frames into it, then cancels it."""

    def __init__(self):
        self.cancellations = 0
        self.queued = []

    async def cancel(self):
        self.cancellations += 1

    async def queue_frame(self, frame):
        self.queued.append(frame)


class _StubWebSocket:
    """Minimal stand-in for ``fastapi.WebSocket``.

    ``incoming`` is replayed one ``receive_json`` call at a time; each call
    yields to the event loop first so the endpoint's pump task can deliver
    the events its queue was pre-filled with at subscribe time. An exhausted
    stub raises ``WebSocketDisconnect``, like a client hanging up.
    """

    def __init__(self, incoming=()):
        self._incoming = list(incoming)
        self.sent = []
        self.accepted = False
        self.close_code = None

    async def accept(self):
        self.accepted = True

    async def close(self, code=1000):
        self.close_code = code

    async def send_json(self, payload):
        self.sent.append(payload)

    async def receive_json(self):
        if not self._incoming:
            raise WebSocketDisconnect(code=1000)
        message = self._incoming.pop(0)
        await asyncio.sleep(0.01)  # let the pump task deliver queued events
        return message


def _chat_endpoint(sessions):
    """The ``/ws/{pc_id}`` route's endpoint function, wired to ``sessions``."""
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None, sessions=sessions)
    routes = {getattr(route, "path", None): route for route in app.routes}
    return routes["/ws/{pc_id}"].endpoint


def test_chat_endpoint_is_registered():
    app = create_app(Settings(), AppConfig(), runner=None, request_handler=None)
    routes = {getattr(route, "path", None): route for route in app.routes}
    assert "/ws/{pc_id}" in routes


def test_chat_endpoint_closes_unknown_session():
    stub = _StubWebSocket()
    asyncio.run(_chat_endpoint({})(stub, "pc-1"))
    # Accepted first so the close code reaches the client, then hung up.
    assert stub.accepted
    assert stub.close_code == 4404
    assert stub.sent == []


def test_chat_endpoint_replays_history_and_ends_on_request():
    bus = ChatEventBus()
    bus.emit(user_event("こんにちは"))
    bus.emit(assistant_event("大阪は近いですか。", removal_mode="before", japanese=True))
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]), chat=bus)
    stub = _StubWebSocket([{"type": "end"}])

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    assert stub.accepted
    # The bus history replayed first, then the end confirmation.
    assert stub.sent[0] == {"type": "user", "text": "こんにちは", "seq": 0}
    assert stub.sent[1] == {
        "type": "assistant",
        "text": "大阪は近いですか。",
        "filtered": "大阪は近いですか。",
        "reading": "おおさかはちかいですか。",
        "interrupted": False,
        "seq": 1,
    }
    assert stub.sent[-1] == {"type": "ended"}
    assert worker.cancellations == 1


def test_chat_endpoint_disconnect_keeps_session():
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]))
    stub = _StubWebSocket()  # hangs up immediately

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    assert stub.accepted
    assert worker.cancellations == 0


def test_chat_endpoint_ignores_non_end_messages():
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]))
    stub = _StubWebSocket([{"type": "ping"}, ["not", "a", "dict"], {"type": "end"}])

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    # Only the end message produced a confirmation.
    assert stub.sent == [{"type": "ended"}]
    assert worker.cancellations == 1


def test_chat_endpoint_speak_replays_a_bubble_as_audio_only():
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]))
    stub = _StubWebSocket([{"type": "speak", "text": "おおさかはちかいですか。"}, {"type": "end"}])

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    assert len(worker.queued) == 1
    frame = worker.queued[0]
    assert isinstance(frame, TTSSpeakFrame)
    assert frame.text == "おおさかはちかいですか。"
    # Audio only: the replay leaves no trace in the context or the transcript.
    assert frame.append_to_context is False
    assert stub.sent == [{"type": "ended"}]


def test_chat_endpoint_explain_asks_the_llm_about_the_text():
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]))
    stub = _StubWebSocket([{"type": "explain", "text": "大阪は近いですか。"}, {"type": "end"}])

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    assert len(worker.queued) == 1
    frame = worker.queued[0]
    assert isinstance(frame, LLMMessagesAppendFrame)
    expected_prompt = (
        'break down "大阪は近いですか。" by sentence and for each sentence, '
        "recite the English translation, followed by the original."
    )
    assert frame.messages == [{"role": "user", "content": expected_prompt}]
    assert frame.run_llm is True
    assert stub.sent == [{"type": "ended"}]


def test_chat_endpoint_ignores_commands_without_text():
    worker = _StubWorker()
    session = Session(worker=worker, context=LLMContext(messages=[]))
    stub = _StubWebSocket([{"type": "speak"}, {"type": "explain", "text": "   "}, {"type": "end"}])

    asyncio.run(_chat_endpoint({"pc-1": session})(stub, "pc-1"))

    assert worker.queued == []
    assert stub.sent == [{"type": "ended"}]
