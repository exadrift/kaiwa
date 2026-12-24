"""FastAPI signaling server and pipecat WorkerRunner lifecycle.

The HTTP server is always up, but a pipecat session (a ``PipelineWorker``
running the STT -> LLM -> TTS pipeline) is only started when a client
initiates a WebRTC connection via ``POST /offer``. The session then lives
until the client disconnects or the server shuts down. Alongside the WebRTC
audio path, ``/ws/{pc_id}`` streams a session's transcript text (final STT
transcripts and the assistant turns with their three text variants) to the
frontend's chat view — see :mod:`backend.chat_events`.
"""

import asyncio
import contextlib
import dataclasses
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from loguru import logger
from pipecat.frames.frames import LLMMessagesAppendFrame, TTSSpeakFrame
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.workers.runner import WorkerRunner
from pydantic import BaseModel

from .app_config import AppConfig, Level, ModelsConfig, Scenario, load_app_config
from .config import Settings
from .llm_context import context_usage, resolve_context_window
from .prompts import explain_prompt
from .readiness import ReadinessChecker
from .session import Session, build_session
from .voices import Voice, list_voices, resolve_voice

# Accepted speech rate range for POST /offer; matches the OpenAI TTS API.
SPEED_MIN = 0.25
SPEED_MAX = 4.0

# Accepted sentence-end wait range for POST /offer, in milliseconds: the VAD's
# stop time, how long the user must be silent before the sentence is treated as
# ended. The frontend's slider spans this range; pipecat's default is 200 ms.
VAD_STOP_MS_MIN = 100
VAD_STOP_MS_MAX = 2000


class OfferRequest(BaseModel):
    """Body of ``POST /offer``: the client's SDP offer."""

    sdp: str
    type: str = "offer"
    pc_id: str | None = None
    restart_pc: bool | None = None
    # Voice selected in the frontend (an id from GET /voices). Optional; when
    # omitted the server falls back to TTS_VOICE_REF or the first catalog voice.
    voice: str | None = None
    # Conversation language selected in the frontend (a value from
    # GET /languages). Optional; when omitted the session runs in the
    # config's default language (the first of its languages list).
    language: str | None = None
    # Difficulty level selected in the frontend (a name from GET /levels).
    # Optional; when omitted the session runs with the plain system prompt.
    level: str | None = None
    # Conversation scenario selected in the frontend (a name from
    # GET /scenarios). Optional; when omitted the session runs with the
    # plain system prompt.
    scenario: str | None = None
    # Speech rate multiplier selected in the frontend (above 1 speaks faster).
    # Optional; 1.0/None is the native rate. Backends without a native speed
    # parameter (llama.cpp's Qwen3-TTS) are time-stretched post-synthesis.
    speed: float | None = None
    # Sentence-end wait selected in the frontend, in milliseconds: how long the
    # user must be silent before the pipeline treats the sentence as ended and
    # flushes the transcript (the VAD's stop time). Optional; None is pipecat's
    # default (200 ms).
    vad_stop_ms: int | None = None


class CandidateRequest(BaseModel):
    """Body of ``POST /candidate``: trickle-ICE candidates for a peer connection."""

    pc_id: str
    candidates: list[dict[str, Any]]


def _require_voice(voice_id: str | None) -> Voice | None:
    """Resolve the requested voice id, or reject it with a 400.

    ``None`` (client picked no voice) is valid: the session then falls back to
    ``TTS_VOICE_REF`` or the first catalog voice.
    """
    if voice_id is None:
        return None
    voice = resolve_voice(voice_id)
    if voice is None:
        known = ", ".join(v.id for v in list_voices()) or "(catalog is empty)"
        msg = f"Unknown voice '{voice_id}'. Known voices: {known}"
        raise HTTPException(status_code=400, detail=msg)
    return voice


def _require_language(app_config: AppConfig, language: str | None) -> str | None:
    """Validate the requested conversation language, or reject it with a 400.

    ``None`` (client picked no language) is valid: the session then runs in
    the config's default language.
    """
    if language is None:
        return None
    if language not in app_config.languages:
        known = ", ".join(app_config.languages)
        msg = f"Unknown language '{language}'. Known languages: {known}"
        raise HTTPException(status_code=400, detail=msg)
    return language


def _require_level(app_config: AppConfig, level: str | None) -> Level | None:
    """Resolve the requested level name, or reject it with a 400.

    ``None`` (client picked no level) is valid: the session then runs
    with the plain system prompt.
    """
    if level is None:
        return None
    resolved = app_config.level_by_name(level)
    if resolved is None:
        known = ", ".join(x.name for x in app_config.levels) or "(none configured)"
        msg = f"Unknown level '{level}'. Known levels: {known}"
        raise HTTPException(status_code=400, detail=msg)
    return resolved


def _require_scenario(app_config: AppConfig, scenario: str | None) -> Scenario | None:
    """Resolve the requested scenario name, or reject it with a 400.

    ``None`` (client picked no scenario) is valid: the session then runs
    with the plain system prompt.
    """
    if scenario is None:
        return None
    resolved = app_config.scenario_by_name(scenario)
    if resolved is None:
        known = ", ".join(s.name for s in app_config.scenarios) or "(none configured)"
        msg = f"Unknown scenario '{scenario}'. Known scenarios: {known}"
        raise HTTPException(status_code=400, detail=msg)
    return resolved


def _require_speed(speed: float | None) -> float | None:
    """Validate the requested speech rate, or reject the offer with a 400.

    ``None`` (client picked no rate) is valid: the session then runs at the
    TTS service default of 1.0.
    """
    if speed is None:
        return None
    if not SPEED_MIN <= speed <= SPEED_MAX:
        msg = f"Speed {speed} out of range ({SPEED_MIN} to {SPEED_MAX})"
        raise HTTPException(status_code=400, detail=msg)
    return speed


def _require_vad_stop_ms(vad_stop_ms: int | None) -> int | None:
    """Validate the requested sentence-end wait, or reject the offer with a 400.

    ``None`` (client picked no wait) is valid: the session then runs at the
    VAD's default stop time.
    """
    if vad_stop_ms is None:
        return None
    if not VAD_STOP_MS_MIN <= vad_stop_ms <= VAD_STOP_MS_MAX:
        msg = (
            f"Sentence-end wait {vad_stop_ms} ms out of range "
            f"({VAD_STOP_MS_MIN} to {VAD_STOP_MS_MAX})"
        )
        raise HTTPException(status_code=400, detail=msg)
    return vad_stop_ms


def _context_response(
    sessions: dict[str, Session],
    context_window_tokens: int | None,
    pc_id: str,
) -> dict[str, Any]:
    """Build the ``GET /context`` payload for one session, or reject with a 404.

    ``context_window_tokens`` is the window resolved at startup (None while
    the lifespan has not resolved it yet).
    """
    session = sessions.get(pc_id)
    if session is None:
        msg = f"No active session '{pc_id}'"
        raise HTTPException(status_code=404, detail=msg)
    return context_usage(session.context, context_window_tokens)


def _greeting_response(sessions: dict[str, Session], pc_id: str) -> dict[str, bool]:
    """Build the ``GET /greeting`` payload for one session, or reject with a 404.

    ``greeting_done`` is true once the session's tutor has delivered its
    opening greeting; the frontend polls this to know when it may enable
    the microphone. See :func:`backend.session.build_session`.
    """
    session = sessions.get(pc_id)
    if session is None:
        msg = f"No active session '{pc_id}'"
        raise HTTPException(status_code=404, detail=msg)
    return {"greeting_done": session.greeting_done.is_set()}


def _prompt_response(sessions: dict[str, Session], pc_id: str) -> dict[str, str]:
    """Build the ``GET /prompt`` payload for one session, or reject with a 404.

    ``system_prompt`` is the fully rendered system prompt the session's tutor
    runs with — the config template with the level's and scenario's values
    appended and the ``<lang>``/``<name>`` placeholders filled. The frontend's
    chat view shows it on demand, so the learner can see what the tutor is
    instructed to do.
    """
    session = sessions.get(pc_id)
    if session is None:
        msg = f"No active session '{pc_id}'"
        raise HTTPException(status_code=404, detail=msg)
    return {"system_prompt": session.system_prompt}


def settings_with_models(settings: Settings, models: ModelsConfig) -> Settings:
    """Return ``settings`` with the pipeline model selection from ``models`` applied.

    The module/model/voice names and the STT language-prompt flag live in the
    config file's ``models:`` section now — not in environment variables — so
    ``run_server`` folds them into the settings once at startup and everything
    downstream (service building, readiness probes) reads them from the
    settings as before. A TTS stage without a ``voice`` keeps the built-in
    default.
    """
    return dataclasses.replace(
        settings,
        stt_module=models.stt.module,
        stt_model=models.stt.model,
        stt_language_prompt=models.stt.language_prompt,
        llm_module=models.llm.module,
        llm_model=models.llm.model,
        tts_module=models.tts.module,
        tts_model=models.tts.model,
        tts_voice=models.tts.voice or settings.tts_voice,
    )


def create_app(
    settings: Settings,
    app_config: AppConfig,
    runner: WorkerRunner,
    request_handler: SmallWebRTCRequestHandler,
    sessions: dict[str, Session] | None = None,
) -> FastAPI:
    """Build the FastAPI app that signals WebRTC sessions to the pipecat runner.

    ``sessions`` maps pc_id to the running session; tests may inject their own
    dict to drive the endpoints (including the chat WebSocket) without a
    pipeline. When omitted the app keeps its own.
    """
    sessions = {} if sessions is None else sessions
    # The conversation model's context window in tokens, resolved once at
    # startup (CONTEXT_WINDOW_TOKENS, else detected from the model server —
    # see backend/llm_context.py). Sessions started before the lifespan
    # resolves it run without summarization; uvicorn only serves requests
    # after the lifespan completes, so in practice every session gets it.
    context_window_tokens: int | None = None
    # A live session owns the GPU: while any session is running the readiness
    # checker must not send probe requests, which would only compete with the
    # pipeline for model slots and add latency to the conversation.
    readiness = ReadinessChecker(settings, session_count=lambda: len(sessions))

    async def lifespan(_app: FastAPI):
        nonlocal context_window_tokens
        # Kick off the first readiness check as soon as the app boots: against
        # a cold model server this starts loading the models right away, so
        # the first /readyz poll — and the first session — finds them already
        # up. See :mod:`backend.readiness`.
        await readiness.snapshot()
        # Detect the conversation model's context window so sessions can
        # summarize long histories instead of overflowing the window.
        context_window_tokens = await resolve_context_window(settings)
        logger.info(f"Conversation context window: {context_window_tokens} tokens")
        yield
        await readiness.aclose()

    app = FastAPI(title="backend", version="0.1.0", lifespan=lifespan)
    # Allow browser clients (e.g. the Svelte frontend) running on a different
    # origin — such as the Vite dev server — to reach the signaling endpoints.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def start_session(
        webrtc_connection,
        voice: Voice | None = None,
        speed: float | None = None,
        language: str | None = None,
        level: Level | None = None,
        scenario: Scenario | None = None,
        vad_stop_ms: int | None = None,
    ) -> None:
        """Callback invoked by the request handler for each new WebRTC connection."""
        pc_id = webrtc_connection.pc_id
        session = await build_session(
            settings,
            app_config,
            webrtc_connection,
            voice=voice,
            tts_speed=speed,
            language=language,
            level=level,
            scenario=scenario,
            vad_stop_ms=vad_stop_ms,
            context_window_tokens=context_window_tokens,
        )

        @session.worker.event_handler("on_pipeline_finished")
        async def _on_pipeline_finished(_worker, _frame) -> None:
            sessions.pop(pc_id, None)
            logger.info(f"[{pc_id}] Session finished")

        sessions[pc_id] = session
        logger.info(f"[{pc_id}] Starting session")
        await runner.add_workers(session.worker)

    @app.get("/voices")
    async def get_voices() -> dict[str, Any]:
        """List the selectable TTS voices; the first entry is the default."""
        catalog = list_voices()
        return {
            "default_voice": catalog[0].id if catalog else None,
            "voices": [{"id": voice.id, "name": voice.name} for voice in catalog],
        }

    @app.get("/languages")
    async def get_languages() -> dict[str, Any]:
        """List the conversation languages the backend serves and the default one."""
        return {
            "default_language": app_config.default_language,
            "languages": list(app_config.languages),
        }

    @app.get("/levels")
    async def get_levels() -> dict[str, Any]:
        """List the conversation difficulty levels the backend offers.

        The frontend fills its level dropdown from this: ``name`` is
        displayed and sent back with ``POST /offer``; ``value`` is the
        instruction the session appends to its system prompt.
        """
        return {"levels": [{"name": x.name, "value": x.value} for x in app_config.levels]}

    @app.get("/scenarios")
    async def get_scenarios() -> dict[str, Any]:
        """List the conversation scenarios the backend offers.

        The frontend fills its scenario dropdown from this: ``name`` is
        displayed and sent back with ``POST /offer``; ``value`` is the
        instruction the session appends to its system prompt.
        """
        return {"scenarios": [{"name": s.name, "value": s.value} for s in app_config.scenarios]}

    @app.post("/offer")
    async def offer(request: OfferRequest) -> dict[str, str]:
        """Exchange an SDP offer for an answer and start a session."""
        # Validate before touching the SDP so a bad voice id, language, level,
        # scenario, speed or sentence-end wait fails fast with a clear error
        # instead of a broken session.
        voice = _require_voice(request.voice)
        language = _require_language(app_config, request.language)
        level = _require_level(app_config, request.level)
        scenario = _require_scenario(app_config, request.scenario)
        speed = _require_speed(request.speed)
        vad_stop_ms = _require_vad_stop_ms(request.vad_stop_ms)

        rtc_request = SmallWebRTCRequest(
            sdp=request.sdp,
            type=request.type,
            pc_id=request.pc_id,
            restart_pc=request.restart_pc,
        )

        async def on_new_connection(webrtc_connection) -> None:
            await start_session(
                webrtc_connection,
                voice=voice,
                speed=speed,
                language=language,
                level=level,
                scenario=scenario,
                vad_stop_ms=vad_stop_ms,
            )

        answer = await request_handler.handle_web_request(rtc_request, on_new_connection)
        if answer is None:
            msg = "Failed to create SDP answer"
            raise RuntimeError(msg)
        logger.info("Sent SDP answer")
        return answer

    @app.post("/candidate")
    async def candidate(request: CandidateRequest) -> dict[str, bool]:
        """Add trickle-ICE candidates to an existing peer connection."""
        candidates = [IceCandidate(**item) for item in request.candidates]
        await request_handler.handle_patch_request(
            SmallWebRTCPatchRequest(pc_id=request.pc_id, candidates=candidates)
        )
        return {"ok": True}

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        """Liveness probe including the currently active sessions."""
        return {"status": "ok", "active_sessions": sorted(sessions)}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        """Readiness of the STT/LLM/TTS model backend, polled by the frontend.

        The first call — and every call until every stage has answered
        successfully once — kicks off a background check that sends one
        minimal request per pipeline stage; a cold model server needs ~30 s
        to load all models. Once the check succeeds the result latches and
        the models are never probed again, and no check is started while a
        session is active. ``ready`` is true only when every stage answered,
        ``checking`` marks an in-flight check. See :mod:`backend.readiness`.
        """
        return await readiness.snapshot()

    @app.get("/context")
    async def context(pc_id: str) -> dict[str, Any]:
        """How full a session's LLM context is; polled by the frontend while connected.

        Reports pipecat's own token estimate for the session's conversation
        history, the context window resolved at startup, and the
        estimated-token threshold at which the oldest turns get summarized
        away (``summarize_at_tokens``) — the point the frontend's progress
        bar reaches at 100%. 404 once the session is gone. See
        :func:`backend.llm_context.context_usage`.
        """
        return _context_response(sessions, context_window_tokens, pc_id)

    @app.get("/greeting")
    async def greeting(pc_id: str) -> dict[str, bool]:
        """Whether a session's tutor has greeted the learner yet; polled by the frontend.

        The tutor speaks first: every session opens with an internal
        instruction that makes the model introduce itself (see
        :func:`backend.session.build_session`). The frontend keeps the
        microphone muted until this reports ``greeting_done: true``, so the
        learner only speaks after hearing the greeting. 404 once the session
        is gone.
        """
        return _greeting_response(sessions, pc_id)

    @app.get("/prompt")
    async def prompt(pc_id: str) -> dict[str, str]:
        """The system prompt a session's tutor runs with; fetched on demand.

        The chat view's prompt button opens this in an overlay: the config
        template with the selected level's and scenario's values appended and
        the ``<lang>``/``<name>`` placeholders filled in. 404 once the session
        is gone.
        """
        return _prompt_response(sessions, pc_id)

    @app.websocket("/ws/{pc_id}")
    async def chat_stream(websocket: WebSocket, pc_id: str) -> None:
        """Stream a session's chat transcript events to the frontend.

        The browser opens this right after the SDP answer, keyed by the same
        ``pc_id`` the session is indexed under: WebRTC stays the audio path,
        this socket is the text side channel. Every event the session's bus
        emits — final STT transcripts, the incremental ``assistant_delta`` /
        ``assistant_cancelled`` stream of a reply being generated, and the
        assistant turns with their text / filtered / reading variants (see
        :mod:`backend.chat_events` and :mod:`backend.chat_stream`) —
        is forwarded as JSON, and the bus replays its recent history first, so
        a mid-conversation connect (or reconnect) catches up instead of
        starting from silence.

        Two command messages drive the tutor from the chat view: ``{"type":
        "speak", "text": "…"}`` replays a bubble — the text goes straight to
        the TTS engine, audio only, leaving no trace in the LLM context or
        the transcript stream — and ``{"type": "explain", "text": "…"}``
        asks the conversational LLM what a bubble means, in English; the
        explanation comes back through the TTS engine as a new chat event.
        A client carries the bubble's reading variant for a replay and its
        filtered variant for an explanation.

        A client ``{"type": "end"}`` message ends the conversation: the server
        confirms with ``{"type": "ended"}``, drops the session and cancels its
        worker, then closes. An unknown or already-ended ``pc_id`` is closed
        with code 4404 (after the accept, so the code reaches the client) —
        the client tells a vanished session from a transient failure and stops
        retrying.
        """
        session = sessions.get(pc_id)
        await websocket.accept()
        if session is None:
            await websocket.close(code=4404)
            return
        logger.info(f"[{pc_id}] Chat stream connected")
        queue = session.chat.subscribe()
        end_requested = False

        async def pump_events() -> None:
            # Forward bus events to the socket until the client goes away; a
            # send failure ends the pump and the receive loop below notices.
            while True:
                await websocket.send_json(await queue.get())

        async def dispatch_command(message: dict) -> None:
            """Run one client command (speak / explain) into the pipeline.

            ``speak`` replays a past bubble: its text — the event's reading
            variant, what the TTS engine was handed last time — is spoken
            again as a ``TTSSpeakFrame``. ``append_to_context=False`` keeps
            the replay audio-only: pipecat neither commits it to the LLM
            context nor reports it as an assistant turn, so replaying a
            bubble never duplicates it in the transcript.

            ``explain`` asks the conversational LLM what a past bubble
            means: its text — the event's filtered variant — is wrapped in
            :func:`backend.prompts.explain_prompt` and appended as a user
            message with ``run_llm=True``, the same mechanism as the
            session's hello prompt (see :func:`backend.session.build_session`).
            The explanation is generated like any reply: transformed on its
            way through the TTS engine, committed to the context, and
            streamed back to the chat view as a new event.
            """
            kind = message["type"]
            text = message.get("text")
            if not isinstance(text, str) or not text.strip():
                logger.warning(f"[{pc_id}] Ignoring {kind} command without text")
                return
            if kind == "speak":
                frame = TTSSpeakFrame(text, append_to_context=False)
            else:
                frame = LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": explain_prompt(text)}],
                    run_llm=True,
                )
            await session.worker.queue_frame(frame)

        pump = asyncio.create_task(pump_events())
        try:
            while True:
                try:
                    message = await websocket.receive_json()
                except (WebSocketDisconnect, ValueError):
                    # Client hung up, or sent something that is not JSON.
                    break
                if isinstance(message, dict):
                    kind = message.get("type")
                    if kind == "end":
                        end_requested = True
                        # The client may already be gone; there is then nothing
                        # to confirm the end to.
                        with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                            await websocket.send_json({"type": "ended"})
                        break
                    if kind in ("speak", "explain"):
                        await dispatch_command(message)
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            session.chat.unsubscribe(queue)
            logger.info(f"[{pc_id}] Chat stream disconnected")

        if end_requested:
            logger.info(f"[{pc_id}] Conversation ended from the client")
            sessions.pop(pc_id, None)
            await session.worker.cancel()

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """Serve the minimal browser client."""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


async def run_server(settings: Settings) -> None:
    """Run the signaling server together with the pipecat worker runner.

    The runner is started with ``auto_end=False`` so it stays alive for the
    whole lifetime of the process and sessions can be added/removed freely.
    """
    app_config = load_app_config(settings.config_path)
    # The model selection lives in the config file, not the environment:
    # fold it into the settings so sessions, probes and services all read
    # the same settings object they always have.
    settings = settings_with_models(settings, app_config.models)
    logger.info(
        f"Conversation config '{settings.config_path}': languages "
        f"{', '.join(app_config.languages)}, {len(app_config.levels)} levels, "
        f"{len(app_config.scenarios)} scenarios"
    )
    models = app_config.models
    logger.info(
        f"Pipeline models: STT {models.stt.module}/{models.stt.model}, "
        f"LLM {models.llm.module}/{models.llm.model}, "
        f"TTS {models.tts.module}/{models.tts.model}"
        + (f" (voice {models.tts.voice})" if models.tts.voice else "")
        + (f" (TTS via {settings.tts_base_url})" if settings.tts_base_url else "")
    )
    missing = list(settings.prompts_missing_language_tag())
    if "<lang>" not in app_config.system_prompt:
        missing.append(f"systemPrompt ({settings.config_path})")
    for name in missing:
        logger.warning(
            f"{name} has no <lang> placeholder: the conversation-language "
            "selector will not affect it"
        )

    request_handler = SmallWebRTCRequestHandler()
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)

    ready = asyncio.Event()

    @runner.event_handler("on_ready")
    async def _on_ready(_runner: WorkerRunner) -> None:
        ready.set()

    runner_task = asyncio.create_task(runner.run(auto_end=False))
    await ready.wait()

    app = create_app(settings, app_config, runner, request_handler)
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)
    logger.info(f"Listening on http://{settings.host}:{settings.port}")
    try:
        await server.serve()
    finally:
        logger.info("Shutting down")
        await request_handler.close()
        await runner.cancel()
        await runner_task
