"""Build a pipecat session: WebRTC transport wired to an STT -> LLM -> TTS pipeline.

A session is created only when a client initiates a WebRTC connection (by
POSTing an SDP offer) and lives until it is torn down — either the client
disconnects or the server shuts down.
"""

import asyncio
import dataclasses
from pathlib import Path

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMMessagesAppendFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from .app_config import AppConfig, Level, Scenario
from .chat_events import ChatEventBus, assistant_event, user_event
from .chat_stream import ReplyStreamTracker
from .config import Settings
from .llm_context import summarization_config
from .phonetics import is_japanese
from .prompts import render_system_prompt
from .services import build_services
from .voices import Voice, list_voices


@dataclasses.dataclass(frozen=True)
class Session:
    """A running session: its pipeline worker plus the LLM context behind it.

    The signaling server keeps one of these per peer connection; ``context``
    is what ``GET /context`` reads to report how full the conversation
    history is. The message list is mutated by the pipeline task — readers
    must snapshot it (e.g. ``list(context.messages)``) instead of iterating
    it in place.

    ``greeting_done`` is set once the tutor's first reply (its greeting —
    see :func:`build_session`) has been generated; ``GET /greeting`` reads
    it so the frontend knows when it may enable the microphone.

    ``chat`` carries the session's transcript events (see
    :mod:`backend.chat_events`): the pipeline emits one event per final STT
    transcript and one per completed assistant reply, and the
    ``/ws/{pc_id}`` WebSocket of :mod:`backend.server` streams them to the
    frontend's chat view.

    ``system_prompt`` is the fully rendered system prompt the session's
    tutor runs with — the config template with the level's and scenario's
    values appended and the ``<lang>``/``<name>`` placeholders filled (see
    :func:`_session_prompt`); ``GET /prompt`` returns it so the frontend's
    chat view can show the learner what the tutor is instructed to do.
    """

    worker: PipelineWorker
    context: LLMContext
    system_prompt: str = ""
    greeting_done: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    chat: ChatEventBus = dataclasses.field(default_factory=ChatEventBus)


async def build_session(
    settings: Settings,
    app_config: AppConfig,
    webrtc_connection: SmallWebRTCConnection,
    voice: Voice | None = None,
    language: str | None = None,
    level: Level | None = None,
    scenario: Scenario | None = None,
    tts_speed: float | None = None,
    vad_stop_ms: int | None = None,
    context_window_tokens: int | None = None,
) -> Session:
    """Build a session — pipeline worker and LLM context — for a new client.

    The worker is *not* started here; the caller adds it to a
    :class:`~pipecat.workers.runner.WorkerRunner`, which runs it until it is
    cancelled (client disconnect or server shutdown).

    The session starts with the tutor greeting the learner: the internal
    hello prompt is queued as a message that makes the model introduce
    itself in the conversation language, and ``Session.greeting_done`` is
    set once that first reply has been generated.

    ``settings`` and ``app_config`` carry the runtime settings and the
    conversation configuration schema (see :mod:`backend.app_config`) — the
    system prompt template and the default language come from there.
    ``voice`` is the voice the client selected in the frontend (see
    :mod:`backend.voices`); when None the server falls back to its default.
    ``language`` is the conversation language the client selected (see
    ``GET /languages``); when None the session runs in the config's default
    language. The language and the voice fill the ``<lang>``/``<name>``
    placeholders of the system prompt, and the language decides whether the
    reply text is phoneticized before synthesis
    (:mod:`backend.phonetics`). ``level`` is the difficulty level the client
    selected (see ``GET /levels``); when set, its value is appended to the
    system prompt (separated by a newline) before the placeholders are
    filled. ``scenario`` is the conversation
    scenario the client selected (see ``GET /scenarios``); when set, its
    value is appended to the system prompt (after the level's, separated by
    a newline) before the placeholders are filled, so the scenario text can
    use the same tags.
    ``tts_speed`` is the speech rate multiplier the client picked (above 1
    speaks faster); when None the TTS service runs at its default rate 1.0.
    ``vad_stop_ms`` is the sentence-end wait the client picked, in
    milliseconds: how long the user must be silent before the pipeline treats
    the sentence as ended and flushes the transcript. When None the VAD runs
    at pipecat's default stop time.
    ``context_window_tokens`` is the conversation model's context window in
    tokens (resolved once at startup by
    :func:`backend.llm_context.resolve_context_window`); when set, the
    session summarizes its history once it approaches the window so long
    conversations keep running. None disables summarization.
    """
    pc_id = webrtc_connection.pc_id
    logger.info(f"[{pc_id}] Building session pipeline")

    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    )

    voice_ref = _resolve_voice_ref(settings, voice)
    if voice is not None:
        logger.info(f"[{pc_id}] TTS voice '{voice.id}' ({voice.path})")
    if language is not None:
        logger.info(f"[{pc_id}] Language '{language}'")
    if level is not None:
        logger.info(f"[{pc_id}] Level '{level.name}'")
    if scenario is not None:
        logger.info(f"[{pc_id}] Scenario '{scenario.name}'")
    if tts_speed is not None and tts_speed != 1.0:
        logger.info(f"[{pc_id}] TTS speed {tts_speed:g}x")
    if vad_stop_ms is not None:
        logger.info(f"[{pc_id}] Sentence-end wait {vad_stop_ms} ms")
    # trace_label tags the timestamped reply-path trace (backend.latency_log):
    # STT/LLM events are logged by handlers registered on the services, and
    # KaiwaTTSService logs its two events under the same tag.
    # The effective language (the client's choice, else the config's default)
    # decides whether the TTS text is phoneticized and which text variants the
    # chat event stream reports.
    effective_language = language or app_config.default_language
    japanese = is_japanese(effective_language)
    stt, llm, tts = build_services(
        settings,
        voice_ref=voice_ref,
        tts_speed=tts_speed,
        trace_label=f"[{pc_id}] ",
        language=effective_language,
    )

    # The system prompt is a template: the selected level's and scenario's
    # values are appended to it (level first, each separated by a newline)
    # and the combined prompt's <lang>/<name> placeholders are then filled
    # with the session's language and voice clip name.
    system_prompt = _session_prompt(settings, app_config, voice, language, level, scenario)
    context = LLMContext(messages=[{"role": "system", "content": system_prompt}])
    # The user aggregator runs Silero VAD. This is what drives STT segmentation:
    # the SegmentedSTTService only flushes a transcript when it receives a
    # VADUserStoppedSpeakingFrame, which the aggregator broadcasts. Without a VAD
    # source the STT service never fires (and the STT model is never loaded). The
    # same VAD also powers user turn detection and interruption for the session.
    # The client's sentence-end wait (``vad_stop_ms``) is the VAD's stop time:
    # how long the silence must last before the user-stopped frame fires (see
    # :func:`_vad_params`).
    # empty_user_turn=None disables the empty-turn recovery that is ON by
    # default: when a user turn ends with no transcript (noise, a cough, speech
    # the ASR missed), the aggregator would append a developer-role message to
    # the context and run the LLM. llama.cpp maps the developer role to system,
    # and the Qwen3 chat template rejects any system message that isn't first,
    # so that message would poison the context and every later LLM call would
    # fail with a 500 "System message must be at the beginning." With None,
    # empty turns are simply left unanswered.
    # Long conversations: once the session's history approaches the model's
    # context window, pipecat compresses the oldest turns into a single
    # summary message (see backend/llm_context.py). The summary is inserted
    # as a user message, so the system-message-first constraint of the Qwen3
    # chat template — the reason empty_user_turn is None above — is never
    # violated by summarization.
    assistant_params: LLMAssistantAggregatorParams | None = None
    if context_window_tokens is not None:
        summarization = summarization_config(context_window_tokens)
        logger.info(
            f"[{pc_id}] Summarizing history beyond {summarization.max_context_tokens} "
            f"estimated tokens (context window: {context_window_tokens})"
        )
        assistant_params = LLMAssistantAggregatorParams(
            enable_auto_context_summarization=True,
            auto_context_summarization_config=summarization,
        )

    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=_vad_params(vad_stop_ms)),
            empty_user_turn=None,
        ),
        assistant_params=assistant_params,
    )

    pipeline = Pipeline(
        [
            transport.input(),  # WebRTC audio in
            stt,  # Speech-to-text
            aggregators.user(),  # User transcript into the LLM context
            llm,  # Conversational model
            tts,  # Text-to-speech
            transport.output(),  # WebRTC audio out
            aggregators.assistant(),  # Assistant transcript into the LLM context
        ]
    )

    worker = PipelineWorker(pipeline, name=f"session-{pc_id}")

    # The tutor speaks first: queue an internal instruction that makes the
    # model greet the learner and introduce itself in the session's language,
    # before the learner says anything. The frame waits in the worker's push
    # queue until the pipeline has started, then flows through the input
    # transport and the STT service (both pass unknown frames downstream) to
    # the user aggregator, which appends it to the context and — because
    # run_llm is set — runs the LLM on it. The assistant's greeting is then
    # committed to the context like any other reply, so later turns know the
    # tutor already introduced itself.
    hello_prompt = _hello_prompt(settings, app_config, voice, language)
    await worker.queue_frame(
        LLMMessagesAppendFrame(
            messages=[{"role": "user", "content": hello_prompt}],
            run_llm=True,
        )
    )

    # Chat transcript stream: mirror the session's text into the event bus
    # the frontend's chat view reads over /ws/{pc_id} (backend.chat_events).
    # The STT side watches final transcripts only — partials are
    # InterimTranscriptionFrame, a sibling class rather than a subclass, so
    # the isinstance check picks up finals alone (same filter as the
    # reply-path trace in backend.latency_log).
    chat = ChatEventBus()

    async def _on_stt_push(_service, frame) -> None:
        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            chat.emit(user_event(frame.text))

    stt.add_event_handler("on_after_push_frame", _on_stt_push)

    # Streaming reply text: the LLM service's token stream is tapped as it is
    # pushed, so the chat view shows the tutor's words while they are being
    # generated — long before the TTS engine speaks the aggregated sentence
    # (see backend.chat_stream). The provisional deltas are superseded by the
    # final assistant event when the turn stops.
    stream = ReplyStreamTracker(chat.emit, label=f"[{pc_id}] ")
    llm.add_event_handler("on_after_push_frame", stream.on_llm_push)

    session = Session(worker=worker, context=context, system_prompt=system_prompt, chat=chat)

    # The first assistant turn is the greeting. Once it has been generated
    # (the aggregator commits the reply to the context before firing this
    # event), GET /greeting reports done and the frontend opens the
    # microphone gate. Later turns fire the event too; only the first counts.
    # The same event closes the turn on the chat bus: the event carries the
    # whole reply's three variants (text / filtered / reading) — derived from
    # message.content, the aggregated reply as the LLM wrote it, because both
    # transforms are pure functions of the text and so report exactly what the
    # engine was handed.
    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def _on_assistant_turn_stopped(_aggregator, message) -> None:
        if not session.greeting_done.is_set():
            session.greeting_done.set()
            logger.info(f"[{pc_id}] Tutor greeted the learner; microphone gate open")
        event = assistant_event(
            message.content or "",
            removal_mode=settings.parentheses_removal,
            japanese=japanese,
            interrupted=message.interrupted,
        )
        if event is not None:
            chat.emit(event)
        # The final event supersedes any provisional streamed bubble: the
        # tracker starts clean for the next response.
        stream.turn_stopped()

    # Tear the session down as soon as the client goes away.
    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(_transport: SmallWebRTCTransport, _client) -> None:
        logger.info(f"[{pc_id}] Client disconnected, tearing down session")
        await worker.cancel()

    return session


def _resolve_voice_ref(settings: Settings, voice: Voice | None) -> str | None:
    """Pick the speaker reference clip for a session.

    Precedence: the voice the client selected, then ``TTS_VOICE_REF``, then
    the first voice of the bundled catalog (alphabetical by file name). When
    nothing is available the result is None and the TTS service runs
    unpinned (the backend may then vary the voice between requests).
    """
    if voice is not None:
        return str(voice.path)
    if settings.tts_voice_ref:
        return settings.tts_voice_ref
    voices = list_voices()
    return str(voices[0].path) if voices else None


def _vad_params(vad_stop_ms: int | None) -> VADParams | None:
    """VAD parameters for the session's sentence-end wait, or None for defaults.

    ``stop_secs`` is how long the user must be silent before the VAD confirms
    the sentence ended: the wait the frontend's setup slider picks, in
    milliseconds on the wire. None keeps pipecat's default parameters.
    """
    if vad_stop_ms is None:
        return None
    return VADParams(stop_secs=vad_stop_ms / 1000)


def _session_prompt(
    settings: Settings,
    app_config: AppConfig,
    voice: Voice | None,
    language: str | None,
    level: Level | None,
    scenario: Scenario | None,
) -> str:
    """Render the session's system prompt for the language, voice, level and scenario.

    When a level or a scenario was selected, their values are appended to
    the system prompt (level first, each separated by a newline) *before*
    rendering: the ``<lang>``/``<name>`` placeholders are then filled once
    over the combined prompt, so a level's or scenario's text can use the
    same tags to craft its own instructions.
    ``<lang>`` becomes the conversation language (the client's choice, else
    the config's default) and ``<name>`` the name of the voice clip the
    session uses.
    """
    lang = language or app_config.default_language
    name = _voice_name(settings, voice)
    prompt = app_config.system_prompt
    if level is not None:
        prompt = f"{prompt}\n{level.value}"
    if scenario is not None:
        prompt = f"{prompt}\n{scenario.value}"
    return render_system_prompt(prompt, language=lang, name=name)


def _hello_prompt(
    settings: Settings, app_config: AppConfig, voice: Voice | None, language: str | None
) -> str:
    """Render the session's internal greeting instruction.

    Same template mechanism as :func:`_session_prompt`: ``<lang>`` becomes
    the conversation language and ``<name>`` the session's voice clip name,
    so the instruction can address the tutor by name if it wants to.
    """
    return render_system_prompt(
        settings.hello_prompt,
        language=language or app_config.default_language,
        name=_voice_name(settings, voice),
    )


def _voice_name(settings: Settings, voice: Voice | None) -> str | None:
    """The ``<name>`` for the prompt: the file name of the session's voice clip.

    Follows the same precedence as :func:`_resolve_voice_ref` — the client's
    voice, then ``TTS_VOICE_REF``, then the first catalog voice — and returns
    the clip's file name without its extension (the voice id, e.g. ``yuuko``
    for ``yuuko.wav``). None when no clip can be resolved, which leaves the
    ``<name>`` tag in the prompt untouched.
    """
    if voice is not None:
        return voice.id
    if settings.tts_voice_ref:
        return Path(settings.tts_voice_ref).stem
    voices = list_voices()
    return voices[0].id if voices else None
