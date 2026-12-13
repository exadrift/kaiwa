"""Build a pipecat session: WebRTC transport wired to an STT -> LLM -> TTS pipeline.

A session is created only when a client initiates a WebRTC connection (by
POSTing an SDP offer) and lives until it is torn down — either the client
disconnects or the server shuts down.
"""

import dataclasses

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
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

from .config import Settings
from .llm_context import summarization_config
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
    """

    worker: PipelineWorker
    context: LLMContext


def build_session(
    settings: Settings,
    webrtc_connection: SmallWebRTCConnection,
    voice: Voice | None = None,
    tts_speed: float | None = None,
    context_window_tokens: int | None = None,
) -> Session:
    """Build a session — pipeline worker and LLM context — for a new client.

    The worker is *not* started here; the caller adds it to a
    :class:`~pipecat.workers.runner.WorkerRunner`, which runs it until it is
    cancelled (client disconnect or server shutdown).

    ``voice`` is the voice the client selected in the frontend (see
    :mod:`backend.voices`); when None the server falls back to its default.
    ``tts_speed`` is the speech rate multiplier the client picked (above 1
    speaks faster); when None the TTS service runs at its default rate 1.0.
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
    if tts_speed is not None and tts_speed != 1.0:
        logger.info(f"[{pc_id}] TTS speed {tts_speed:g}x")
    stt, llm, tts = build_services(settings, voice_ref=voice_ref, tts_speed=tts_speed)

    context = LLMContext(messages=[{"role": "system", "content": settings.system_prompt}])
    # The user aggregator runs Silero VAD. This is what drives STT segmentation:
    # the SegmentedSTTService only flushes a transcript when it receives a
    # VADUserStoppedSpeakingFrame, which the aggregator broadcasts. Without a VAD
    # source the STT service never fires (and the STT model is never loaded). The
    # same VAD also powers user turn detection and interruption for the session.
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
            vad_analyzer=SileroVADAnalyzer(),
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

    # Tear the session down as soon as the client goes away.
    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(_transport: SmallWebRTCTransport, _client) -> None:
        logger.info(f"[{pc_id}] Client disconnected, tearing down session")
        await worker.cancel()

    return Session(worker=worker, context=context)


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
