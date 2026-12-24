"""TTS service that pins the generated voice to a fixed speaker reference clip.

The Qwen3-TTS model served by llama.cpp ships no predefined voices: a request
without a speaker reference makes the server log "no speaker reference
provided, the model may behave randomly" and it samples a different speaker
for every generation. Pipecat synthesizes one request per sentence, so the
voice changes between sentences of the same reply.

:class:`KaiwaTTSService` pins the voice by attaching a short reference clip as
the ``speaker_ref_b64`` body field on every request. llama.cpp's
OpenAI-compatible ``/v1/audio/speech`` endpoint forwards unknown fields to its
``/tts`` handler, so the field reaches the model unchanged.

A proxy in front of the TTS engine can break this: LiteLLM's native
``/v1/audio/speech`` route rebuilds the request and drops the field, so the
voice would drift between sentences. When the shared backend is such a
proxy, point the service at a pass-through route that forwards the body
unchanged — ``TTS_BASE_URL`` (``settings.tts_base_url``), e.g. LiteLLM's
``/voice-ref`` pass-through endpoint — while STT and LLM keep the shared
``OPENAI_BASE_URL``.

The reference clip is supplied per session by the caller — from the voice
catalog (:mod:`backend.voices`, ``assets/voices/``) or ``TTS_VOICE_REF`` —
and can be any clean speech recording (wav or mp3, 30 s or less) to give the
session a different voice.

The service also applies a per-session speech ``speed`` (above 1 speaks
faster). llama.cpp's Qwen3-TTS rejects the OpenAI ``speed`` request
parameter, so the rate is implemented as pitch-preserving time stretching of
the synthesized audio (:mod:`backend.timestretch`) rather than a body field.
At the default rate of 1.0 the synthesized audio is streamed to the
transport as it arrives, like the parent service; a stretched rate must
buffer the whole sentence before it can be time-stretched.
"""

import asyncio
import base64
import time
from collections.abc import AsyncGenerator
from pathlib import Path

from loguru import logger
from openai import BadRequestError
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.openai.tts import VALID_VOICES, OpenAITTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import assert_given

from .timestretch import stretch_pcm


class KaiwaTTSService(OpenAITTSService):
    """OpenAI-compatible TTS service with a voice pinned via ``speaker_ref_b64``."""

    def __init__(
        self,
        *,
        voice_ref: str | Path | None = None,
        speed: float = 1.0,
        trace_label: str = "",
        **kwargs,
    ) -> None:
        """Build the service, loading the speaker reference clip once.

        Args:
            voice_ref: Path to a short (30 s or less) wav/mp3 speech clip used
                as the speaker reference. When omitted (or the file is
                missing) the service still works, but the backend may vary
                the voice between requests.
            speed: Speech rate multiplier applied to every utterance (above 1
                speaks faster). The Qwen3-TTS backend has no native speed
                parameter, so this is implemented as pitch-preserving time
                stretching of the synthesized audio
                (:mod:`backend.timestretch`). 1.0 (default) leaves the audio
                untouched.
            trace_label: Prefix for the reply-path trace lines
                :meth:`run_tts` logs (``Prompt passed to TTS`` /
                ``Speech received from TTS``); the session passes its
                ``[<pc_id>]`` tag so concurrent sessions stay distinguishable
                (see :mod:`backend.latency_log`).
            **kwargs: Forwarded to :class:`OpenAITTSService` (api_key, base_url,
                settings, ...).
        """
        super().__init__(**kwargs)
        self._speed = float(speed)
        self._trace_label = trace_label
        if self._speed != 1.0:
            logger.info(
                f"TTS speed {self._speed:g}x via post-processing time stretch "
                "(the backend has no native speed parameter)"
            )
        self._speaker_ref_b64: str | None = None
        if voice_ref is not None:
            path = Path(voice_ref)
            if path.is_file():
                self._speaker_ref_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                logger.info(f"TTS voice pinned with speaker reference {path}")
            else:
                logger.warning(
                    f"TTS speaker reference {path} not found; the backend may vary "
                    "the voice between requests. Point TTS_VOICE_REF (or the "
                    "selected catalog voice) at a short (<= 30 s) wav/mp3 clip."
                )

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize ``text``, mirroring :meth:`OpenAITTSService.run_tts`.

        Differences from the parent: the ``speaker_ref_b64`` extra body field
        pins the voice, and ``speed`` is deliberately *not* sent in the body
        (the Qwen3-TTS backend rejects it). At the default rate of 1.0 the
        audio is streamed chunk by chunk like the parent; a stretched rate
        buffers the whole utterance, time-stretches it off the event loop,
        and then emits it. Keep the rest in sync with the parent
        implementation.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech data.
        """
        # Reply-path trace (see backend.latency_log): the sentence handed to
        # synthesis, and the first audio of its result. ``started`` anchors
        # the "Speech received" latency for both delivery modes.
        started = time.perf_counter()
        logger.info(f"{self._trace_label}Prompt passed to TTS: {text!r}")

        voice = assert_given(self._settings.voice)
        if voice is None:
            yield ErrorFrame(error="OpenAI TTS voice must be specified")
            return
        if voice not in VALID_VOICES:
            yield ErrorFrame(
                error=f"OpenAI TTS voice {voice!r} is not supported "
                f"(must be one of: {', '.join(sorted(VALID_VOICES))})"
            )
            return
        extra_body: dict[str, str] = {}
        if self._speaker_ref_b64 is not None:
            extra_body["speaker_ref_b64"] = self._speaker_ref_b64
        try:
            # Setup API parameters
            create_params = {
                "input": text,
                "model": self._settings.model,
                "voice": VALID_VOICES[voice],
                "response_format": "pcm",
            }

            if self._settings.instructions:
                create_params["instructions"] = self._settings.instructions

            # Note: unlike the parent, ``speed`` is never sent in the request
            # body — llama.cpp rejects it (400 "'speed' is not supported for
            # speech"). The speed factor is applied to the audio afterwards.

            async with self._client.audio.speech.with_streaming_response.create(
                **create_params, extra_body=extra_body or None
            ) as r:
                if r.status_code != 200:
                    error = await r.text()
                    logger.error(
                        f"{self} error getting audio (status: {r.status_code}, error: {error})"
                    )
                    yield ErrorFrame(
                        error=f"Error getting audio (status: {r.status_code}, error: {error})"
                    )
                    return

                await self.start_tts_usage_metrics(text)

                chunk_size = self.chunk_size

                if self._speed == 1.0:
                    # Default rate: stream audio as it arrives — the first
                    # chunk reaches the listener while the rest of the
                    # sentence is still being synthesized, mirroring the
                    # parent implementation.
                    first = True
                    async for chunk in r.iter_bytes(chunk_size):
                        if len(chunk) > 0:
                            if first:
                                first = False
                                self._log_first_audio(chunk, started)
                            await self.stop_ttfb_metrics()
                            yield TTSAudioRawFrame(
                                chunk, self.sample_rate, 1, context_id=context_id
                            )
                    return

                # A stretched rate needs the complete utterance: buffer it,
                # time-stretch it off the event loop, then emit in chunk_size
                # pieces. The backend synthesizes faster than real time, so
                # the buffering costs a fraction of a second.
                chunks: list[bytes] = []
                async for chunk in r.iter_bytes(chunk_size):
                    if len(chunk) > 0:
                        await self.stop_ttfb_metrics()
                        chunks.append(chunk)
                if not chunks:
                    return

                audio = b"".join(chunks)
                # Pure-numpy work: keep it off the event loop so the VAD,
                # transport and the rest of the pipeline stay responsive.
                audio = await asyncio.to_thread(stretch_pcm, audio, self.sample_rate, self._speed)
                emitted = False
                for i in range(0, len(audio), chunk_size):
                    if not emitted:
                        # Stretched rate: the trace fires when the first
                        # stretched audio reaches the pipeline — synthesis
                        # plus stretching included, which is this mode's
                        # real TTS-stage cost.
                        emitted = True
                        self._log_first_audio(audio[i : i + chunk_size], started)
                    frame = TTSAudioRawFrame(
                        audio[i : i + chunk_size], self.sample_rate, 1, context_id=context_id
                    )
                    yield frame
        except BadRequestError as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")

    def _log_first_audio(self, first_chunk: bytes, started: float) -> None:
        """Log the reply-path trace event: first audio of an utterance.

        Args:
            first_chunk: The first audio bytes handed to the pipeline.
            started: :func:`time.perf_counter` reading at ``run_tts`` entry;
                the elapsed milliseconds are the TTS stage's latency for
                this utterance.
        """
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            f"{self._trace_label}Speech received from TTS: "
            f"first audio {len(first_chunk)} bytes, {elapsed_ms:.0f} ms after request"
        )
