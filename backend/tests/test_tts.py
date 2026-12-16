"""Tests for backend.tts.KaiwaTTSService.run_tts.

The service has two delivery modes, and the difference is a latency property
worth pinning down:

* at the default rate (1.0) the synthesized audio is streamed chunk by chunk
  as it arrives from the backend — the first audio reaches the listener while
  the rest of the sentence is still being synthesized;
* a stretched rate must buffer the whole utterance before the time stretch
  can run, so no audio is emitted until the last network chunk landed.

Both modes are exercised against a fake streaming response that records the
interleaving of chunk consumption and frame delivery.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from loguru import logger
from pipecat.frames.frames import TTSAudioRawFrame
from pipecat.services.openai.tts import OpenAITTSService

from backend.tts import KaiwaTTSService

RATE = 24000


@pytest.fixture
def log_lines() -> list[str]:
    """Capture the log lines emitted during a test (message text only)."""
    captured: list[str] = []
    # loguru terminates each sink record with a newline; strip it so tests
    # can compare the message text exactly.
    sink_id = logger.add(
        lambda m: captured.append(str(m).rstrip("\n")), level="INFO", format="{message}"
    )
    yield captured
    logger.remove(sink_id)


class _FakeSpeechResponse:
    """Stand-in for the OpenAI streaming speech response.

    Records ``chunk<i>`` events as :meth:`iter_bytes` hands out chunks so
    tests can assert when audio was consumed versus when frames were
    delivered to the caller.
    """

    def __init__(self, chunks: list[bytes], events: list[str]) -> None:
        self._chunks = chunks
        self._events = events
        self.status_code = 200

    async def __aenter__(self) -> "_FakeSpeechResponse":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def iter_bytes(self, size: int):
        for i, chunk in enumerate(self._chunks):
            self._events.append(f"chunk{i}")
            yield chunk


async def _noop(*args: object, **kwargs: object) -> None:
    return None


def _make_service(speed: float) -> KaiwaTTSService:
    service = KaiwaTTSService(
        speed=speed,
        api_key="test-key",
        sample_rate=RATE,
        settings=OpenAITTSService.Settings(voice="alloy", model="qwen3-tts"),
    )
    # The pipeline sets the sample rate during setup (chunk_size derives from
    # it); simulate the configured state so the service behaves as in
    # production.
    service._sample_rate = RATE  # type: ignore[attr-defined]
    # Metrics/tracing internals are irrelevant here; keep the test focused
    # on the streaming-vs-buffering delivery behavior.
    service.start_tts_usage_metrics = _noop  # type: ignore[method-assign]
    service.stop_ttfb_metrics = _noop  # type: ignore[method-assign]
    return service


def _install_fake_client(service: KaiwaTTSService, chunks: list[bytes], events: list[str]) -> None:
    response = _FakeSpeechResponse(chunks, events)
    service._client = SimpleNamespace(
        audio=SimpleNamespace(
            speech=SimpleNamespace(
                with_streaming_response=SimpleNamespace(create=lambda **kwargs: response)
            )
        )
    )


async def _consume(service: KaiwaTTSService, events: list[str]) -> list[TTSAudioRawFrame]:
    frames: list[TTSAudioRawFrame] = []
    async for frame in service.run_tts("Hello there.", "ctx-1"):
        frames.append(frame)
        events.append(f"frame{len(frames) - 1}")
    return frames


def _sine(seconds: float) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    return (np.sin(2 * np.pi * 440.0 * t) * 12000).astype("<i2").tobytes()


async def test_default_rate_streams_chunks_as_they_arrive():
    """At speed 1.0 the first frame is delivered before the last chunk lands."""
    service = _make_service(1.0)
    chunks = [b"a" * 100, b"b" * 100, b"c" * 100]
    events: list[str] = []
    _install_fake_client(service, chunks, events)

    frames = await _consume(service, events)

    # Frames mirror the network chunks one-for-one...
    assert [frame.audio for frame in frames] == chunks
    # ...and delivery interleaves with consumption: the first frame reached
    # the caller before the final chunk was even read from the response.
    assert events.index("frame0") < events.index("chunk2")


async def test_stretched_rate_buffers_before_emitting():
    """A stretched rate waits for the whole utterance, then emits stretched audio."""
    service = _make_service(1.5)
    pcm = _sine(1.0)
    chunks = [pcm[:4000], pcm[4000:8000], pcm[8000:]]
    events: list[str] = []
    _install_fake_client(service, chunks, events)

    frames = await _consume(service, events)

    # Every chunk was consumed before the first frame was delivered.
    last_chunk = max(i for i, e in enumerate(events) if e.startswith("chunk"))
    first_frame = min(i for i, e in enumerate(events) if e.startswith("frame"))
    assert first_frame > last_chunk
    # The emitted audio is the time-stretched utterance (1.5x → ~2/3 length).
    total = b"".join(frame.audio for frame in frames)
    assert len(total) == pytest.approx(len(pcm) / 1.5, rel=0.05)


async def test_run_tts_traces_prompt_and_first_audio(log_lines):
    """Streaming mode logs both TTS trace events under the session label.

    The reply-path trace (backend.latency_log) needs the sentence handed to
    synthesis and the first audio of its result, timestamped; the first-audio
    line reports the chunk size and the milliseconds since the request.
    """
    service = _make_service(1.0)
    service._trace_label = "[abc] "
    chunks = [b"a" * 100, b"b" * 100]
    events: list[str] = []
    _install_fake_client(service, chunks, events)

    await _consume(service, events)

    assert "[abc] Prompt passed to TTS: 'Hello there.'" in log_lines
    audio_lines = [line for line in log_lines if "Speech received from TTS" in line]
    assert len(audio_lines) == 1  # once per utterance, not once per chunk
    assert audio_lines[0].startswith("[abc] Speech received from TTS: first audio 100 bytes, ")
    assert audio_lines[0].endswith("ms after request")


async def test_stretched_path_traces_prompt_and_first_audio(log_lines):
    """Buffered mode logs the same two events; the audio line fires on emit."""
    service = _make_service(1.5)
    pcm = _sine(0.5)
    chunks = [pcm[:2000], pcm[2000:]]
    events: list[str] = []
    _install_fake_client(service, chunks, events)

    await _consume(service, events)

    assert any("Prompt passed to TTS: 'Hello there.'" in line for line in log_lines)
    audio_lines = [line for line in log_lines if "Speech received from TTS" in line]
    assert len(audio_lines) == 1
    assert "first audio" in audio_lines[0] and "ms after request" in audio_lines[0]
