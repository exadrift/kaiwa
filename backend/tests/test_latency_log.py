"""Tests for backend.latency_log: the timestamped reply-path console trace.

The tracer logs one line per hand-off of a conversation turn (STT transcript
received, prompt passed to the LLM, first LLM token, and — inside
``KaiwaTTSService.run_tts`` — prompt passed to TTS and first TTS audio; the
latter two are covered in ``test_tts.py``). These tests pin the frame-to-line
mapping: which frames produce a line, what the line quotes, and that the
handler registration lands on the right services and events.
"""

import pytest
from loguru import logger
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext

from backend.latency_log import PipelineTracer, attach_pipeline_tracing

TS = "2026-01-01T00:00:00.000Z"


@pytest.fixture
def lines() -> list[str]:
    """Capture the log lines emitted during a test (message text only)."""
    captured: list[str] = []
    # loguru terminates each sink record with a newline; strip it so tests
    # can compare the message text exactly.
    sink_id = logger.add(
        lambda m: captured.append(str(m).rstrip("\n")), level="INFO", format="{message}"
    )
    yield captured
    logger.remove(sink_id)


def _context_frame(speculation: bool = False) -> LLMContextFrame:
    return LLMContextFrame(context=LLMContext(messages=[]), speculation=speculation)


async def test_final_transcription_is_logged(lines):
    """Event 1: the STT final transcript produces one quoted line."""
    tracer = PipelineTracer("[abc] ")
    await tracer.on_stt_push(None, TranscriptionFrame(text="hello tutor", user_id="", timestamp=TS))
    assert lines == ["[abc] STT message received: 'hello tutor'"]


async def test_interim_transcriptions_are_not_logged(lines):
    """Only the final transcript marks the turn's text as complete."""
    tracer = PipelineTracer()
    await tracer.on_stt_push(None, InterimTranscriptionFrame(text="hel", user_id="", timestamp=TS))
    assert lines == []


async def test_prompt_line_quotes_the_user_turn(lines):
    """Event 2: the utterance broadcast before the context frame is quoted."""
    tracer = PipelineTracer("[abc] ")
    await tracer.on_llm_input(None, LLMContextUserTurnFrame(text="hello?", timestamp=TS))
    await tracer.on_llm_input(None, _context_frame())
    assert lines == ["[abc] Prompt passed to LLM: 'hello?'"]


async def test_prompt_line_without_user_turn_is_marked_internal(lines):
    """An inference with no preceding user turn (greeting, summarization)."""
    tracer = PipelineTracer()
    await tracer.on_llm_input(None, _context_frame())
    assert lines == ["Prompt passed to LLM (internal prompt)"]


async def test_speculative_inference_is_marked(lines):
    """Eager-turn-end speculation is visible as such in the trace."""
    tracer = PipelineTracer()
    await tracer.on_llm_input(None, LLMContextUserTurnFrame(text="hi", timestamp=TS))
    await tracer.on_llm_input(None, _context_frame(speculation=True))
    assert lines == ["Prompt passed to LLM (speculative): 'hi'"]


async def test_user_turn_text_is_consumed_once(lines):
    """The stashed utterance does not leak into a later context frame."""
    tracer = PipelineTracer()
    await tracer.on_llm_input(None, LLMContextUserTurnFrame(text="hi", timestamp=TS))
    await tracer.on_llm_input(None, _context_frame())
    await tracer.on_llm_input(None, _context_frame())
    assert lines == [
        "Prompt passed to LLM: 'hi'",
        "Prompt passed to LLM (internal prompt)",
    ]


async def test_first_token_logged_once_per_response(lines):
    """Event 3: one first-token line per LLM response, quoting the first token."""
    tracer = PipelineTracer("[abc] ")
    await tracer.on_llm_push(None, LLMFullResponseStartFrame())
    await tracer.on_llm_push(None, LLMTextFrame(text="Hel"))
    await tracer.on_llm_push(None, LLMTextFrame(text="lo"))
    await tracer.on_llm_push(None, LLMFullResponseEndFrame())
    # The next response logs its own first token again (the end frame reset
    # the flag; an interrupted response without an end frame is covered by
    # the start-frame reset).
    await tracer.on_llm_push(None, LLMTextFrame(text="Bye"))
    assert lines == [
        "[abc] Response received from LLM (first token): 'Hel'",
        "[abc] Response received from LLM (first token): 'Bye'",
    ]


class _FakeService:
    """Records the event handlers registered on a pipeline service."""

    def __init__(self) -> None:
        self.registered: list[tuple[str, str]] = []

    def add_event_handler(self, name: str, handler) -> None:
        self.registered.append((name, handler.__name__))


def test_attach_registers_handlers_on_stt_and_llm():
    """The trace hooks land on the frame events, without extra pipeline stages."""
    stt, llm = _FakeService(), _FakeService()
    attach_pipeline_tracing(stt, llm, label="[abc] ")
    assert stt.registered == [("on_after_push_frame", "on_stt_push")]
    assert llm.registered == [
        ("on_before_process_frame", "on_llm_input"),
        ("on_after_push_frame", "on_llm_push"),
    ]
