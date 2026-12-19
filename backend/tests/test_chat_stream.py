"""Tests for backend.chat_stream: incremental streaming of the assistant's reply.

The tracker taps the LLM service's ``on_after_push_frame`` hook and publishes
``assistant_delta`` / ``assistant_cancelled`` events as tokens arrive, so the
chat view can paint a provisional bubble long before TTS finishes the turn.
These tests pin the publishing rules (first token immediate, then coalesced
by character count and elapsed time), the payload shapes, the per-response
bookkeeping (a new response starts from a clean snapshot; a closed tracker
ignores trailing tokens), and the cancellation / turn-stop resets.

``time.monotonic`` is replaced by a manually advanced fake clock, so the
interval coalescing is tested deterministically rather than by sleeping.
"""

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)

from backend.chat_stream import (
    MIN_CHARS,
    MIN_INTERVAL,
    ReplyStreamTracker,
    assistant_cancelled_event,
    assistant_delta_event,
)


class FakeClock:
    """Stand-in for the ``time`` module: a manually advanced monotonic clock.

    Starts far from zero so the ``_last_publish = 0.0`` sentinel behaves like
    "never published" (the first publish of a response is always immediate).
    """

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class EmitCollector:
    """Collects the chat events a tracker publishes, by type."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def __call__(self, event: dict) -> None:
        self.events.append(event)

    @property
    def deltas(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "assistant_delta"]

    @property
    def cancelled(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "assistant_cancelled"]


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    """Replace ``backend.chat_stream.time`` with a deterministic fake clock."""
    fake = FakeClock()
    monkeypatch.setattr("backend.chat_stream.time", fake)
    return fake


@pytest.fixture
def emit() -> EmitCollector:
    return EmitCollector()


async def _push(tracker: ReplyStreamTracker, frame: Frame) -> None:
    """Deliver one frame to the tracker, the way pipecat fires the handler."""
    await tracker.on_llm_push(None, frame)


def test_delta_event_shape():
    assert assistant_delta_event("abc", "bc") == {
        "type": "assistant_delta",
        "text": "abc",
        "delta": "bc",
    }


def test_cancelled_event_shape():
    assert assistant_cancelled_event("abc") == {
        "type": "assistant_cancelled",
        "text": "abc",
    }


async def test_first_token_publishes_immediately(emit, clock):
    """The fastest possible first paint: no waiting for MIN_CHARS/interval."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMFullResponseStartFrame())
    await _push(tracker, LLMTextFrame(text="こんにちは"))
    assert len(emit.deltas) == 1
    assert emit.deltas[0]["text"] == "こんにちは"
    assert emit.deltas[0]["delta"] == "こんにちは"


async def test_short_followups_coalesce_within_the_interval(emit, clock):
    """Below MIN_CHARS and inside MIN_INTERVAL: tokens coalesce into one delta."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMTextFrame(text="0123456789"))  # first: immediate
    clock.advance(0.05)  # inside MIN_INTERVAL
    await _push(tracker, LLMTextFrame(text="abc"))  # short and soon: coalesced
    assert len(emit.deltas) == 1
    clock.advance(MIN_INTERVAL + 0.05)  # interval elapsed
    await _push(tracker, LLMTextFrame(text="de"))  # publishes on the timer
    assert len(emit.deltas) == 2
    assert emit.deltas[1]["text"] == "0123456789abcde"
    assert emit.deltas[1]["delta"] == "abcde"


async def test_min_chars_threshold_publishes_without_waiting(emit, clock):
    """MIN_CHARS reached: publish immediately even inside MIN_INTERVAL."""
    tracker = ReplyStreamTracker(emit, min_chars=4, min_interval=10.0)
    await _push(tracker, LLMTextFrame(text="ab"))  # first: immediate
    await _push(tracker, LLMTextFrame(text="cd"))  # 2 unpublished < 4: coalesced
    assert len(emit.deltas) == 1
    await _push(tracker, LLMTextFrame(text="ef"))  # 4 unpublished >= 4: publishes
    assert len(emit.deltas) == 2
    assert emit.deltas[1]["text"] == "abcdef"
    assert emit.deltas[1]["delta"] == "cdef"


async def test_defaults_are_the_module_constants(emit, clock):
    """The tracker's defaults are MIN_CHARS / MIN_INTERVAL."""
    tracker = ReplyStreamTracker(emit)
    assert tracker._min_chars == MIN_CHARS
    assert tracker._min_interval == MIN_INTERVAL


async def test_start_frame_starts_a_clean_snapshot(emit, clock):
    """A new response never leaks the previous one's text into its snapshot."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMTextFrame(text="first turn"))
    await _push(tracker, LLMFullResponseStartFrame())
    await _push(tracker, LLMTextFrame(text="second"))
    assert emit.deltas[-1]["text"] == "second"
    assert emit.deltas[-1]["delta"] == "second"


async def test_end_frame_closes_the_tracker_against_stray_text(emit, clock):
    """Tokens racing an ended response are ignored, not streamed."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMTextFrame(text="done"))
    await _push(tracker, LLMFullResponseEndFrame())
    await _push(tracker, LLMTextFrame(text="stray"))
    assert [d["text"] for d in emit.deltas] == ["done"]
    assert not tracker.streaming


async def test_start_frame_reopens_a_closed_tracker(emit, clock):
    """The next response's start frame reopens a tracker closed by an end."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMFullResponseEndFrame())
    await _push(tracker, LLMFullResponseStartFrame())
    await _push(tracker, LLMTextFrame(text="next response"))
    assert emit.deltas[-1]["text"] == "next response"
    assert tracker.streaming


@pytest.mark.parametrize("frame_cls", [InterruptionFrame, CancelFrame])
async def test_interruption_finalizes_the_provisional_bubble(emit, clock, frame_cls):
    """An interruption emits ``assistant_cancelled`` and closes the tracker."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMTextFrame(text="Hello, how are"))
    await _push(tracker, frame_cls())
    assert len(emit.cancelled) == 1
    assert emit.cancelled[0]["type"] == "assistant_cancelled"
    assert emit.cancelled[0]["text"] == "Hello, how are"
    # Tokens racing the cancellation never reopen a dangling bubble.
    await _push(tracker, LLMTextFrame(text=" you?"))
    assert [d["text"] for d in emit.deltas] == ["Hello, how are"]
    assert not tracker.streaming


async def test_interruption_without_streamed_text_emits_nothing(emit, clock):
    """An interruption before any token produces no event (no bubble to close)."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, InterruptionFrame())
    assert emit.events == []


async def test_turn_stopped_closes_the_tracker(emit, clock):
    """After the turn stops, trailing tokens open no dangling bubble."""
    tracker = ReplyStreamTracker(emit)
    await _push(tracker, LLMTextFrame(text="tail"))
    tracker.turn_stopped()
    await _push(tracker, LLMTextFrame(text="more"))
    assert [d["text"] for d in emit.deltas] == ["tail"]
    assert not tracker.streaming


async def test_streaming_property(emit, clock):
    """``streaming`` is true only while the current response has text."""
    tracker = ReplyStreamTracker(emit)
    assert not tracker.streaming
    await _push(tracker, LLMTextFrame(text="x"))
    assert tracker.streaming
    await _push(tracker, LLMFullResponseEndFrame())
    assert not tracker.streaming


async def test_publish_advances_the_published_mark(emit, clock):
    """Each delta's ``delta`` is exactly what was not published before."""
    tracker = ReplyStreamTracker(emit, min_chars=3, min_interval=0.0)
    await _push(tracker, LLMTextFrame(text="abc"))
    await _push(tracker, LLMTextFrame(text="def"))
    await _push(tracker, LLMTextFrame(text="ghi"))
    # With min_interval=0.0 every token publishes; the clock advance below is
    # belt-and-braces for the interval term (0.0 elapsed still satisfies it).
    clock.advance(MIN_INTERVAL + 0.01)
    await _push(tracker, LLMTextFrame(text="j"))
    deltas = [(d["text"], d["delta"]) for d in emit.deltas]
    assert deltas[0] == ("abc", "abc")
    assert deltas[-1][0].endswith("j")
    # Every delta's increment equals the text minus the previous snapshot.
    prev = ""
    for text, delta in deltas:
        assert text.startswith(prev)
        assert delta == text[len(prev) :]
        prev = text
