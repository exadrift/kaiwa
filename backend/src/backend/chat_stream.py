"""Incremental streaming of the assistant's reply onto the chat event bus.

The aggregator only surfaces a completed turn (``on_assistant_turn_stopped``),
so without this module the chat view would not show the tutor's words until
the whole reply had been generated *and* spoken. The tracker below taps the
LLM service's frame stream instead — the same ``on_after_push_frame`` hook
:mod:`backend.latency_log` uses — and emits provisional chat events as the
tokens arrive:

- ``assistant_delta`` — a cumulative ``text`` snapshot plus the incremental
  ``delta``, emitted at most every ``MIN_INTERVAL`` seconds once at least
  ``MIN_CHARS`` characters have accumulated (coalescing keeps the transcript
  socket quiet on fast token streams);
- ``assistant_cancelled`` — an interruption (``InterruptionFrame`` /
  ``CancelFrame``) cut the reply short: the provisional bubble is finalized
  with what was streamed so far, never left dangling. The LLM service does
  see these frames — it handles them and re-pushes them downstream (its
  ``process_frame`` passes every non-context frame through ``push_frame``,
  which fires the ``on_after_push_frame`` hook) — so the tracker hears about
  the interruption at the LLM, ahead of the aggregator that closes the turn.

The tracker then closes itself: once a response ends
(``LLMFullResponseEndFrame``), is interrupted, or the turn stops
(:meth:`ReplyStreamTracker.turn_stopped`), text frames that still arrive —
an inference task's last tokens racing the cancellation, say — are ignored
instead of opening a provisional bubble no final event would ever replace.
The next response's ``LLMFullResponseStartFrame`` reopens it.

The final ``assistant`` event of :func:`backend.chat_events.assistant_event`
still arrives when the turn stops and supersedes the provisional bubble
(the frontend replaces it); the three text variants (``text`` /
``filtered`` / ``reading``) are per-turn pure functions, so the provisional
events carry the raw text alone and never duplicate that work.

One tracker lives per session, attached in :func:`backend.session.build_session`.
"""

import time

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)

#: Characters streamed per response before an ``assistant_delta`` is published
#: after the first one (coalescing threshold). The first token of a response
#: is always published immediately — the fastest possible first paint.
MIN_CHARS = 24
#: Minimum seconds between two ``assistant_delta`` events (coalescing).
MIN_INTERVAL = 0.15


def assistant_delta_event(text: str, delta: str) -> dict:
    """Build the chat event for one incremental streaming update.

    Args:
        text: The reply text streamed so far (cumulative snapshot).
        delta: The increment since the previous event (may be empty).

    Returns:
        The event dict. ``text`` alone is enough to render the bubble;
        ``delta`` lets a client append instead of replacing.
    """
    return {"type": "assistant_delta", "text": text, "delta": delta}


def assistant_cancelled_event(text: str) -> dict:
    """Build the chat event finalizing a provisional bubble cut short.

    Args:
        text: The reply text streamed before the interruption.

    Returns:
        The event dict; an empty ``text`` closes a bubble that never opened.
    """
    return {"type": "assistant_cancelled", "text": text}


class ReplyStreamTracker:
    """Emits incremental chat events for the assistant's reply as it streams.

    The state is per-turn bookkeeping only: the text accumulated for the
    current response, when it was last published, and how much of it has
    already been published. One tracker lives per session; the LLM service
    holds it through the registered handler.
    """

    def __init__(
        self,
        emit,
        *,
        label: str = "",
        min_chars: int = MIN_CHARS,
        min_interval: float = MIN_INTERVAL,
    ) -> None:
        """Build a tracker that publishes through ``emit``.

        Args:
            emit: Callable taking one chat event dict (the session's
                :meth:`backend.chat_events.ChatEventBus.emit`).
            label: Session tag prefixing the log line (e.g. ``"[abc123] "``);
                empty for a single unlabeled session.
            min_chars: Characters accumulated per turn before the first
                delta is published (coalescing threshold).
            min_interval: Minimum seconds between two published deltas.
        """
        self._emit = emit
        self._label = label
        self._min_chars = max(1, min_chars)
        self._min_interval = min_interval
        self._streamed = ""
        self._published = ""
        self._last_publish = 0.0
        self._closed = False

    @property
    def streaming(self) -> bool:
        """Whether any text of the current response has been streamed."""
        return bool(self._streamed)

    def _log(self, message: str) -> None:
        logger.info(f"{self._label}{message}")

    def _publish(self) -> None:
        self._emit(assistant_delta_event(self._streamed, self._streamed[len(self._published) :]))
        self._published = self._streamed
        self._last_publish = time.monotonic()

    async def on_llm_push(self, _service, frame: Frame) -> None:
        """Follow the LLM's token stream and publish provisional deltas.

        Registered on the LLM service's ``on_after_push_frame`` event: the
        tokens are observed the moment they leave the service, long before
        TTS speaks the aggregated sentence.
        """
        if isinstance(frame, LLMFullResponseStartFrame):
            # A new response starts clean: an interrupted previous one (no
            # end frame) must not leak its text into this turn's snapshot,
            # and a tracker closed by an abrupt end reopens for these tokens.
            self._reset()
            self._closed = False
            return
        if isinstance(frame, LLMFullResponseEndFrame):
            # The response is complete; the turn's final assistant event
            # (fired when the turn stops) supersedes the provisional bubble.
            # Text still arriving after this point belongs to no response.
            self._reset()
            self._closed = True
            return
        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            if self._streamed:
                self._log(f"Reply interrupted; provisional bubble finalized: {self._streamed!r}")
                self._emit(assistant_cancelled_event(self._streamed))
            self._reset()
            self._closed = True
            return
        if isinstance(frame, LLMTextFrame):
            if self._closed:
                # Tokens racing the cancellation (or trailing an ended
                # response) would open a bubble no final event replaces.
                return
            if not self._streamed:
                self._log(f"Streaming reply text to the chat view (first token: {frame.text!r})")
            self._streamed += frame.text
            if (
                len(self._streamed) - len(self._published) >= self._min_chars
                or time.monotonic() - self._last_publish >= self._min_interval
            ):
                self._publish()

    def turn_stopped(self) -> None:
        """Reset the tracker for the next turn.

        Called from the aggregator's ``on_assistant_turn_stopped`` handler
        (after the final ``assistant`` event has been emitted): whatever was
        streamed is superseded, so the next response starts from a clean
        slate — and the tracker stays closed until that response's start
        frame, so tokens trailing the stopped turn open no dangling bubble.
        """
        self._reset()
        self._closed = True

    def _reset(self) -> None:
        self._streamed = ""
        self._published = ""
        self._last_publish = 0.0
