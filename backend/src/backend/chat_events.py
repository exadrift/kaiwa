"""Per-session chat transcript events, streamed to the frontend over WebSocket.

The frontend chat view renders every conversation turn as text: the learner's
side from the STT final transcripts, the tutor's side from the assistant's
replies — one message per turn. Each assistant message carries three
variants of the reply, so the client can show all of them without another
round trip:

- ``text`` — the reply text exactly as the LLM wrote it (what the
  conversation context keeps);
- ``filtered`` — the text after the non-verbal-character and
  parenthesized-reading cleanup of :mod:`backend.tts_text`, i.e. what the
  TTS engine is handed;
- ``reading`` — the filtered text after Japanese phoneticization
  (:mod:`backend.phonetics`) for Japanese sessions; equal to ``filtered``
  for every other language, which get no phoneticization transform.

Which variants the client shows is purely its business: the chat view renders
one bubble per turn and, with its debug toggle on, highlights the three
sections inside that single bubble.

The variants are derived when the turn completes (the
``on_assistant_turn_stopped`` handler in :mod:`backend.session`) instead of
tapping the TTS service mid-flight: both transforms are pure functions of the
text, so applying them here reproduces exactly what the engine speaks,
independently of how the TTS module wires its transforms.

While the reply is being generated it is also streamed incrementally
(:mod:`backend.chat_stream`): ``assistant_delta`` events — a cumulative
``text`` snapshot plus the incremental ``delta`` — grow a provisional bubble
token by token, and ``assistant_cancelled`` finalizes it when an interruption
cuts the reply short. Neither carries the variants: the final ``assistant``
event of the completed turn supersedes the provisional bubble, and the three
variants live only there.

The bus keeps a bounded history of recent events, so a WebSocket that
connects (or reconnects) mid-session replays what already happened instead of
starting from silence. Every event carries a monotonically increasing ``seq``
number — stamped at emit time and retained in the history — so a reconnecting
client can skip the replayed duplicates instead of rendering them twice.
See ``/ws/{pc_id}`` in :mod:`backend.server`.
"""

import asyncio
import contextlib

from .phonetics import phoneticize_japanese
from .tts_text import clean_tts_text

#: Events retained per session for replay by late subscribers.
HISTORY_LIMIT = 500
#: Per-subscriber backlog before the oldest undelivered event is dropped.
QUEUE_LIMIT = 1000


def user_event(text: str) -> dict:
    """Build the chat event for one final STT transcript."""
    return {"type": "user", "text": text}


def assistant_event(
    text: str,
    *,
    removal_mode: str,
    japanese: bool,
    interrupted: bool = False,
) -> dict | None:
    """Build the chat event for one assistant turn, or ``None`` when empty.

    Args:
        text: The aggregated reply text as the LLM wrote it.
        removal_mode: The session's ``PARENTHESES_REMOVAL`` mode, passed on to
            :func:`backend.tts_text.clean_tts_text`.
        japanese: Whether the session's language is Japanese — the only
            languages that get the phoneticization transform.
        interrupted: Whether the turn was interrupted (``text`` is then
            whatever was generated before the interruption).

    Returns:
        The event dict, or ``None`` when ``text`` carries no text (e.g. a turn
        interrupted before any token arrived) — an empty bubble is noise.
    """
    if not text.strip():
        return None
    filtered = clean_tts_text(text, removal_mode)
    reading = phoneticize_japanese(filtered) if japanese else filtered
    return {
        "type": "assistant",
        "text": text,
        "filtered": filtered,
        "reading": reading,
        "interrupted": interrupted,
    }


class ChatEventBus:
    """Fan-out pub/sub for one session's chat events.

    The pipeline task emits (:meth:`emit`); each open WebSocket of the session
    subscribes (:meth:`subscribe`) and gets its own queue. A subscriber whose
    client is too slow to keep up drops its oldest undelivered event instead
    of growing without bound — the transcript stream is a side channel, never
    worth stalling the conversation for.
    """

    def __init__(self, history_limit: int = HISTORY_LIMIT) -> None:
        self._history: list[dict] = []
        self._history_limit = history_limit
        self._subscribers: list[asyncio.Queue] = []
        self._next_seq = 0

    def subscribe(self) -> asyncio.Queue:
        """Register a listener; its queue is pre-filled with the retained history."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_LIMIT)
        for event in self._history:
            queue.put_nowait(event)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Drop a listener (idempotent)."""
        with contextlib.suppress(ValueError):
            self._subscribers.remove(queue)

    def emit(self, event: dict) -> None:
        """Stamp, deliver, and retain ``event``.

        The event gains a ``seq`` key: a per-bus counter starting at 0 that
        increases by one per emitted event. Replayed history entries keep the
        stamp they were given at emit time, so a client that reconnects can
        tell which events it has already rendered and skip them.
        """
        event["seq"] = self._next_seq
        self._next_seq += 1
        self._history.append(event)
        overflow = len(self._history) - self._history_limit
        if overflow > 0:
            del self._history[:overflow]
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # The subscriber is not keeping up: drop its oldest undelivered
                # event to make room for the newest one.
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(event)
