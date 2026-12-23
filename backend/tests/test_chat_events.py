"""Tests for the chat transcript events and the per-session event bus."""

from backend.chat_events import ChatEventBus, assistant_event, user_event


def test_user_event_shape():
    assert user_event("hello") == {"type": "user", "text": "hello"}


def test_assistant_event_skips_blank_turns():
    # A turn with no text (e.g. interrupted before any token arrived) emits
    # no event — an empty bubble would be noise.
    assert assistant_event("", removal_mode="before", japanese=True) is None
    assert assistant_event("   \n ", removal_mode="before", japanese=False) is None


def test_assistant_event_before_mode_and_non_japanese():
    event = assistant_event("岡山（おかやま）は近いです。", removal_mode="before", japanese=False)
    assert event["type"] == "assistant"
    assert event["text"] == "岡山（おかやま）は近いです。"
    assert event["filtered"] == "おかやまは近いです。"
    # Non-Japanese sessions get no phoneticization, so that variant equals
    # the filtered one.
    assert event["reading"] == event["filtered"]
    assert event["interrupted"] is False


def test_assistant_event_in_mode_keeps_the_word():
    event = assistant_event("岡山（おかやま）は近いです。", removal_mode="in", japanese=False)
    assert event["filtered"] == "岡山は近いです。"


def test_assistant_event_phoneticizes_japanese():
    event = assistant_event("大阪は近いですか。", removal_mode="before", japanese=True)
    assert event["filtered"] == "大阪は近いですか。"
    assert event["reading"] == "おおさかはちかいですか。"


def test_assistant_event_carries_the_interrupted_flag():
    event = assistant_event("やあ", removal_mode="before", japanese=False, interrupted=True)
    assert event["interrupted"] is True


def test_bus_replays_history_to_new_subscribers():
    bus = ChatEventBus()
    bus.emit(user_event("first"))
    bus.emit(user_event("second"))
    queue = bus.subscribe()
    assert queue.get_nowait() == {**user_event("first"), "seq": 0}
    assert queue.get_nowait() == {**user_event("second"), "seq": 1}
    assert queue.empty()


def test_bus_stamps_a_monotonic_sequence_number():
    # The seq stamp lets a reconnecting client skip replayed history it has
    # already rendered: it counts up from 0 and survives into the history.
    bus = ChatEventBus()
    live = bus.subscribe()
    bus.emit(user_event("a"))
    bus.emit(user_event("b"))
    assert live.get_nowait()["seq"] == 0
    assert live.get_nowait()["seq"] == 1
    replay = bus.subscribe()
    assert replay.get_nowait()["seq"] == 0
    assert replay.get_nowait()["seq"] == 1


def test_bus_fans_out_and_unsubscribes():
    bus = ChatEventBus()
    first = bus.subscribe()
    second = bus.subscribe()
    bus.emit(user_event("hi"))
    assert first.get_nowait() == {**user_event("hi"), "seq": 0}
    assert second.get_nowait() == {**user_event("hi"), "seq": 0}
    bus.unsubscribe(second)
    bus.unsubscribe(second)  # idempotent
    bus.emit(user_event("again"))
    assert first.get_nowait() == {**user_event("again"), "seq": 1}
    assert second.empty()


def test_bus_drops_oldest_for_a_slow_subscriber(monkeypatch):
    monkeypatch.setattr("backend.chat_events.QUEUE_LIMIT", 2)
    bus = ChatEventBus()
    queue = bus.subscribe()
    for index in range(5):
        bus.emit({"type": "ping", "n": index})
    delivered = []
    while not queue.empty():
        delivered.append(queue.get_nowait())
    # Only the newest events survive: the backlog drops its oldest first.
    assert delivered == [
        {"type": "ping", "n": 3, "seq": 3},
        {"type": "ping", "n": 4, "seq": 4},
    ]


def test_bus_trims_history():
    bus = ChatEventBus(history_limit=3)
    for index in range(10):
        bus.emit({"type": "ping", "n": index})
    queue = bus.subscribe()
    replayed = []
    while not queue.empty():
        replayed.append(queue.get_nowait())
    assert [event["n"] for event in replayed] == [7, 8, 9]
