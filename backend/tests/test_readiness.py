"""Tests for the readiness checker and the /readyz endpoint wiring."""

import time

import pytest

from backend import server
from backend.app_config import AppConfig
from backend.config import Settings
from backend.readiness import STAGES, ReadinessChecker, StageStatus


def _ok(stage: str) -> StageStatus:
    return StageStatus(stage=stage, ok=True, latency_ms=5, checked_at="2026-01-01T00:00:00+00:00")


def _fail(stage: str, error: str = "boom") -> StageStatus:
    return StageStatus(stage=stage, ok=False, error=error, checked_at="2026-01-01T00:00:00+00:00")


def _stub(monkeypatch, checker, stage, result, calls=None):
    """Replace one stage probe with a stub that returns ``result`` or raises it."""

    async def probe():
        if calls is not None:
            calls.append(stage)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(checker, f"_probe_{stage}", probe)


@pytest.fixture
async def checker(monkeypatch):
    """A checker whose three probes all succeed (and never touch the network)."""
    instance = ReadinessChecker(Settings(openai_base_url="http://127.0.0.1:9/v1"))
    for stage in STAGES:
        _stub(monkeypatch, instance, stage, _ok(stage))
    yield instance
    await instance.aclose()


async def test_first_snapshot_triggers_check_and_reports_checking(checker):
    snap = await checker.snapshot()
    assert snap["ready"] is False
    assert snap["checking"] is True
    assert snap["checked_at"] is None
    assert all(status["ok"] is None for status in snap["stages"].values())


async def test_wait_snapshot_reports_ready(checker):
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is True
    assert snap["checking"] is False
    assert snap["checked_at"] is not None
    assert all(
        status["ok"] is True and status["latency_ms"] == 5 for status in snap["stages"].values()
    )


async def test_failed_stage_blocks_ready(monkeypatch, checker):
    _stub(monkeypatch, checker, "llm", _fail("llm", "model exploded"))
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is False
    assert snap["stages"]["llm"]["ok"] is False
    assert snap["stages"]["llm"]["error"] == "model exploded"
    assert snap["stages"]["stt"]["ok"] is True
    assert snap["stages"]["tts"]["ok"] is True


async def test_unexpected_probe_exception_is_reported_as_failure(monkeypatch, checker):
    _stub(monkeypatch, checker, "tts", RuntimeError("connection reset"))
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is False
    assert snap["stages"]["tts"]["ok"] is False
    assert "RuntimeError" in snap["stages"]["tts"]["error"]


async def test_cached_success_avoids_reprobe(monkeypatch, checker):
    calls: list[str] = []
    for stage in STAGES:
        _stub(monkeypatch, checker, stage, _ok(stage), calls)
    await checker.snapshot(wait=True)
    assert sorted(calls) == sorted(STAGES)
    calls.clear()
    snap = await checker.snapshot()  # ready is latched: served from cache
    assert snap["ready"] is True
    assert snap["checking"] is False
    assert calls == []


async def test_ready_latches_and_never_rechecks(monkeypatch, checker):
    """Once every stage has answered, no further probes are ever started."""
    calls: list[str] = []
    for stage in STAGES:
        _stub(monkeypatch, checker, stage, _ok(stage), calls)
    await checker.snapshot(wait=True)
    calls.clear()
    checker._last_done = time.monotonic() - 1e6  # long past any retry window
    snap = await checker.snapshot()
    assert snap["ready"] is True  # latched outcome stays visible …
    assert snap["checking"] is False  # … and no refresh is started
    assert calls == []


async def test_checks_are_suppressed_while_a_session_is_active(monkeypatch):
    """Live sessions own the GPU: no probes are started until they end."""
    active = {"count": 0}
    instance = ReadinessChecker(
        Settings(openai_base_url="http://127.0.0.1:9/v1"),
        session_count=lambda: active["count"],
    )
    calls: list[str] = []
    for stage in STAGES:
        _stub(monkeypatch, instance, stage, _ok(stage), calls)
    try:
        active["count"] = 1
        snap = await instance.snapshot(wait=True)
        assert snap["ready"] is False
        assert snap["checking"] is False  # suppressed, not even started
        assert calls == []

        active["count"] = 0
        snap = await instance.snapshot(wait=True)
        assert snap["ready"] is True
        assert sorted(calls) == sorted(STAGES)
    finally:
        await instance.aclose()


async def test_failure_is_retried_after_backoff(monkeypatch, checker):
    _stub(monkeypatch, checker, "llm", _fail("llm", "down"))
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is False
    _stub(monkeypatch, checker, "llm", _ok("llm"))
    checker.retry_backoff = 0
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is True


async def test_repeated_failures_escalate_retry_backoff(monkeypatch, checker):
    """A persistently failing stage is re-probed less and less often."""
    _stub(monkeypatch, checker, "llm", _fail("llm", "down"))
    for streak in (1, 2, 3, 4):
        checker._last_done = time.monotonic() - 1e6  # force the check to be due
        snap = await checker.snapshot(wait=True)
        assert snap["ready"] is False
        assert checker._fail_streak == streak
    # The 2 s base doubled three times …
    assert checker._retry_wait_s() == pytest.approx(checker.retry_backoff * 2**3)
    # … and stay capped, no matter how long the stage remains broken.
    checker._fail_streak = 1000
    assert checker._retry_wait_s() == checker.max_retry_backoff


async def test_success_resets_the_failure_streak(monkeypatch, checker):
    _stub(monkeypatch, checker, "llm", _fail("llm", "down"))
    await checker.snapshot(wait=True)
    assert checker._fail_streak == 1
    _stub(monkeypatch, checker, "llm", _ok("llm"))
    checker._last_done = time.monotonic() - 1e6
    snap = await checker.snapshot(wait=True)
    assert snap["ready"] is True
    assert checker._fail_streak == 0


async def test_full_check_against_unreachable_backend():
    """The real probes fail fast with per-stage errors (nothing listens on :9)."""
    checker = ReadinessChecker(Settings(openai_base_url="http://127.0.0.1:9/v1"))
    try:
        snap = await checker.snapshot(wait=True)
        assert snap["ready"] is False
        assert all(status["ok"] is False and status["error"] for status in snap["stages"].values())
    finally:
        await checker.aclose()


async def test_stt_probe_pins_the_json_response_format():
    """The STT probe sends ``response_format="json"`` explicitly: LiteLLM
    injects ``verbose_json`` into transcription requests that omit the field,
    which Qwen3-ASR backends reject (only 'json' is supported)."""
    checker = ReadinessChecker(Settings(openai_base_url="http://127.0.0.1:9/v1"))
    captured: dict = {}

    class _FakeTranscriptions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return object()

    class _FakeAudio:
        transcriptions = _FakeTranscriptions()

    class _FakeClient:
        audio = _FakeAudio()

    real_client = checker._client
    checker._client = _FakeClient()
    try:
        status = await checker._probe_stt()
    finally:
        await real_client.close()

    assert status.ok is True
    assert captured["response_format"] == "json"


async def test_readyz_endpoint(monkeypatch):
    """GET /readyz is wired to the readiness checker's snapshot payload."""

    class _FakeChecker:
        def __init__(self, settings, session_count=None):
            self.settings = settings

        async def snapshot(self, *, wait: bool = False):
            return {"ready": True, "checking": False, "checked_at": "t", "stages": {}}

        async def aclose(self):
            pass

    monkeypatch.setattr(server, "ReadinessChecker", _FakeChecker)
    app = server.create_app(Settings(), AppConfig(), None, None)
    routes = {route.path: route for route in app.routes if hasattr(route, "endpoint")}
    readyz = routes["/readyz"]
    assert "GET" in readyz.methods
    # Call the endpoint directly: the app's HTTP stack (httpx2 via openai 3.x)
    # has no ASGI test transport, and FastAPI's routing/serialization is not
    # what this test is about.
    assert await readyz.endpoint() == {
        "ready": True,
        "checking": False,
        "checked_at": "t",
        "stages": {},
    }
