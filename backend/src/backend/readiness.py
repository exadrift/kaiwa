"""Readiness probe for the shared OpenAI-compatible model server.

The model server behind ``OPENAI_BASE_URL`` (llama-swap in front of
llama-server) loads each model on first use, which takes on the order of 30
seconds on a cold start before STT, LLM and TTS can actually serve requests.
:class:`ReadinessChecker` verifies the whole pipeline up front by sending one
minimal request per stage — a 1-token chat completion for the conversation
model, a short speech synthesis for TTS and a silent-audio transcription for
STT — and exposes the outcome through ``GET /readyz`` for the frontend to
poll and show a ready indicator.

Checks are triggered lazily (first ``/readyz`` poll, or app startup) and run
the three stage probes concurrently, so a cold start finishes as soon as the
slowest model is loaded. Once every stage has answered successfully the
result *latches*: no further probes are ever issued — the model server is
left alone so a live session never competes with probe traffic for GPU time
— until the backend restarts. Checks are also suppressed while sessions are
active (see ``session_count``), even before the first success. A failed
check is retried with exponential backoff — :data:`RETRY_BACKOFF_S` doubling
per consecutive failure up to :data:`MAX_RETRY_BACKOFF_S` — so browser
polling never hammers the models, even while a stage is persistently broken
(a dead runner, a lost GPU device).
"""

import asyncio
import contextlib
import io
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from loguru import logger
from openai import AsyncOpenAI

from .config import Settings

# The pipeline stages probed, in pipeline order.
STAGES = ("stt", "llm", "tts")

# Generous per-probe timeout: a cold model load (llama-swap starting a
# llama-server and reading the GGUF) can take tens of seconds before the
# first response comes back.
PROBE_TIMEOUT_S = 120.0
# Retry a failed check no sooner than this, doubling after each consecutive
# failure …
RETRY_BACKOFF_S = 2.0
# … up to this ceiling. A persistently failing stage — e.g. a model runner
# whose Vulkan device was lost — is then probed at most once a minute
# instead of every couple of seconds, but still recovers on its own once
# the stage is fixed or its runner restarted.
MAX_RETRY_BACKOFF_S = 60.0


@dataclass
class StageStatus:
    """Outcome of probing one pipeline stage (``ok is None``: not probed yet)."""

    stage: str
    ok: bool | None = None
    latency_ms: int | None = None
    error: str | None = None
    checked_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view for the ``/readyz`` payload."""
        return {
            "ok": self.ok,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "checked_at": self.checked_at,
        }


class ReadinessChecker:
    """Probe the STT/LLM/TTS stages of the model server and latch the outcome.

    The state is exposed by the FastAPI app as ``GET /readyz``; see the
    module docstring for the polling/caching behaviour.
    """

    def __init__(
        self,
        settings: Settings,
        session_count: Callable[[], int] | None = None,
    ) -> None:
        """Build the checker.

        Args:
            settings: Application settings (model server URL, model names).
            session_count: Reports how many sessions are currently live.
                While it returns a positive number no new checks are started:
                probe requests would compete with the live pipeline for GPU
                time and slots. Defaults to "no sessions".
        """
        self._settings = settings
        self._session_count = session_count if session_count is not None else lambda: 0
        self._client = AsyncOpenAI(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            timeout=PROBE_TIMEOUT_S,
            max_retries=0,
        )
        # The TTS probe runs against the TTS stage's base URL, which can
        # differ from the shared one: TTS_BASE_URL points at a pass-through
        # route (e.g. LiteLLM's voice-cloning endpoint) that forwards the
        # synthesis body unchanged. Probe the route the sessions synthesize
        # through so a misconfigured pass-through surfaces here instead of
        # in every session.
        if settings.tts_base_url:
            self._tts_client = AsyncOpenAI(
                base_url=settings.tts_base_url,
                api_key=settings.openai_api_key,
                timeout=PROBE_TIMEOUT_S,
                max_retries=0,
            )
        else:
            self._tts_client = self._client
        self._stages: dict[str, StageStatus] = {name: StageStatus(name) for name in STAGES}
        self._task: asyncio.Task[None] | None = None
        # Monotonic time when the last check finished, and its outcome, for
        # the cache TTL / retry backoff. None before the first check.
        self._last_done: float | None = None
        self._last_all_ok: bool | None = None
        self._last_checked_at: str | None = None
        # Consecutive failed checks; drives the escalating retry backoff.
        self._fail_streak: int = 0
        # Instance attributes (not just the module constants) so tests can
        # tune the caching behaviour.
        self.retry_backoff = RETRY_BACKOFF_S
        self.max_retry_backoff = MAX_RETRY_BACKOFF_S

    async def snapshot(self, *, wait: bool = False) -> dict[str, Any]:
        """Return the current readiness state, starting a check when due.

        The first call — and every call until every stage has answered
        successfully once — kicks off a background check and reports
        ``checking: true``; the probes never block the HTTP request itself.
        Once the check succeeds the result latches and later calls are pure
        cache reads, and no check is started while sessions are active.
        ``wait=True`` awaits the in-flight check before returning, for tests
        and scripts that want the outcome immediately.
        """
        task = self._task
        if (task is None or task.done()) and self._check_due():
            task = self._task = asyncio.create_task(self._run_check())
        if wait and task is not None and not task.done():
            await task
        return self._state_dict()

    async def aclose(self) -> None:
        """Cancel any in-flight check and release the HTTP client."""
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._client.close()
        if self._tts_client is not self._client:
            await self._tts_client.close()

    @property
    def _all_ok(self) -> bool:
        """Whether every stage last probed successfully."""
        return all(status.ok is True for status in self._stages.values())

    def _check_due(self) -> bool:
        """Whether a (re)check should start now, based on the last outcome."""
        if self._session_count() > 0:
            # A live session owns the GPU: probing it would only add latency.
            return False
        if self._last_all_ok:
            # Ready is latched: once every stage has answered, stop probing
            # for good (a backend restart resets the checker).
            return False
        if self._last_done is None:
            return True
        return (time.monotonic() - self._last_done) >= self._retry_wait_s()

    def _retry_wait_s(self) -> float:
        """Delay before the next retry, escalating with consecutive failures.

        The first retry keeps the base :attr:`retry_backoff` so transient
        failures recover quickly; every further consecutive failure doubles
        the wait, capped at :attr:`max_retry_backoff`.
        """
        exponent = max(self._fail_streak - 1, 0)
        return min(self.retry_backoff * 2**exponent, self.max_retry_backoff)

    def _state_dict(self) -> dict[str, Any]:
        task = self._task
        return {
            "ready": self._all_ok,
            "checking": task is not None and not task.done(),
            "checked_at": self._last_checked_at,
            "stages": {name: status.to_dict() for name, status in self._stages.items()},
        }

    async def _run_check(self) -> None:
        """Probe all stages concurrently and record the outcome."""
        results = await asyncio.gather(
            self._probe_stt(), self._probe_llm(), self._probe_tts(), return_exceptions=True
        )
        now = _now_iso()
        for stage, result in zip(STAGES, results, strict=True):
            if isinstance(result, BaseException):
                # The probes catch their own API errors; this is a safety net
                # for unexpected failures so one stage cannot lose the others.
                self._stages[stage] = StageStatus(
                    stage=stage, ok=False, error=_describe(result), checked_at=now
                )
            else:
                self._stages[stage] = result
        self._last_done = time.monotonic()
        self._last_checked_at = now
        all_ok = self._all_ok
        # Escalate the retry delay while failures persist so a dead stage
        # (e.g. a GPU with a lost Vulkan device) is not probed every couple
        # of seconds forever; a success resets the streak.
        self._fail_streak = 0 if all_ok else self._fail_streak + 1
        self._log_outcome(all_ok)

    def _log_outcome(self, all_ok: bool) -> None:
        """Log readiness transitions; repeated identical outcomes stay at debug."""
        if all_ok == self._last_all_ok:
            logger.debug(f"Readiness recheck: all_ok={all_ok} (fail streak {self._fail_streak})")
            return
        self._last_all_ok = all_ok
        if all_ok:
            timings = ", ".join(f"{stage} {self._stages[stage].latency_ms} ms" for stage in STAGES)
            logger.info(f"Readiness: all stages ready ({timings})")
        else:
            failed = "; ".join(
                f"{stage}: {self._stages[stage].error}"
                for stage in STAGES
                if self._stages[stage].ok is not True
            )
            logger.warning(f"Readiness: not ready — {failed}")

    async def _probe_llm(self) -> StageStatus:
        """Probe the conversation stage with a minimal 1-token completion."""
        started = time.monotonic()
        try:
            await self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
        except Exception as exc:
            return StageStatus(stage="llm", ok=False, error=_describe(exc), checked_at=_now_iso())
        return StageStatus(
            stage="llm", ok=True, latency_ms=_elapsed_ms(started), checked_at=_now_iso()
        )

    async def _probe_tts(self) -> StageStatus:
        """Probe the speech stage with a short synthesis."""
        started = time.monotonic()
        try:
            # The TTS stage's own client: the pass-through route (when
            # TTS_BASE_URL is set) the sessions synthesize through.
            await self._tts_client.audio.speech.create(
                model=self._settings.tts_model,
                input="Ready.",
                voice=self._settings.tts_voice,
                response_format="pcm",
            )
        except Exception as exc:
            return StageStatus(stage="tts", ok=False, error=_describe(exc), checked_at=_now_iso())
        return StageStatus(
            stage="tts", ok=True, latency_ms=_elapsed_ms(started), checked_at=_now_iso()
        )

    async def _probe_stt(self) -> StageStatus:
        """Probe the speech-recognition stage with a silent clip transcription."""
        started = time.monotonic()
        try:
            await self._client.audio.transcriptions.create(
                model=self._settings.stt_model,
                file=("readiness-probe.wav", io.BytesIO(_silent_wav()), "audio/wav"),
                # Pin the response format: LiteLLM injects "verbose_json"
                # into transcription requests that omit the field, which
                # Qwen3-ASR-family backends reject (only "json" is
                # supported). "json" is the default on OpenAI and llama.cpp,
                # so pinning it is safe for every backend.
                response_format="json",
            )
        except Exception as exc:
            return StageStatus(stage="stt", ok=False, error=_describe(exc), checked_at=_now_iso())
        return StageStatus(
            stage="stt", ok=True, latency_ms=_elapsed_ms(started), checked_at=_now_iso()
        )


def _silent_wav(seconds: float = 0.2, sample_rate: int = 16000) -> bytes:
    """Return a short silent 16-bit mono WAV, used to probe the STT stage."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return buf.getvalue()


def _elapsed_ms(started: float) -> int:
    """Milliseconds since ``started`` (a :func:`time.monotonic` reading)."""
    return round((time.monotonic() - started) * 1000)


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string (second precision)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _describe(exc: BaseException) -> str:
    """Compact, UI-safe description of a probe failure."""
    return f"{type(exc).__name__}: {exc}"[:300]
