"""Tests for context-window detection and summarization sizing."""

from types import SimpleNamespace
from typing import Any

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from backend import llm_context
from backend.config import Settings
from backend.llm_context import (
    FALLBACK_CONTEXT_WINDOW_TOKENS,
    MIN_MESSAGES_AFTER_SUMMARY,
    SUMMARIZATION_PROMPT,
    TRIGGER_FRACTION,
    context_usage,
    detect_context_window,
    resolve_context_window,
    summarization_config,
    summarization_trigger,
)

_LLM = "qwen3-conversation"


def _settings(**kwargs: Any) -> Settings:
    kwargs.setdefault("openai_base_url", "http://model-server/v1")
    kwargs.setdefault("llm_model", _LLM)
    return Settings(**kwargs)


def _model(model_id: str, **extra: Any) -> SimpleNamespace:
    """Stand-in for openai's Model: extra fields land as attributes too."""
    namespace = SimpleNamespace(id=model_id, model_extra=extra)
    for key, value in extra.items():
        setattr(namespace, key, value)
    return namespace


def _patch_models(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    """Point the detection's AsyncOpenAI at a fake ``/models`` response.

    ``result`` is the payload ``models.list()`` resolves to — or an exception
    instance to raise.
    """

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.models = self

        async def list(self) -> Any:
            if isinstance(result, BaseException):
                raise result
            return result

        async def close(self) -> None:
            pass

    monkeypatch.setattr(llm_context, "AsyncOpenAI", FakeOpenAI)


async def test_detect_reads_context_length(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = SimpleNamespace(
        data=[_model("qwen3-asr", context_length=8192), _model(_LLM, context_length=65536)]
    )
    _patch_models(monkeypatch, payload)
    assert await detect_context_window(_settings()) == 65536


async def test_detect_reads_model_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # No context_length attribute: the SDK-style model_extra spelling is used.
    model = SimpleNamespace(id=_LLM, model_extra={"context_length": 16384})
    _patch_models(monkeypatch, SimpleNamespace(data=[model]))
    assert await detect_context_window(_settings()) == 16384


async def test_detect_reads_meta_n_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    model = SimpleNamespace(id=_LLM, model_extra={"meta": {"n_ctx": 32768}})
    _patch_models(monkeypatch, SimpleNamespace(data=[model]))
    assert await detect_context_window(_settings()) == 32768


async def test_detect_returns_none_when_model_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = SimpleNamespace(data=[_model("other-model", context_length=8192)])
    _patch_models(monkeypatch, payload)
    assert await detect_context_window(_settings()) is None


async def test_detect_returns_none_without_window(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = SimpleNamespace(data=[SimpleNamespace(id=_LLM, model_extra={})])
    _patch_models(monkeypatch, payload)
    assert await detect_context_window(_settings()) is None


async def test_detect_returns_none_on_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_models(monkeypatch, RuntimeError("connection refused"))
    assert await detect_context_window(_settings()) is None


def test_summarization_config_sizes_from_window() -> None:
    config = summarization_config(65536)
    # 3/16 of the window, and 1/8 of that as the summary budget (inside the clamp).
    assert config.max_context_tokens == int(65536 * TRIGGER_FRACTION) == 12288
    assert config.max_unsummarized_messages is None
    summary = config.summary_config
    assert summary.target_context_tokens == 1536
    assert summary.min_messages_after_summary == MIN_MESSAGES_AFTER_SUMMARY
    assert summary.summarization_prompt == SUMMARIZATION_PROMPT


def test_summarization_config_clamps_summary_target() -> None:
    # Tiny window: the proportional target (768 // 8 = 96) is floored.
    assert summarization_config(4096).summary_config.target_context_tokens == 500
    # Huge window: it is capped.
    assert summarization_config(1_048_576).summary_config.target_context_tokens == 4000


async def test_resolve_prefers_explicit_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _explode(settings: Settings) -> int:
        raise AssertionError("detection must not run when CONTEXT_WINDOW_TOKENS is set")

    monkeypatch.setattr(llm_context, "detect_context_window", _explode)
    assert await resolve_context_window(_settings(context_window_tokens=32000)) == 32000


async def test_resolve_uses_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _detect(settings: Settings) -> int:
        return 65536

    monkeypatch.setattr(llm_context, "detect_context_window", _detect)
    assert await resolve_context_window(_settings()) == 65536


async def test_resolve_falls_back_when_undetected(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _detect(settings: Settings) -> int | None:
        return None

    monkeypatch.setattr(llm_context, "detect_context_window", _detect)
    assert await resolve_context_window(_settings()) == FALLBACK_CONTEXT_WINDOW_TOKENS


def test_summarization_trigger_is_a_window_fraction() -> None:
    assert summarization_trigger(65536) == int(65536 * TRIGGER_FRACTION) == 12288
    # Tiny windows never collapse to a zero threshold.
    assert summarization_trigger(1) >= 1


def test_context_usage_reports_estimate_and_threshold() -> None:
    context = LLMContext(
        messages=[
            {"role": "system", "content": "s" * 400},
            {"role": "user", "content": "a" * 400},
        ]
    )
    usage = context_usage(context, 65536)
    # pipecat's estimate: content (len // 4) plus per-message overhead.
    assert usage["estimated_tokens"] >= 200
    assert usage["messages"] == 2
    assert usage["context_window_tokens"] == 65536
    assert usage["summarize_at_tokens"] == 12288
    assert usage["fraction"] == usage["estimated_tokens"] / 12288


def test_context_usage_empty_context() -> None:
    usage = context_usage(LLMContext(messages=[]), 65536)
    assert usage["estimated_tokens"] == 0
    assert usage["fraction"] == 0.0


def test_context_usage_without_window() -> None:
    usage = context_usage(LLMContext(messages=[{"role": "user", "content": "hi"}]), None)
    assert usage["context_window_tokens"] is None
    assert usage["summarize_at_tokens"] is None
    assert usage["fraction"] is None
