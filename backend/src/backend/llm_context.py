"""Context-window detection and automatic summarization for long conversations.

A session's LLM context grows with every turn, while the conversation model
serves a finite context window (``n_ctx``). Without intervention a long
session eventually exceeds the window and every further inference fails.

This module keeps conversations running indefinitely:

1. The model's context window is detected at startup from the
   OpenAI-compatible ``/models`` endpoint (llama-server reports it as
   ``context_length``); ``CONTEXT_WINDOW_TOKENS`` overrides the detection.
2. pipecat's automatic context summarization is sized from that window (see
   :func:`summarization_config`): once a session's history approaches the
   window, the oldest turns are compressed into a single summary message and
   the recent turns are kept verbatim.

The trigger is sized conservatively because pipecat estimates tokens as
``len(text) // 4`` — a heuristic calibrated for English that underestimates
Japanese (Qwen3 tokenizes Japanese at roughly one token per character) by up
to 4x; see :data:`TRIGGER_FRACTION`.
"""

from typing import Any

from loguru import logger
from openai import AsyncOpenAI
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.utils.context.llm_context_summarization import (
    LLMAutoContextSummarizationConfig,
    LLMContextSummarizationUtil,
    LLMContextSummaryConfig,
)

from .config import Settings

# Timeout for the startup /models probe. The endpoint answers from the model
# server's configuration without loading any model, so this only needs to
# cover a round-trip — or a hung connection, which must not block startup
# forever.
DETECT_TIMEOUT_S = 10.0

# Context window assumed when the model server does not report one (endpoint
# down, proxy stripping the field, ...). Deliberately small: summarizing a
# little too eagerly keeps the conversation alive, while assuming too large a
# window overflows it. Override with CONTEXT_WINDOW_TOKENS.
FALLBACK_CONTEXT_WINDOW_TOKENS = 8192

# Fraction of the context window at which summarization kicks in.
#
# pipecat counts context tokens as len(text) // 4 per message. That
# 4-chars-per-token heuristic underestimates Japanese by roughly 2.5-4x (the
# Qwen3 tokenizer spends about one token per Japanese character), so
# triggering at 3/16 of the window still leaves the real token count at about
# 3/4 of the window in the worst case (one token per character) — headroom
# for the summary call itself, the next user and assistant turn, and
# estimation error. For English-heavy text the trigger simply fires earlier
# than strictly necessary, which is harmless.
TRIGGER_FRACTION = 3 / 16

# Recent messages kept verbatim after a summarization (~3 exchanges), so the
# conversation resumes with its immediate context intact.
MIN_MESSAGES_AFTER_SUMMARY = 6

# The summary's token budget (the max_tokens of the summary call) is 1/8 of
# the trigger threshold, clamped to this range.
MIN_SUMMARY_TOKENS = 500
MAX_SUMMARY_TOKENS = 4000
SUMMARY_TARGET_DIVISOR = 8

# Summarization instruction, sent as the system message of the one-shot
# summary inference. Japanese keeps the summary compact and consistent with
# the conversation it compresses. pipecat inserts the produced summary itself
# as a *user* message, so the Qwen3 chat-template constraint that the system
# message comes first (see the empty_user_turn note in backend/session.py) is
# never violated.
SUMMARIZATION_PROMPT = """\
あなたは会話要約のアシスタントです。以下はユーザーとAIアシスタントの会話の記録です。

会話を簡潔な日本語の要約にしてください。以下を必ず残してください:
- 会話の場面設定と、今進んでいる話題
- ユーザーが伝えた重要な事実や希望
- 未回答の質問や、次に話すための話題

挨拶や雑談、繰り返しの情報は省略してください。要約のみを出力し、他の文章は書かないでください。"""


async def detect_context_window(settings: Settings) -> int | None:
    """Look up the conversation model's context window on the model server.

    Queries the OpenAI-compatible ``/models`` endpoint and reads the
    ``context_length`` llama-server reports for the conversation model
    (``models.llm.model`` in the config file; the OpenAI SDK
    keeps unknown model fields accessible as attributes, with ``model_extra``
    as a fallback). Returns ``None`` when the server cannot be reached, does
    not list the model, or does not report a window — the caller decides the
    fallback.
    """
    client = AsyncOpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        timeout=DETECT_TIMEOUT_S,
        max_retries=0,
    )
    try:
        models = await client.models.list()
    except Exception as exc:
        logger.warning(f"Could not list models at {settings.openai_base_url}: {exc}")
        return None
    finally:
        await client.close()

    for model in models.data:
        if model.id == settings.llm_model:
            window = _model_context_length(model)
            if window is None:
                logger.warning(
                    f"Model '{model.id}' at {settings.openai_base_url} does not "
                    "report a context window (context_length)"
                )
            return window
    logger.warning(f"Model '{settings.llm_model}' is not listed at {settings.openai_base_url}")
    return None


def _model_context_length(model: Any) -> int | None:
    """Extract the context window llama-server reports for ``model``.

    llama-server embeds ``context_length`` and ``meta.n_ctx`` in its model
    objects; both spellings are accepted.
    """
    extra: dict[str, Any] = getattr(model, "model_extra", None) or {}
    candidates = (
        getattr(model, "context_length", None),
        extra.get("context_length"),
        (extra.get("meta") or {}).get("n_ctx"),
    )
    for value in candidates:
        if isinstance(value, int) and value > 0:
            return value
    return None


async def resolve_context_window(settings: Settings) -> int:
    """The context window to size summarization against.

    ``CONTEXT_WINDOW_TOKENS`` wins; otherwise the window is detected from the
    model server, falling back to :data:`FALLBACK_CONTEXT_WINDOW_TOKENS` when
    detection fails.
    """
    if settings.context_window_tokens is not None:
        return settings.context_window_tokens
    detected = await detect_context_window(settings)
    if detected is None:
        logger.warning(
            f"Cannot detect the context window of '{settings.llm_model}'; assuming "
            f"{FALLBACK_CONTEXT_WINDOW_TOKENS} tokens. Set CONTEXT_WINDOW_TOKENS "
            "to override."
        )
        return FALLBACK_CONTEXT_WINDOW_TOKENS
    return detected


def summarization_trigger(context_window_tokens: int) -> int:
    """The estimated-token count at which a session's history gets summarized.

    Shared by :func:`summarization_config` (the threshold pipecat enforces)
    and :func:`context_usage` (the threshold ``GET /context`` reports), so
    the frontend's progress bar reaches 100% exactly where summarization
    kicks in.
    """
    return max(1, int(context_window_tokens * TRIGGER_FRACTION))


def summarization_config(context_window_tokens: int) -> LLMAutoContextSummarizationConfig:
    """Build pipecat's auto-summarization config for a context window.

    The trigger threshold is a conservative fraction of the window (see
    :data:`TRIGGER_FRACTION`); message-count triggering stays off so the
    token bound alone governs.
    """
    trigger = summarization_trigger(context_window_tokens)
    target = max(MIN_SUMMARY_TOKENS, min(MAX_SUMMARY_TOKENS, trigger // SUMMARY_TARGET_DIVISOR))
    return LLMAutoContextSummarizationConfig(
        max_context_tokens=trigger,
        max_unsummarized_messages=None,
        summary_config=LLMContextSummaryConfig(
            target_context_tokens=target,
            min_messages_after_summary=MIN_MESSAGES_AFTER_SUMMARY,
            summarization_prompt=SUMMARIZATION_PROMPT,
        ),
    )


def context_usage(context: LLMContext, context_window_tokens: int | None) -> dict[str, Any]:
    """Snapshot of how full a session's LLM context is (the ``GET /context`` payload).

    The estimate is pipecat's own — the same
    ``LLMContextSummarizationUtil.estimate_context_tokens`` heuristic the
    summarization trigger compares against its threshold — so
    ``estimated_tokens / summarize_at_tokens`` reaches 1.0 exactly when
    pipecat compresses the oldest turns into a summary message.
    ``context_window_tokens`` is None for sessions running without
    summarization, leaving the threshold fields None as well.
    """
    estimated = LLMContextSummarizationUtil.estimate_context_tokens(context)
    trigger = summarization_trigger(context_window_tokens) if context_window_tokens else None
    return {
        "estimated_tokens": estimated,
        "messages": len(context.messages),
        "context_window_tokens": context_window_tokens,
        "summarize_at_tokens": trigger,
        "fraction": (estimated / trigger) if trigger else None,
    }
