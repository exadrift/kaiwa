"""Factory that builds the STT, LLM and TTS services from configuration.

Each pipeline stage names the module to use via the config file's ``models:``
section (``models.stt.module``, ``models.llm.module``, ``models.tts.module`` —
see :mod:`backend.app_config`). A module is either a short name from
:data:`SERVICE_REGISTRY` below or a dotted path to any pipecat service class
(e.g. ``pipecat.services.openai.stt.OpenAISTTService``).

Every service is constructed against the shared OpenAI-compatible backend
(``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``) whenever its class accepts
``api_key`` / ``base_url``. Services that speak the OpenAI Realtime protocol
derive a ``ws(s)://...`` URL from the HTTP base URL automatically. The TTS
stage instead runs against ``TTS_BASE_URL`` when it is set — a pass-through
route (e.g. LiteLLM's ``/voice-ref`` endpoint) that forwards the synthesis
body, the speaker reference field included, unchanged to the TTS engine;
STT and LLM always keep the shared URL.
"""

import dataclasses
import inspect
import re
from importlib import import_module
from pathlib import Path
from typing import Any

from loguru import logger
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAISTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService, OpenAITTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from .config import Settings
from .latency_log import attach_pipeline_tracing
from .phonetics import is_japanese, phonetics_transformer
from .stt import KaiwaSTTService
from .tts import KaiwaTTSService
from .tts_text import tts_text_transformer

# Short names available out of the box, per pipeline stage.
SERVICE_REGISTRY: dict[str, dict[str, type]] = {
    "stt": {
        "openai": OpenAISTTService,
        "openai_realtime": OpenAIRealtimeSTTService,
        # OpenAI-compatible STT pinned to response_format="json", for
        # backends that reject every other transcription response format
        # (e.g. Qwen3-ASR behind LiteLLM, which injects verbose_json into
        # requests that omit the field).
        "openai_json": KaiwaSTTService,
    },
    "llm": {
        "openai": OpenAILLMService,
    },
    "tts": {
        "openai": OpenAITTSService,
        "openai_realtime": OpenAIRealtimeTTSService,
        # OpenAI-compatible TTS pinned to a fixed speaker reference clip, for
        # backends whose TTS model has no predefined voices (e.g. llama.cpp's
        # Qwen3-TTS, which would otherwise sample a random voice per request).
        # Behind a proxy that rebuilds request bodies (LiteLLM), set
        # TTS_BASE_URL to its voice-cloning pass-through route so the
        # speaker_ref_b64 field survives to the engine.
        "openai_voice_ref": KaiwaTTSService,
    },
}

# English language names (as written in config.yaml's ``languages``) mapped to
# the ISO 639-1 codes the transcription APIs expect. A name is matched on whole
# words, case-insensitively, so a variant such as "Japanese (casual)" resolves
# like its base language — the leniency :func:`backend.phonetics.is_japanese`
# applies — while "Malayalam" is not captured by "malay".
_LANGUAGE_CODES: dict[str, str] = {
    "arabic": "ar",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "malay": "ms",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "slovak": "sk",
    "slovenian": "sl",
    "spanish": "es",
    "swedish": "sv",
    "tagalog": "tl",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}


def _stt_language_code(language: str) -> str | None:
    """The ISO 639-1 code for a conversation language name, if it is known."""
    for name, code in _LANGUAGE_CODES.items():
        if re.search(rf"\b{re.escape(name)}\b", language, re.IGNORECASE):
            return code
    return None


# The languages Qwen3-ASR supports (the 30 entries of the QwenLM/Qwen3-ASR
# README, keyed by ISO 639-1 code), mapped to the canonical English names the
# Qwen3-ASR tooling uses. With ``models.stt.languagePrompt`` set to ``on``,
# the session language is sent to the STT service as a "语种信息：<name>"
# system prompt (the transcription API's ``prompt`` parameter) — the context format
# Qwen3-ASR was trained with. **Only Qwen3-ASR-family models understand it**:
# they detect the language from the audio and drop the ``language`` parameter,
# but honour this prompt; other backends may misread the text as style
# guidance. One code bridges kaiwa's vocabulary rather than mirroring the
# official list: "tl" (what a config.yaml "Tagalog" maps to) gets the
# "Filipino" hint — the name Qwen3-ASR uses for the same language. The
# official "fil", "yue", "fa" and "mk" entries are unreachable until
# :data:`_LANGUAGE_CODES` grows matching names.
_QWEN3_ASR_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tl": "Filipino",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}

# The context format Qwen3-ASR understands: a system message declaring the
# spoken language ("语种信息" — "language information"). Verified against a
# live qwen3-asr server: this prompt decides the transcription language (both
# the English and the Chinese language name work), while free-form hints such
# as "The audio is in Japanese." are ignored.
_QWEN3_ASR_LANG_PROMPT = "语种信息：{language}"


def _qwen3_asr_language_prompt(code: str) -> str | None:
    """The Qwen3-ASR language prompt for an ISO 639-1 code, or None.

    **Qwen3-ASR only**: the returned "语种信息：<name>" string is the context
    format Qwen3-ASR was trained with and no other transcription backend
    understands it (they ignore the ``language`` parameter and may treat the
    text as style guidance), so callers must send it only when the STT model
    is Qwen3-ASR — see ``models.stt.languagePrompt``. ``None`` means the code is
    not one of the languages Qwen3-ASR supports.
    """
    name = _QWEN3_ASR_LANGUAGES.get(code)
    if name is None:
        return None
    return _QWEN3_ASR_LANG_PROMPT.format(language=name)


def build_services(
    settings: Settings,
    *,
    voice_ref: str | Path | None = None,
    tts_speed: float | None = None,
    trace_label: str = "",
    language: str = "",
) -> tuple[STTService, LLMService, TTSService]:
    """Instantiate the STT, LLM and TTS services described by ``settings``.

    ``voice_ref`` selects the TTS speaker reference clip for this session and
    overrides ``settings.tts_voice_ref`` (see :mod:`backend.voices`). It is
    ignored by TTS services that do not accept a ``voice_ref`` argument.

    ``tts_speed`` is the per-session speech rate multiplier chosen by the
    client (above 1 speaks faster). Services that support speed take it as an
    init parameter — native for OpenAI-compatible TTS, a time stretch for
    :class:`~backend.tts.KaiwaTTSService` — or via their ``Settings`` field;
    it is ignored by services that have neither.

    The TTS service also gets the reply-text cleanup of
    :mod:`backend.tts_text` (quotation marks dropped, parenthesized readings
    resolved per ``settings.parentheses_removal``) registered as a pipecat
    text transform, so only the synthesized speech is affected. Japanese
    sessions additionally get the phoneticization stage of
    :mod:`backend.phonetics` registered after it: kanji words rewritten into
    their dictionary readings as the last step before synthesis.

    ``language`` is the conversation language the session runs in (the
    client's choice, else the config's default). It also becomes the STT
    service's language hint — the session language as an ISO 639-1 code — so
    the transcription model is told what to listen for instead of assuming
    its default (English). When ``settings.stt_language_prompt`` is enabled,
    the language is additionally sent as a Qwen3-ASR-only ``语种信息`` system
    prompt through the transcription API's ``prompt`` parameter (see
    :data:`_QWEN3_ASR_LANGUAGES`). Only Japanese gets the phoneticization
    transform; for any other language the reply text reaches the engine as
    the cleanup produced it.

    ``trace_label`` tags the timestamped reply-path trace of this session (see
    :mod:`backend.latency_log`): the STT/LLM event handlers are registered
    here, and TTS services that accept a ``trace_label`` parameter (i.e.
    :class:`~backend.tts.KaiwaTTSService`) log their two events under the
    same tag. Services that do not accept it simply are not traced there.
    """
    stt = _build("stt", settings.stt_module, settings.stt_model, settings, language=language)
    llm = _build("llm", settings.llm_module, settings.llm_model, settings)
    tts = _build(
        "tts",
        settings.tts_module,
        settings.tts_model,
        settings,
        voice=settings.tts_voice,
        voice_ref=voice_ref if voice_ref is not None else settings.tts_voice_ref,
        speed=tts_speed,
        trace_label=trace_label,
    )
    _attach_tts_text_cleanup(tts, settings.parentheses_removal)
    _attach_tts_phonetics(tts, language, trace_label)
    attach_pipeline_tracing(stt, llm, label=trace_label)
    return stt, llm, tts


def _attach_tts_text_cleanup(tts: Any, mode: str) -> None:
    """Register the reply-text cleanup of :mod:`backend.tts_text` on ``tts``.

    pipecat applies a TTS service's text transforms to the aggregated reply
    text just before synthesis: the engine never sees quotation marks or
    parenthesized readings, while the conversation context keeps the text as
    the LLM wrote it. A TTS service that is not a
    :class:`~pipecat.services.tts_service.TTSService` cannot carry transforms;
    warn instead of failing silently so the gap stays visible.
    """
    if not hasattr(tts, "add_text_transformer"):
        logger.warning(
            f"TTS service {type(tts).__name__} does not support text transforms; "
            "quotes and parenthesized readings will be synthesized as written."
        )
        return
    tts.add_text_transformer(tts_text_transformer(mode))


def _attach_tts_phonetics(tts: Any, language: str, trace_label: str) -> None:
    """Register the Japanese phoneticization stage of :mod:`backend.phonetics`.

    Only Japanese sessions get the transform (:func:`is_japanese`); for any
    other language the reply text reaches the engine untouched. Registered
    *after* the :mod:`backend.tts_text` cleanup — pipecat applies text
    transforms in registration order — so phoneticization is the last
    processing step before synthesis and sees the text the cleanup produced.
    A TTS service that is not a
    :class:`~pipecat.services.tts_service.TTSService` cannot carry
    transforms; warn instead of failing silently so the gap stays visible.
    """
    if not is_japanese(language):
        return
    if not hasattr(tts, "add_text_transformer"):
        logger.warning(
            f"TTS service {type(tts).__name__} does not support text transforms; "
            "Japanese replies will be synthesized without phoneticization."
        )
        return
    tts.add_text_transformer(phonetics_transformer(trace_label))


def to_realtime_url(base_url: str) -> str:
    """Convert an OpenAI-compatible HTTP(S) base URL to a Realtime WebSocket URL."""
    url = base_url.rstrip("/")
    if url.endswith("/realtime"):
        return url
    if url.startswith("https://"):
        return f"wss://{url[len('https://') :]}/realtime"
    if url.startswith("http://"):
        return f"ws://{url[len('http://') :]}/realtime"
    return url


def _resolve(stage: str, module: str) -> type:
    """Resolve a stage module name to a pipecat service class."""
    if "." in module:  # dotted path like "pipecat.services.openai.stt.OpenAISTTService"
        module_path, _, class_name = module.rpartition(".")
        try:
            return getattr(import_module(module_path), class_name)
        except (ImportError, AttributeError) as exc:
            msg = f"Cannot import service '{module}': {exc}"
            raise ValueError(msg) from exc

    registry = SERVICE_REGISTRY.get(stage, {})
    if module not in registry:
        known = ", ".join(sorted(registry)) or "(none)"
        msg = (
            f"Unknown {stage.upper()} module '{module}'. "
            f"Known short names: {known}. "
            "Alternatively use a dotted path, e.g. 'pipecat.services.openai.stt.OpenAISTTService'."
        )
        raise ValueError(msg)
    return registry[module]


def _build(
    stage: str,
    module: str,
    model: str,
    settings: Settings,
    *,
    voice: str | None = None,
    voice_ref: str | None = None,
    speed: float | None = None,
    language: str = "",
    trace_label: str = "",
) -> Any:
    """Instantiate one service class, wiring it to the shared OpenAI backend."""
    service_cls = _resolve(stage, module)
    params = inspect.signature(service_cls.__init__).parameters
    # Some services (e.g. OpenAILLMService) forward api_key/base_url to their
    # parent class through **kwargs instead of declaring them explicitly.
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {}
    if "api_key" in params or accepts_kwargs:
        kwargs["api_key"] = settings.openai_api_key
    if "base_url" in params or accepts_kwargs:
        # The TTS stage can run against its own base URL (TTS_BASE_URL): a
        # pass-through route (e.g. LiteLLM's /voice-ref endpoint) that
        # forwards the synthesis body — speaker_ref_b64 included —
        # unchanged, while the shared OPENAI_BASE_URL route rebuilds
        # requests and drops the field. STT and LLM keep the shared URL.
        base_url = settings.openai_base_url
        if stage == "tts" and settings.tts_base_url:
            base_url = settings.tts_base_url
        kwargs["base_url"] = _maybe_realtime_url(params.get("base_url"), base_url)

    settings_cls = getattr(service_cls, "Settings", None)
    setting_fields = _settings_fields(settings_cls)
    setting_kwargs: dict[str, Any] = {}
    if model and "model" in setting_fields:
        setting_kwargs["model"] = model
    if voice and "voice" in setting_fields:
        setting_kwargs["voice"] = voice
    # Speed: services that declare a ``speed`` init parameter consume it
    # directly (OpenAITTSService forwards it to the API natively;
    # KaiwaTTSService time-stretches the audio because llama.cpp rejects the
    # parameter). Otherwise fall back to the Settings dataclass field.
    if speed is not None and "speed" not in params and "speed" in setting_fields:
        setting_kwargs["speed"] = speed
    # STT language hint: the session's language as an ISO 639-1 code, so the
    # transcription model is told what to listen for instead of falling back
    # to its default (OpenAI's STT assumes English). Every pipecat STT
    # settings dataclass declares a ``language`` field; a service without one
    # simply keeps its default.
    if language:
        code = _stt_language_code(language)
        if code is None:
            logger.warning(
                f"Cannot map conversation language '{language}' to an STT "
                "language hint; transcription keeps the STT service's default."
            )
        elif "language" in setting_fields:
            setting_kwargs["language"] = Language(code)
        # Qwen3-ASR language prompt (models.stt.languagePrompt): the same session
        # language as a "语种信息：<name>" system prompt through the
        # transcription API's ``prompt`` parameter. Qwen3-ASR ignores the
        # ``language`` parameter and detects the language from the audio, but
        # honours this prompt — and *only* Qwen3-ASR-family models understand
        # it, so the flag must stay off for other backends (see
        # _QWEN3_ASR_LANGUAGES).
        if code is not None and settings.stt_language_prompt:
            prompt = _qwen3_asr_language_prompt(code)
            if prompt is None:
                logger.warning(
                    f"models.stt.languagePrompt is on, but '{language}' ({code}) "
                    "is not a language Qwen3-ASR supports; no language prompt sent."
                )
            elif "prompt" in setting_fields:
                setting_kwargs["prompt"] = prompt
            else:
                logger.warning(
                    "models.stt.languagePrompt is on, but the STT service does "
                    "not accept a prompt; the language hint will not be sent."
                )
    if setting_kwargs and settings_cls is not None:
        kwargs["settings"] = settings_cls(**setting_kwargs)
    elif model and "model" in params:
        kwargs["model"] = model
    if voice_ref and "voice_ref" in params:
        kwargs["voice_ref"] = voice_ref
    if speed is not None and "speed" in params:
        kwargs["speed"] = speed
    # The reply-path trace label (see backend.latency_log): only services
    # that declare the parameter (KaiwaTTSService) can log under it.
    if trace_label and "trace_label" in params:
        kwargs["trace_label"] = trace_label

    return service_cls(**kwargs)


def _maybe_realtime_url(base_url_param: inspect.Parameter | None, base_url: str) -> str:
    """Use the Realtime WebSocket URL when the service defaults to a realtime endpoint."""
    default = base_url_param.default if base_url_param is not None else None
    wants_realtime = isinstance(default, str) and "realtime" in default
    return to_realtime_url(base_url) if wants_realtime else base_url


def _settings_fields(settings_cls: Any) -> set[str]:
    """Return the field names of a service ``Settings`` dataclass (if any)."""
    if settings_cls is None or not dataclasses.is_dataclass(settings_cls):
        return set()
    return {f.name for f in dataclasses.fields(settings_cls)}
