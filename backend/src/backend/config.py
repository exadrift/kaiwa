"""Application configuration loaded from environment variables (.env supported).

The conversation schema (languages, system prompt, scenarios) and the
pipeline model selection (the stt/llm/tts modules, models and the TTS
voice) live in a YAML file instead — see :mod:`backend.app_config`;
``CONFIG_PATH`` below points at it.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from .tts_text import REMOVAL_BEFORE, REMOVAL_MODES

# The internal instruction that makes the tutor speak first: queued as a
# user-role message when a session starts, it tells the model to greet the
# learner and introduce itself before the learner says anything. Like the
# system prompt it is a template — <lang>/<name> are filled per session.
DEFAULT_HELLO_PROMPT = (
    "(Internal instruction: the learner has just joined the session. "
    "Greet them and introduce yourself in <lang>.)"
)

# Environment variables that used to carry the pipeline model selection and
# the STT language prompt; they moved to the config file's ``models:``
# section (see app_config.py). Setting them is now ignored — from_env warns
# so a stale .env or deployment does not silently run with the built-in
# defaults.
_MIGRATED_ENV_VARS = (
    "STT_MODULE",
    "STT_MODEL",
    "STT_LANGUAGE_PROMPT",
    "LLM_MODULE",
    "LLM_MODEL",
    "TTS_MODULE",
    "TTS_MODEL",
    "TTS_VOICE",
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the server and the pipecat sessions it hosts."""

    # Server
    host: str = "0.0.0.0"
    port: int = 7860
    log_level: str = "INFO"

    # Shared OpenAI-compatible backend used by the STT, LLM and TTS modules.
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = "not-needed"

    # Pipeline modules (short names or dotted paths, see services.py). The
    # module/model/voice names and the STT language-prompt flag below are not
    # read from the environment: they live in the config file's ``models:``
    # section and run_server folds them into the settings at startup
    # (server.settings_with_models). These defaults mirror
    # app_config.DEFAULT_MODELS.
    stt_module: str = "openai"
    stt_model: str = "gpt-4o-mini-transcribe"
    # Send the session's language to the STT service as a ``prompt`` hint on
    # every transcription request. The prompt sent ("语种信息：<language>",
    # e.g. "语种信息：Russian") is the context format Qwen3-ASR was trained
    # with and **only Qwen3-ASR-family models understand it** — Qwen3-ASR
    # detects the language from the audio and drops the ``language``
    # parameter, but honours this prompt. Other backends may misread the text
    # as style guidance, so keep this off unless the STT model is Qwen3-ASR
    # (e.g. llama.cpp's qwen3-asr). Set by the config file's
    # ``models.stt.languagePrompt`` ("on"/"off"). See _QWEN3_ASR_LANGUAGES in
    # services.py.
    stt_language_prompt: bool = False
    llm_module: str = "openai"
    llm_model: str = "gpt-4.1-mini"
    tts_module: str = "openai"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"
    # Optional speaker reference clip (wav/mp3, 30 s or less) that pins the TTS
    # voice for backends whose model has no predefined voices (e.g. llama.cpp's
    # Qwen3-TTS); see src/backend/tts.py. None uses the bundled
    # assets/tts-voice-ref.wav.
    tts_voice_ref: str | None = None
    # Optional base URL for the TTS stage only, overriding OPENAI_BASE_URL
    # when set; STT and LLM keep the shared URL. Point it at a proxy
    # pass-through route that forwards the synthesis request body unchanged
    # when the shared backend rebuilds requests and drops fields the TTS
    # engine needs: LiteLLM's native /audio/speech route strips the
    # llama.cpp-specific speaker_ref_b64 the openai_voice_ref module
    # attaches (see src/backend/tts.py), while a pass_through_endpoints
    # route such as https://litellm.example/voice-ref/v1 delivers the body
    # to the TTS engine as-is. None (the default) uses OPENAI_BASE_URL for
    # every stage.
    tts_base_url: str | None = None
    # How parenthesized readings in the LLM's replies are handled before TTS
    # synthesis, e.g. 岡山（おかやま）: "before" (default) speaks the reading
    # in place of the word, "in" keeps the word and drops the reading. See
    # src/backend/tts_text.py.
    parentheses_removal: str = REMOVAL_BEFORE

    # Conversation
    # Path of the YAML conversation configuration schema (languages,
    # system prompt, scenarios, models — see src/backend/app_config.py). Loaded
    # from CONFIG_PATH; relative paths resolve from the working
    # directory the server is started from.
    config_path: str = "config.yaml"
    # Internal instruction that makes the tutor greet the learner first: it is
    # queued as a user-role message when a session starts, so the model
    # introduces itself in the conversation language before the learner says
    # anything. Also a <lang>/<name> template; see DEFAULT_HELLO_PROMPT.
    hello_prompt: str = DEFAULT_HELLO_PROMPT
    # Token budget of the conversation model's context window. None (the
    # default) detects it at startup from the model's context_length on
    # OPENAI_BASE_URL; see backend/llm_context.py. Sessions summarize their
    # history before approaching the window, so conversations can run
    # indefinitely.
    context_window_tokens: int | None = None

    def prompts_missing_language_tag(self) -> tuple[str, ...]:
        """Names of the prompt settings whose template has no ``<lang>`` tag.

        The conversation-language selector (``GET /languages``) only reaches
        a prompt through that tag — see :mod:`backend.prompts`. A template
        without it silently ignores the selector, so ``run_server`` warns
        about such settings at startup. The system prompt template lives in
        the YAML config file instead (see :mod:`backend.app_config`);
        ``run_server`` checks it separately.
        """
        if "<lang>" not in self.hello_prompt:
            return ("HELLO_PROMPT",)
        return ()

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = ".env") -> "Settings":
        """Build settings from environment variables, optionally loading a .env file.

        Real environment variables take precedence over the .env file. The
        pipeline model selection and the STT language prompt are not read
        here — they live in the config file's ``models:`` section (see
        :mod:`backend.app_config`) and are folded into the settings at
        startup.
        """
        if dotenv_path is not None:
            load_dotenv(dotenv_path, override=False)

        stale = [name for name in _MIGRATED_ENV_VARS if os.environ.get(name)]
        if stale:
            logger.warning(
                f"Ignoring environment variable(s) {', '.join(stale)}: the "
                "pipeline model selection and the STT language prompt moved "
                "to the 'models' section of the config file (see config.yaml "
                "and src/backend/app_config.py)"
            )

        return cls(
            host=_env_str("HOST", cls.host),
            port=_env_int("PORT", cls.port),
            log_level=_env_str("LOG_LEVEL", cls.log_level),
            openai_base_url=_env_str("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env_str("OPENAI_API_KEY", cls.openai_api_key),
            tts_voice_ref=_env_opt_str("TTS_VOICE_REF"),
            tts_base_url=_env_opt_str("TTS_BASE_URL"),
            parentheses_removal=_env_choice(
                "PARENTHESES_REMOVAL", cls.parentheses_removal, REMOVAL_MODES
            ),
            config_path=_env_str("CONFIG_PATH", cls.config_path),
            hello_prompt=_env_str("HELLO_PROMPT", cls.hello_prompt),
            context_window_tokens=_env_opt_int("CONTEXT_WINDOW_TOKENS"),
        )


def _env_str(name: str, default: str) -> str:
    """Read a non-empty string environment variable, falling back to ``default``."""
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_opt_str(name: str) -> str | None:
    """Read a string environment variable, returning ``None`` when unset or empty."""
    value = os.environ.get(name)
    return value if value not in (None, "") else None


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """Read an environment variable restricted to ``choices``, falling back to ``default``."""
    value = _env_str(name, default)
    if value not in choices:
        allowed = ", ".join(repr(choice) for choice in choices)
        msg = f"Environment variable {name} must be one of {allowed}, got {value!r}"
        raise ValueError(msg)
    return value


def _env_opt_int(name: str) -> int | None:
    """Read an integer environment variable, ``None`` when unset or empty."""
    value = _env_opt_str(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as exc:
        msg = f"Environment variable {name} must be an integer, got {value!r}"
        raise ValueError(msg) from exc


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to ``default``."""
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError as exc:
        msg = f"Environment variable {name} must be an integer, got {value!r}"
        raise ValueError(msg) from exc
