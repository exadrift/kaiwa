"""Application configuration loaded from environment variables (.env supported).

The conversation schema (languages, system prompt, scenarios) lives in a
YAML file instead — see :mod:`backend.app_config`; ``CONFIG_PATH`` below
points at it.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .tts_text import REMOVAL_BEFORE, REMOVAL_MODES

# The internal instruction that makes the tutor speak first: queued as a
# user-role message when a session starts, it tells the model to greet the
# learner and introduce itself before the learner says anything. Like the
# system prompt it is a template — <lang>/<name> are filled per session.
DEFAULT_HELLO_PROMPT = (
    "(Internal instruction: the learner has just joined the session. "
    "Greet them and introduce yourself in <lang>.)"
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

    # Pipeline modules (short names or dotted paths, see services.py)
    stt_module: str = "openai"
    stt_model: str = "gpt-4o-mini-transcribe"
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
    # How parenthesized readings in the LLM's replies are handled before TTS
    # synthesis, e.g. 岡山（おかやま）: "before" (default) speaks the reading
    # in place of the word, "in" keeps the word and drops the reading. See
    # src/backend/tts_text.py.
    parentheses_removal: str = REMOVAL_BEFORE

    # Conversation
    # Path of the YAML conversation configuration schema (languages,
    # system prompt, scenarios — see src/backend/app_config.py). Loaded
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

        Real environment variables take precedence over the .env file.
        """
        if dotenv_path is not None:
            load_dotenv(dotenv_path, override=False)

        return cls(
            host=_env_str("HOST", cls.host),
            port=_env_int("PORT", cls.port),
            log_level=_env_str("LOG_LEVEL", cls.log_level),
            openai_base_url=_env_str("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env_str("OPENAI_API_KEY", cls.openai_api_key),
            stt_module=_env_str("STT_MODULE", cls.stt_module),
            stt_model=_env_str("STT_MODEL", cls.stt_model),
            llm_module=_env_str("LLM_MODULE", cls.llm_module),
            llm_model=_env_str("LLM_MODEL", cls.llm_model),
            tts_module=_env_str("TTS_MODULE", cls.tts_module),
            tts_model=_env_str("TTS_MODEL", cls.tts_model),
            tts_voice=_env_str("TTS_VOICE", cls.tts_voice),
            tts_voice_ref=_env_opt_str("TTS_VOICE_REF"),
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
