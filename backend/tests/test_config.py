"""Tests for backend.config."""

import pytest

from backend.config import DEFAULT_HELLO_PROMPT, Settings

ENV_VARS = (
    "HOST",
    "PORT",
    "LOG_LEVEL",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "STT_MODULE",
    "STT_MODEL",
    "STT_LANGUAGE_PROMPT",
    "LLM_MODULE",
    "LLM_MODEL",
    "TTS_MODULE",
    "TTS_MODEL",
    "TTS_VOICE",
    "TTS_VOICE_REF",
    "TTS_BASE_URL",
    "PARENTHESES_REMOVAL",
    "CONFIG_PATH",
    "HELLO_PROMPT",
    "CONTEXT_WINDOW_TOKENS",
)

# The pipeline model selection and the STT language prompt moved from
# environment variables to the config file's ``models:`` section — from_env
# must ignore them.
MODEL_ENV_VARS = (
    "STT_MODULE",
    "STT_MODEL",
    "STT_LANGUAGE_PROMPT",
    "LLM_MODULE",
    "LLM_MODEL",
    "TTS_MODULE",
    "TTS_MODEL",
    "TTS_VOICE",
)


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every environment variable Settings reads."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults(clean_env):
    settings = Settings.from_env(dotenv_path=None)
    assert settings.host == "0.0.0.0"
    assert settings.port == 7860
    assert settings.log_level == "INFO"
    assert settings.openai_base_url == "http://localhost:8000/v1"
    assert settings.stt_module == "openai"
    assert settings.stt_language_prompt is False
    assert settings.llm_module == "openai"
    assert settings.tts_module == "openai"
    assert settings.tts_voice == "alloy"
    assert settings.tts_voice_ref is None
    assert settings.parentheses_removal == "before"
    assert settings.config_path == "config.yaml"
    assert settings.hello_prompt == DEFAULT_HELLO_PROMPT
    assert settings.context_window_tokens is None


def test_from_env_overrides(clean_env, monkeypatch):
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example:1234/v1")
    monkeypatch.setenv("TTS_VOICE_REF", "/tmp/voice.wav")
    monkeypatch.setenv("PARENTHESES_REMOVAL", "in")
    monkeypatch.setenv("CONFIG_PATH", "/etc/kaiwa/config.yaml")
    monkeypatch.setenv("HELLO_PROMPT", "Ahoy! Introduce yourself in <lang>.")
    settings = Settings.from_env(dotenv_path=None)
    assert settings.port == 9000
    assert settings.openai_base_url == "http://example:1234/v1"
    assert settings.tts_voice_ref == "/tmp/voice.wav"
    assert settings.parentheses_removal == "in"
    assert settings.config_path == "/etc/kaiwa/config.yaml"
    assert settings.hello_prompt == "Ahoy! Introduce yourself in <lang>."


def test_migrated_model_env_vars_are_ignored(clean_env, monkeypatch):
    """The model selection and the STT language prompt moved to config.yaml's
    models section; from_env no longer reads the old environment variables
    and keeps the defaults."""
    for name in MODEL_ENV_VARS:
        monkeypatch.setenv(name, "from-the-environment")
    settings = Settings.from_env(dotenv_path=None)
    assert settings.stt_module == "openai"
    assert settings.stt_model == "gpt-4o-mini-transcribe"
    assert settings.stt_language_prompt is False
    assert settings.llm_module == "openai"
    assert settings.llm_model == "gpt-4.1-mini"
    assert settings.tts_module == "openai"
    assert settings.tts_model == "gpt-4o-mini-tts"
    assert settings.tts_voice == "alloy"


def test_empty_env_falls_back_to_defaults(clean_env, monkeypatch):
    monkeypatch.setenv("PORT", "")
    monkeypatch.setenv("TTS_VOICE_REF", "")
    monkeypatch.setenv("PARENTHESES_REMOVAL", "")
    monkeypatch.setenv("CONTEXT_WINDOW_TOKENS", "")
    settings = Settings.from_env(dotenv_path=None)
    assert settings.port == 7860
    assert settings.tts_voice_ref is None
    assert settings.parentheses_removal == "before"
    assert settings.context_window_tokens is None


def test_invalid_port(clean_env, monkeypatch):
    monkeypatch.setenv("PORT", "not-a-number")
    with pytest.raises(ValueError, match="PORT"):
        Settings.from_env(dotenv_path=None)


def test_context_window_tokens(clean_env, monkeypatch):
    monkeypatch.setenv("CONTEXT_WINDOW_TOKENS", "65536")
    settings = Settings.from_env(dotenv_path=None)
    assert settings.context_window_tokens == 65536


def test_invalid_context_window_tokens(clean_env, monkeypatch):
    monkeypatch.setenv("CONTEXT_WINDOW_TOKENS", "not-a-number")
    with pytest.raises(ValueError, match="CONTEXT_WINDOW_TOKENS"):
        Settings.from_env(dotenv_path=None)


def test_invalid_parentheses_removal(clean_env, monkeypatch):
    monkeypatch.setenv("PARENTHESES_REMOVAL", "sideways")
    with pytest.raises(ValueError, match="PARENTHESES_REMOVAL"):
        Settings.from_env(dotenv_path=None)


def test_prompts_missing_language_tag_defaults():
    assert Settings().prompts_missing_language_tag() == ()


def test_prompts_missing_language_tag_hardcoded():
    settings = Settings(hello_prompt="Greet the learner and introduce yourself.")
    assert settings.prompts_missing_language_tag() == ("HELLO_PROMPT",)
