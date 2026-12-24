"""Tests for backend.app_config (the YAML conversation configuration schema)."""

import pytest

from backend.app_config import (
    DEFAULT_MODELS,
    DEFAULT_SYSTEM_PROMPT,
    AppConfig,
    Level,
    ModelConfig,
    Scenario,
    load_app_config,
)
from backend.languages import DEFAULT_LANGUAGE, LANGUAGES

VALID_YAML = """
languages:
  - Japanese
  - Russian
systemPrompt: You are <name>, a friendly <lang> language tutor.
levels:
  - name: Beginner
    value: Speak slowly in <lang>.
  - name: Intermediate
    value: Speak naturally in <lang>.
scenarios:
  - name: Cafe
    value: Talk over coffee in <lang>.
  - name: Park
    value: Take a walk in <lang>.
models:
  stt:
    module: openai
    model: whisper-1
    languagePrompt: "on"
  llm:
    module: openai
    model: gpt-4.1-mini
  tts:
    module: openai_voice_ref
    model: tts-1
    voice: nova
"""


def _write(tmp_path, text):
    """Write ``text`` to a config file under ``tmp_path`` and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_match_the_builtins():
    config = AppConfig()
    assert config.languages == LANGUAGES
    assert config.default_language == DEFAULT_LANGUAGE
    assert config.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert config.levels == ()
    assert config.scenarios == ()
    assert config.models == DEFAULT_MODELS


def test_from_yaml_parses_the_schema(tmp_path):
    config = AppConfig.from_yaml(_write(tmp_path, VALID_YAML))
    assert config.languages == ("Japanese", "Russian")
    # The first language is the default for sessions that pick none.
    assert config.default_language == "Japanese"
    assert config.system_prompt == "You are <name>, a friendly <lang> language tutor."
    assert config.levels == (
        Level(name="Beginner", value="Speak slowly in <lang>."),
        Level(name="Intermediate", value="Speak naturally in <lang>."),
    )
    assert config.scenarios == (
        Scenario(name="Cafe", value="Talk over coffee in <lang>."),
        Scenario(name="Park", value="Take a walk in <lang>."),
    )
    assert config.models.stt == ModelConfig(
        module="openai", model="whisper-1", language_prompt=True
    )
    assert config.models.llm == ModelConfig(module="openai", model="gpt-4.1-mini")
    assert config.models.tts == ModelConfig(
        module="openai_voice_ref", model="tts-1", voice="nova"
    )


def test_from_yaml_models_tts_voice_is_optional(tmp_path):
    yaml_text = (
        "languages: [Japanese]\nsystemPrompt: Hi <lang>.\n"
        "models:\n  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
        "  tts: {module: openai, model: tts-1}\n"
    )
    config = AppConfig.from_yaml(_write(tmp_path, yaml_text))
    assert config.models.tts == ModelConfig(module="openai", model="tts-1")
    assert config.models.tts.voice is None
    # languagePrompt defaults to off when the stt stage omits it.
    assert config.models.stt.language_prompt is False


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ('languagePrompt: "on"', True),
        ('languagePrompt: "off"', False),
        # YAML 1.1 resolves bare on/off to booleans; both forms are accepted.
        ("languagePrompt: on", True),
        ("languagePrompt: off", False),
    ],
)
def test_from_yaml_language_prompt_accepts_on_off(tmp_path, token, expected):
    yaml_text = (
        "languages: [Japanese]\nsystemPrompt: Hi <lang>.\n"
        "models:\n"
        f"  stt: {{module: openai, model: s1, {token}}}\n"
        "  llm: {module: openai, model: gpt}\n"
        "  tts: {module: openai, model: tts-1}\n"
    )
    config = AppConfig.from_yaml(_write(tmp_path, yaml_text))
    assert config.models.stt.language_prompt is expected


def test_from_yaml_allows_no_levels(tmp_path):
    yaml_text = (
        "languages: [Japanese]\nsystemPrompt: Hi <lang>.\n"
        "models:\n  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
        "  tts: {module: openai, model: tts-1}\n"
    )
    config = AppConfig.from_yaml(_write(tmp_path, yaml_text))
    assert config.levels == ()


def test_from_yaml_allows_no_scenarios(tmp_path):
    yaml_text = (
        "languages: [Japanese]\nsystemPrompt: Hi <lang>.\n"
        "models:\n  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
        "  tts: {module: openai, model: tts-1}\n"
    )
    config = AppConfig.from_yaml(_write(tmp_path, yaml_text))
    assert config.scenarios == ()


def test_level_by_name(tmp_path):
    config = AppConfig.from_yaml(_write(tmp_path, VALID_YAML))
    assert config.level_by_name("Beginner") == Level(
        name="Beginner", value="Speak slowly in <lang>."
    )
    assert config.level_by_name("Nope") is None


def test_scenario_by_name(tmp_path):
    config = AppConfig.from_yaml(_write(tmp_path, VALID_YAML))
    assert config.scenario_by_name("Cafe") == Scenario(
        name="Cafe", value="Talk over coffee in <lang>."
    )
    assert config.scenario_by_name("Nope") is None


def test_missing_file_falls_back_to_defaults(tmp_path):
    config = load_app_config(tmp_path / "nope.yaml")
    assert config == AppConfig()


def test_shipped_config_file_is_valid(tmp_path):
    """The config.yaml bundled with the backend must parse and validate."""
    from pathlib import Path

    shipped = Path(__file__).resolve().parents[1] / "config.yaml"
    config = AppConfig.from_yaml(shipped)
    assert config.languages
    assert config.system_prompt.strip()
    assert all(level.name.strip() and level.value.strip() for level in config.levels)
    assert [level.name for level in config.levels] == ["Beginner", "Student", "Intermediate"]
    assert all(scenario.name.strip() and scenario.value.strip() for scenario in config.scenarios)
    # The bundled config points at this deployment's LiteLLM-proxied models,
    # which LiteLLM lists under their plain backend ids (GET /v1/models).
    assert config.models.stt.model == "qwen3-asr"
    assert config.models.llm.model == "qwen3-conversation"
    assert config.models.tts.model == "qwen3-tts"
    assert config.models.tts.module == "openai_voice_ref"
    assert config.models.tts.voice == "alloy"
    assert config.models.stt.language_prompt is True


def test_invalid_yaml_raises(tmp_path):
    path = _write(tmp_path, "languages: [unclosed\n")
    with pytest.raises(ValueError, match="not valid YAML"):
        AppConfig.from_yaml(path)


@pytest.mark.parametrize(
    ("yaml_text", "match"),
    [
        ("- a\n- b\n", "must contain a YAML mapping"),  # a list, not a mapping
        ("systemPrompt: Hi <lang>.\n", "missing the 'languages' key"),
        ("languages: []\nsystemPrompt: Hi <lang>.\n", "'languages' must be a non-empty list"),
        ("languages: 3\nsystemPrompt: Hi <lang>.\n", "'languages' must be a non-empty list"),
        ("languages: ['']\nsystemPrompt: Hi <lang>.\n", "non-empty strings"),
        ("languages: [Japanese]\n", "missing the 'systemPrompt' key"),
        ("languages: [Japanese]\nsystemPrompt: ''\n", "'systemPrompt' must be a non-empty"),
        ("languages: [Japanese]\nsystemPrompt: Hi\nlevels: 3\n", "'levels' must be a list"),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nlevels:\n  - name: Beginner\n",
            "non-empty 'value'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nlevels:\n  - value: x\n",
            "non-empty 'name'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\n"
            "levels:\n  - name: Beginner\n    value: a\n  - name: Beginner\n    value: b\n",
            "duplicate level name",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nlevels:\n  - Beginner\n",
            "must be a mapping",
        ),
        ("languages: [Japanese]\nsystemPrompt: Hi\nscenarios: 3\n", "'scenarios' must be a list"),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nscenarios:\n  - name: Cafe\n",
            "non-empty 'value'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nscenarios:\n  - value: x\n",
            "non-empty 'name'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\n"
            "scenarios:\n  - name: Cafe\n    value: a\n  - name: Cafe\n    value: b\n",
            "duplicate scenario name",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nscenarios:\n  - Cafe\n",
            "must be a mapping",
        ),
        ("languages: [Japanese]\nsystemPrompt: Hi\n", "missing the 'models' key"),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels: 3\n",
            "'models' must be a mapping",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1}\n  tts: {module: openai, model: tts-1}\n",
            "missing the 'llm' stage",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n  stt: s1\n"
            "  llm: {module: openai, model: gpt}\n  tts: {module: openai, model: tts-1}\n",
            "'models.stt' must be a mapping",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai}\n  llm: {module: openai, model: gpt}\n"
            "  tts: {module: openai, model: tts-1}\n",
            "non-empty 'model'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
            "  tts: {module: openai, voice: nova}\n",
            "non-empty 'model'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1, voice: nova}\n"
            "  llm: {module: openai, model: gpt}\n  tts: {module: openai, model: tts-1}\n",
            "only valid under 'models.tts'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
            "  tts: {module: openai, model: tts-1, voice: ''}\n",
            "non-empty 'voice'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1}\n  llm: {module: openai, model: gpt}\n"
            "  tts: {module: openai, model: tts-1, languagePrompt: on}\n",
            "only valid under 'models.stt'",
        ),
        (
            "languages: [Japanese]\nsystemPrompt: Hi\nmodels:\n"
            "  stt: {module: openai, model: s1, languagePrompt: maybe}\n"
            "  llm: {module: openai, model: gpt}\n  tts: {module: openai, model: tts-1}\n",
            "must be 'on' or 'off'",
        ),
    ],
)
def test_invalid_config_raises(tmp_path, yaml_text, match):
    with pytest.raises(ValueError, match=match):
        AppConfig.from_yaml(_write(tmp_path, yaml_text))
