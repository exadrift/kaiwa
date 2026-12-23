"""Tests for how a session renders its prompts (the <lang>/<name> tags)."""

from pathlib import Path

import pytest

from backend.app_config import AppConfig, Level, Scenario
from backend.config import Settings
from backend.session import _hello_prompt, _session_prompt, _vad_params, _voice_name
from backend.voices import Voice

PROMPT = "You are <name>, a friendly <lang> language tutor."
HELLO = "(Internal instruction: greet the learner and introduce yourself in <lang>.)"


def _voice(voice_id: str) -> Voice:
    """A catalog voice stand-in: only the id (the clip's file name) matters."""
    return Voice(id=voice_id, name=voice_id.title(), path=Path(f"/voices/{voice_id}.wav"))


@pytest.fixture(autouse=True)
def empty_catalog(monkeypatch):
    """Keep the tests independent of the clips bundled in assets/voices."""
    monkeypatch.setattr("backend.session.list_voices", lambda *args, **kwargs: [])


def test_selected_language_and_voice_fill_the_tags():
    config = AppConfig(system_prompt=PROMPT)
    prompt = _session_prompt(Settings(), config, _voice("yuuko"), "Russian", None, None)
    assert prompt == "You are yuuko, a friendly Russian language tutor."


def test_language_falls_back_to_the_default():
    config = AppConfig(system_prompt=PROMPT)
    prompt = _session_prompt(Settings(), config, _voice("yuuko"), None, None, None)
    assert prompt == "You are yuuko, a friendly Japanese language tutor."


def test_level_value_is_appended_to_the_prompt():
    config = AppConfig(system_prompt=PROMPT)
    level = Level(name="Beginner", value="Level: beginner. Speak slowly in <lang>.")
    prompt = _session_prompt(Settings(), config, _voice("yuuko"), "Russian", level, None)
    assert prompt == (
        "You are yuuko, a friendly Russian language tutor."
        "\nLevel: beginner. Speak slowly in Russian."
    )


def test_scenario_value_is_appended_to_the_prompt():
    config = AppConfig(system_prompt=PROMPT)
    scenario = Scenario(name="Cafe", value="Setting: a cafe, chatting in <lang> as <name>.")
    prompt = _session_prompt(Settings(), config, _voice("yuuko"), "Russian", None, scenario)
    assert prompt == (
        "You are yuuko, a friendly Russian language tutor."
        "\nSetting: a cafe, chatting in Russian as yuuko."
    )


def test_level_is_appended_before_the_scenario():
    config = AppConfig(system_prompt=PROMPT)
    level = Level(name="Beginner", value="Level: beginner.")
    scenario = Scenario(name="Cafe", value="Setting: a cafe.")
    prompt = _session_prompt(Settings(), config, _voice("yuuko"), "Russian", level, scenario)
    assert prompt == (
        "You are yuuko, a friendly Russian language tutor.\nLevel: beginner.\nSetting: a cafe."
    )


def test_voice_name_falls_back_to_tts_voice_ref():
    settings = Settings(tts_voice_ref="/clips/custom-speaker.wav")
    assert _voice_name(settings, None) == "custom-speaker"


def test_unresolvable_voice_keeps_the_name_tag():
    config = AppConfig(system_prompt=PROMPT)
    prompt = _session_prompt(Settings(), config, None, "Japanese", None, None)
    assert prompt == "You are <name>, a friendly Japanese language tutor."


def test_hello_prompt_fills_the_language_tag():
    prompt = _hello_prompt(Settings(hello_prompt=HELLO), AppConfig(), _voice("yuuko"), "Russian")
    assert prompt == "(Internal instruction: greet the learner and introduce yourself in Russian.)"


def test_hello_prompt_falls_back_to_the_default_language():
    prompt = _hello_prompt(Settings(hello_prompt=HELLO), AppConfig(), _voice("yuuko"), None)
    assert "Japanese" in prompt
    assert "<lang>" not in prompt


def test_hello_prompt_fills_the_voice_name_too():
    prompt = _hello_prompt(
        Settings(hello_prompt="Say hi as <name> in <lang>."), AppConfig(), None, "Korean"
    )
    assert prompt == "Say hi as <name> in Korean."


def test_vad_params_default_without_a_wait():
    assert _vad_params(None) is None


def test_vad_params_convert_the_millisecond_wait_to_seconds():
    params = _vad_params(500)
    assert params is not None
    assert params.stop_secs == 0.5
