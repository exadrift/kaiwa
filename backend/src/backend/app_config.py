"""The conversation configuration schema, loaded from a YAML file.

The schema (see ``config.yaml`` in the backend root) has five keys:

``languages``
    The conversation languages the backend serves. ``GET /languages``
    lists them and ``POST /offer`` accepts one; the first entry is the
    default for sessions that pick none.
``systemPrompt``
    The system prompt template sent as the first message of every
    session — the ``<lang>``/``<name>`` placeholders are filled per
    session (see :mod:`backend.prompts`).
``levels``
    Conversation difficulty levels the learner can pick in the
    frontend (``GET /levels``): each entry maps a ``name`` shown in the
    dropdown to a ``value`` — an instruction appended to the system
    prompt when that level is selected.
``scenarios``
    Conversation scenarios the learner can pick in the frontend
    (``GET /scenarios``): each entry maps a ``name`` shown in the
    dropdown to a ``value`` — an instruction appended to the system
    prompt when that scenario is selected.
``models``
    The pipeline model selection: which module builds each stage
    (``stt``, ``llm``, ``tts``) and which model it runs. The TTS stage
    also takes an optional ``voice``; the STT stage an optional
    ``languagePrompt`` (``on``/``off``). This section replaced the
    STT_MODULE/STT_MODEL/STT_LANGUAGE_PROMPT/LLM_MODULE/LLM_MODEL/
    TTS_MODULE/TTS_MODEL/TTS_VOICE environment variables.

The file location comes from the ``CONFIG_PATH`` environment variable
(:attr:`backend.config.Settings.config_path`; default ``config.yaml``,
relative to the working directory). A missing file is not fatal — the
built-in defaults below are used with a warning — but a file that
exists and cannot be parsed or fails validation is a hard error, so a
broken config can never be silently ignored.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from .languages import DEFAULT_LANGUAGE, LANGUAGES

DEFAULT_SYSTEM_PROMPT = (
    "You are <name>, a friendly <lang> language tutor. "
    "Keep the conversation in <lang>, except when the learner directly asks "
    "you a question in English. Your job is to be engaging while using easy, "
    "brief conversational language that helps the learner get comfortable "
    "speaking: keep the language relatively simple, at a level someone who is a "
    "beginner to the language, "
    "and not fluent would be comfortable with. Your goal is fluency, so focus on keeping the "
    "conversation going: react naturally and drive the conversation without "
    "being overwhelming. Keep "
    "your responses brief and avoid long run-on paragraphs, which are hard "
    "for the learner to follow. Try to keep responses limited to 1 to 2 short sentences. "
    "Make the conversation scenario-oriented; you "
    "are not an assistant, you are a conversation partner sharing an everyday "
    "scenario with the learner.  Most important, keep your sentences short as to not overwhelm "
    "the student."
)


@dataclass(frozen=True)
class Scenario:
    """One conversation scenario: a display name plus its prompt instruction."""

    name: str
    value: str


@dataclass(frozen=True)
class Level:
    """One conversation difficulty level: a display name plus its prompt instruction."""

    name: str
    value: str


@dataclass(frozen=True)
class ModelConfig:
    """One pipeline stage's model selection.

    ``module`` is a short name from :data:`backend.services.SERVICE_REGISTRY`
    or a dotted path to a pipecat service class; ``model`` names the model to
    run through it. ``voice`` is TTS-only — the speaker name the TTS service
    synthesizes with — and None when not set. ``language_prompt`` (the YAML
    key ``languagePrompt``, ``on``/``off``) is STT-only: whether the session
    language is also sent to the STT service as a Qwen3-ASR language prompt;
    False when not set.
    """

    module: str
    model: str
    voice: str | None = None
    language_prompt: bool = False


@dataclass(frozen=True)
class ModelsConfig:
    """The ``models:`` section: the STT, LLM and TTS model selections."""

    stt: ModelConfig
    llm: ModelConfig
    tts: ModelConfig


# The built-in model selection — the same defaults backend.config.Settings
# carries, so the settings and the config file can never disagree about
# what "the default" is. Used when the config file is missing entirely; in
# a file that exists the models section is required.
DEFAULT_MODELS = ModelsConfig(
    stt=ModelConfig(module="openai", model="gpt-4o-mini-transcribe"),
    llm=ModelConfig(module="openai", model="gpt-4.1-mini"),
    tts=ModelConfig(module="openai", model="gpt-4o-mini-tts", voice="alloy"),
)


@dataclass(frozen=True)
class AppConfig:
    """The validated conversation configuration schema."""

    # Conversation languages served, in the order the frontend lists them.
    languages: tuple[str, ...] = LANGUAGES
    # Language of a session whose offer picks none.
    default_language: str = DEFAULT_LANGUAGE
    # System prompt template (<lang>/<name> placeholders, see backend.prompts).
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Conversation difficulty levels offered by GET /levels.
    levels: tuple[Level, ...] = ()
    # Conversation scenarios offered by GET /scenarios.
    scenarios: tuple[Scenario, ...] = ()
    # Pipeline model selection (the models section).
    models: ModelsConfig = DEFAULT_MODELS

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        """Parse and validate the YAML configuration file at ``path``.

        Raises ``ValueError`` naming the offending key when the file is
        not a mapping or a key is missing or malformed.
        """
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as exc:
            msg = f"Cannot read config file {path}: {exc}"
            raise ValueError(msg) from exc
        except yaml.YAMLError as exc:
            msg = f"Config file {path} is not valid YAML: {exc}"
            raise ValueError(msg) from exc

        if data is None:  # an empty file is a mapping without keys
            data = {}
        if not isinstance(data, dict):
            msg = f"Config file {path} must contain a YAML mapping, got {type(data).__name__}"
            raise ValueError(msg)

        languages = _languages_field(data, path)
        return cls(
            languages=languages,
            # The first language is the default — the same convention
            # GET /voices uses for the default voice.
            default_language=languages[0],
            system_prompt=_system_prompt_field(data, path),
            levels=_levels_field(data, path),
            scenarios=_scenarios_field(data, path),
            models=_models_field(data, path),
        )

    def level_by_name(self, name: str) -> Level | None:
        """The level named ``name``, or None when no level has that name."""
        return next((level for level in self.levels if level.name == name), None)

    def scenario_by_name(self, name: str) -> Scenario | None:
        """The scenario named ``name``, or None when no scenario has that name."""
        return next((scenario for scenario in self.scenarios if scenario.name == name), None)


def load_app_config(path: str | Path) -> AppConfig:
    """Load the conversation configuration schema from ``path``.

    A missing file falls back to the built-in defaults (with a warning)
    so the server still starts; a file that exists but cannot be parsed
    or fails validation raises ``ValueError`` and stops the server.
    """
    path = Path(path)
    if not path.is_file():
        logger.warning(f"Config file '{path}' not found; using the built-in defaults")
        return AppConfig()
    return AppConfig.from_yaml(path)


def _languages_field(data: dict[str, Any], path: Path) -> tuple[str, ...]:
    """Validate the ``languages`` key: a non-empty list of non-empty strings."""
    if "languages" not in data:
        msg = f"Config file {path} is missing the 'languages' key"
        raise ValueError(msg)
    languages = data["languages"]
    if not isinstance(languages, list) or not languages:
        msg = f"Config file {path}: 'languages' must be a non-empty list"
        raise ValueError(msg)
    for item in languages:
        if not isinstance(item, str) or not item.strip():
            msg = f"Config file {path}: 'languages' entries must be non-empty strings, got {item!r}"
            raise ValueError(msg)
    return tuple(languages)


def _system_prompt_field(data: dict[str, Any], path: Path) -> str:
    """Validate the ``systemPrompt`` key: a non-empty string."""
    if "systemPrompt" not in data:
        msg = f"Config file {path} is missing the 'systemPrompt' key"
        raise ValueError(msg)
    system_prompt = data["systemPrompt"]
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        msg = f"Config file {path}: 'systemPrompt' must be a non-empty string"
        raise ValueError(msg)
    return system_prompt


def _levels_field(data: dict[str, Any], path: Path) -> tuple[Level, ...]:
    """Validate the ``levels`` key: a list of unique name/value mappings.

    The key itself is optional — a config without levels simply
    offers none in the frontend dropdown.
    """
    levels = data.get("levels", [])
    if not isinstance(levels, list):
        msg = f"Config file {path}: 'levels' must be a list"
        raise ValueError(msg)
    parsed: list[Level] = []
    names: set[str] = set()
    for item in levels:
        if not isinstance(item, dict):
            msg = f"Config file {path}: each 'levels' entry must be a mapping, got {item!r}"
            raise ValueError(msg)
        name = item.get("name")
        value = item.get("value")
        if not isinstance(name, str) or not name.strip():
            msg = f"Config file {path}: each 'levels' entry needs a non-empty 'name', got {item!r}"
            raise ValueError(msg)
        if not isinstance(value, str) or not value.strip():
            msg = f"Config file {path}: level '{name}' needs a non-empty 'value'"
            raise ValueError(msg)
        if name in names:
            msg = f"Config file {path}: duplicate level name '{name}'"
            raise ValueError(msg)
        names.add(name)
        parsed.append(Level(name=name, value=value))
    return tuple(parsed)


def _scenarios_field(data: dict[str, Any], path: Path) -> tuple[Scenario, ...]:
    """Validate the ``scenarios`` key: a list of unique name/value mappings.

    The key itself is optional — a config without scenarios simply
    offers none in the frontend dropdown.
    """
    scenarios = data.get("scenarios", [])
    if not isinstance(scenarios, list):
        msg = f"Config file {path}: 'scenarios' must be a list"
        raise ValueError(msg)
    parsed: list[Scenario] = []
    names: set[str] = set()
    for item in scenarios:
        if not isinstance(item, dict):
            msg = f"Config file {path}: each 'scenarios' entry must be a mapping, got {item!r}"
            raise ValueError(msg)
        name = item.get("name")
        value = item.get("value")
        if not isinstance(name, str) or not name.strip():
            msg = (
                f"Config file {path}: each 'scenarios' entry needs a non-empty 'name', got {item!r}"
            )
            raise ValueError(msg)
        if not isinstance(value, str) or not value.strip():
            msg = f"Config file {path}: scenario '{name}' needs a non-empty 'value'"
            raise ValueError(msg)
        if name in names:
            msg = f"Config file {path}: duplicate scenario name '{name}'"
            raise ValueError(msg)
        names.add(name)
        parsed.append(Scenario(name=name, value=value))
    return tuple(parsed)


def _models_field(data: dict[str, Any], path: Path) -> ModelsConfig:
    """Validate the ``models`` key: the stt/llm/tts model selections.

    The key is required — a config file that exists must say which models
    the pipeline runs, so a missing section is a hard error rather than a
    silent fallback to the built-in defaults.
    """
    if "models" not in data:
        msg = f"Config file {path} is missing the 'models' key"
        raise ValueError(msg)
    models = data["models"]
    if not isinstance(models, dict):
        msg = f"Config file {path}: 'models' must be a mapping, got {models!r}"
        raise ValueError(msg)
    return ModelsConfig(
        stt=_model_stage_field(models, "stt", path),
        llm=_model_stage_field(models, "llm", path),
        tts=_model_stage_field(models, "tts", path),
    )


def _model_stage_field(models: dict[str, Any], stage: str, path: Path) -> ModelConfig:
    """Validate one ``models.<stage>`` sub-mapping.

    ``module`` and ``model`` are required for every stage. ``voice`` is only
    valid under ``models.tts`` and ``languagePrompt`` only under
    ``models.stt``.
    """
    section = f"models.{stage}"
    if stage not in models:
        msg = f"Config file {path}: 'models' is missing the '{stage}' stage"
        raise ValueError(msg)
    stage_config = models[stage]
    if not isinstance(stage_config, dict):
        msg = f"Config file {path}: '{section}' must be a mapping, got {stage_config!r}"
        raise ValueError(msg)
    voice = None
    if "voice" in stage_config:
        if stage != "tts":
            msg = f"Config file {path}: 'voice' is only valid under 'models.tts'"
            raise ValueError(msg)
        voice = _model_str_field(stage_config, "voice", section, path)
    language_prompt = False
    if "languagePrompt" in stage_config:
        if stage != "stt":
            msg = f"Config file {path}: 'languagePrompt' is only valid under 'models.stt'"
            raise ValueError(msg)
        language_prompt = _model_on_off_field(stage_config, "languagePrompt", section, path)
    return ModelConfig(
        module=_model_str_field(stage_config, "module", section, path),
        model=_model_str_field(stage_config, "model", section, path),
        voice=voice,
        language_prompt=language_prompt,
    )


def _model_str_field(stage_config: dict[str, Any], key: str, section: str, path: Path) -> str:
    """Validate one string field of a ``models.<stage>`` mapping."""
    value = stage_config.get(key)
    if not isinstance(value, str) or not value.strip():
        msg = f"Config file {path}: '{section}' needs a non-empty '{key}', got {value!r}"
        raise ValueError(msg)
    return value


def _model_on_off_field(stage_config: dict[str, Any], key: str, section: str, path: Path) -> bool:
    """Validate one ``on``/``off`` field of a ``models.<stage>`` mapping.

    YAML 1.1 resolves bare ``on``/``off`` to booleans, so both the quoted
    strings ``"on"``/``"off"`` and the bare words are accepted.
    """
    value = stage_config[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("on", "off"):
        return value.strip().lower() == "on"
    msg = f"Config file {path}: '{section}.{key}' must be 'on' or 'off', got {value!r}"
    raise ValueError(msg)
