"""Tests for the services factory."""

import base64

import pytest
from loguru import logger
from openai.types.audio.transcription import Transcription
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAIRealtimeSTTService, OpenAISTTService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService, OpenAITTSService

from backend.config import Settings
from backend.services import (
    _QWEN3_ASR_LANGUAGES,
    SERVICE_REGISTRY,
    _qwen3_asr_language_prompt,
    build_services,
    to_realtime_url,
)
from backend.stt import KaiwaSTTService
from backend.tts import KaiwaTTSService
from backend.voices import list_voices


@pytest.fixture
def lines() -> list[str]:
    """Capture the log lines emitted during a test (message text only)."""
    captured: list[str] = []
    # loguru terminates each sink record with a newline; strip it so tests
    # can compare the message text exactly.
    sink_id = logger.add(
        lambda m: captured.append(str(m).rstrip("\n")), level="INFO", format="{message}"
    )
    yield captured
    logger.remove(sink_id)


def test_build_services_defaults():
    stt, llm, tts = build_services(Settings())
    assert isinstance(stt, OpenAISTTService)
    assert isinstance(llm, OpenAILLMService)
    assert isinstance(tts, OpenAITTSService)


def test_build_services_realtime_stt():
    settings = Settings(stt_module="openai_realtime", tts_module="openai_realtime")
    stt, llm, tts = build_services(settings)
    assert isinstance(stt, OpenAIRealtimeSTTService)
    assert isinstance(llm, OpenAILLMService)
    assert isinstance(tts, OpenAIRealtimeTTSService)


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("Japanese", "ja"),
        ("japanese", "ja"),
        ("Japanese (casual)", "ja"),
        ("Chinese", "zh"),
        ("Russian", "ru"),
        ("English", "en"),
    ],
)
def test_build_services_stt_gets_the_session_language(language, expected):
    stt, _llm, _tts = build_services(Settings(), language=language)
    # The transcription model is told what to listen for instead of
    # assuming its default (English).
    assert stt._settings.language == expected


def test_build_services_stt_language_realtime():
    settings = Settings(stt_module="openai_realtime")
    stt, _llm, _tts = build_services(settings, language="Japanese")
    assert stt._settings.language == "ja"


def test_build_services_stt_language_default_is_english():
    stt, _llm, _tts = build_services(Settings())
    # No session language: the service keeps its own default.
    assert stt._settings.language == "en"


def test_build_services_stt_language_unmappable_keeps_default_and_warns(lines):
    stt, _llm, _tts = build_services(Settings(), language="Klingon")
    # An unmappable language leaves the STT service's own default (English)
    # in place, with a warning so the gap stays visible.
    assert stt._settings.language == "en"
    assert any("Klingon" in line for line in lines)


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("Russian", "语种信息：Russian"),
        ("Japanese", "语种信息：Japanese"),
        # A language variant resolves to its base language's canonical name.
        ("Japanese (casual)", "语种信息：Japanese"),
        ("Chinese", "语种信息：Chinese"),
        ("English", "语种信息：English"),
    ],
)
def test_build_services_stt_language_prompt_enabled(language, expected):
    settings = Settings(stt_language_prompt=True)
    stt, _llm, _tts = build_services(settings, language=language)
    # The session language is sent as the Qwen3-ASR system prompt (through
    # the transcription API's prompt parameter), on top of the ISO code.
    assert stt._settings.prompt == expected
    assert stt._settings.language in ("ru", "ja", "zh", "en")


def test_build_services_stt_language_prompt_disabled_by_default():
    stt, _llm, _tts = build_services(Settings(), language="Russian")
    # Off by default: only Qwen3-ASR understands the 语种信息 prompt format;
    # other backends may misread the text as style guidance.
    assert not isinstance(stt._settings.prompt, str)


def test_build_services_stt_language_prompt_unsupported_language_warns(lines):
    settings = Settings(stt_language_prompt=True)
    stt, _llm, _tts = build_services(settings, language="Norwegian")
    # Norwegian is not among Qwen3-ASR's languages: no prompt is sent, and
    # the gap stays visible in the log.
    assert not isinstance(stt._settings.prompt, str)
    assert any("Norwegian" in line for line in lines)


def test_build_services_stt_language_prompt_without_language():
    settings = Settings(stt_language_prompt=True)
    stt, _llm, _tts = build_services(settings)
    # No session language: no prompt is sent.
    assert not isinstance(stt._settings.prompt, str)


def test_build_services_stt_openai_json():
    settings = Settings(stt_module="openai_json")
    stt, _llm, _tts = build_services(settings)
    assert isinstance(stt, KaiwaSTTService)


async def test_stt_openai_json_pins_the_response_format():
    """The transcription request must carry ``response_format="json"``:
    LiteLLM injects ``verbose_json`` into requests that omit the field, which
    the Qwen3-ASR backend rejects (only 'json' is supported)."""
    settings = Settings(stt_module="openai_json", stt_language_prompt=True)
    stt, _llm, _tts = build_services(settings, language="Chinese")

    captured: dict = {}

    class _FakeTranscriptions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return Transcription(text="")

    class _FakeAudio:
        transcriptions = _FakeTranscriptions()

    class _FakeClient:
        audio = _FakeAudio()

    stt._client = _FakeClient()
    await stt._transcribe(b"RIFF-fake-audio")

    assert captured["response_format"] == "json"
    assert captured["model"] == settings.stt_model
    # The session language and the Qwen3-ASR language prompt still travel
    # alongside the pinned response format.
    assert captured["language"] == "zh"
    assert captured["prompt"] == "语种信息：Chinese"


def test_qwen3_asr_languages_cover_the_official_list():
    # The 30 languages Qwen3-ASR supports (QwenLM/Qwen3-ASR README), plus the
    # "tl" bridge for kaiwa's Tagalog name (Qwen3-ASR calls it Filipino).
    official = {
        "zh",
        "en",
        "yue",
        "ar",
        "de",
        "fr",
        "es",
        "pt",
        "id",
        "it",
        "ko",
        "ru",
        "th",
        "vi",
        "ja",
        "tr",
        "hi",
        "ms",
        "nl",
        "sv",
        "da",
        "fi",
        "pl",
        "cs",
        "fil",
        "fa",
        "el",
        "hu",
        "mk",
        "ro",
    }
    assert len(official) == 30
    assert official <= set(_QWEN3_ASR_LANGUAGES)
    assert "tl" in _QWEN3_ASR_LANGUAGES


def test_qwen3_asr_language_prompt_unsupported_codes():
    # Languages kaiwa can name but Qwen3-ASR does not support get no prompt.
    assert _qwen3_asr_language_prompt("no") is None  # Norwegian
    assert _qwen3_asr_language_prompt("sk") is None  # Slovak
    assert _qwen3_asr_language_prompt("uk") is None  # Ukrainian
    assert _qwen3_asr_language_prompt("ru") == "语种信息：Russian"


def test_build_services_dotted_path():
    settings = Settings(stt_module="pipecat.services.openai.stt.OpenAISTTService")
    stt, _, _ = build_services(settings)
    assert isinstance(stt, OpenAISTTService)


def test_build_services_voice_ref_tts():
    settings = Settings(tts_module="openai_voice_ref")
    voice = list_voices()[0]  # first bundled catalog voice
    _stt, _llm, tts = build_services(settings, voice_ref=voice.path)
    assert isinstance(tts, KaiwaTTSService)
    expected = base64.b64encode(voice.path.read_bytes()).decode("ascii")
    assert tts._speaker_ref_b64 == expected


def test_build_services_voice_ref_unpinned_without_ref():
    settings = Settings(tts_module="openai_voice_ref")
    _stt, _llm, tts = build_services(settings)
    assert isinstance(tts, KaiwaTTSService)
    # No voice_ref and no TTS_VOICE_REF: the service runs unpinned.
    assert tts._speaker_ref_b64 is None


def test_build_services_voice_ref_overrides_settings(tmp_path):
    ref = tmp_path / "voice.wav"
    ref.write_bytes(b"RIFFfake-wav-data")
    settings = Settings(tts_module="openai_voice_ref", tts_voice_ref="/nonexistent/settings.wav")
    _stt, _llm, tts = build_services(settings, voice_ref=ref)
    assert isinstance(tts, KaiwaTTSService)
    expected = base64.b64encode(b"RIFFfake-wav-data").decode("ascii")
    assert tts._speaker_ref_b64 == expected


def test_build_services_voice_ref_ignored_for_plain_openai(tmp_path):
    ref = tmp_path / "voice.wav"
    ref.write_bytes(b"RIFFfake-wav-data")
    settings = Settings(tts_module="openai", tts_voice_ref=str(ref))
    _stt, _llm, tts = build_services(settings, voice_ref=ref)
    # Plain OpenAITTSService does not accept voice_ref; it must be ignored.
    assert type(tts) is OpenAITTSService


def test_build_services_voice_ref_override(tmp_path):
    ref = tmp_path / "voice.wav"
    ref.write_bytes(b"RIFFfake-wav-data")
    settings = Settings(tts_module="openai_voice_ref", tts_voice_ref=str(ref))
    _stt, _llm, tts = build_services(settings)
    assert isinstance(tts, KaiwaTTSService)
    expected = base64.b64encode(b"RIFFfake-wav-data").decode("ascii")
    assert tts._speaker_ref_b64 == expected


def test_build_services_tts_speed_kaiwa_stretches_audio():
    settings = Settings(tts_module="openai_voice_ref")
    _stt, _llm, tts = build_services(settings, tts_speed=1.4)
    assert isinstance(tts, KaiwaTTSService)
    # The Qwen3-TTS backend has no native speed parameter: the service must
    # time-stretch the audio instead of sending ``speed`` in the request body.
    assert tts._speed == pytest.approx(1.4)


def test_build_services_tts_speed_default_is_identity():
    _stt, _llm, tts = build_services(Settings(tts_module="openai_voice_ref"))
    assert isinstance(tts, KaiwaTTSService)
    assert tts._speed == pytest.approx(1.0)


def test_build_services_tts_speed_plain_openai_is_native():
    _stt, _llm, tts = build_services(Settings(), tts_speed=1.25)
    assert isinstance(tts, OpenAITTSService)
    # Plain OpenAI-compatible TTS supports speed natively in the request body.
    assert tts._settings.speed == pytest.approx(1.25)


def test_build_services_attaches_tts_text_cleanup():
    _stt, _llm, tts = build_services(Settings())
    # The reply-text cleanup runs as a pipecat text transform on the TTS
    # service: it reaches the synthesizer only, the context keeps the LLM's
    # text as written.
    assert len(tts._text_transforms) == 1
    text_type, _transform = tts._text_transforms[0]
    assert text_type == "*"


async def test_build_services_tts_text_cleanup_follows_settings():
    settings = Settings(parentheses_removal="in")
    _stt, _llm, tts = build_services(settings)
    _text_type, transform = tts._text_transforms[0]
    assert await transform("「裕子（ゆうこ）」", "sentence") == "裕子"


def test_build_services_voice_ref_tts_gets_cleanup_too():
    settings = Settings(tts_module="openai_voice_ref")
    _stt, _llm, tts = build_services(settings)
    assert len(tts._text_transforms) == 1


def test_build_services_phonetics_only_for_japanese():
    _stt, _llm, tts = build_services(Settings(), language="Japanese")
    # The cleanup plus the phoneticization stage.
    assert len(tts._text_transforms) == 2
    _stt, _llm, tts = build_services(Settings(), language="Russian")
    # Non-Japanese sessions keep the pipeline minimal: cleanup only.
    assert len(tts._text_transforms) == 1


async def test_build_services_phonetics_runs_after_cleanup():
    _stt, _llm, tts = build_services(Settings(), language="Japanese")
    # pipecat applies the text transforms in registration order, so the
    # phoneticization stage sees the text the cleanup produced.
    _cleanup_type, cleanup = tts._text_transforms[0]
    _phonetics_type, phonetics = tts._text_transforms[1]
    text = await cleanup("「大阪（おおさか）」は近いです。", "sentence")
    assert text == "おおさかは近いです。"
    assert await phonetics(text, "sentence") == "おおさかはちかいです。"


def test_unknown_module_raises():
    settings = Settings(llm_module="nope")
    with pytest.raises(ValueError, match="Unknown LLM module"):
        build_services(settings)


def test_unimportable_dotted_path_raises():
    settings = Settings(tts_module="does.not.Exist")
    with pytest.raises(ValueError, match="Cannot import service"):
        build_services(settings)


def test_registry_covers_all_stages():
    assert set(SERVICE_REGISTRY) == {"stt", "llm", "tts"}


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:8000/v1", "ws://localhost:8000/v1/realtime"),
        ("https://api.openai.com/v1", "wss://api.openai.com/v1/realtime"),
        ("http://localhost:8000/v1/", "ws://localhost:8000/v1/realtime"),
        ("ws://localhost:8000/v1/realtime", "ws://localhost:8000/v1/realtime"),
    ],
)
def test_to_realtime_url(base_url, expected):
    assert to_realtime_url(base_url) == expected
