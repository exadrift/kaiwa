"""Tests for backend.phonetics: Japanese phoneticization before synthesis.

The stage rewrites every kanji word of a Japanese reply into its dictionary
reading (SudachiDict-core), in hiragana, right before the text reaches the
TTS engine, and logs the phoneticized version as soon as the processing
completes. These tests pin the dictionary lookups, the script conversion,
the pass-through of non-kanji text, the language detection, and the
transform's log line.
"""

import pytest
from loguru import logger

from backend.phonetics import is_japanese, phoneticize_japanese, phonetics_transformer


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


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("Japanese", True),
        ("japanese", True),
        ("JAPANESE", True),
        ("Japanese (casual)", True),
        ("Russian", False),
        ("English", False),
        ("", False),
    ],
)
def test_is_japanese(language, expected):
    assert is_japanese(language) is expected


def test_kanji_words_become_their_dictionary_readings():
    # Readings come out in hiragana, not the dictionary's katakana: the engine
    # reads one script for every word, whichever form the LLM wrote.
    assert phoneticize_japanese("大阪は近いですか。") == "おおさかはちかいですか。"
    assert phoneticize_japanese("裕子は大阪在住です。") == "ゆうこはおおさかざいじゅうです。"


def test_compounds_are_read_as_one_word():
    # 東京駅 is a single dictionary entry: the longest match wins.
    assert phoneticize_japanese("東京駅で会いましょう。") == "とうきょうえきであいましょう。"


def test_non_kanji_text_passes_through():
    text = "こんにちは、東京へようこそ。"
    assert phoneticize_japanese(text) == "こんにちは、とうきょうへようこそ。"
    assert phoneticize_japanese("Hello, world!") == "Hello, world!"
    assert phoneticize_japanese("") == ""


def test_katakana_loanwords_pass_through_unchanged():
    # Only dictionary readings are converted: katakana the LLM wrote itself
    # (loanwords, long-vowel mark ー included) is not a reading and stays.
    assert (
        phoneticize_japanese("コーヒーを飲んで、ケーキを食べる。")
        == "コーヒーをのんで、ケーキをたべる。"
    )


def test_digits_are_left_to_the_tts_engine():
    # A per-word reading of 3 is さん, which would misread the counter 3月
    # (さんがつ): digits keep their surface form for the engine to read.
    assert phoneticize_japanese("3月5日") == "3がつ5か"


async def test_transform_phoneticizes_and_logs(lines):
    transform = phonetics_transformer("[abc] ")
    result = await transform("大阪は近いですか。", "sentence")
    assert result == "おおさかはちかいですか。"
    # The phoneticized version is logged as soon as processing completes.
    assert lines == ["[abc] Phoneticized reply text: 'おおさかはちかいですか。'"]
