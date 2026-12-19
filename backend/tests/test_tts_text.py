"""Tests for backend.tts_text."""

import pytest

from backend.tts_text import (
    REMOVAL_BEFORE,
    REMOVAL_IN,
    clean_tts_text,
    tts_text_transformer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Real-world furigana annotations, "before" mode: the reading in the
        # parentheses replaces the annotated word.
        ("裕子（ゆうこ）", "ゆうこ"),
        ("「児島（こじま）」", "こじま"),
        ("島波海道（しまなみかいどう）", "しまなみかいどう"),
        # The parenthesized content need not be a reading — it simply takes
        # the word's place.
        ("備後ふじ（備後富士）", "備後富士"),
        # Half-width parentheses, optionally preceded by a space.
        ("岡山 (おかやま)", "おかやま"),
        # The annotated word follows a particle: only the word is replaced,
        # the text in front of it stays.
        ("私の名前（なまえ）は裕子です", "私のなまえは裕子です"),
        ("本日の報告（ほうこく）", "本日のほうこく"),
        # Several annotations in one reply.
        ("東京（とうきょう）は都会（とかい）です", "とうきょうはとかいです"),
        # An annotation after a quoted word: the quotes are dropped first, so
        # the word is still glued to the parentheses.
        ("「東京」（とうきょう）", "とうきょう"),
        # Non-Japanese words work the same way.
        ("Tokyo（とうきょう）", "とうきょう"),
    ],
)
def test_clean_before_replaces_word_with_reading(text, expected):
    assert clean_tts_text(text, REMOVAL_BEFORE) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("裕子（ゆうこ）", "裕子"),
        ("「児島（こじま）」", "児島"),
        ("島波海道（しまなみかいどう）", "島波海道"),
        ("備後ふじ（備後富士）", "備後ふじ"),
        ("岡山 (おかやま) です", "岡山 です"),
        # "in" keeps the whole word in front of the parentheses, particles
        # included.
        ("私の名前（なまえ）は裕子です", "私の名前は裕子です"),
    ],
)
def test_clean_in_keeps_word_and_drops_reading(text, expected):
    assert clean_tts_text(text, REMOVAL_IN) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Quotation characters are always dropped, with or without annotations.
        ("「こんにちは」", "こんにちは"),
        ("『テスト』", "テスト"),
        ("\u201cquoted\u201d", "quoted"),
        # Single quotes are apostrophes in English and must survive.
        ("don't", "don't"),
        # Nothing to clean: unchanged.
        ("こんにちは、世界！", "こんにちは、世界！"),
        ("", ""),
    ],
)
def test_quotes_always_dropped(text, expected):
    assert clean_tts_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Emoji are stripped; the words and punctuation around them stay.
        ("こんにちは😊", "こんにちは"),
        ("会える🎉！", "会える！"),
        ("Nice work!👍", "Nice work!"),
        # Multi-codepoint emoji come out whole: ZWJ sequences, skin-tone
        # modifiers, flags, keycap overlays.
        ("一家族👨‍👩‍👧", "一家族"),
        ("👍🏽", ""),
        ("🇯🇵", ""),
        ("1️⃣番目", "1番目"),
        # Markdown markup is stripped: emphasis, headings, code spans.
        ("**重要**な言葉", "重要な言葉"),
        ("*イタリック*", "イタリック"),
        ("## 語彙", " 語彙"),
        ("`kanji`", "kanji"),
        ("_emphasis_", "emphasis"),
        # Junk and markup mixed in one reply.
        ("こんにちは😊**世界**🌍", "こんにちは世界"),
        # A wholly non-verbal turn cleans up to nothing (the chat bus then
        # emits no event at all).
        ("😊🎉✨", ""),
    ],
)
def test_nonverbal_characters_stripped(text, expected):
    assert clean_tts_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Regular punctuation, numbers and letters survive untouched.
        ("こんにちは、世界！123abc", "こんにちは、世界！123abc"),
        ("don't stop — 3〜5個です", "don't stop — 3〜5個です"),
        ("○×問題に答えましょう", "○×問題に答えましょう"),
        ("20度なら大丈夫です", "20度なら大丈夫です"),
        ("1+1=2、3-4、5%です", "1+1=2、3-4、5%です"),
        # The middle dot and the wave dash are punctuation, not emoji.
        ("語彙・文法・発音", "語彙・文法・発音"),
    ],
)
def test_speakable_characters_kept(text, expected):
    assert clean_tts_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Markup between a word and its parentheses must not block the
        # annotation from resolving.
        ("**岡山（おかやま）**です", "おかやまです"),
        ("「岡山（おかやま）」😊", "おかやま"),
    ],
)
def test_markup_around_annotations(text, expected):
    assert clean_tts_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # An empty annotation carries no reading: the word stays.
        ("岡山（）", "岡山"),
        # Unclosed parentheses are left alone — nothing well-defined to resolve.
        ("岡山（おかやま", "岡山（おかやま"),
        # A stray annotation with no word in front of it: the content is
        # spoken as is.
        ("。（おかやま）", "。おかやま"),
    ],
)
def test_annotation_edge_cases(text, expected):
    assert clean_tts_text(text, REMOVAL_BEFORE) == expected


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="Unknown parenthesis removal mode"):
        clean_tts_text("テキスト", "sideways")


async def test_transformer_cleans_text_for_the_synthesizer():
    before = tts_text_transformer(REMOVAL_BEFORE)
    assert await before("裕子（ゆうこ）", "sentence") == "ゆうこ"
    assert await before("こんにちは😊**世界**", "sentence") == "こんにちは世界"
    inside = tts_text_transformer(REMOVAL_IN)
    assert await inside("「裕子（ゆうこ）」", "sentence") == "裕子"
