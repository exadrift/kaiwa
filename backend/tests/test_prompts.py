"""Tests for the prompt templates: system prompt rendering, the explain command."""

from backend.prompts import explain_prompt, render_system_prompt

TEMPLATE = "You are <name>, a friendly <lang> language tutor. Keep it in <lang>."


def test_fills_lang_and_name():
    rendered = render_system_prompt(TEMPLATE, language="Japanese", name="yuuko")
    assert rendered == "You are yuuko, a friendly Japanese language tutor. Keep it in Japanese."
    assert "<lang>" not in rendered
    assert "<name>" not in rendered


def test_fills_every_occurrence():
    rendered = render_system_prompt("<lang> <lang> <name>", language="Russian", name="phil")
    assert rendered == "Russian Russian phil"


def test_missing_name_keeps_the_tag():
    rendered = render_system_prompt(TEMPLATE, language="Russian")
    assert "<name>" in rendered
    assert "Russian" in rendered


def test_template_without_tags_is_unchanged():
    plain = "A prompt without any placeholders."
    assert render_system_prompt(plain, language="Japanese", name="yuuko") == plain


def test_explain_prompt_wraps_the_message():
    assert explain_prompt("大阪は近いですか。") == (
        'break down "大阪は近いですか。" by sentence and for each sentence, '
        "recite the English translation, followed by the original."
    )
