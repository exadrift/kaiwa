"""Phoneticization of the LLM's Japanese reply text on its way to the TTS engine.

Japanese text mixes kanji with kana, and a TTS engine given the raw text may
misread a kanji word — or read it in the wrong language entirely. The
phoneticization stage rewrites every kanji word into its dictionary reading
before synthesis, so the engine speaks what the dictionary says:
``大阪は近いですか。`` becomes ``おおさかはちかいですか。``. The reading is
written in hiragana rather than the dictionary's katakana: hiragana is the
script of natural Japanese text, it is the script of the furigana
annotations :mod:`backend.tts_text` resolves, and engines read it more
reliably than all-katakana text — a word the LLM wrote as 安い and one it
wrote as やすい now reach the engine in the same script instead of ヤスイ
and やすい.

The dictionary is `SudachiDict-core` — the core edition of the Sudachi
project's Japanese dictionary (Works Applications, Apache-2.0), a well-known,
actively maintained system dictionary reached through the SudachiPy analyzer.
Sudachi segments the text into dictionary words (longest match wins, so a
compound such as 東京駅 is looked up and read as one word) and every morpheme
that contains a kanji is replaced, greedily and left to right, by its
dictionary reading converted to hiragana. Morphemes without a reading keep
their surface form. Everything else — kana, Latin letters, digits,
punctuation — passes through unchanged (katakana loanwords the LLM wrote
stay katakana). Digits are deliberately left to the TTS engine's own number
reading: a per-word reading of ``3`` is ``さん``, which would misread the
counter ``3月`` (``さんがつ``).

The stage runs as a pipecat ``TextTransform`` on the TTS service, registered
*after* the reply-text cleanup of :mod:`backend.tts_text` — pipecat applies
the transforms in registration order, so phoneticization is the last
processing step before synthesis and sees the text the cleanup produced
(annotations already resolved, quotes already gone). Only sessions whose
language is Japanese get the transform (:func:`backend.services` gates
registration on :func:`is_japanese`); the phoneticized text is logged as soon
as the processing completes, and the processed version is what reaches the
engine. The conversation context keeps the text as the LLM wrote it — only
the synthesizer sees the phoneticized version.
"""

import re

from loguru import logger
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.transforms.text_transform import TextTransform
from sudachipy import Dictionary, tokenizer

# CJK kanji ranges, the same coverage the reply-text cleanup uses for words.
_KANJI_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")

# Katakana ァ–ヶ (U+30A1–U+30F6) convert to hiragana at a fixed offset; the
# long-vowel mark ー and the iteration marks belong to both scripts and pass
# through untouched.
_KATAKANA_START = 0x30A1
_KATAKANA_END = 0x30F6
_KATAKANA_TO_HIRAGANA = 0x60

# Compound-aware segmentation: 東京駅 is one dictionary word, not three.
_SPLIT_MODE = tokenizer.Tokenizer.SplitMode.C

# The Sudachi tokenizer is created once per process and shared by every
# session; the dictionary is memory-mapped, so creating it costs ~25 ms. The
# first Japanese phoneticization pays that cost — and nothing else does.
_tokenizer: tokenizer.Tokenizer | None = None


def is_japanese(language: str) -> bool:
    """Whether a conversation language is Japanese.

    The language name is matched case-insensitively as a substring, so a
    variant such as ``"Japanese (casual)"`` counts as Japanese while
    ``"Russian"`` does not.
    """
    return "japanese" in language.lower()


def _get_tokenizer() -> tokenizer.Tokenizer:
    """Return the shared Sudachi tokenizer, creating it on first use."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Dictionary().create()
        logger.info("Japanese phoneticization dictionary loaded (SudachiDict-core)")
    return _tokenizer


def _to_hiragana(text: str) -> str:
    """Rewrite katakana letters into their hiragana equivalents.

    Dictionary readings come from Sudachi in katakana; the engine reads the
    hiragana form more reliably (see the module docstring). Characters
    outside the katakana letter range — ー, ・, Latin letters, digits — pass
    through unchanged.
    """
    return "".join(
        chr(ord(ch) - _KATAKANA_TO_HIRAGANA)
        if _KATAKANA_START <= ord(ch) <= _KATAKANA_END
        else ch
        for ch in text
    )


def phoneticize_japanese(text: str) -> str:
    """Rewrite ``text`` so every kanji word is spoken as its dictionary reading.

    Greedy left-to-right dictionary substitution driven by Sudachi's
    analyzer: the text is segmented into dictionary words — the longest match
    wins, so compounds like 東京駅 are read as one word — and each morpheme
    containing a kanji is replaced by its dictionary reading, in hiragana. Morphemes
    without a reading (rare, e.g. some proper nouns) keep their surface form.
    Everything else passes through unchanged; digits are left to the TTS
    engine's own number reading (see the module docstring).

    Args:
        text: The reply text as produced by the earlier TTS text stages.

    Returns:
        The text to synthesize.
    """
    pieces: list[str] = []
    for morpheme in _get_tokenizer().tokenize(text, _SPLIT_MODE):
        surface = morpheme.surface()
        if _KANJI_RE.search(surface):
            reading = morpheme.reading_form()
            pieces.append(_to_hiragana(reading) if reading else surface)
        else:
            pieces.append(surface)
    return "".join(pieces)


def phonetics_transformer(trace_label: str = "") -> TextTransform:
    """Build a pipecat text transform that phoneticizes Japanese reply text.

    Register the result on a TTS service (``add_text_transformer``) *after*
    the :mod:`backend.tts_text` cleanup transform so it runs on the text the
    cleanup produced — the last processing step before synthesis. The caller
    registers it only for Japanese sessions (see :func:`is_japanese`); the
    transform phoneticizes the aggregated reply text, logs the result as soon
    as the processing completes, and hands the processed version to the TTS
    engine.

    Args:
        trace_label: Prefix for the log line (the session's ``[<pc_id>]``
            tag), matching the reply-path trace of :mod:`backend.latency_log`.

    Returns:
        An async ``(text, text_type) -> text`` transform.
    """

    async def transform(text: str, text_type: str | TextType) -> str:
        phoneticized = phoneticize_japanese(text)
        logger.info(f"{trace_label}Phoneticized reply text: {phoneticized!r}")
        return phoneticized

    return transform
