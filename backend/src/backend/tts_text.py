"""Cleanup of the LLM's reply text on its way to the TTS engine.

Japanese replies carry two things a speech engine does not need:

- **Furigana annotations** — a parenthesized reading after a word, e.g.
  ``岡山（おかやま）`` or ``「児島（こじま）」``. A TTS engine given the raw
  text reads both the word and the reading, saying every annotated name
  twice.
- **Quotation marks** — ``「`` ``」`` ``『`` ``』`` and double quotes carry no
  sound and are always dropped.

Whatever the language, replies also carry **non-verbal characters** a speech
engine cannot vocalize: emoji, and the markdown markup models emit for
emphasis and structure — bold/italic asterisks, heading hashes, code
backticks, underscore emphasis. Engines read some of that markup aloud by
name ("asterisk", "backtick"), so it is stripped before anything else;
regular punctuation, letters, and numbers pass through untouched.

How a parenthesized annotation is resolved is the ``PARENTHESES_REMOVAL``
setting (see :mod:`backend.config`):

- ``"before"`` (default): the word in front of the annotation is replaced by
  the annotation's content — ``岡山（おかやま）`` is spoken as ``おかやま``.
- ``"in"``: the word is kept and the annotation is dropped — ``岡山``.

The cleanup is registered as a pipecat ``TextTransform`` on the TTS service
(:func:`tts_text_transformer`): pipecat applies it to the aggregated reply
text just before synthesis, so a parenthesized section that arrives across
several streaming chunks is still resolved, and the conversation context
keeps the text exactly as the LLM wrote it — only the synthesizer sees the
cleaned version.
"""

import re

from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.transforms.text_transform import TextTransform

# ``PARENTHESES_REMOVAL`` values.
REMOVAL_BEFORE = "before"
REMOVAL_IN = "in"
REMOVAL_MODES: tuple[str, ...] = (REMOVAL_BEFORE, REMOVAL_IN)

# Characters a speech engine cannot vocalize, stripped before anything else:
#
# - emoji — the pictograph and symbol blocks below, plus the invisible glue
#   of multi-codepoint emoji (variation selectors, the zero-width joiner,
#   combining keycaps) and the byte-order mark models occasionally emit;
# - markdown markup — asterisk emphasis, heading hashes, code backticks,
#   underscore emphasis: engines read some of it aloud by name ("asterisk",
#   "backtick").
#
# Everything speakable passes through: letters, numbers, regular
# punctuation, kana, kanji, the long-vowel mark, the middle dot ・, and
# geometric marks like the ○ of an ○× exercise.
_NONVERBAL_RE = re.compile(
    "["
    # Mahjong/playing cards, enclosed alphanumerics and CJK buttons, and the
    # regional-indicator pairs flags are built from.
    "\U0001f000-\U0001f2ff"
    # Pictographs: weather, animals, food, buildings, transport — plus the
    # skin-tone modifiers that dress them up.
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f680-\U0001f6ff"  # transport & map symbols
    "\U0001f700-\U0001f7ff"  # alchemical & extended geometric shapes: colored circles & squares
    "\U0001f900-\U0001f9ff"  # supplemental symbols & pictographs
    "\U0001fa00-\U0001faff"  # chess symbols & pictographs extended-A
    "\u200d"  # zero-width joiner — glues emoji sequences together
    "\u203c\u2049\u2139\u3030\u303d\u3297\u3299"  # emoji-default symbols
    "\u20e0-\u20e3"  # combining keycaps (the keycap-digit overlays)
    "\u2300-\u23ff"  # miscellaneous technical: clocks & watches, media controls
    "\u2600-\u26ff"  # miscellaneous symbols: sun, smiley, suits, note, gear
    "\u2700-\u27bf"  # dingbats: check marks, sparkles, hearts, arrows
    "\u2b00-\u2bff"  # arrows & symbols: star, up/down/left arrows
    "\ufe00-\ufe0f"  # variation selectors (emoji/text presentation)
    "\ufeff"  # byte-order mark / zero-width no-break space
    # Markdown markup: *emphasis*, # headings, `code`, _emphasis_.
    "*`#_"
    "]"
)

# Quotation characters that carry no sound: always dropped. Single quotes are
# deliberately absent — in English they are apostrophes ("don't"), not quotes.
_QUOTE_RE = re.compile(r"[「」『』“”\"]")

# Characters a word is made of: kana, kanji, the iteration mark 々, the middle
# dot ・, half-width katakana, plus ASCII letters and digits.
_WORD = r"0-9A-Za-z\u3005\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uFF66-\uFF9F"

# A parenthesized annotation: （...） or (...), content free of any bracket.
# ``word`` captures the run of word characters glued in front of the opening
# bracket (possibly empty), with at most one space between the two. Japanese
# writes without spaces, so the run can reach further back than the annotated
# word itself — see ``_PARTICLES`` below.
_ANNOTATION_RE = re.compile(f"(?P<word>[{_WORD}]*)\\s?[（(](?P<content>[^（）()]*)[）)]")

# Single-character particles. An annotation attaches to the word right in
# front of it, but the captured run can start earlier in the sentence:
# 「私の名前（なまえ）」 captures 「私の名前」. Splitting the run at its last
# particle recovers the annotated word — 「名前」 — and keeps the text in
# front of it — 「私の」 — intact.
_PARTICLES = "のはがをにへとでもやかで"


def clean_tts_text(text: str, mode: str = REMOVAL_BEFORE) -> str:
    """Rewrite ``text`` for the TTS engine: strip non-verbal characters, drop
    quotes, resolve annotations.

    Emoji and markdown markup (asterisks, heading hashes, code backticks,
    underscore emphasis) are stripped first — a speech engine cannot vocalize
    them and often reads the markup aloud by name. Quotation characters are
    then removed, and parenthesized annotations are resolved according to
    ``mode``; unclosed or nested parentheses are left alone (there is nothing
    well-defined to resolve).

    Args:
        text: The reply text as the LLM wrote it.
        mode: ``"before"`` replaces the word in front of the annotation with
            the annotation's content (``岡山（おかやま）`` → ``おかやま``);
            ``"in"`` keeps the word and drops the annotation (→ ``岡山``).

    Returns:
        The text to synthesize.

    Raises:
        ValueError: ``mode`` is not one of :data:`REMOVAL_MODES`.
    """
    if mode not in REMOVAL_MODES:
        msg = (
            f"Unknown parenthesis removal mode {mode!r} "
            f"(expected one of {', '.join(REMOVAL_MODES)})"
        )
        raise ValueError(msg)

    # Non-verbal characters go first: emoji or markdown between a word and
    # its parentheses would otherwise keep the annotation from resolving.
    text = _NONVERBAL_RE.sub("", text)
    # Quotes too: 「東京」（とうきょう） only becomes resolvable once the
    # quotation mark between the word and the parentheses is gone.
    text = _QUOTE_RE.sub("", text)
    if mode == REMOVAL_IN:
        return _ANNOTATION_RE.sub(lambda m: m.group("word"), text)

    def _speak_the_reading(m: re.Match[str]) -> str:
        word, content = m.group("word"), m.group("content")
        if not content.strip():
            # An empty annotation carries no reading: keep the word.
            return word
        # Replace the annotated word — the run after its last particle — not
        # the text in front of it.
        cut = max((i for i, ch in enumerate(word) if ch in _PARTICLES), default=-1)
        return (word[: cut + 1] if cut >= 0 else "") + content

    return _ANNOTATION_RE.sub(_speak_the_reading, text)


def tts_text_transformer(mode: str) -> TextTransform:
    """Build a pipecat text transform that cleans reply text for the TTS engine.

    Register the result on a TTS service (``add_text_transformer``): pipecat
    applies it to the aggregated text right before synthesis, so only the
    speech is affected and the conversation context keeps the LLM's text.

    Args:
        mode: One of :data:`REMOVAL_MODES`, passed to :func:`clean_tts_text`.

    Returns:
        An async ``(text, text_type) -> text`` transform.
    """

    async def transform(text: str, text_type: str | TextType) -> str:
        return clean_tts_text(text, mode)

    return transform
