"""The languages a conversation can be held in.

The frontend lists them via ``GET /languages`` and sends the picked one with
``POST /offer``; the choice fills the ``<lang>`` placeholder of the system
prompt (see :mod:`backend.prompts`), while the session's voice clip fills
``<name>``. Adding a language is a one-line change here — the prompt
template takes care of the rest.
"""

# Languages served today, in the order the frontend lists them.
LANGUAGES: tuple[str, ...] = ("Russian", "Japanese")

# Language of a session whose offer picks none: the app's original focus,
# and the level guidance (N4) in DEFAULT_SYSTEM_PROMPT is Japanese-oriented.
DEFAULT_LANGUAGE: str = "Japanese"


def is_supported(language: str) -> bool:
    """Whether ``language`` is one of the served languages (exact match)."""
    return language in LANGUAGES
