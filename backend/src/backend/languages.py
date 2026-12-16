"""The built-in fallback conversation languages.

The conversation configuration file (``config.yaml`` — see
:mod:`backend.app_config`) is the source of truth for the languages the
backend serves; the values here are the defaults used when the config
file is missing. ``GET /languages`` lists them and ``POST /offer``
accepts one; the choice fills the ``<lang>`` placeholder of the system
prompt (see :mod:`backend.prompts`), while the session's voice clip
fills ``<name>``. To change the served languages, edit ``config.yaml``.
"""

# Languages served when no config file is loaded, in the order the
# frontend lists them.
LANGUAGES: tuple[str, ...] = ("Russian", "Japanese")

# Language of a session whose offer picks none: the app's original focus,
# and the level guidance in the default system prompt is Japanese-oriented.
DEFAULT_LANGUAGE: str = "Japanese"
