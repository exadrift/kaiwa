"""Rendering the prompt templates (system prompt, hello prompt, scenarios).

The system prompt (the ``systemPrompt`` key of the conversation config —
see :mod:`backend.app_config`) and the hello prompt
(:data:`backend.config.DEFAULT_HELLO_PROMPT` / the ``HELLO_PROMPT``
setting) are templates: ``<lang>`` marks where the conversation language
goes and ``<name>`` where the session's voice name goes. A selected
scenario's ``value`` is appended to the system prompt template *before*
rendering, so its text can use the same tags. Every session renders its
templates with its own choices before they enter the LLM context, so one
template serves every language and voice.
"""


def render_system_prompt(template: str, *, language: str, name: str | None = None) -> str:
    """Fill the ``<lang>``/``<name>`` placeholders of a prompt template.

    ``<lang>`` is replaced everywhere it occurs with the conversation
    language. ``<name>`` is only replaced when ``name`` is given — when no
    voice clip could be resolved for the session the template keeps the
    literal tag.
    """
    prompt = template.replace("<lang>", language)
    if name is not None:
        prompt = prompt.replace("<name>", name)
    return prompt
