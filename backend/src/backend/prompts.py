"""Rendering the prompt templates (system prompt, hello prompt, levels, scenarios).

The system prompt (the ``systemPrompt`` key of the conversation config —
see :mod:`backend.app_config`) and the hello prompt
(:data:`backend.config.DEFAULT_HELLO_PROMPT` / the ``HELLO_PROMPT``
setting) are templates: ``<lang>`` marks where the conversation language
goes and ``<name>`` where the session's voice name goes. A selected
level's and scenario's ``values`` are appended to the system prompt
template *before* rendering (level first), so their text can use the same
tags. Every session renders its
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


def explain_prompt(message: str) -> str:
    """Build the instruction the chat view's explain button asks the tutor with.

    The learner taps explain on one of the tutor's bubbles: the bubble's
    filtered text (what the TTS engine was handed) is wrapped into this
    template and fed to the conversational LLM as a user message — the same
    mechanism as the session's hello prompt (see
    :func:`backend.session.build_session`). The explanation is generated
    like any other reply, so it flows back out through the TTS engine's
    transforms and reaches the chat view as a new assistant event.
    """
    # The order is scoped per sentence on purpose: phrased globally ("first
    # give the translation, then the original") the model emits all the
    # translations, then all the originals, in a block.
    return (
        f'break down "{message}" by sentence and for each sentence, '
        "recite the English translation, followed by the original."
    )
