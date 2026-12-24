"""STT service that pins the transcription response format to ``json``.

LiteLLM's OpenAI-compatible ``/v1/audio/transcriptions`` proxy injects
``response_format="verbose_json"`` into every request that omits the field
(the injected duration is used for cost calculation). Qwen3-ASR servers —
llama.cpp's llama-server, and the llama-swap backend behind LiteLLM — reject
every response format except ``json``:

    litellm.BadRequestError: OpenAIException - Only 'json' response_format
    is supported for transcription

so a transcription request without an explicit format fails against that
stack, even though the model itself transcribes audio just fine.

:class:`KaiwaSTTService` mirrors :meth:`OpenAISTTService._transcribe` but
always sends ``response_format="json"`` — the format every supported backend
accepts (it is also the default on api.openai.com and on llama.cpp), so the
field never has to be inferred. The plain ``json`` response carries only the
transcript text, so the parent's diarization (``diarized_json``) and
probability-metrics (``verbose_json`` / ``include``) request paths are
deliberately not reproduced: configure ``models.stt.module`` as the plain
``openai`` module for backends that need them.
"""

from typing import Any

from openai.types.audio.transcription import Transcription
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.utils.types import assert_given


class KaiwaSTTService(OpenAISTTService):
    """OpenAI-compatible STT service pinned to ``response_format="json"``."""

    async def _transcribe(self, audio: bytes) -> Transcription:
        """Transcribe ``audio``, mirroring :meth:`OpenAISTTService._transcribe`.

        Differences from the parent: ``response_format="json"`` is always
        sent — omitting the field lets LiteLLM inject ``verbose_json``, which
        Qwen3-ASR-family backends reject — and the parent's diarization and
        probability-metrics branches are not reproduced (they require the
        ``diarized_json``/``verbose_json`` formats; see the module docstring).
        Keep the rest in sync with the parent implementation.

        Args:
            audio: The audio bytes to transcribe.

        Returns:
            The transcription response; the caller reads its ``text``.
        """
        assert self._settings.language is not None

        model = assert_given(self._settings.model)
        assert model is not None

        # Build kwargs dict with only set parameters
        kwargs: dict[str, Any] = {
            "file": ("audio.wav", audio, "audio/wav"),
            "model": model,
            "language": self._settings.language,
            # The one deliberate difference from the parent: pin the response
            # format. Omitting it lets LiteLLM inject "verbose_json", which
            # Qwen3-ASR backends reject ("Only 'json' response_format is
            # supported for transcription").
            "response_format": "json",
        }

        if self._settings.prompt is not None:
            kwargs["prompt"] = self._settings.prompt

        if self._settings.temperature is not None:
            kwargs["temperature"] = self._settings.temperature

        if self._settings.keywords:
            kwargs["keywords"] = self._settings.keywords

        return await self._client.audio.transcriptions.create(**kwargs)
