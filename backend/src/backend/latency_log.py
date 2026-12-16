"""Timestamped console trace of the reply path: STT -> LLM -> TTS.

Reply latency is only diagnosable if every hand-off is timestamped. This
module logs the events of a conversation turn as they cross the pipecat
stage boundaries, via loguru — whose default sink stamps every line with
millisecond precision, so each line below carries its timestamp:

1. ``STT message received`` — the STT service pushed its final transcript.
2. ``Prompt passed to LLM`` — the user aggregator handed the conversation
   context to the LLM service (an ``LLMContextFrame``); the utterance that
   triggered it is quoted from the ``LLMContextUserTurnFrame`` broadcast
   moments earlier.
3. ``Response received from LLM (first token)`` — the LLM service pushed
   its first text token (time-to-first-token, the dominant latency term).
4. ``Prompt passed to TTS`` — a sentence reached synthesis; logged inside
   :meth:`backend.tts.KaiwaTTSService.run_tts`, because the per-sentence
   text only exists there.
5. ``Speech received from TTS`` — the first audio of that utterance was
   yielded to the pipeline, also inside ``run_tts``.

Events 1–3 are pipecat event handlers (``on_after_push_frame`` /
``on_before_process_frame``) registered on the existing services, so no
extra pipeline stage is inserted and the trace does not perturb the latency
it measures. Every line carries the session label (``[<pc_id>]``) and the
event name, so the console can be followed with e.g.::

    <process output> | grep --line-buffered -E 'STT message|passed to|received from'
"""

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.services.llm_service import LLMService
from pipecat.services.stt_service import STTService


class PipelineTracer:
    """Logs one session's STT -> LLM events as frames cross the services.

    The state is per-turn bookkeeping only: the user utterance broadcast just
    before the current inference (so the "Prompt passed to LLM" line can
    quote it), and whether the first token of the current LLM response has
    been logged. One tracer lives per session; the services hold it through
    the registered handlers.
    """

    def __init__(self, label: str = "") -> None:
        """Build a tracer whose lines are prefixed with ``label``.

        Args:
            label: Session tag prefixing every line (e.g. ``"[abc123] "``);
                empty for a single unlabeled session.
        """
        self._label = label
        self._pending_user_text: str | None = None
        self._first_token_logged = False

    def _log(self, message: str) -> None:
        logger.info(f"{self._label}{message}")

    async def on_stt_push(self, _service: STTService, frame: Frame) -> None:
        """Log event 1: the STT service pushed a final transcript downstream.

        Interim (partial) transcripts are ignored — the final one is the
        moment the turn's text is complete and the reply path starts.
        """
        if isinstance(frame, TranscriptionFrame):
            self._log(f"STT message received: {frame.text!r}")

    async def on_llm_input(self, _service: LLMService, frame: Frame) -> None:
        """Log event 2: the pipeline handed the conversation to the LLM.

        The user aggregator broadcasts an ``LLMContextUserTurnFrame`` (the
        user's aggregated utterance) right before pushing the
        ``LLMContextFrame`` that triggers inference; the utterance is quoted
        with that line. Inference without a preceding user turn (the greeting,
        a summarization run) is logged as an internal prompt.
        """
        if isinstance(frame, LLMContextUserTurnFrame):
            self._pending_user_text = frame.text
        elif isinstance(frame, LLMContextFrame):
            text = self._pending_user_text
            self._pending_user_text = None
            mark = " (speculative)" if frame.speculation else ""
            if text is None:
                self._log(f"Prompt passed to LLM{mark} (internal prompt)")
            else:
                self._log(f"Prompt passed to LLM{mark}: {text!r}")

    async def on_llm_push(self, _service: LLMService, frame: Frame) -> None:
        """Log event 3: the first text token of an LLM response was pushed.

        One line per response: the flag resets when a response starts or
        ends, so an interrupted reply (which may end without an end frame)
        does not suppress the next response's line.
        """
        if isinstance(frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame)):
            self._first_token_logged = False
            return
        if isinstance(frame, LLMTextFrame) and not self._first_token_logged:
            self._first_token_logged = True
            self._log(f"Response received from LLM (first token): {frame.text!r}")


def attach_pipeline_tracing(stt: STTService, llm: LLMService, *, label: str = "") -> PipelineTracer:
    """Register the reply-path trace on one session's STT and LLM services.

    Events 4–5 (``Prompt passed to TTS`` / ``Speech received from TTS``) are
    logged inside :meth:`backend.tts.KaiwaTTSService.run_tts` instead — the
    per-sentence synthesis text and first-audio moment only exist there — and
    take the same ``label`` via the service's ``trace_label`` parameter.

    Args:
        stt: The session's speech-to-text service.
        llm: The session's conversation model service.
        label: Session tag prefixing every traced line.

    Returns:
        The tracer (the services hold it through the handlers regardless).
    """
    tracer = PipelineTracer(label)
    stt.add_event_handler("on_after_push_frame", tracer.on_stt_push)
    llm.add_event_handler("on_before_process_frame", tracer.on_llm_input)
    llm.add_event_handler("on_after_push_frame", tracer.on_llm_push)
    return tracer
