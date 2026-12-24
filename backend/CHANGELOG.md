# 0.1.0
- initial release
- optional TTS-stage base URL override (`TTS_BASE_URL`): point the TTS
  stage at a proxy pass-through route (e.g. LiteLLM's `/voice-ref`
  `pass_through_endpoints` entry) that forwards the synthesis body
  unchanged, so the `speaker_ref_b64` voice-clone field reaches the
  Qwen3-TTS engine instead of being dropped by LiteLLM's native
  `/audio/speech` route; the readiness TTS probe and the startup
  pipeline-models log line follow the same URL
- per-session chat transcript events (`chat_events.py`) streamed over
  `WS /ws/{pc_id}`: final STT transcripts and assistant turns carrying
  their `text`/`filtered`/`reading` variants — retained-history replay
  with monotonic `seq` stamps for reconnect dedup, `{"type": "end"}` to
  end the session and close code 4404 for unknown sessions
- non-verbal-character stripping in the TTS text cleanup (`tts_text.py`):
  emoji, emoji selectors/joiners, and markdown markup (`*`, `#`, backtick,
  `_`) are removed before synthesis — letters, numbers and regular
  punctuation pass through