# 0.1.0
- initial release
- per-session chat transcript events (`chat_events.py`) streamed over
  `WS /ws/{pc_id}`: final STT transcripts and assistant turns carrying
  their `text`/`filtered`/`reading` variants — retained-history replay
  with monotonic `seq` stamps for reconnect dedup, `{"type": "end"}` to
  end the session and close code 4404 for unknown sessions
- non-verbal-character stripping in the TTS text cleanup (`tts_text.py`):
  emoji, emoji selectors/joiners, and markdown markup (`*`, `#`, backtick,
  `_`) are removed before synthesis — letters, numbers and regular
  punctuation pass through