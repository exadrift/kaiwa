# 0.1.0
- initial release
- full-screen chat view (`ChatView.svelte`): live transcript over the
  session's WebSocket — one bubble per turn, with the debug toggle
  highlighting the LLM/filtered/reading sections inside it — with a context
  meter, autoscroll with jump-to-latest, bounded reconnects (history replay
  deduped by `seq`) and an End button