<script>
  /**
   * Full-screen conversation transcript.
   *
   * Mounts in place of the setup card while a session is connected. The
   * transcript arrives over a WebSocket side channel (`/ws/{pc_id}`) that
   * streams the backend's chat events: one per final STT transcript (the
   * learner's words) and one per assistant turn. An assistant message
   * carries three keys — `text` (the reply as the LLM wrote it), `filtered`
   * (the text the TTS engine is handed) and `reading` (the phoneticized
   * Japanese reading) — so the client can show all of them without another
   * round trip.
   *
   * While the LLM generates a reply it is streamed token by token:
   * `assistant_delta` events (cumulative `text` snapshot) grow a provisional
   * bubble with a caret, so the words appear as they are produced — long
   * before the TTS engine speaks them. The final `assistant` event replaces
   * that provisional bubble in place (adding the three text variants), and
   * `assistant_cancelled` finalizes it with whatever was streamed when an
   * interruption cut the reply short.
   *
   * Each turn is a single bubble: the plain `text` by default, and with the
   * debug toggle on, the three variants highlighted as sections inside that
   * one bubble (LLM / TTS / よみ), so comparing what the model said with
   * what the engine speaks stays purely client-side.
   *
   * Every assistant bubble carries two actions: replay (`speak`) sends the
   * bubble's `reading` text back over the socket for the backend to say it
   * again — audio only, no new transcript event — and explain (`explain`)
   * sends the `filtered` text and the tutor answers what it means, in
   * English, as a new turn.
   *
   * The socket survives transient backend hiccups with a bounded number of
   * reconnects — the bus replays its retained history and the `seq` stamps
   * keep already-rendered events from appearing twice. Close code 4404
   * (session unknown) is final: the conversation is over, so hand back to
   * the setup card instead of retrying.
   */
  import { onDestroy } from 'svelte';

  let {
    pcId,
    backendUrl,
    contextUsage = null,
    greetingDone = false,
    error = '',
    onend,
  } = $props();

  /**
   * @typedef {Object} ChatMessage
   * @property {number} id — client-side key for the keyed each block.
   * @property {'user' | 'assistant'} role
   * @property {string} [text] — user events: the final STT transcript;
   *   assistant events: the reply as the LLM wrote it.
   * @property {string} [filtered] — assistant events: what the TTS engine gets.
   * @property {string} [reading] — assistant events: the Japanese reading.
   * @property {boolean} [interrupted] — assistant events: turn was cut short.
   * @property {boolean} [streaming] — provisional bubble still growing:
   *   shown with a caret and without the action buttons; the final event
   *   replaces it in place.
   * @property {boolean} [provisional] — bubble grew from `assistant_delta`
   *   events: the final `assistant` event replaces it in place (even after
   *   `assistant_cancelled` finalized it) instead of appending a duplicate.
   */

  /** @type {ChatMessage[]} */
  let messages = $state([]);
  /** Debug mode highlights the three text variants inside one bubble. */
  let debug = $state(false);
  /** Section toggles (only visible while debug mode is on). */
  let showFiltered = $state(true);
  let showReading = $state(true);
  /** True while the reader sits at (or near) the bottom of the transcript. */
  let atBottom = $state(true);
  /** True between a dropped socket and its reconnect (or the final give-up). */
  let linkDown = $state(false);

  /** @type {HTMLElement | undefined} */
  let scrollEl = $state(undefined);

  const RECONNECT_DELAY_MS = 1500;
  const MAX_RECONNECT_ATTEMPTS = 5;
  /** Distance from the bottom (px) that still counts as "at the bottom". */
  const BOTTOM_THRESHOLD_PX = 60;

  /** @type {WebSocket | null} */
  let socket = null;
  let reconnectTimer = null;
  let reconnectAttempts = 0;
  /** Set once this side is done with the session (End pressed, 4404, or unmount). */
  let finished = false;
  /** Highest seq rendered so far; replayed events at or below it are skipped. */
  let lastSeq = -1;
  let nextId = 0;

  /** Bar fill 0–100: the history size relative to the summarization point. */
  const contextPercent = $derived.by(() => {
    const fraction = contextUsage?.fraction;
    if (typeof fraction !== 'number') return 0;
    return Math.min(100, Math.max(0, Math.round(fraction * 100)));
  });

  /** Human-readable token count for the meter caption. */
  function formatTokens(n) {
    if (typeof n !== 'number') return '?';
    return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
  }

  function wsUrl() {
    const base = backendUrl.replace(/\/+$/, '').replace(/^http/, 'ws');
    return `${base}/ws/${encodeURIComponent(pcId)}`;
  }

  function scheduleReconnect() {
    if (finished) return;
    if (reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
      // The backend is not coming back (or the session is gone for good):
      // hand back to the setup card instead of spinning forever.
      finished = true;
      onend?.();
      return;
    }
    reconnectAttempts += 1;
    linkDown = true;
    reconnectTimer = setTimeout(connect, RECONNECT_DELAY_MS);
  }

  function connect() {
    if (finished) return;
    try {
      socket = new WebSocket(wsUrl());
    } catch {
      // A malformed URL should not happen, but a synchronous failure must
      // not take the view down either.
      socket = null;
      scheduleReconnect();
      return;
    }
    socket.onopen = () => {
      reconnectAttempts = 0;
      linkDown = false;
    };
    socket.onmessage = (event) => {
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return; // Never let a malformed frame take the view down.
      }
      handleEvent(payload);
    };
    socket.onclose = (event) => {
      socket = null;
      if (finished) return;
      if (event.code === 4404) {
        // The backend no longer knows this session — it ended or the server
        // restarted. There is nothing to reconnect to.
        finished = true;
        onend?.();
        return;
      }
      scheduleReconnect();
    };
  }
  function handleEvent(payload) {
    if (payload === null || typeof payload !== 'object') return;
    // A reconnect replays the bus history from the start: skip anything
    // already rendered instead of showing it twice.
    if (typeof payload.seq === 'number') {
      if (payload.seq <= lastSeq) return;
      lastSeq = payload.seq;
    }
    const last = messages[messages.length - 1];
    if (payload.type === 'user') {
      messages = [...messages, { id: nextId++, role: 'user', text: payload.text ?? '' }];
    } else if (payload.type === 'assistant_delta') {
      // The reply is streaming: grow the provisional bubble in place — the
      // cumulative `text` is authoritative, so a replayed delta is simply
      // idempotent — or open one when the previous turn already closed.
      if (last?.provisional) {
        last.text = payload.text ?? '';
        last.streaming = true;
      } else {
        messages = [
          ...messages,
          {
            id: nextId++,
            role: 'assistant',
            text: payload.text ?? '',
            streaming: true,
            provisional: true,
          },
        ];
      }
    } else if (payload.type === 'assistant_cancelled') {
      // An interruption cut the reply short: finalize the provisional bubble
      // with what was streamed. The final assistant event (the turn stopping
      // as interrupted) still follows and replaces it in place.
      if (last?.provisional) {
        last.streaming = false;
        last.interrupted = true;
        if (payload.text) last.text = payload.text;
      }
    } else if (payload.type === 'assistant') {
      // One message per turn: the three text variants ride in a single
      // bubble — highlighted as sections while debug mode is on.
      const final = {
        text: payload.text ?? '',
        filtered: payload.filtered ?? '',
        reading: payload.reading ?? '',
        interrupted: payload.interrupted === true,
      };
      if (last?.provisional) {
        // Supersede the provisional bubble in place — same id, so no
        // duplicate — adding the variants the streamed deltas never carried.
        last.text = final.text;
        last.filtered = final.filtered;
        last.reading = final.reading;
        last.interrupted = final.interrupted;
        last.streaming = false;
        last.provisional = false;
      } else {
        messages = [...messages, { id: nextId++, role: 'assistant', ...final }];
      }
    }
    // {"type": "ended"} is the server's confirmation of our own end request;
    // the view is on its way out either way.
  }

  function onScroll() {
    if (!scrollEl) return;
    const distance = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
    atBottom = distance < BOTTOM_THRESHOLD_PX;
  }

  function jumpToLatest() {
    atBottom = true;
    if (scrollEl) scrollEl.scrollTop = scrollEl.scrollHeight;
  }

  /** Ask the backend to end the session, then hand back to the setup card. */
  function endConversation() {
    if (finished) return;
    finished = true;
    try {
      socket?.send(JSON.stringify({ type: 'end' }));
    } catch {
      // The socket may already be gone; closing the peer connection ends the
      // backend session either way.
    }
    onend?.();
  }

  /**
   * Send a command to the backend over the transcript socket. `speak`
   * replays a bubble (the backend feeds its text straight to the TTS
   * engine, audio only); `explain` asks the tutor what a bubble means, in
   * English, and the explanation comes back as a new message.
   */
  function sendCommand(type, text) {
    if (finished || !text) return;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    try {
      socket.send(JSON.stringify({ type, text }));
    } catch {
      // The socket may already be gone; the command is simply not delivered.
    }
  }

  // Follow new messages only while the reader is at the bottom — scrolling up
  // for context must never be yanked back down. Re-runs when the variant
  // toggles change the bubble heights, too, so the view stays pinned. A
  // streaming bubble grows in place (the array length does not change), so
  // the last message's text is tracked as well.
  $effect(() => {
    void messages.length;
    void messages[messages.length - 1]?.text;
    void debug;
    void showFiltered;
    void showReading;
    void atBottom;
    if (atBottom && messages.length > 0 && scrollEl) {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  });

  // Open the transcript socket when the view mounts and tear it down when it
  // unmounts. The reset makes a re-run (props changed) start from a clean
  // slate: a different session id means a different conversation.
  $effect(() => {
    void pcId;
    finished = false;
    reconnectAttempts = 0;
    lastSeq = -1;
    messages = [];
    linkDown = false;
    connect();
    return () => {
      finished = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      socket?.close();
      socket = null;
    };
  });

  onDestroy(() => {
    // The mount effect's cleanup normally handles this; the explicit guard
    // covers the case where the component is torn down before the effect ran.
    finished = true;
  });
</script>
<div class="chat">
  <header class="chat-header">
    <div class="chat-header-top">
      <h1>Kaiwa</h1>
      <span class="chat-status" class:error={Boolean(error)} class:warn={!error && linkDown}>
        {error
          ? error
          : linkDown
            ? 'Transcript link lost — reconnecting…'
            : greetingDone
              ? ''
              : 'Waiting for the tutor to greet you…'}
      </span>
    </div>
    <div
      class="context-meter"
      title={contextUsage?.summarize_at_tokens != null
        ? `The oldest turns are compressed into a single summary message once the history passes ${contextUsage.summarize_at_tokens} estimated tokens (pipecat heuristic: ~4 characters per token).`
        : undefined}
    >
      <div
        class="context-bar"
        role="progressbar"
        aria-label="Conversation context usage"
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={contextPercent}
      >
        <div
          class="context-fill"
          class:warn={contextPercent >= 75 && contextPercent < 95}
          class:full={contextPercent >= 95}
          style:width={`${contextPercent}%`}
        ></div>
      </div>
      <span class="context-numbers">
        {#if contextUsage?.summarize_at_tokens != null}
          Context {contextPercent}% — {formatTokens(contextUsage.estimated_tokens)} /
          {formatTokens(contextUsage.summarize_at_tokens)} tokens
        {:else if contextUsage}
          Context — {formatTokens(contextUsage.estimated_tokens)} tokens (summarization off)
        {:else}
          Context — measuring…
        {/if}
      </span>
    </div>
  </header>

  <div class="messages" bind:this={scrollEl} onscroll={onScroll}>
    {#if messages.length === 0}
      <p class="empty">Waiting for the conversation…</p>
    {/if}
    {#each messages as m (m.id)}
      {#if m.role === 'user'}
        <div class="row user">
          <div class="bubble user-bubble">{m.text}</div>
        </div>
      {:else}
        <div class="row assistant">
          <div class="bubble assistant-bubble">
            {#if debug && !m.streaming}
              <!-- Debug: one bubble, the turn's three text variants as
                   highlighted sections — what the model said, what the engine
                   is handed, and the Japanese reading. The variants only exist
                   once the final event lands, so a still-streaming bubble
                   shows its plain text with the caret instead. -->
              <div class="section section-llm"><span class="tag">LLM</span>{m.text}</div>
              {#if showFiltered}
                <div class="section section-tts"><span class="tag">TTS</span>{m.filtered}</div>
              {/if}
              {#if showReading}
                <div class="section section-yomi"><span class="tag">よみ</span>{m.reading}</div>
              {/if}
            {:else}
              {m.text}{#if m.streaming}<span class="caret" aria-hidden="true"></span>{/if}
            {/if}
          </div>
          <!-- No replay/explain while the bubble is still streaming: both
               commands need the variants, which only the final event carries. -->
          <div class="bubble-actions" class:streaming={m.streaming}>
            <button
              type="button"
              class="bubble-btn"
              onclick={() => sendCommand('speak', m.reading)}
              title="Replay — hear this message again"
              aria-label="Replay this message"
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
              </svg>
            </button>
            <button
              type="button"
              class="bubble-btn"
              onclick={() => sendCommand('explain', m.filtered)}
              title="Explain — ask the tutor what this means, in English"
              aria-label="Explain this message"
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="10" />
                <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                <line x1="12" y1="17" x2="12.01" y2="17" />
              </svg>
            </button>
          </div>
          {#if m.interrupted}<span class="interrupted">interrupted</span>{/if}
        </div>
      {/if}
    {/each}
  </div>

  {#if !atBottom && messages.length > 0}
    <button
      type="button"
      class="jump"
      onclick={jumpToLatest}
      title="Jump to the latest message"
      aria-label="Jump to the latest message"
    >
      <svg
        width="14"
        height="14"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
      >
        <polyline points="6 9 12 15 18 9" />
      </svg>
      Latest
    </button>
  {/if}

  <footer class="chat-footer">
    <div class="footer-tools">
      <button
        type="button"
        class="icon-toggle"
        class:on={debug}
        onclick={() => (debug = !debug)}
        title="Debug: compare the text variants"
        aria-label="Toggle debug variants"
        aria-pressed={debug}
      >
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <polyline points="16 18 22 12 16 6" />
          <polyline points="8 6 2 12 8 18" />
        </svg>
      </button>
      {#if debug}
        <button
          type="button"
          class="icon-toggle"
          class:on={showFiltered}
          onclick={() => (showFiltered = !showFiltered)}
          title="Filtered text — what the TTS engine is handed"
          aria-label="Toggle filtered text"
          aria-pressed={showFiltered}
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            stroke-linejoin="round"
            aria-hidden="true"
          >
            <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
          </svg>
        </button>
        <button
          type="button"
          class="icon-toggle"
          class:on={showReading}
          onclick={() => (showReading = !showReading)}
          title="Phoneticized reading"
          aria-label="Toggle reading"
          aria-pressed={showReading}
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            stroke-linejoin="round"
            aria-hidden="true"
          >
            <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
            <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
          </svg>
        </button>
      {/if}
    </div>
    <button
      type="button"
      class="end"
      onclick={endConversation}
      title="End the conversation"
      aria-label="End the conversation"
    >
      <svg
        width="16"
        height="16"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
      >
        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
        <polyline points="16 17 21 12 16 7" />
        <line x1="21" y1="12" x2="9" y2="12" />
      </svg>
      End
    </button>
  </footer>
</div>

<style>
  /* Full-viewport column: header and footer stay put while the transcript
     scrolls between them. The palette variables come from App.svelte's
     :global(html) rules, so the view follows the active theme. */
  .chat {
    position: fixed;
    inset: 0;
    display: flex;
    flex-direction: column;
    background: var(--bg);
  }

  .chat-header {
    flex: none;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    padding: 0.75rem 1rem 0.6rem;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }

  .chat-header-top {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
  }

  h1 {
    font-size: 1.1rem;
    margin: 0;
  }

  .chat-status {
    font-size: 0.8rem;
    color: var(--fg-muted);
    min-height: 1.2em;
  }

  .chat-status.error {
    color: var(--bad);
  }

  .chat-status.warn {
    color: var(--wait);
  }

  .context-meter {
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  .context-bar {
    flex: 1;
    height: 0.35rem;
    border-radius: 999px;
    background: var(--chip-bg);
    overflow: hidden;
  }

  .context-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 0.4s ease;
  }

  .context-fill.warn {
    background: var(--wait);
  }

  .context-fill.full {
    background: var(--bad);
  }

  .context-numbers {
    font-size: 0.7rem;
    color: var(--fg-faint);
    white-space: nowrap;
  }

  .messages {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    padding: 1rem;
    overflow-y: auto;
    overscroll-behavior: contain;
  }

  .empty {
    margin: auto;
    font-size: 0.9rem;
    color: var(--fg-faint);
    text-align: center;
  }

  .row {
    display: flex;
    flex-direction: column;
  }

  .row.user {
    align-items: flex-start;
  }

  .row.assistant {
    align-items: flex-end;
  }

  .bubble {
    padding: 0.55rem 0.8rem;
    border-radius: 0.9rem;
    font-size: 0.95rem;
    line-height: 1.45;
    max-width: min(85%, 38rem);
    overflow-wrap: break-word;
    /* The LLM's line breaks are meaningful (lists, short paragraphs). */
    white-space: pre-wrap;
  }

  .user-bubble {
    background: var(--accent);
    color: var(--accent-fg);
    border-bottom-left-radius: 0.25rem;
  }

  .assistant-bubble {
    background: var(--chip-bg);
    border: 1px solid var(--border);
    color: var(--fg);
    border-bottom-right-radius: 0.25rem;
  }

  /* Per-bubble actions under the assistant bubble: replay (speak the
     reading again, audio only) and explain (ask what it means, in English). */
  .bubble-actions {
    display: flex;
    align-items: center;
    gap: 0.15rem;
    margin-top: 0.15rem;
  }

  /* Hidden while the bubble is still streaming: replay/explain need the
     text variants, which only the final event carries. */
  .bubble-actions.streaming {
    display: none;
  }

  .bubble-btn {
    display: grid;
    place-items: center;
    width: 1.75rem;
    height: 1.75rem;
    padding: 0;
    border: 1px solid transparent;
    border-radius: 0.4rem;
    background: transparent;
    color: var(--fg-faint);
    cursor: pointer;
  }

  .bubble-btn:hover {
    color: var(--fg);
    border-color: var(--fg-faint);
  }

  /* Debug mode: the turn's three text variants, highlighted inside the one
     bubble — blue for what the model said, amber for what the engine is
     handed, green for the Japanese reading. The color-mix tints follow the
     active theme's palette. */
  .section {
    padding: 0.25rem 0.5rem;
    border-left: 3px solid;
    border-radius: 0.4rem;
  }

  .section + .section {
    margin-top: 0.35rem;
  }

  .section-llm {
    border-left-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, transparent);
  }

  .section-tts {
    border-left-color: var(--wait);
    background: color-mix(in srgb, var(--wait) 12%, transparent);
  }

  .section-yomi {
    border-left-color: var(--chip-ok-fg);
    background: color-mix(in srgb, var(--chip-ok-fg) 14%, transparent);
  }

  .tag {
    display: inline-block;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.05rem 0.35rem;
    margin-right: 0.45rem;
    border: 1px solid var(--border);
    border-radius: 0.35rem;
    background: var(--control-bg);
    color: var(--fg-muted);
    vertical-align: 0.15em;
  }

  .interrupted {
    margin-top: 0.2rem;
    font-size: 0.7rem;
    font-style: italic;
    color: var(--fg-faint);
  }

  /* Caret marking a provisional bubble that is still streaming: a blinking
     block in the accent colour, so the growing words read as live text. */
  .caret {
    display: inline-block;
    width: 0.5em;
    height: 1.05em;
    margin-left: 0.15em;
    vertical-align: text-bottom;
    border-radius: 1px;
    background: var(--accent);
    animation: caret-blink 1s step-end infinite;
  }

  @keyframes caret-blink {
    50% {
      opacity: 0;
    }
  }

  .jump {
    position: absolute;
    bottom: 4.25rem;
    left: 50%;
    transform: translateX(-50%);
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.4rem 0.8rem;
    border: 1px solid var(--control-border);
    border-radius: 999px;
    background: var(--panel);
    color: var(--fg-muted);
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    box-shadow: var(--panel-shadow);
  }

  .jump:hover {
    color: var(--fg);
    border-color: var(--fg-faint);
  }

  .chat-footer {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.6rem 1rem;
    border-top: 1px solid var(--border);
    background: var(--panel);
  }

  .footer-tools {
    display: flex;
    gap: 0.4rem;
  }

  .icon-toggle {
    display: grid;
    place-items: center;
    width: 2.25rem;
    height: 2.25rem;
    padding: 0;
    border: 1px solid var(--control-border);
    border-radius: 0.5rem;
    background: var(--control-bg);
    color: var(--fg-muted);
    cursor: pointer;
  }

  .icon-toggle:hover {
    color: var(--fg);
    border-color: var(--fg-faint);
  }

  .icon-toggle.on {
    color: var(--accent);
    border-color: var(--accent);
  }

  .end {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.5rem 0.9rem;
    border: 1px solid var(--bad);
    border-radius: 0.5rem;
    background: transparent;
    color: var(--bad);
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
  }

  .end:hover {
    background: var(--chip-bad-bg);
  }
</style>
