<script>
  import { onDestroy } from 'svelte';

  import ChatView from './ChatView.svelte';

  let microphones = $state([]);
  let speakers = $state([]);
  let voices = $state([]);
  let languages = $state([]);
  let scenarios = $state([]);
  let levels = $state([]);
  let selectedMic = $state('');
  let selectedSpeaker = $state('');
  let selectedVoice = $state('');
  let selectedLanguage = $state('');
  // Level: '' means no level (plain conversation).
  let selectedLevel = $state('');
  // Scenario: '' means no scenario (plain conversation).
  let selectedScenario = $state('');
  // Speed slider position: -50..+50 with 0 = the default 1.0x speed, so the
  // thumb starts in the center of the track. Logarithmic mapping keeps equal
  // thumb movement equal relative change: each unit is ~1.4%, the left end is
  // 0.5x (slower) and the right end 2x (faster), mirrored around 1x.
  let speedStep = $state(0);
  const speechRate = $derived(Math.pow(2, Number(speedStep) / 50));
  // Sentence-end wait (the VAD's stop time): how long the user must be silent
  // before the tutor treats the sentence as ended and replies. The backend
  // accepts 100-2000 ms and defaults to 200 ms; shorter waits reply faster but
  // cut into pauses between sentences.
  let vadStopMs = $state(200);
  const vadStopWait = $derived(Math.round(Number(vadStopMs)));
  let connected = $state(false);
  let starting = $state(false);
  let status = $state('Requesting microphone permission…');
  let error = $state('');

  // Theme: dark by default; the toggle in the page header switches to light
  // and the choice is persisted in localStorage.
  const THEME_KEY = 'kaiwa-theme';
  let theme = $state('dark');

  // Backend readiness (GET /readyz): the model server loads each model on
  // first use (~30 s cold), so poll until every pipeline stage can serve
  // requests. The Start button stays disabled until the pipeline is fully
  // warm; once ready the backend latches (it stops probing the models for
  // good), so the slower poll that follows is a cheap cache read that only
  // notices backend restarts.
  let readiness = $state(null);
  let readinessTimer = null;
  const READINESS_POLL_MS = 2500;
  const READINESS_IDLE_POLL_MS = 15000;
  const READINESS_FETCH_TIMEOUT_MS = 5000;
  const STAGES = ['stt', 'llm', 'tts'];

  // Context meter (GET /context): while a session is connected, poll how
  // full its LLM context is. The bar measures the history against the
  // threshold at which the backend summarizes the oldest turns away, so it
  // fills during the conversation and drops back down at ~100%.
  let contextUsage = $state(null);
  let contextTimer = null;
  /** pc_id of the connected session (from the SDP answer); null when idle. */
  let activePcId = $state(null);
  const CONTEXT_POLL_MS = 3000;
  const CONTEXT_FETCH_TIMEOUT_MS = 5000;

  // Greeting gate (GET /greeting): the tutor speaks first — every session
  // opens with the model greeting the learner and introducing itself in the
  // chosen language. The microphone stays muted until the backend reports
  // the greeting is done, so the learner only speaks after hearing it.
  let greetingDone = $state(false);
  let greetingTimer = null;
  const GREETING_POLL_MS = 600;
  const GREETING_FETCH_TIMEOUT_MS = 3000;

  // While a session is connected the setup card gives way to the
  // full-screen transcript view (ChatView). The peer connection id is part
  // of the gate: without it the transcript socket has nothing to subscribe
  // to, so the card stays (with its Stop button) as the way out.
  const chatOpen = $derived(connected && activePcId !== null);

  const backendStatus = $derived.by(() => {
    if (readiness === null) return { kind: 'unknown', label: 'Checking backend…', hint: '' };
    if (readiness.error) return { kind: 'bad', label: 'Backend unreachable', hint: readiness.error };
    if (readiness.ready) return { kind: 'ok', label: 'All models ready', hint: '' };
    if (readiness.checking) {
      return {
        kind: 'wait',
        label: 'Warming up models…',
        hint: 'The model server loads each model on first use — this can take ~30 s.',
      };
    }
    return {
      kind: 'bad',
      label: 'Model server not ready',
      hint: 'One or more pipeline stages failed their readiness probe.',
    };
  });

  // Start is allowed only once the readiness probe says every stage is warm
  // and at least one microphone is available.
  const canStart = $derived(readiness?.ready === true && microphones.length > 0);

  /** Why the Start button is disabled; empty when it is actionable. */
  const startHint = $derived.by(() => {
    if (connected) return '';
    if (readiness === null) return 'Checking backend readiness…';
    if (readiness.error) {
      return `Backend unreachable — cannot verify the models: ${readiness.error}`;
    }
    if (!readiness.ready) {
      return readiness.checking
        ? 'Waiting for the STT/LLM/TTS models to warm up…'
        : 'Model server not ready — see the stage chips above.';
    }
    if (microphones.length === 0) return 'No microphone detected.';
    return '';
  });

  /** @type {HTMLAudioElement | undefined} */
  let remoteAudio = $state(undefined);

  /** @type {RTCPeerConnection | null} */
  let pc = null;
  /** @type {MediaStream | null} */
  let localStream = null;

  // Runtime configuration: index.html loads /env.js, which the container's
  // entrypoint regenerates at startup from the BACKEND_URL environment
  // variable (docker-entrypoint.d/10-runtime-config.sh). The literal default
  // covers the case where env.js is not served.
  const BACKEND_URL = window.__KAIWA_CONFIG__?.backendUrl || 'http://localhost:7860';

  async function refreshDevices() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    microphones = devices
      .filter((d) => d.kind === 'audioinput')
      .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Microphone ${i + 1}` }));
    speakers = devices
      .filter((d) => d.kind === 'audiooutput')
      .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Speaker ${i + 1}` }));

    if (microphones.length > 0 && !microphones.some((m) => m.deviceId === selectedMic)) {
      selectedMic = microphones[0].deviceId;
    }
    if (speakers.length > 0 && !speakers.some((s) => s.deviceId === selectedSpeaker)) {
      selectedSpeaker = speakers[0].deviceId;
    }
  }

  async function loadVoices() {
    try {
      const response = await fetch(`${BACKEND_URL}/voices`);
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      voices = data.voices ?? [];
      // Always keep a valid selection: prefer the current one if the backend
      // still offers it, otherwise default to the first voice in the list.
      if (!voices.some((v) => v.id === selectedVoice)) {
        selectedVoice = data.default_voice ?? voices[0]?.id ?? '';
      }
    } catch (err) {
      // Voice selection is optional — the backend falls back to its default
      // voice when the offer carries none.
      console.warn(`Could not load voices: ${err.message}`);
    }
  }

  async function loadLanguages() {
    try {
      const response = await fetch(`${BACKEND_URL}/languages`);
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      languages = data.languages ?? [];
      // Always keep a valid selection: prefer the current one if the backend
      // still offers it, otherwise fall back to its default language.
      if (!languages.includes(selectedLanguage)) {
        selectedLanguage = data.default_language ?? languages[0] ?? '';
      }
    } catch (err) {
      // Language selection is optional — the backend falls back to its
      // default language when the offer carries none.
      console.warn(`Could not load languages: ${err.message}`);
    }
  }

  async function loadLevels() {
    try {
      const response = await fetch(`${BACKEND_URL}/levels`);
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      levels = data.levels ?? [];
      // Keep the persisted choice if the backend still offers it; levels
      // are optional, so an unknown one resets to "None" rather than a
      // default (the backend appends no level instruction then).
      if (!levels.some((l) => l.name === selectedLevel)) {
        selectedLevel = '';
      }
    } catch (err) {
      // Level selection is optional — the backend runs a plain
      // conversation when the offer carries none.
      console.warn(`Could not load levels: ${err.message}`);
    }
  }

  async function loadScenarios() {
    try {
      const response = await fetch(`${BACKEND_URL}/scenarios`);
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      scenarios = data.scenarios ?? [];
      // Keep the persisted choice if the backend still offers it; scenarios
      // are optional, so an unknown one resets to "None" rather than a
      // default (the backend appends no scenario instruction then).
      if (!scenarios.some((s) => s.name === selectedScenario)) {
        selectedScenario = '';
      }
    } catch (err) {
      // Scenario selection is optional — the backend runs a plain
      // conversation when the offer carries none.
      console.warn(`Could not load scenarios: ${err.message}`);
    }
  }

  async function pollReadiness() {
    let nextDelay = READINESS_POLL_MS;
    try {
      const response = await fetch(`${BACKEND_URL}/readyz`, {
        signal: AbortSignal.timeout(READINESS_FETCH_TIMEOUT_MS),
      });
      if (!response.ok) throw new Error(`status ${response.status}`);
      readiness = await response.json();
      if (readiness.ready) {
        // Ready: slow the poll down, but keep it running — the backend has
        // latched and no longer probes the models, so these are cheap cache
        // reads that still notice a backend restart.
        nextDelay = READINESS_IDLE_POLL_MS;
      }
    } catch (err) {
      // Keep polling: the backend may become reachable later (e.g. the
      // kubectl port-forward restarts), and the fetch timeout keeps a hung
      // connection from stalling the loop.
      readiness = { ready: false, checking: false, error: err.message, stages: {} };
    }
    readinessTimer = setTimeout(pollReadiness, nextDelay);
  }

  function startContextPolling() {
    stopContextPolling();
    contextUsage = null;
    if (activePcId !== null) pollContext();
  }

  function stopContextPolling() {
    if (contextTimer !== null) {
      clearTimeout(contextTimer);
      contextTimer = null;
    }
  }

  async function pollContext() {
    if (!connected || activePcId === null) return;
    try {
      const response = await fetch(
        `${BACKEND_URL}/context?pc_id=${encodeURIComponent(activePcId)}`,
        { signal: AbortSignal.timeout(CONTEXT_FETCH_TIMEOUT_MS) },
      );
      if (response.status === 404) {
        // The backend session is gone; the peer connection will follow.
        contextUsage = null;
        return;
      }
      if (!response.ok) throw new Error(`status ${response.status}`);
      contextUsage = await response.json();
    } catch {
      // Transient failure: keep the last reading and retry next tick.
    }
    contextTimer = setTimeout(pollContext, CONTEXT_POLL_MS);
  }

  function startGreetingPolling() {
    stopGreetingPolling();
    if (activePcId === null) {
      // No session id to poll (unexpected): don't leave the microphone
      // muted forever — open the gate right away.
      setMicEnabled(true);
      return;
    }
    pollGreeting();
  }

  function stopGreetingPolling() {
    if (greetingTimer !== null) {
      clearTimeout(greetingTimer);
      greetingTimer = null;
    }
  }

  async function pollGreeting() {
    if (!connected || activePcId === null || greetingDone) return;
    try {
      const response = await fetch(
        `${BACKEND_URL}/greeting?pc_id=${encodeURIComponent(activePcId)}`,
        { signal: AbortSignal.timeout(GREETING_FETCH_TIMEOUT_MS) },
      );
      if (response.status === 404) {
        // The backend session is gone; the peer connection will follow.
        return;
      }
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      if (data.greeting_done) {
        // The tutor's greeting is out: open the microphone gate.
        greetingDone = true;
        setMicEnabled(true);
        if (!error) status = 'Connected';
        return;
      }
    } catch {
      // Transient failure: keep the microphone muted and retry next tick.
    }
    greetingTimer = setTimeout(pollGreeting, GREETING_POLL_MS);
  }

  /** Open or close the microphone gate (muted until the tutor greets us). */
  function setMicEnabled(enabled) {
    if (localStream) {
      for (const track of localStream.getAudioTracks()) track.enabled = enabled;
    }
  }

  onDestroy(() => {
    if (readinessTimer !== null) clearTimeout(readinessTimer);
    stopContextPolling();
    stopGreetingPolling();
  });

  function stageTitle(stage) {
    const s = readiness?.stages?.[stage];
    const name = stage.toUpperCase();
    if (!s || s.ok === null || s.ok === undefined) {
      return readiness?.checking ? `${name}: checking…` : `${name}: not checked yet`;
    }
    if (s.ok) return `${name}: ok (${s.latency_ms} ms)`;
    return `${name}: ${s.error ?? 'failed'}`;
  }

  // The <html data-theme> attribute drives the palette; mirror it from state so
  // the toggle icon and the CSS can never drift apart (e.g. after HMR reloads).
  $effect(() => {
    document.documentElement.dataset.theme = theme;
  });

  /** Switch between the dark (default) and light themes. */
  function toggleTheme() {
    theme = theme === 'dark' ? 'light' : 'dark';
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Storage can be unavailable (e.g. private mode); the theme still applies.
    }
  }

  /** Restore the saved theme; dark is the default when nothing is stored. */
  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem(THEME_KEY);
    } catch {
      // Ignore unreadable storage.
    }
    theme = saved === 'light' ? 'light' : 'dark';
    // Set the attribute before first mount so there is no flash of the other palette.
    document.documentElement.dataset.theme = theme;
  }

  // Persisted UI settings: microphone, speaker, voice, language, level,
  // scenario, speech speed, and the sentence-end wait are stored in
  // localStorage on change and restored on load, so the panel comes back
  // the way the user left it.
  // The theme keeps its own key (above) so it can be applied before first paint.
  const SETTINGS_KEY = 'kaiwa-settings';
  /** True once stored settings have been read; guards against saving defaults over them. */
  let settingsRestored = false;

  /** Restore persisted settings; anything missing or invalid keeps its default. */
  function loadSettings() {
    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? 'null');
    } catch {
      // Ignore unreadable or corrupt storage.
    }
    settingsRestored = true;
    if (!saved || typeof saved !== 'object') return;
    if (typeof saved.mic === 'string' && saved.mic !== '') selectedMic = saved.mic;
    if (typeof saved.speaker === 'string' && saved.speaker !== '') selectedSpeaker = saved.speaker;
    if (typeof saved.voice === 'string' && saved.voice !== '') selectedVoice = saved.voice;
    if (typeof saved.language === 'string' && saved.language !== '')
      selectedLanguage = saved.language;
    if (typeof saved.level === 'string') selectedLevel = saved.level;
    if (typeof saved.scenario === 'string') selectedScenario = saved.scenario;
    const step = Number(saved.speedStep);
    if (Number.isFinite(step)) {
      speedStep = Math.min(50, Math.max(-50, Math.round(step)));
    }
    const vadStop = Number(saved.vadStopMs);
    if (Number.isFinite(vadStop)) {
      vadStopMs = Math.min(2000, Math.max(100, Math.round(vadStop)));
    }
  }

  /** Write the current settings to storage (a no-op before restoration runs). */
  function saveSettings() {
    if (!settingsRestored) return;
    try {
      localStorage.setItem(
        SETTINGS_KEY,
        JSON.stringify({
          mic: selectedMic,
          speaker: selectedSpeaker,
          voice: selectedVoice,
          language: selectedLanguage,
          level: selectedLevel,
          scenario: selectedScenario,
          speedStep: Number(speedStep),
          vadStopMs: Number(vadStopMs),
        }),
      );
    } catch {
      // Storage can be unavailable (e.g. private mode); settings just won't persist.
    }
  }

  // Persist whenever any setting changes. The effect's first run happens
  // after loadSettings() below, so saved values are never clobbered by the
  // pre-enumeration defaults.
  $effect(() => {
    void selectedMic;
    void selectedSpeaker;
    void selectedVoice;
    void selectedLanguage;
    void selectedLevel;
    void selectedScenario;
    void speedStep;
    void vadStopMs;
    saveSettings();
  });

  async function init() {
    if (!navigator.mediaDevices?.getUserMedia) {
      status = '';
      error = 'Microphone access requires a secure context (HTTPS or localhost).';
      return;
    }
    try {
      // Prompt for permission up-front; device labels are only exposed after
      // the user grants access.
      const temp = await navigator.mediaDevices.getUserMedia({ audio: true });
      temp.getTracks().forEach((t) => t.stop());

      await refreshDevices();
      navigator.mediaDevices.addEventListener('devicechange', refreshDevices);
      await loadVoices();
      await loadLanguages();
      await loadLevels();
      await loadScenarios();
      status = 'Ready';
    } catch (err) {
      status = '';
      error = `Microphone access is required: ${err.message}`;
    }
  }

  initTheme();
  loadSettings();
  init();
  pollReadiness();

  // Route remote audio to the selected output device whenever it changes.
  $effect(() => {
    if (remoteAudio && selectedSpeaker) {
      applySink();
    }
  });

  async function applySink() {
    if (remoteAudio && selectedSpeaker && typeof remoteAudio.setSinkId === 'function') {
      try {
        await remoteAudio.setSinkId(selectedSpeaker);
      } catch {
        // setSinkId is unsupported or failed; fall back to the default output.
      }
    }
  }

  function waitForIceGathering(connection) {
    return new Promise((resolve) => {
      if (connection.iceGatheringState === 'complete') {
        resolve();
        return;
      }
      connection.addEventListener('icegatheringstatechange', () => {
        if (connection.iceGatheringState === 'complete') resolve();
      });
    });
  }

  async function start() {
    if (connected || starting) return;
    // Defense in depth: the button is disabled until the pipeline is warm,
    // but guard here too so a stale UI can never open a cold session.
    if (readiness?.ready !== true) {
      error = 'Cannot start yet: the backend models are not fully warmed up.';
      return;
    }
    starting = true;
    error = '';
    try {
      status = 'Starting session…';
      const audio = selectedMic ? { deviceId: { exact: selectedMic } } : true;
      localStream = await navigator.mediaDevices.getUserMedia({ audio });
      // The tutor speaks first: keep the microphone muted until the backend
      // reports the greeting is done (GET /greeting), so the learner only
      // speaks after hearing the tutor introduce itself.
      greetingDone = false;
      setMicEnabled(false);

      pc = new RTCPeerConnection();
      for (const track of localStream.getTracks()) {
        pc.addTrack(track, localStream);
      }
      pc.ontrack = (event) => {
        if (remoteAudio) remoteAudio.srcObject = event.streams[0];
      };
      pc.onconnectionstatechange = () => {
        if (pc?.connectionState === 'failed') {
          error = 'WebRTC connection failed.';
          // The conversation is over: fall back to the setup card with the
          // error instead of stranding the learner in the chat view.
          stop();
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await waitForIceGathering(pc);

      const response = await fetch(`${BACKEND_URL}/offer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
          voice: selectedVoice || undefined,
          language: selectedLanguage || undefined,
          level: selectedLevel || undefined,
          scenario: selectedScenario || undefined,
          speed: speechRate,
          vad_stop_ms: vadStopWait,
        }),
      });
      if (!response.ok) {
        throw new Error(`offer request failed with status ${response.status}`);
      }
      const answer = await response.json();
      await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });

      // The SDP answer carries the peer connection id — the key the backend
      // indexes sessions by, and what GET /context, GET /greeting and the
      // transcript WebSocket poll by. Set it before flipping `connected`:
      // the chat view opens off both, and its transcript socket needs the
      // id the moment it mounts.
      activePcId = answer.pc_id ?? null;
      connected = true;
      status = 'Connected — microphone off until the tutor greets you';
      startContextPolling();
      startGreetingPolling();
    } catch (err) {
      error = `Could not start session: ${err.message}`;
      stop();
    } finally {
      starting = false;
    }
  }

  function stop() {
    if (pc) {
      // Closing the peer connection ends the backend session (on_client_disconnected).
      pc.close();
      pc = null;
    }
    if (localStream) {
      localStream.getTracks().forEach((t) => t.stop());
      localStream = null;
    }
    if (remoteAudio) remoteAudio.srcObject = null;
    connected = false;
    stopContextPolling();
    contextUsage = null;
    stopGreetingPolling();
    greetingDone = false;
    activePcId = null;
    if (!error) status = 'Ready';
  }

  function toggle() {
    if (connected) {
      stop();
    } else {
      start();
    }
  }
</script>
<main>
  {#if chatOpen}
    <ChatView
      pcId={activePcId}
      backendUrl={BACKEND_URL}
      contextUsage={contextUsage}
      greetingDone={greetingDone}
      {error}
      onend={stop}
    />
  {:else}
    <header class="page-header">
      <h1>Kaiwa</h1>
      <button
        type="button"
        class="theme-toggle"
        onclick={toggleTheme}
        title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
      >
        {#if theme === 'dark'}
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
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
          </svg>
        {:else}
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
            <circle cx="12" cy="12" r="4" />
            <path
              d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"
            />
          </svg>
        {/if}
      </button>
    </header>

    <section class="panel">
      <div class="readiness" title={backendStatus.hint || undefined}>
        <span
          class="dot"
          class:ok={backendStatus.kind === 'ok'}
          class:bad={backendStatus.kind === 'bad'}
          class:wait={backendStatus.kind === 'wait'}
        ></span>
        <span class="readiness-label">Backend: {backendStatus.label}</span>
        <span class="stages">
          {#each STAGES as stage}
            {@const s = readiness?.stages?.[stage]}
            <span
              class="stage"
              class:ok={s?.ok === true}
              class:bad={s?.ok === false}
              title={stageTitle(stage)}
            >{stage.toUpperCase()}</span>
          {/each}
        </span>
      </div>

      <label class="field">
        <span>Microphone</span>
        <select bind:value={selectedMic} disabled={connected}>
          {#each microphones as mic (mic.deviceId)}
            <option value={mic.deviceId}>{mic.label}</option>
          {/each}
        </select>
      </label>

      <label class="field">
        <span>Speaker</span>
        <select bind:value={selectedSpeaker} disabled={connected}>
          {#each speakers as spk (spk.deviceId)}
            <option value={spk.deviceId}>{spk.label}</option>
          {/each}
        </select>
      </label>

      {#if languages.length > 0}
        <label class="field">
          <span>Language</span>
          <select bind:value={selectedLanguage} disabled={connected}>
            {#each languages as language (language)}
              <option value={language}>{language}</option>
            {/each}
          </select>
        </label>
      {/if}

      {#if voices.length > 0}
        <label class="field">
          <span>Voice</span>
          <select bind:value={selectedVoice} disabled={connected}>
            {#each voices as voice (voice.id)}
              <option value={voice.id}>{voice.name}</option>
            {/each}
          </select>
        </label>
      {/if}

      {#if levels.length > 0}
        <label class="field">
          <span>Level</span>
          <select bind:value={selectedLevel} disabled={connected}>
            <option value="">None</option>
            {#each levels as level (level.name)}
              <option value={level.name}>{level.name}</option>
            {/each}
          </select>
        </label>
      {/if}

      {#if scenarios.length > 0}
        <label class="field">
          <span>Scenario</span>
          <select bind:value={selectedScenario} disabled={connected}>
            <option value="">None</option>
            {#each scenarios as scenario (scenario.name)}
              <option value={scenario.name}>{scenario.name}</option>
            {/each}
          </select>
        </label>
      {/if}

      <label class="field">
        <span>Speed: {speechRate.toFixed(2)}×</span>
        <input
          type="range"
          min="-50"
          max="50"
          step="1"
          bind:value={speedStep}
          disabled={connected}
        />
      </label>

      <label class="field">
        <span>Sentence-end wait: {vadStopWait} ms</span>
        <input
          type="range"
          min="100"
          max="2000"
          step="50"
          bind:value={vadStopMs}
          disabled={connected}
        />
      </label>

      <button
        type="button"
        onclick={toggle}
        disabled={starting || (!connected && !canStart)}
        title={startHint || undefined}
      >
        {starting ? 'Starting…' : connected ? 'Stop' : 'Start'}
      </button>
    </section>

    <p class="status" class:error={Boolean(error)}>{error || status}</p>
  {/if}

  <audio bind:this={remoteAudio} autoplay></audio>
</main>

<style>
  /* Theme variables. Dark is the default; the header toggle sets
     data-theme="light" on <html> (persisted in localStorage) to override. */
  :global(html) {
    color-scheme: dark;
    --bg: #0b0d12;
    --panel: #1c222e;
    --border: #333c4d;
    --fg: #e6e9ef;
    --fg-muted: #9aa3b2;
    --fg-faint: #7c8494;
    --control-bg: #151a25;
    --control-border: #414b5e;
    --accent: #3b82f6;
    --accent-fg: #ffffff;
    --btn-disabled-bg: #343d4f;
    --btn-disabled-fg: #7c8494;
    --ok: #22c55e;
    --bad: #ef4444;
    --wait: #f59e0b;
    --dot-idle: #6b7280;
    --chip-bg: #272e3d;
    --chip-fg: #9aa3b2;
    --chip-ok-bg: rgba(34, 197, 94, 0.16);
    --chip-ok-fg: #4ade80;
    --chip-bad-bg: rgba(239, 68, 68, 0.16);
    --chip-bad-fg: #f87171;
    --panel-shadow: 0 2px 16px rgba(0, 0, 0, 0.4);
  }

  :global(html[data-theme="light"]) {
    color-scheme: light;
    --bg: #ffffff;
    --panel: #ffffff;
    --border: #d0d4da;
    --fg: #111827;
    --fg-muted: #555;
    --fg-faint: #6b7280;
    --control-bg: #fff;
    --control-border: #c4c9d0;
    --accent: #2563eb;
    --accent-fg: #fff;
    --btn-disabled-bg: #9db6ee;
    --btn-disabled-fg: #fff;
    --ok: #16a34a;
    --bad: #dc2626;
    --wait: #d97706;
    --dot-idle: #9ca3af;
    --chip-bg: #eef0f3;
    --chip-fg: #6b7280;
    --chip-ok-bg: #dcfce7;
    --chip-ok-fg: #15803d;
    --chip-bad-bg: #fee2e2;
    --chip-bad-fg: #b91c1c;
    --panel-shadow: none;
  }

  main {
    max-width: 26rem;
    margin: 4rem auto;
    padding: 0 1rem;
  }

  .page-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.5rem;
  }

  h1 {
    font-size: 1.5rem;
    margin: 0;
  }

  .panel {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 1.5rem;
    border: 1px solid var(--border);
    border-radius: 0.75rem;
    background: var(--panel);
    box-shadow: var(--panel-shadow);
  }

  .field {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    font-size: 0.9rem;
  }

  .field span {
    font-weight: 600;
    color: var(--fg-muted);
  }

  select {
    font-size: 1rem;
    padding: 0.5rem;
    border: 1px solid var(--control-border);
    border-radius: 0.5rem;
    background: var(--control-bg);
    color: var(--fg);
  }

  /* Explicit option colors: the dropdown popup is painted by the browser,
     and several of them (Chrome on Linux in particular) fill it with the
     select's dark background while keeping the UA default near-black option
     text — unreadable in dark mode. */
  select option {
    background: var(--panel);
    color: var(--fg);
  }

  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }

  button {
    font-size: 1rem;
    font-weight: 600;
    padding: 0.65rem 1rem;
    border: none;
    border-radius: 0.5rem;
    background: var(--accent);
    color: var(--accent-fg);
    cursor: pointer;
  }

  button:disabled {
    background: var(--btn-disabled-bg);
    color: var(--btn-disabled-fg);
    cursor: not-allowed;
  }

  .theme-toggle {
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

  .theme-toggle:hover {
    color: var(--fg);
    border-color: var(--fg-faint);
  }

  .readiness {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.85rem;
    color: var(--fg-muted);
  }

  .dot {
    flex: none;
    width: 0.6rem;
    height: 0.6rem;
    border-radius: 50%;
    background: var(--dot-idle);
  }

  .dot.ok {
    background: var(--ok);
  }

  .dot.bad {
    background: var(--bad);
  }

  .dot.wait {
    background: var(--wait);
    animation: pulse 1.2s ease-in-out infinite;
  }

  @keyframes pulse {
    50% {
      opacity: 0.35;
    }
  }

  .readiness-label {
    font-weight: 600;
    color: var(--fg-muted);
  }

  .stages {
    margin-left: auto;
    display: flex;
    gap: 0.3rem;
  }

  .stage {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.15rem 0.4rem;
    border-radius: 0.4rem;
    background: var(--chip-bg);
    color: var(--chip-fg);
  }

  .stage.ok {
    background: var(--chip-ok-bg);
    color: var(--chip-ok-fg);
  }

  .stage.bad {
    background: var(--chip-bad-bg);
    color: var(--chip-bad-fg);
  }

  .status {
    margin-top: 1rem;
    font-size: 0.9rem;
    color: var(--fg-muted);
    min-height: 1.2em;
  }

  .status.error {
    color: var(--bad);
  }
</style>