# Backend

Boilerplate Python backend project, managed with [uv](https://docs.astral.sh/uv/).

It hosts a minimal [Pipecat](https://docs.pipecat.ai/) voice pipeline over
WebRTC: a session starts when a browser client connects and runs until it is
torn down. STT, LLM and TTS modules and models are configured via `.env` and
all point at one shared OpenAI-compatible base URL.

## Requirements

- [uv](https://docs.astral.sh/uv/#installation) (Python itself is managed by uv)

## Setup

```bash
uv sync
cp .env.example .env   # then adjust to your OpenAI-compatible backend
```

## Usage

```bash
uv run backend          # run the server (default: http://0.0.0.0:7860)
uv run python -m backend
```

Then open <http://localhost:7860/> in a browser (Chrome recommended), allow
microphone access and press **Connect**. A pipecat session
(`STT → LLM → TTS` over WebRTC) is created for the connection and torn down
when you press **Disconnect** or close the page.

### Endpoints

| Method | Path          | Purpose                                        |
| ------ | ------------- | ---------------------------------------------- |
| POST   | `/offer`      | SDP offer/answer exchange, starts a session    |
| POST   | `/candidate`  | Trickle-ICE candidates for an existing peer    |
| GET    | `/voices`     | Selectable TTS voices (first entry is default) |
| GET    | `/languages`  | Conversation languages + the default one       |
| GET    | `/levels`     | Conversation difficulty levels (name + value)  |
| GET    | `/scenarios`  | Conversation scenarios (name + instruction)    |
| GET    | `/healthz`    | Liveness probe + active session list           |
| GET    | `/readyz`     | Readiness of the STT/LLM/TTS model backend     |
| GET    | `/context`    | Context usage of a session (`?pc_id=`)         |
| GET    | `/greeting`   | Has the session's tutor greeted (`?pc_id=`)    |
| GET    | `/prompt`     | Session's rendered system prompt (`?pc_id=`)   |
| WS     | `/ws/{pc_id}` | Transcript stream for a session (WebSocket)    |
| GET    | `/`           | Minimal browser client                         |

### Configuration

Settings live in two files: `.env` (see `.env.example`) for the server and
model-server wiring, and `config.yaml` for the conversation configuration
(languages, system prompt, levels, scenarios; see "Languages", "Levels" and
"Scenarios" below) and the pipeline model selection.
`CONFIG_PATH` overrides the location of the YAML file (default: `config.yaml`
in the working directory). The three pipeline stages each take a module
(short name or dotted path to a pipecat service class) and a model in the
YAML file's `models:` section, and share `OPENAI_BASE_URL` / `OPENAI_API_KEY`:

```yaml
models:
  stt:
    module: openai              # or openai_realtime, or a dotted path
    model: gpt-4o-mini-transcribe
    languagePrompt: "on"        # STT only; "on" | "off" — Qwen3-ASR language prompt
  llm:
    module: openai
    model: gpt-4.1-mini
  tts:
    module: openai              # or openai_voice_ref to pin a reference clip
    model: gpt-4o-mini-tts
    voice: alloy                # TTS only; optional, defaults to "alloy"
```

```ini
OPENAI_BASE_URL=http://localhost:8000/v1
# TTS_BASE_URL=https://litellm.example/voice-ref/v1 # TTS-stage override: pass-through route when behind LiteLLM (see "Voices")
# TTS_VOICE_REF=/path/to/voice.wav # fallback clip when no voice is selected
# CONTEXT_WINDOW_TOKENS=65536      # context window for auto-summarization (default: detected)
# PARENTHESES_REMOVAL=before       # furigana handling for TTS: before | in
```

`openai_realtime` services derive a `ws(s)://…/realtime` URL from
`OPENAI_BASE_URL` automatically.

`config.yaml`'s `systemPrompt` sets the system prompt of the conversational
model: it is sent as the first message of every session's LLM context, so the
whole conversation follows it. The prompt is a template — see "Languages"
below: `<lang>` and `<name>` are filled per session with the conversation
language and the voice clip's name. The default is a friendly language-tutor
persona; see `DEFAULT_SYSTEM_PROMPT` in `src/backend/app_config.py`.

The tutor greets the learner first. Every session opens by queuing an
internal instruction (`HELLO_PROMPT`, also a `<lang>`/`<name>` template)
that makes the model introduce itself in the conversation language before
the learner says anything. The frontend keeps the microphone muted until
`GET /greeting?pc_id=…` reports the first reply is done, then opens it —
the learner can only speak after hearing the greeting.

### Long conversations

A session's LLM context grows with every turn, but the conversation model
serves a finite context window. Once a session's history approaches the
window, the backend automatically summarizes the oldest turns into a single
summary message (the most recent turns are kept verbatim), so conversations
can run indefinitely.

The window is detected at startup from the model's `context_length` on
`OPENAI_BASE_URL` — llama-server reports it on its `/v1/models` endpoint —
and the startup log shows the result (`Conversation context window: N
tokens`). Set `CONTEXT_WINDOW_TOKENS` to override the detection (e.g. when
the server does not report the window, or to budget a smaller window than
the server offers). If detection fails the backend assumes a conservative
8192 tokens; see `src/backend/llm_context.py`.

While a session is connected the frontend polls `GET /context?pc_id=…` and
renders the history size as a progress bar in the chat view header: it fills
as the conversation grows and drops back down when the oldest turns are
summarized away at the threshold (the bar measures pipecat's own token
estimate against that threshold, so 100% is exactly when history is
compressed).

### Transcript stream

`WS /ws/{pc_id}` is the text side channel of a session: WebRTC carries the
audio, this socket carries the transcript. The frontend opens it right after
the SDP answer, keyed by the same `pc_id` the session is indexed under, and
the backend forwards every chat event the session's bus emits — one per final
STT transcript (the learner's words) and one per assistant turn:

```json
{"type": "user", "text": "…", "seq": 0}
{"type": "assistant", "text": "…", "filtered": "…", "reading": "…", "interrupted": false, "seq": 1}
```

`text` is the reply exactly as the LLM wrote it, `filtered` is what the TTS
engine is handed (after the non-verbal-character and parenthesized-reading
cleanup), `reading` is the Japanese reading for Japanese sessions (equal to
`filtered` for every other language). All three variants always travel in
the event — which ones the client shows is purely its business; the chat
view renders one bubble per turn and, with its debug toggle on, highlights
the three sections inside that single bubble.

Every event carries a `seq` number stamped at emit time, and the bus retains
the recent history (500 events), so a connect or reconnect mid-conversation
replays what already happened; the client skips replayed events by `seq`. A
subscriber that falls too far behind drops its oldest undelivered event
rather than stall the conversation.

A client ends the conversation by sending `{"type": "end"}`: the server
confirms with `{"type": "ended"}`, drops the session and cancels its worker,
then closes. An unknown or already-ended `pc_id` is closed with code `4404`
(after the accept, so the code reaches the client) — the client tells a
vanished session apart from a transient failure and stops retrying.

Two more client commands drive the chat view's per-bubble buttons.
`{"type": "speak", "text": "…"}` replays a bubble — the text (the event's
`reading` variant) goes straight to the TTS engine as a `TTSSpeakFrame` with
`append_to_context=False`, so the replay is audio only: nothing enters the
LLM context and no transcript event is emitted. `{"type": "explain", "text":
"…"}` asks what a bubble means — the text (the event's `filtered` variant) is
wrapped in an instruction that asks, for each sentence, for the English
translation first and the original second (`explain_prompt` in
`src/backend/prompts.py`) and fed to the conversational LLM as a user
message, the same mechanism as the session's greeting; the explanation
flows back out through the TTS engine and arrives as a new assistant event
like any other reply.

### Voices

The `openai_voice_ref` TTS module pins the generated voice to a speaker
reference clip. Use it with backends whose TTS model has no predefined voices
— llama.cpp's Qwen3-TTS otherwise samples a random speaker per request, so
the voice changes between sentences.

Every `*.wav` / `*.mp3` clip in `assets/voices/` is one selectable voice
(sorted by file name; the first is the default). `GET /voices` lists them and
`POST /offer` accepts a `voice` id — the frontend sends the voice the user
picked, and each session synthesizes with that clip for its whole lifetime.
To add a voice, drop a clean speech recording (30 s or less) into
`assets/voices/`; no code change required. `TTS_VOICE_REF` overrides the
fallback used when a client selects no voice.

Behind LiteLLM, synthesis must go through a pass-through route: LiteLLM's
native `/v1/audio/speech` endpoint rebuilds the request and drops the
`speaker_ref_b64` field the `openai_voice_ref` module attaches, so the voice
would drift between sentences. The LiteLLM config forwards a path prefix to
the TTS engine unchanged (a `pass_through_endpoints` entry with
`path: /voice-ref` and `include_subpath: true`); point the TTS stage at it
with `TTS_BASE_URL` — the prefix plus `/v1`, e.g.
`https://litellm.kube.local.lan/voice-ref/v1`. STT and LLM keep the shared
`OPENAI_BASE_URL`, the readiness TTS probe follows the same route, and
direct (llama-swap) setups need no override.

### Languages

The `languages` list in `config.yaml` defines the conversation languages the
backend serves (for now Russian and Japanese); `GET /languages` lists them and
which one is the default (the first entry), and `POST /offer` accepts a
`language` field, which the frontend renders as a dropdown.

The selected language also guides transcription: each session passes it to
the STT service as an ISO 639-1 language hint (`ja` for Japanese, `zh` for
Chinese, `ru` for Russian — the name-to-code table lives in
`src/backend/services.py`), so the speech-to-text model is told what to
listen for instead of assuming English. A name that cannot be mapped leaves
the STT service's default in place, with a warning in the log.

Some backends ignore that hint. Qwen3-ASR (e.g. llama.cpp's `qwen3-asr`)
detects the language from the audio and drops the `language` parameter, but
it honours a system prompt in its trained context format: with
`models.stt.languagePrompt: "on"` in the config file, the session language is
additionally sent as the transcription request's `prompt` — `语种信息：Russian`,
say — which makes the model transcribe in that language. **This prompt works
with Qwen3-ASR models only**; other backends may misread the text as style
guidance, so leave it off for them. The languages Qwen3-ASR covers (its 30) are listed in
`_QWEN3_ASR_LANGUAGES` in `src/backend/services.py`; a session language
outside that list logs a warning and sends no prompt.

The system prompt is a template filled per session: `<lang>` becomes the
selected language and `<name>` the file name (without extension) of the
voice clip the session uses — "You are yuuko, a friendly Japanese language
tutor." A session whose offer picks no language runs in the first configured
language. Adding a language is a one-line change in `config.yaml`; the prompt
template needs no edit.

### Levels

The `levels` list in `config.yaml` defines optional conversation difficulty
levels (e.g. "beginner", "student", "intermediate"): each entry has a `name`
shown in the frontend dropdown and a `value` — an instruction that is appended
to the system prompt (separated by a newline, before any scenario's) when that
level is selected. The `<lang>`/`<name>` placeholders are filled *after* the
append, so a level's text can use the same tags to craft its own instructions.
`GET /levels` lists them and `POST /offer` accepts a `level` field (the level
name); an offer without one (or "None" in the frontend) runs a plain
conversation.

### Scenarios

The `scenarios` list in `config.yaml` defines optional conversation scenarios
(e.g. "Cafe", "Park"): each entry has a `name` shown in the frontend dropdown
and a `value` — an instruction that is appended to the system prompt
(separated by a newline) when that scenario is selected. The `<lang>`/`<name>`
placeholders are filled *after* the append, so a scenario's text can use the
same tags to craft its own instructions. `GET /scenarios` lists them and
`POST /offer` accepts a `scenario` field (the scenario name); an offer
without one (or "None" in the frontend) runs a plain conversation.

### Speech speed

`POST /offer` also accepts a `speed` field: a speech rate multiplier between
0.25 and 4.0 (1.0 = native rate). The frontend renders it as a 0.5–2× slider,
and each session keeps the rate chosen at connect time.

How the rate is applied depends on the TTS module:

- `openai_voice_ref` (llama.cpp's Qwen3-TTS): the backend has **no native
  speed parameter** — it rejects `speed` with a 400 — so the service buffers
  each synthesized sentence and time-stretches it with a pitch-preserving
  WSOLA algorithm (`src/backend/timestretch.py`). The local server generates
  speech ~3× faster than real time, so buffering adds only a fraction of a
  second of latency per sentence.
- `openai` / `openai_realtime`: the rate is forwarded natively to the
  OpenAI-compatible API as the `speed` request parameter.

### Sentence-end wait

`POST /offer` also accepts a `vad_stop_ms` field: how long the user must be
silent — in milliseconds — before the pipeline treats the sentence as ended
and flushes the transcript to the model (the VAD's stop time). The frontend
renders it as a 100–2000 ms slider, and an offer without the field runs at
pipecat's default (200 ms). Shorter waits make the tutor reply faster but cut
into pauses between sentences; longer waits are more patient but add latency
to every turn.

### TTS text cleanup

Japanese replies annotate words with parenthesized readings — 岡山（おかやま）
— and quote them with 「」. Before synthesis the backend drops quotation
characters and resolves the annotations (`src/backend/tts_text.py`), so the
engine never reads an annotated name twice. `PARENTHESES_REMOVAL` picks how
an annotation is resolved:

- `before` (default): the word is replaced by its reading — 岡山（おかやま）
  is spoken as おかやま.
- `in`: the word is kept and the reading dropped — 岡山.

Whatever the language, replies also carry characters a speech engine cannot
vocalize: emoji, and the markdown markup models emit for emphasis and
structure (`**bold**`, `## headings`, backticks, underscores). The cleanup
strips those first — with the invisible selectors and joiners multi-codepoint
emoji are built from — before anything else; regular punctuation, letters,
and numbers pass through untouched, since engines would otherwise read some
of the markup aloud by name ("asterisk", "backtick").

The cleanup runs as a pipecat text transform on the TTS service, so it only
affects what is spoken: the conversation context keeps the text as the LLM
wrote it.

### Japanese phoneticization

Japanese sessions phoneticize the reply text before synthesis: every kanji
word is replaced by its dictionary reading, in hiragana — 大阪は近いですか。
is spoken as おおさかはちかいですか。 (`src/backend/phonetics.py`). The
reading is hiragana rather than the dictionary's katakana because engines
read it more reliably and it matches the script of the resolved furigana
annotations above — whichever form the LLM wrote a word in, the engine sees
one script. The dictionary is SudachiDict-core, the core edition of the
Sudachi project's Japanese
dictionary (Works Applications, Apache-2.0), reached through the SudachiPy
analyzer: the text is segmented into dictionary words — the longest match
wins, so compounds like 東京駅 are read as one word — and each kanji word is
replaced greedily, left to right, by its reading. Kana, Latin letters,
digits and punctuation pass through unchanged; digits are left to the
engine's own number reading. The dictionary is fully local: the
`sudachidict-core` package bundles a ~207 MB dictionary file (shipped as a
~72 MB wheel) that SudachiPy memory-maps into the process — no network
access at runtime, and the load is a one-time ~0.2 s on the first Japanese
reply.

The stage is the last step of the reply-text pipeline: it is registered as a
pipecat text transform after the cleanup above, so it sees the text the
cleanup produced, and the phoneticized version — logged as soon as the
processing completes — is what reaches the TTS engine. Sessions in other
languages are not affected.

### Readiness

The model server loads each model on first use, which takes ~30 s on a cold
start before the pipeline can serve requests. `GET /readyz` reports whether
the whole backend is actually ready: app startup (or the first poll) kicks off
a background check that sends one minimal request per stage — a 1-token chat
completion for the LLM, a short synthesis for TTS and a silent-audio
transcription for STT — concurrently, so a cold start finishes as soon as the
slowest model is loaded. The payload looks like:

```json
{
  "ready": true,
  "checking": false,
  "checked_at": "2026-12-12T20:16:22+00:00",
  "stages": {
    "stt": {"ok": true, "latency_ms": 2165, "error": null, "checked_at": "…"},
    "llm": {"ok": true, "latency_ms": 280, "error": null, "checked_at": "…"},
    "tts": {"ok": true, "latency_ms": 2868, "error": null, "checked_at": "…"}
  }
}
```

`ready` is true only when every stage answered; `checking` marks an in-flight
check; per-stage `ok`/`error`/`latency_ms` say which stage is the problem.
Probing stops for good once every stage has answered: the result *latches*
and no model request is ever sent again (until the backend restarts), so a
live session never competes with readiness probes for GPU time. Checks are
also suppressed while any session is active, even before the first success.
Failures are retried with exponential backoff — 2 s doubling per consecutive
failure up to a 60 s cap (`RETRY_BACKOFF_S` / `MAX_RETRY_BACKOFF_S` in
`src/backend/readiness.py`) — so browser polling never hammers the models,
and a persistently broken stage (a dead runner, a lost GPU device) is probed
at most once a minute instead of every couple of seconds, while still
recovering on its own once fixed. The frontend polls `/readyz` every 2.5 s
until the pipeline is warm — the Start button stays disabled until then — then
slows to once every 15 s; those later polls are cheap cache reads that still
notice a backend restart. Because the result latches, a model server that
dies *after* the first success is only noticed when a session fails or the
backend restarts. The UI shows a status dot plus per-stage chips in the
connection panel, and keeps polling while the backend is unreachable so the
indicator recovers on its own (e.g. when the port-forward comes back).

## Testing & Linting

```bash
uv run pytest           # run tests
uv run ruff check .     # lint
uv run ruff format .    # format
```

## Adding Dependencies

```bash
uv add <package>            # runtime dependency
uv add --group dev <package> # dev dependency
```