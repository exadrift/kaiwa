# kaiwa Helm chart

Deploys the whole Kaiwa application — the Svelte frontend and the pipecat
voice backend — to a Kubernetes cluster.

```
browser ──HTTPS/HTTP──▶ frontend Service (nginx, :80)   [static Svelte bundle]
browser ──HTTP+WebRTC──▶ backend Service (:7860)        [signaling + audio media]
backend ──OpenAI-compatible API──▶ model server (STT/LLM/TTS)
```

The frontend bundle talks to the backend **directly from the browser**, and
WebRTC audio media flows browser ↔ backend. The backend URL is runtime
configuration: `frontend.backendUrl` becomes the `BACKEND_URL` environment
variable and the frontend container regenerates `/env.js` at startup, so the
bundle picks the value up without a rebuild. The backend allows any origin
(CORS `*`), so the two can live on different hosts.

## Layout

```
chart/
├── Chart.yaml              # parent chart "kaiwa"
├── values.yaml             # the documented interface: frontend:/backend: keys
├── templates/NOTES.txt
└── charts/                 # vendored subcharts (no `helm dependency update`)
    ├── frontend/           # Deployment + Service + values.yaml
    └── backend/            # Deployment + Service + Secret + values.yaml
```

The subcharts are vendored under `charts/` and declared in `Chart.yaml` as
`file://` dependencies (so `helm lint` validates them); Helm renders them
straight from `charts/`, so `helm dependency update` is not needed. The
parent `values.yaml` passes data to each subchart through the top-level
`frontend:` and `backend:` keys (Helm merges them onto the subchart's own
`values.yaml`, which mirrors the same defaults so each subchart also works
standalone).

## Prerequisites — build and push the images

The chart deploys prebuilt images; set `frontend.image.repository` /
`backend.image.repository` (tags default to the chart `appVersion`, 0.1.0).

```sh
# Backend (from backend/):
docker build -t ghcr.io/example/kaiwa-backend:0.1.0 .

# Frontend (from frontend/):
docker build -t ghcr.io/example/kaiwa-frontend:0.1.0 .
```

The backend URL is not a build input: it is runtime configuration
(`frontend.backendUrl` → `BACKEND_URL` environment variable → `/env.js`
regenerated at container startup), so changing the backend's public address
later only needs a values change + `helm upgrade`, never a rebuild.

## Install

```sh
helm install kaiwa ./chart \
  --set frontend.image.repository=ghcr.io/example/kaiwa-frontend \
  --set backend.image.repository=ghcr.io/example/kaiwa-backend \
  --set frontend.backendUrl=https://backend.example.com \
  --set backend.config.openaiBaseUrl=https://api.openai.com/v1 \
  --set backend.config.openaiApiKey=sk-...
```

Render without a cluster: `helm template kaiwa ./chart`. Validate:
`helm lint --strict ./chart`.

## Configuration

Everything lives under the two top-level keys in `chart/values.yaml`
(see the comments there). The most important ones:

| Key | Default | Meaning |
| --- | --- | --- |
| `frontend.image.repository` / `.tag` | `ghcr.io/example/kaiwa-frontend` / appVersion | Frontend image |
| `frontend.service.type` / `.port` | `LoadBalancer` / `80` | User-facing Service |
| `frontend.backendUrl` | `http://localhost:7860` | Public backend URL for browsers → `BACKEND_URL` env var (runtime, no rebuild) |
| `backend.image.repository` / `.tag` | `ghcr.io/example/kaiwa-backend` / appVersion | Backend image |
| `backend.port` | `7860` | Container port (also the `PORT` env var) |
| `backend.service.type` / `.port` | `LoadBalancer` / `7860` | Signaling Service; must be reachable from browsers |
| `backend.config.openaiBaseUrl` | `""` | OpenAI-compatible model server URL — set in practice |
| `backend.config.ttsBaseUrl` | `""` | Optional TTS-stage base URL override → `TTS_BASE_URL`; pass-through route when the model server rebuilds requests (LiteLLM voice cloning, see backend README "Voices") |
| `backend.config.openaiApiKey` | `""` | Model server API key → Secret → `OPENAI_API_KEY` |
| `backend.secret.existingSecret` | `""` | Use an existing Secret instead (key `openai-api-key`) |
| `backend.config.extraEnv` | `{}` | Extra environment variables — the pipeline model selection moved to `config.yaml`'s `models:` section (baked into the image, see below) |
| `backend.hostNetwork` | `false` | See "WebRTC media reachability" |
| `backend.resources` | 500m/512Mi → 2/2Gi | The pipeline is heavy (onnxruntime VAD, OpenCV, 207 MB SudachiDict mmap) |

The conversation config (`config.yaml`: languages, system prompt, levels,
scenarios and the `models:` pipeline model selection) is baked into the
backend image at build time; `backend.config.configPath` can point at a
different file if you mount one (e.g. via your own ConfigMap).

## WebRTC media reachability

Signaling (`/offer`, `/candidate`) is plain HTTP on the backend Service
port. But the audio itself is WebRTC: pipecat/aiortc negotiate **ephemeral
UDP ports** through ICE and advertise the pod's address in candidates.
Options when pod IPs are not routable from the internet (typical for cloud
LoadBalancers):

- `backend.hostNetwork: true` — the backend binds the node's network, so ICE
  candidates point at the node IP. Point the LoadBalancer/NodePort (and
  `frontend.backendUrl`) at the node. Simplest, but one backend per node
  port and no pod isolation.
- A cluster with pod-IP routing (e.g. overlay networks exposed publicly) —
  keep the defaults and use the LoadBalancer/pod address directly.
- `backend.service.extraPorts` exposes fixed container/Service ports — it
  only helps once the app configures a fixed UDP port range in aiortc
  (currently it does not).

The chat view's transcript stream (`/ws/{pc_id}`) is a WebSocket on the same
backend Service port as the signaling. Any proxy in front of it — Ingress,
LoadBalancer — must forward the `Upgrade`/`Connection` headers; nginx-ingress
does so by default, and a direct `hostNetwork` setup needs nothing at all.

## TLS

Browsers only grant microphone access on **https** (or `localhost`). Serve
the frontend over TLS in production (Ingress with a certificate, or a
LoadBalancer with TLS termination) — the chart intentionally stays
ingress-agnostic; put any ingress in front of `frontend.service`
(set its type to `ClusterIP` if you do).

## Probes and secrets

- Backend probes target `/healthz` (a trivial always-200 endpoint).
  `/readyz` is the model-warmup indicator the frontend polls for its UI —
  it always answers 200, latches after the first success and pauses probing
  during sessions, so it is deliberately *not* a Kubernetes probe.
  A `startupProbe` (up to ~2 min) covers the cold start, during which the
  app resolves the model's context window before serving.
- The backend runs as non-root (uid 10001) per its Dockerfile. The
  frontend's `nginx:alpine` binds port 80 as root by default; its
  `podSecurityContext`/`securityContext` values are empty for that reason —
  harden them only after moving nginx to an unprivileged port.