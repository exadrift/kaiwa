# Voice backend: FastAPI WebRTC signaling + pipecat STT/LLM/TTS pipeline.
#
# glibc-based on purpose: the pipeline's native dependencies (onnxruntime for
# Silero VAD, opencv-python-headless, soundfile) publish no musl wheels, so
# an Alpine base is not an option. python:3.12-slim is the minimal official
# Python image.
FROM python:3.12-slim AS build

# uv pinned to the version used in development; uv.lock drives the installs.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app

# Install the locked dependencies first so this layer is cached across
# source-only changes. README.md is part of the project metadata (the build
# backend reads it), so it comes along.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Keep the source layout: voices.py resolves the voice catalog relative to
# the package (../../assets/voices), and uv sync installs the project
# editable, so those relative paths stay valid inside the virtualenv.
COPY src ./src
COPY assets ./assets
# The configuration schema (languages, system prompt, levels, scenarios and
# the models section); CONFIG_PATH defaults to config.yaml relative to the
# working directory (/app).
COPY config.yaml ./
RUN uv sync --frozen --no-dev

# Runtime stage: app + virtualenv only — no uv binary, no package cache.
FROM python:3.12-slim

RUN useradd --uid 10001 app

WORKDIR /app
COPY --from=build /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app
EXPOSE 7860

CMD ["backend"]