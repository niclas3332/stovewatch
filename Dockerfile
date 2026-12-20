# Web UI (React): static files only.
FROM node:24-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Build: dependencies + project into a venv (no tests here; run them locally).
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.13-slim-bookworm
# ffmpeg grabs frames from the RTSP stream; tzdata for local timestamps (TZ).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg tzdata \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY config/layout.toml config/layout.toml
COPY --from=web /web/dist web/dist
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 TZ=Europe/Berlin
# Mounts: /app/config/calibration (calibration from `stovewatch calibrate`),
# /app/data (state/, events and captures/), /app/models (person model, downloaded on first start).
# Web UI on 8080 (login: camera user/password)
EXPOSE 8080
ENTRYPOINT ["stovewatch"]
CMD ["watch", "--save"]
