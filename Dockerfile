# syntax=docker/dockerfile:1
#
#   docker build -t ai-service .
#   docker run -p 8000:8000 -e API_KEYS=change-me ai-service
#   docker run --rm -e DATABASE_URL=… ai-service alembic upgrade head   (migrations)
#
# The runtime image has the virtualenv only (no uv, no sources, no dev
# dependencies), runs as the non-root `app` user (uid 10001) and defaults to
# APP_ENV=production, which refuses unsafe settings at startup.

ARG PYTHON_VERSION=3.13
ARG UV_VERSION=0.13.14
# Module extras to install (pyproject [project.optional-dependencies]):
# `all`, or e.g. `chat,rag,observability` for a smaller image.
ARG EXTRAS=all

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ─── Build: resolve the locked dependencies into /app/.venv ─────────────────
FROM python:${PYTHON_VERSION}-slim AS build
ARG EXTRAS
COPY --from=uv /uv /usr/local/bin/uv
# The image's own CPython (pyproject prefers uv-managed Pythons for local dev).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PYTHON_PREFERENCE=only-system \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first (cached until uv.lock changes), then the project itself.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project $(echo "$EXTRAS" | tr ',' '\n' | sed 's/^/--extra /')
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable $(echo "$EXTRAS" | tr ',' '\n' | sed 's/^/--extra /')

# ─── Runtime ────────────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime
# Set by the release workflow; reported on /health/live.
ARG APP_VERSION=dev
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    APP_VERSION=${APP_VERSION}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
# Migrations run from the same image: `docker run … alembic upgrade head`.
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations ./migrations
USER app
# API, and Prometheus metrics (keep 9464 on the internal network).
EXPOSE 8000 9464
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health/live\", timeout=2)"]
CMD ["python", "-m", "app"]
