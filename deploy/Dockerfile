# One Dockerfile, three application images (Milestone 9, §16). Build a target with
# --target mcp|api|worker; compose.yaml builds all three, tagged with the commit SHA.
#
#   mcp     the tool server: documents, database, the search index
#   api     the agent API (Maya, Webex), Vendor, and the renewal inbox; also the browser UI
#   worker  the renewal worker: the event plane, a separate entry point from the API
#
# None of them holds model credentials: they reach the model through the gateway
# (llm.py, MODEL_BACKEND=gateway) with a gateway key. No image contains the dataset
# (mounted read-only at run time) or .env (.dockerignore).

FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_BACKEND=gateway

# A real user with a fixed uid; the containers never run as root.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

# Requirements before source: a source edit does not reinstall faiss.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py llm.py ./
# The state directory: a named volume is mounted here and inherits this ownership.
RUN mkdir -p /app/var && chown appuser:appuser /app/var


# --- the tool server ----------------------------------------------------------------------
FROM base AS mcp
COPY server/ ./server/
USER appuser
ENV MCP_HOST=0.0.0.0 MCP_PORT=9890
EXPOSE 9890
HEALTHCHECK --interval=15s --timeout=4s --start-period=180s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9890/health', timeout=3)"
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA
ENV NOVAOPS_GIT_SHA=$GIT_SHA
CMD ["python", "-m", "server.server"]


# --- the agent API ------------------------------------------------------------------------
FROM base AS api
# server/ is here for server.db (the caller check and the renewal reset), not for tools:
# the agent still reaches tools only over MCP (agent/ imports nothing from server/).
COPY agent/ ./agent/
COPY server/ ./server/
COPY vendor/ ./vendor/
COPY renewal/ ./renewal/
COPY api/ ./api/
COPY ui/ ./ui/
USER appuser
ENV NOVAOPS_API_HOST=0.0.0.0 NOVAOPS_API_PORT=8000
EXPOSE 8000
# Liveness only: /health touches no dependency and calls no model.
HEALTHCHECK --interval=15s --timeout=4s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA
ENV NOVAOPS_GIT_SHA=$GIT_SHA
CMD ["python", "-m", "api.app"]


# --- the renewal worker -------------------------------------------------------------------
FROM base AS worker
COPY renewal/ ./renewal/
COPY server/ ./server/
USER appuser
HEALTHCHECK --interval=15s --timeout=4s --start-period=30s --retries=5 \
    CMD python -m renewal.worker --check
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA
ENV NOVAOPS_GIT_SHA=$GIT_SHA
CMD ["python", "-m", "renewal.worker"]
