# Serving image: FastAPI + the champion bundle. Multi-stage, non-root, no build tools at runtime.
# Default build serves the scikit-learn baseline (no torch, small image):
#   docker build -f docker/Dockerfile -t paper-triage-api .
# A transformer champion needs the 'deep' extra:
#   docker build -f docker/Dockerfile --build-arg EXTRAS="--extra deep" -t paper-triage-api:deep .
ARG PYTHON=3.13

FROM python:${PYTHON}-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
ARG EXTRAS=""
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable ${EXTRAS}

FROM python:${PYTHON}-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build --chown=app:app /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PAPER_TRIAGE_BUNDLE=/models/champion
USER app
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "paper_triage.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
