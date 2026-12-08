FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UMSA_DATA_DIR=/app/runtime
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
COPY --chown=10001:10001 . .
RUN useradd --create-home --uid 10001 umsa && mkdir -p /app/runtime && chown -R umsa:umsa /app/runtime
USER umsa
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/salud', timeout=3)"]
CMD ["/app/.venv/bin/gunicorn", "--bind=0.0.0.0:8000", "--workers=1", "--threads=2", "--timeout=180", "--access-logfile=-", "app:app"]
