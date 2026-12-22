FROM ghcr.io/astral-sh/uv:0.11.8 AS uv

FROM python:3.12-slim AS builder

COPY --from=uv /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-default-groups

RUN .venv/bin/python -c \
    "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"
RUN chmod -R a+rX /opt/fastembed_cache

FROM python:3.12-slim AS runtime

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /opt/fastembed_cache /opt/fastembed_cache
COPY backend ./backend
COPY migration ./migration
COPY alembic.ini ./

RUN useradd --system --uid 10001 --create-home appuser

USER appuser

EXPOSE 8000

# How many entries Render appends to X-Forwarded-For after the caller's own
# address, measured twice against the running service: the header arrives as
# [caller, public hop, private hop]. Set in the image because it describes the
# platform this image is deployed to, not the code; a local run of the image
# without a proxy in front should override it to 0. If Render ever appends a
# different number, the log says so -- see unexpected_proxy_shape().
ENV PROXY_HOPS=2

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn backend.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --no-access-log --log-level warning"]
