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

# --forwarded-allow-ips: this image only ever runs behind a proxy. Uvicorn's
# ProxyHeadersMiddleware walks X-Forwarded-For from the right, skips the hops
# named here, and takes the first entry that is not one of them -- the caller.
# Naming the private ranges rather than a hop count is what keeps it correct
# when the platform adds a hop: measured, Render appends three entries today.
# A forged entry cannot win, because a caller's own value is always to the left
# of the address the outermost proxy wrote.
ENV FORWARDED_ALLOW_IPS="127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,fc00::/7"

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn backend.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --no-access-log --log-level warning"]
