import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import cache

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.routing import iter_route_contexts

from backend.api.endpoints import books, categories, health, recommendations
from backend.core.config import settings
from backend.core.logging import configure_logging
from backend.ml.embedder import FastEmbedEmbedder

logger = logging.getLogger(__name__)
request_logger = logging.getLogger("backend.request")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging(settings.LOG_LEVEL)
    # Load the model once per process, not per request (it takes seconds).
    started = time.perf_counter()
    app.state.embedder = FastEmbedEmbedder()
    load_time_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "Embedder loaded",
        extra={
            "model": app.state.embedder.model_name,
            "load_time_ms": load_time_ms,
        },
    )
    yield


app = FastAPI(
    lifespan=lifespan,
    title=settings.PROJECT_NAME,
    description="Read-only API over the book catalog.",
    version="0.2.0",
)

app.include_router(health.router, tags=["health"])
app.include_router(categories.router, prefix="/categories", tags=["categories"])
app.include_router(books.router, prefix="/books", tags=["books"])
app.include_router(
    recommendations.router, prefix="/recommendations", tags=["recommendations"]
)


@cache
def route_paths() -> dict[int, str]:
    return {
        id(context.original_route): context.path
        for context in iter_route_contexts(app.routes)
    }


@app.middleware("http")
async def log_request(request: Request, call_next):
    if request.url.path == "/health/live":
        return await call_next(request)

    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        route_path = route_paths().get(id(route), "unmatched")
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        request_logger.info(
            "request completed",
            extra={
                "method": request.method,
                "route": route_path,
                "status": status_code,
                "duration_ms": duration_ms,
            },
        )


@app.exception_handler(Exception)
def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Same {"detail": ...} shape as FastAPI's 404/422, and no internals leaked.
    # Starlette re-raises after sending this response; Uvicorn logs the traceback once.
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")
