import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import cache

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.routing import iter_route_contexts
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from backend.api.endpoints import (
    auth,
    books,
    categories,
    favorites,
    health,
    me,
    recommendations,
)
from backend.core.config import settings
from backend.core.logging import configure_logging
from backend.core.security import (
    client_addr_kind,
    forwarded_entries,
    security_headers,
    verify_csrf,
)
from backend.ml.embedder import FastEmbedEmbedder
from backend.web import routes as web_routes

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


API_PREFIX = "/api"

app = FastAPI(
    lifespan=lifespan,
    title=settings.PROJECT_NAME,
    description="Read-only API over the book catalog, plus each visitor's own data.",
    version="0.3.0",
    docs_url=f"{API_PREFIX}/docs",
    redoc_url=f"{API_PREFIX}/redoc",
    openapi_url=f"{API_PREFIX}/openapi.json",
    swagger_ui_oauth2_redirect_url=f"{API_PREFIX}/docs/oauth2-redirect",
)


CSP_EXEMPT_PATHS = frozenset(
    {
        app.docs_url,
        app.redoc_url,
        app.swagger_ui_oauth2_redirect_url,
    }
    - {None}
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Constrain what every page may load."""
    response = await call_next(request)
    response.headers.update(
        security_headers(
            path=request.url.path,
            csp_exempt=CSP_EXEMPT_PATHS,
            https=settings.session_https_only,
        )
    )
    return response


def add_session_middleware(app: FastAPI) -> None:
    """Sign the session cookie (DEC-24).

    same_site="lax", not "strict": Google's callback is a top-level navigation
    from another site, and "strict" would withhold the cookie there, so the
    `state` check could never find what it stored. "lax" does send the cookie on
    a top-level GET, and still withholds it from cross-site POSTs, which keeps
    the write endpoints of task 5.3 out of reach of a plain CSRF form.
    """
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.SESSION_SECRET,
        max_age=settings.SESSION_MAX_AGE,
        same_site="lax",
        https_only=settings.session_https_only,
    )


add_session_middleware(app)

app.mount("/static", StaticFiles(directory=web_routes.STATIC_DIR), name="static")

app.include_router(health.router, tags=["health"])
app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(me.router, prefix=f"{API_PREFIX}/me", tags=["me"])
app.include_router(
    favorites.router, prefix=f"{API_PREFIX}/favorites", tags=["favorites"]
)
app.include_router(
    categories.router, prefix=f"{API_PREFIX}/categories", tags=["categories"]
)
app.include_router(books.router, prefix=f"{API_PREFIX}/books", tags=["books"])
app.include_router(
    recommendations.router,
    prefix=f"{API_PREFIX}/recommendations",
    tags=["recommendations"],
)
app.include_router(
    web_routes.router, tags=["pages"], dependencies=[Depends(verify_csrf)]
)


@cache
def route_paths() -> tuple[dict[int, str], dict[int, str]]:
    contexts = tuple(iter_route_contexts(app.routes))
    paths_by_route = {id(context.original_route): context.path for context in contexts}
    paths_by_endpoint: dict[int, str] = {}
    for context in contexts:
        endpoint = getattr(context.original_route, "endpoint", None)
        if endpoint is not None:
            paths_by_endpoint[id(endpoint)] = context.path
    return paths_by_route, paths_by_endpoint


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
        paths_by_route, paths_by_endpoint = route_paths()
        if route is not None:
            route_path = paths_by_route.get(id(route), route.path)
        else:
            # A Mount answers the request itself and sets no route, but it
            # does set root_path to its own prefix. Log that prefix, never the
            # caller's path: one label per mount, and a genuine 404 still
            # reads as "unmatched". (We are not served under a root_path.)
            route_path = paths_by_endpoint.get(
                id(request.scope.get("endpoint")),
                request.scope.get("root_path") or "unmatched",
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        request_logger.info(
            "request completed",
            extra={
                "method": request.method,
                "route": route_path,
                "status": status_code,
                "duration_ms": duration_ms,
                # How many hops wrote to X-Forwarded-For -- a count, never the
                # addresses, which are a visitor's personal data. The rate
                # limit has to pick the caller out of that header, and twice
                # now a guess about its shape has been wrong in production;
                # this is the measurement. It stays because the number
                # changing is exactly what would silently break the limit.
                "xff_count": len(forwarded_entries(request)),
                "client_addr_kind": client_addr_kind(request),
            },
        )


@app.exception_handler(Exception)
def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Same {"detail": ...} shape as FastAPI's 404/422, and no internals leaked.
    # Starlette re-raises after sending this response; Uvicorn logs the traceback once.
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
