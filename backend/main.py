from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from backend.api.endpoints import books, categories, health, recommendations
from backend.core.config import settings
from backend.ml.embedder import SentenceTransformerEmbedder


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Load the model once per process, not per request (it takes seconds).
    app.state.embedder = SentenceTransformerEmbedder(device=settings.EMBEDDER_DEVICE)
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


@app.exception_handler(Exception)
def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Same {"detail": ...} shape as FastAPI's 404/422, and no internals leaked.
    # No logging here: Starlette re-raises after sending this response, and the
    # server (uvicorn) logs the traceback once.
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")
