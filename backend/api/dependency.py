from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from backend.db.session import SessionLocal
from backend.ml.embedder import Embedder


def get_db() -> Iterator[Session]:
    """One session per request, always closed (returned to the pool)."""
    with SessionLocal() as session:
        yield session


def get_embedder(request: Request) -> Embedder:
    """The embedder loaded once at startup."""
    return request.app.state.embedder
