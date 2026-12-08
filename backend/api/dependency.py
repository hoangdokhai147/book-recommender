from collections.abc import Iterator

from sqlalchemy.orm import Session

from backend.db.session import SessionLocal


def get_db() -> Iterator[Session]:
    """One session per request, always closed (returned to the pool)."""
    with SessionLocal() as session:
        yield session
