from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.api.dependency import get_db

router = APIRouter()


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    """Readiness check: process is running and the database is reachable."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc
    return {"status": "ok"}


@router.get("/health/live")
def health_live() -> dict[str, str]:
    """Liveness check: only report whether the process is responding."""
    return {"status": "ok"}


@router.head("/health/live", include_in_schema=False)
def health_live_head() -> Response:
    return Response(status_code=status.HTTP_200_OK)
