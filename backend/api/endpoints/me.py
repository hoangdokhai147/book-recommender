from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.api.dependency import get_db, require_user
from backend.api.params import MAX_PG_INT
from backend.models import User
from backend.repositories import event as event_repo
from backend.schemas.user import DeletedHistoryResponse, HistoryListResponse, Me

router = APIRouter()


@router.get("", response_model=Me)
def get_me(user: Annotated[User, Depends(require_user)]):
    """Return the signed-in user's profile."""
    return user


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    user: Annotated[User, Depends(require_user)],
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=MAX_PG_INT),
    db: Session = Depends(get_db),
):
    """Paginated activity history of the signed-in user (newest first)."""
    items, total = event_repo.list_for_user(db, user.id, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.delete("/history", response_model=DeletedHistoryResponse)
def delete_history(
    user: Annotated[User, Depends(require_user)],
    db: Session = Depends(get_db),
):
    """Delete all activity history belonging to the signed-in user."""
    deleted = event_repo.delete_for_user(db, user.id)
    db.commit()
    return {"deleted": deleted}
