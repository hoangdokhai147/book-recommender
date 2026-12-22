from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.dependency import get_db, require_user
from backend.api.params import MAX_PG_INT, DbId
from backend.core.events import EventType
from backend.models import Book, Event, User
from backend.repositories import favorite as favorite_repo
from backend.schemas.user import FavoriteListResponse

router = APIRouter()


@router.get("", response_model=FavoriteListResponse)
def list_favorites(
    user: Annotated[User, Depends(require_user)],
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=MAX_PG_INT),
    db: Session = Depends(get_db),
):
    """Paginated list of books saved by the signed-in user."""
    items, total = favorite_repo.list_for_user(db, user.id, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.post("/{book_id}", status_code=status.HTTP_204_NO_CONTENT)
def add_favorite(
    book_id: DbId,
    user: Annotated[User, Depends(require_user)],
    db: Session = Depends(get_db),
):
    """Save a book to the signed-in user's favorites (idempotent)."""
    if db.scalar(select(Book.id).where(Book.id == book_id)) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Book not found"
        )
    if favorite_repo.add(db, user.id, book_id):
        db.add(
            Event(
                user_id=user.id,
                event_type=EventType.FAVORITE_ADDED,
                payload={"book_id": book_id},
            )
        )
    db.commit()


@router.delete("/{book_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_favorite(
    book_id: DbId,
    user: Annotated[User, Depends(require_user)],
    db: Session = Depends(get_db),
):
    """Remove a book from the signed-in user's favorites (idempotent)."""
    if favorite_repo.remove(db, user.id, book_id):
        db.add(
            Event(
                user_id=user.id,
                event_type=EventType.FAVORITE_REMOVED,
                payload={"book_id": book_id},
            )
        )
    db.commit()
