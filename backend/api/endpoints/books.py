from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.api.dependency import get_db
from backend.repositories import book as book_repo
from backend.schemas.book import BookListResponse

router = APIRouter()


@router.get("", response_model=BookListResponse)
def list_books(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    category_id: int | None = Query(default=None, ge=1),
    q: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
):
    """Paginated book catalog with optional category and case-insensitive title filter."""
    items, total = book_repo.list_books(
        db, limit=limit, offset=offset, category_id=category_id, q=q
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}
