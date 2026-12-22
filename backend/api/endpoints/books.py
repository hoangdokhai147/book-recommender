from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.api.dependency import get_db, get_embedder
from backend.api.params import MAX_PG_INT, DbId, SearchQuery
from backend.ml.embedder import Embedder
from backend.repositories import book as book_repo
from backend.schemas.book import BookDetail, BookListResponse
from backend.schemas.recommendation import SimilarBookItem
from backend.services.recommendation import RecommendationService

router = APIRouter()
MAX_SIMILAR_LIMIT = 50


@router.get("", response_model=BookListResponse)
def list_books(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=MAX_PG_INT),
    category_id: DbId | None = None,
    q: SearchQuery | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
):
    """Paginated book catalog with optional category and case-insensitive title filter."""
    items, total = book_repo.list_books(
        db, limit=limit, offset=offset, category_id=category_id, q=q
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{book_id}", response_model=BookDetail)
def get_book(
    book_id: DbId,
    db: Session = Depends(get_db),
):
    """Single book detail with description, source_categories, and optional emotions."""
    book = book_repo.get_book(db, book_id)
    if book is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Book not found"
        )
    return book


@router.get("/{book_id}/similar", response_model=list[SimilarBookItem])
def get_similar_books(
    book_id: DbId,
    limit: int = Query(default=8, ge=1, le=MAX_SIMILAR_LIMIT),
    db: Session = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
):
    """Return the closest catalog books to this book's stored embedding."""
    books = RecommendationService(db, embedder).similar(book_id, limit=limit)
    if books is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Book or embedding not found",
        )
    return books
