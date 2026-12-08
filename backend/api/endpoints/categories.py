from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.dependency import get_db
from backend.repositories import category as category_repo
from backend.schemas.category import Category

router = APIRouter()


@router.get("", response_model=list[Category])
def list_categories(db: Session = Depends(get_db)):
    """All categories with their book counts (4 in the catalog: no pagination)."""
    return category_repo.list_with_book_count(db)
