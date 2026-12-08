from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend import models
from backend.api.dependency import get_db
from backend.schema.categories import Category, CategoryCreate, CategoryUpdate

router = APIRouter()


@router.get("/", response_model=List[Category])
def list_category(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    """
    Get list of categories, paginate sample use skip/limit
    """
    categories = db.query(models.Category).offset(skip).limit(limit=limit).all()
    return categories


@router.get("/{category_id}", response_model=Category)
def get_category(category_id: int, db: Session = Depends(get_db)):
    """
    Get category detail by id
    """
    category = (
        db.query(models.Category).filter(models.Category.id == category_id).first()
    )
    if not category:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Category not found",
        )
    return category


@router.post("/", response_model=Category, status_code=status.HTTP_201_CREATED)
def create_category(category_in: CategoryCreate, db: Session = Depends(get_db)):
    """
    Create a new category. Check unique name
    """
    existing = (
        db.query(models.Category)
        .filter(models.Category.name == category_in.name)
        .first()
    )

    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Category with this name is already exists",
        )

    category = models.Category(name=category_in.name)
    db.add(category)
    db.commit()
    db.refresh(category)

    return category
