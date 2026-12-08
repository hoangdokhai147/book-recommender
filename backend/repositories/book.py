"""Book queries. Repositories return ORM rows/counts; routers turn them into schemas."""

from collections.abc import Sequence

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from backend.models import Book, BookAuthor


def _build_filters(
    *, category_id: int | None = None, q: str | None = None
) -> list[ColumnElement[bool]]:
    """Build shared WHERE clauses for both the COUNT and data queries."""
    filters: list[ColumnElement[bool]] = []
    if category_id is not None:
        filters.append(Book.category_id == category_id)
    if q:
        filters.append(Book.title.icontains(q, autoescape=True))
    return filters


def list_books(
    session: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    category_id: int | None = None,
    q: str | None = None,
) -> tuple[Sequence[Book], int]:
    """Return a page of books and the total matching count.

    Orders by (title, id) for deterministic pagination when titles collide,
    """
    filters = _build_filters(category_id=category_id, q=q)

    total = session.scalar(select(func.count(Book.id)).where(*filters))
    items = session.scalars(
        select(Book)
        .where(*filters)
        .options(
            joinedload(Book.category),
            selectinload(Book.author_links).selectinload(BookAuthor.author),
        )
        .order_by(Book.title, Book.id)
        .limit(limit)
        .offset(offset)
    ).all()
    return items, total


def get_book(session: Session, book_id: int) -> Book | None:
    """Return a single book by id with category, emotions, and ordered authors."""
    return session.scalar(
        select(Book)
        .where(Book.id == book_id)
        .options(
            joinedload(Book.category),
            joinedload(Book.emotions),
            selectinload(Book.author_links).selectinload(BookAuthor.author),
        )
    )
