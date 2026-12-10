"""Book queries. Repositories return ORM rows/counts; routers turn them into schemas."""

from collections.abc import Sequence

from sqlalchemy import ColumnElement, Row, and_, func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from backend.models import Book, BookAuthor, BookEmbedding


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


def get_embedding(session: Session, book_id: int, *, model: str) -> list[float] | None:
    """Return one book's stored vector for the requested model, if present."""
    return session.scalar(
        select(BookEmbedding.embedding).where(
            BookEmbedding.book_id == book_id,
            BookEmbedding.model == model,
        )
    )


def nearest_books(
    session: Session,
    vector: Sequence[float],
    *,
    model: str,
    limit: int,
    category_id: int | None = None,
    exclude_id: int | None = None,
) -> Sequence[Row[tuple[Book, float]]]:
    """Books whose `model` vector is closest to `vector`, most similar first.

    Rows have `.Book` and `.similarity` (cosine, 1 = same direction). Exact
    search, no index. The category filter is in the WHERE clause, so
    `limit` counts books of that category only (pre-filter): small categories
    still get `limit` results. Books without a `model` vector are skipped.
    """
    distance = BookEmbedding.embedding.cosine_distance(vector)
    filters = _build_filters(category_id=category_id)
    if exclude_id is not None:
        filters.append(Book.id != exclude_id)

    stmt = (
        select(Book, (1 - distance).label("similarity"))
        # One vector per (book, model): joining on both keys avoids a row per model.
        .join(
            BookEmbedding,
            and_(BookEmbedding.book_id == Book.id, BookEmbedding.model == model),
        )
        .where(*filters)
        .options(
            joinedload(Book.category),
            joinedload(Book.emotions),  # the tone re-ranking reads them
            selectinload(Book.author_links).selectinload(BookAuthor.author),
        )
        .order_by(distance, Book.id)  # id breaks ties: stable results
        .limit(limit)
    )
    return session.execute(stmt).all()
