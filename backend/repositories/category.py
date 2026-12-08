"""Category queries. Repositories return rows; routers turn them into schemas."""

from collections.abc import Sequence

from sqlalchemy import Row, func, select
from sqlalchemy.orm import Session

from backend.models import Book, Category


def list_with_book_count(session: Session) -> Sequence[Row[tuple[int, str, int]]]:
    """Every category with its number of books, ordered by name, in one query.

    LEFT JOIN + COUNT(books.id) keeps categories without books (count 0);
    an inner join would drop them and COUNT(*) would count them as 1.
    """
    stmt = (
        select(Category.id, Category.name, func.count(Book.id).label("book_count"))
        .outerjoin(Book, Book.category_id == Category.id)
        .group_by(Category.id)
        .order_by(Category.name)
    )
    return session.execute(stmt).all()
