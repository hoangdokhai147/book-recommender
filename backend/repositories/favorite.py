"""Favorite queries and mutations. Scoped to a single user_id."""

from collections.abc import Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, joinedload, selectinload

from backend.models import Book, BookAuthor, Favorite


def list_for_user(
    session: Session,
    user_id: int,
    *,
    limit: int,
    offset: int,
) -> tuple[Sequence[Book], int]:
    """Return a page of the user's saved books and the total saved count."""
    total = session.scalar(
        select(func.count()).select_from(Favorite).where(Favorite.user_id == user_id)
    )
    items = session.scalars(
        select(Book)
        .join(Favorite, Favorite.book_id == Book.id)
        .where(Favorite.user_id == user_id)
        .options(
            joinedload(Book.category),
            selectinload(Book.author_links).selectinload(BookAuthor.author),
        )
        .order_by(Favorite.created_at.desc(), Book.id)
        .limit(limit)
        .offset(offset)
    ).all()
    return items, total


def add(session: Session, user_id: int, book_id: int) -> bool:
    """Save a book for the user. Return True if newly added, False if already saved."""
    stmt = (
        insert(Favorite)
        .values(user_id=user_id, book_id=book_id)
        .on_conflict_do_nothing(index_elements=[Favorite.user_id, Favorite.book_id])
        .returning(Favorite.book_id)
    )
    return session.scalar(stmt) is not None


def remove(session: Session, user_id: int, book_id: int) -> bool:
    """Remove a saved book for the user. Return True if removed, False if absent."""
    result = session.execute(
        delete(Favorite).where(
            Favorite.user_id == user_id,
            Favorite.book_id == book_id,
        )
    )
    return result.rowcount > 0


def saved_book_ids(session: Session, user_id: int, book_ids: Sequence[int]) -> set[int]:
    """Which of `book_ids` this user has saved.

    One query for a whole page of results, so rendering a filled or empty heart
    per book costs nothing per book.
    """
    if not book_ids:
        return set()
    return set(
        session.scalars(
            select(Favorite.book_id).where(
                Favorite.user_id == user_id, Favorite.book_id.in_(book_ids)
            )
        ).all()
    )
