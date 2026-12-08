from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, SmallInteger, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base

if TYPE_CHECKING:
    from backend.models.books import Book


class Author(Base):
    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Stored stripped: " Tolkien" and "Tolkien" would otherwise both pass UNIQUE.
    name: Mapped[str] = mapped_column(String(255), unique=True)

    book_links: Mapped[list["BookAuthor"]] = relationship(back_populates="author")


class BookAuthor(Base):
    """Many-to-many link between books and authors; `position` keeps author order."""

    __tablename__ = "book_authors"
    __table_args__ = (UniqueConstraint("book_id", "position"),)

    book_id: Mapped[int] = mapped_column(
        ForeignKey("books.id", ondelete="CASCADE"), primary_key=True
    )
    author_id: Mapped[int] = mapped_column(
        ForeignKey("authors.id", ondelete="RESTRICT"), primary_key=True
    )
    position: Mapped[int] = mapped_column(SmallInteger)

    book: Mapped["Book"] = relationship(back_populates="author_links")
    author: Mapped[Author] = relationship(back_populates="book_links")
