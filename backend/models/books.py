from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base
from backend.models.author import BookAuthor
from backend.models.category import Category

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2; HNSW (Phase 3) needs a fixed dimension


class Book(Base):
    __tablename__ = "books"

    id: Mapped[int] = mapped_column(primary_key=True)
    # ISBNs are identifiers, not numbers: 4,306 isbn10 start with 0, 450 contain X.
    isbn13: Mapped[str] = mapped_column(String(13), unique=True)
    isbn10: Mapped[str | None] = mapped_column(String(10), unique=True)
    title: Mapped[str] = mapped_column(Text)
    subtitle: Mapped[str | None] = mapped_column(Text)
    thumbnail: Mapped[str | None] = mapped_column(Text)
    # NOT NULL: the description is what gets embedded and searched.
    description: Mapped[str] = mapped_column(Text)
    published_year: Mapped[int | None]
    average_rating: Mapped[float | None] = mapped_column(Float)
    num_pages: Mapped[int | None]
    ratings_count: Mapped[int | None]
    category_id: Mapped[int] = mapped_column(
        ForeignKey("categories.id", ondelete="RESTRICT"), index=True
    )
    # Original Google Books category (479 values), kept as text only.
    source_categories: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # onupdate only fires for ORM updates; bulk upserts must set it themselves.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    category: Mapped[Category] = relationship(back_populates="books")
    # passive_deletes: let the database CASCADE instead of loading children first.
    author_links: Mapped[list[BookAuthor]] = relationship(
        back_populates="book",
        order_by=BookAuthor.position,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    emotions: Mapped["BookEmotions | None"] = relationship(
        back_populates="book", cascade="all, delete-orphan", passive_deletes=True
    )
    embeddings: Mapped[list["BookEmbedding"]] = relationship(
        back_populates="book", cascade="all, delete-orphan", passive_deletes=True
    )


class BookEmotions(Base):
    """Derived data (DEC-1): one row per book, written by the emotion model."""

    __tablename__ = "book_emotions"

    book_id: Mapped[int] = mapped_column(
        ForeignKey("books.id", ondelete="CASCADE"), primary_key=True
    )
    anger: Mapped[float] = mapped_column(Float)
    disgust: Mapped[float] = mapped_column(Float)
    fear: Mapped[float] = mapped_column(Float)
    joy: Mapped[float] = mapped_column(Float)
    neutral: Mapped[float] = mapped_column(Float)
    sadness: Mapped[float] = mapped_column(Float)
    surprise: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(100))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    book: Mapped[Book] = relationship(back_populates="emotions")


class BookEmbedding(Base):
    """Derived data (DEC-1): one row per (book, model); 384-dim models only."""

    __tablename__ = "book_embeddings"

    book_id: Mapped[int] = mapped_column(
        ForeignKey("books.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(String(100), primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    book: Mapped[Book] = relationship(back_populates="embeddings")
