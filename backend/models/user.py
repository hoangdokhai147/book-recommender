from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base

if TYPE_CHECKING:
    from backend.models.books import Book


class User(Base):
    """A person who signed in with Google (DEC-21): no password is ever stored."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Google's `sub` is the identity: stable for life and never reassigned.
    # An email can move between accounts, so keying on it would lose a user's
    # favorites the day they change address.
    google_sub: Mapped[str] = mapped_column(String(255), unique=True)
    # Deliberately NOT unique: if an address moves to another Google account,
    # a UNIQUE here would reject a legitimate login.
    email: Mapped[str] = mapped_column(Text, index=True)
    display_name: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # passive_deletes: let the database CASCADE instead of loading children first.
    favorites: Mapped[list["Favorite"]] = relationship(
        back_populates="user", cascade="all, delete", passive_deletes=True
    )


class Favorite(Base):
    """A book a user saved. User data: it cannot be rebuilt by the pipeline."""

    __tablename__ = "favorites"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    # RESTRICT, unlike the CASCADE used for derived rows (emotions, embeddings):
    # a catalog mistake must fail loudly, not silently delete what people saved.
    book_id: Mapped[int] = mapped_column(
        ForeignKey("books.id", ondelete="RESTRICT"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped[User] = relationship(back_populates="favorites")
    book: Mapped["Book"] = relationship()


class Event(Base):
    """Append-only product event log (DEC-23).

    Not the ops log: that one carries no query string. This table is
    the user's own activity, kept to build a search history, to reproduce poor
    results, and to grow the evaluation set with real queries.
    """

    __tablename__ = "events"
    # Serves "my recent activity"; analytics indexes wait until they are needed.
    __table_args__ = (Index("ix_events_user_id_created_at", "user_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # NULL for anonymous visitors: the query is still useful as evaluation data
    # without being tied to a person.
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=False
    )
    # Validated in Python (EventType), not a Postgres ENUM, so a new event type
    # needs no migration. Same approach as Tone.
    event_type: Mapped[str] = mapped_column(String(50))
    # Its own column, not part of `payload`: this is the field DEC-23 is about,
    # and it gets filtered and exported to extend the eval set.
    query: Mapped[str | None] = mapped_column(Text)
    # Per-event-type details (book_id, category_id, tone, result_count). JSONB
    # keeps the table narrow and lets Phase 6 add event types without a
    # migration; the trade-off is no foreign keys inside it.
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped[User | None] = relationship()
