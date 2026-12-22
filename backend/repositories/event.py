"""Activity event log queries and mutations."""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.core.events import EventType
from backend.models import Event


def record(
    session: Session,
    *,
    event_type: EventType,
    user_id: int | None = None,
    query: str | None = None,
    payload: dict[str, Any] | None = None,
) -> None:
    """Append an event to the session (caller commits)."""
    session.add(
        Event(
            user_id=user_id,
            event_type=event_type,
            query=query,
            payload=payload,
        )
    )


def list_for_user(
    session: Session,
    user_id: int,
    *,
    limit: int,
    offset: int,
) -> tuple[Sequence[Event], int]:
    """Return a page of the user's events (newest first) and the total count."""
    total = session.scalar(
        select(func.count()).select_from(Event).where(Event.user_id == user_id)
    )
    items = session.scalars(
        select(Event)
        .where(Event.user_id == user_id)
        .order_by(Event.created_at.desc(), Event.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return items, total


def delete_for_user(session: Session, user_id: int) -> int:
    """Delete all events belonging to `user_id` and return the number of rows removed."""
    result = session.execute(delete(Event).where(Event.user_id == user_id))
    return result.rowcount
