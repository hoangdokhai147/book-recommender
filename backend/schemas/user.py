from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.schemas.book import BookSummary


class Me(BaseModel):
    """Profile of the signed-in user returned by GET /me."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    display_name: str | None


class FavoriteListResponse(BaseModel):
    """Paginated response envelope for GET /favorites."""

    items: list[BookSummary]
    total: int
    limit: int
    offset: int


class EventItem(BaseModel):
    """One activity row returned by GET /me/history."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    event_type: str
    query: str | None
    payload: dict[str, Any] | None
    created_at: datetime


class HistoryListResponse(BaseModel):
    """Paginated response envelope for GET /me/history."""

    items: list[EventItem]
    total: int
    limit: int
    offset: int


class DeletedHistoryResponse(BaseModel):
    """Count of deleted history rows returned by DELETE /me/history."""

    deleted: int
