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
