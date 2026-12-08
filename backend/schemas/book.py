from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CategoryRef(BaseModel):
    """Minimal category representation embedded in book responses."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str


class BookSummary(BaseModel):
    """A book item in paginated list responses."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    isbn13: str
    isbn10: str | None
    title: str
    subtitle: str | None
    thumbnail: str | None
    published_year: int | None
    average_rating: float | None
    num_pages: int | None
    ratings_count: int | None
    category: CategoryRef
    # Book exposes `author_links` (ordered by BookAuthor.position), not `authors`.
    # validation_alias maps ORM `author_links` -> output field `authors` without
    # adding presentation properties to the SQLAlchemy model.
    authors: list[str] = Field(validation_alias="author_links")

    @field_validator("authors", mode="before")
    @classmethod
    def _extract_author_names(cls, value: Any) -> list[str]:
        return [link.author.name for link in value]


class BookListResponse(BaseModel):
    """Paginated response envelope for GET /books."""

    items: list[BookSummary]
    total: int
    limit: int
    offset: int
