from pydantic import BaseModel, ConfigDict

from backend.schemas.book import BookSummary


class RecommendationItem(BaseModel):
    """A recommendation result containing a book and its ranking scores."""

    model_config = ConfigDict(from_attributes=True)

    book: BookSummary
    similarity: float
    score: float
