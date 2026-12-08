from pydantic import BaseModel, ConfigDict


class Category(BaseModel):
    """A category as returned to clients."""

    # from_attributes: build from ORM objects or SQLAlchemy rows (attribute access).
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    book_count: int
