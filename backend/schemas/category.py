from pydantic import BaseModel, ConfigDict


class Category(BaseModel):
    """A category as returned to clients."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
