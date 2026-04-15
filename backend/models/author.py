from backend.db.base import Base
from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import relationship


class Author(Base):
    __tablename__ = "authors"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, unique=True, index=True)

    # Relationship
    books = relationship("Book", back_populates="author")
