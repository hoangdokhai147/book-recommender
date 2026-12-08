from backend.db.base import Base
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    VARCHAR,
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func


class Book(Base):
    __tablename__ = "books"

    id = Column(Integer, primary_key=True)

    isbn13 = Column(VARCHAR(13), unique=True, nullable=False)
    isbn10 = Column(VARCHAR(10), unique=True, nullable=True)

    title = Column(VARCHAR(255), index=True, nullable=False)
    subtitle = Column(VARCHAR(255), nullable=True)

    thumbnail = Column(String, nullable=True)  # Saved path or direct URL
    description = Column(Text, nullable=True)

    published_year = Column(Integer, index=True, nullable=True)

    average_rating = Column(Float, nullable=True)
    num_pages = Column(Integer, nullable=True)
    ratings_count = Column(Integer, nullable=True)

    created_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Relationships with Author, Category
    author_id = Column(
        Integer,
        ForeignKey("authors.id", ondelete="RESTRICT"),
        nullable=False,
    )
    category_id = Column(
        Integer,
        ForeignKey("categories.id", ondelete="RESTRICT"),
        nullable=False,
    )
    author = relationship("Author", back_populates="books")
    category = relationship("Category", back_populates="books")
