from db.base import Base
from sqlalchemy import Column, Float, ForeignKey, Integer, String, Text, VARCHAR
from sqlalchemy.orm import relationship


class Book(Base):
    __tablename__ = "books"

    id = Column(Integer, primary_key=True)

    isbn13 = Column(VARCHAR(13), unique=True, nullable=False)
    isbn10 = Column(VARCHAR(10), unique=True, nullable=True)

    title = Column(VARCHAR(255), index=True, nullable=False)
    subtitle = Column(VARCHAR(255), nullable=True)

    thumbnail = Column(String, nullable=True)
    description = Column(Text, nullable=True)

    published_year = Column(Integer, index=True, nullable=True)

    average_rating = Column(Float, nullable=True)
    num_pages = Column(Integer, nullable=True)
    ratings_count = Column(Integer, nullable=True)

    # Relationships
    author_id = Column(Integer, ForeignKey("authors.id"), nullable=False)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=False)
