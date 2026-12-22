"""Small builders for API and repository tests.

Each test creates exactly the rows it needs, so the data a test depends on is
visible in the test itself. Only the fields a test cares about need passing;
the rest get valid defaults.
"""

import math
from itertools import count

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.ml.embedder import MODEL_NAME
from backend.models import (
    Author,
    Book,
    BookAuthor,
    BookEmbedding,
    BookEmotions,
    Category,
    User,
)
from backend.models.books import EMBEDDING_DIM

_isbn = count(1)
_user = count(1)


def make_user(
    session: Session,
    *,
    email: str | None = None,
    display_name: str | None = "Test User",
    google_sub: str | None = None,
) -> User:
    n = next(_user)
    user = User(
        google_sub=google_sub or f"google-sub-{n}",
        email=email or f"user{n}@example.com",
        display_name=display_name,
    )
    session.add(user)
    session.flush()
    return user


def make_category(session: Session, name: str = "Fiction") -> Category:
    category = Category(name=name)
    session.add(category)
    session.flush()
    return category


def make_book(
    session: Session,
    category: Category,
    *,
    title: str = "A Book",
    authors: list[str] = (),
    emotions: dict[str, float] | None = None,
    embedding: list[float] | None = None,
    embedding_model: str = MODEL_NAME,
    **fields,
) -> Book:
    """Create a book; authors are reused by name and keep the given order.

    `embedding` (384 floats, see `vector()`) is stored under `embedding_model`.
    """
    n = next(_isbn)
    book = Book(
        isbn13=fields.pop("isbn13", f"{9780000000000 + n}"),
        title=title,
        description=fields.pop("description", f"Description of {title}"),
        category=category,
        **fields,
    )
    session.add(book)
    session.flush()

    for position, name in enumerate(authors):
        author = session.scalar(select(Author).where(Author.name == name))
        if author is None:
            author = Author(name=name)
            session.add(author)
            session.flush()
        session.add(BookAuthor(book_id=book.id, author_id=author.id, position=position))

    if emotions is not None:
        session.add(BookEmotions(book_id=book.id, model_version="test", **emotions))

    if embedding is not None:
        session.add(
            BookEmbedding(book_id=book.id, model=embedding_model, embedding=embedding)
        )

    session.flush()
    return book


def vector(*weights: float, dim: int = EMBEDDING_DIM) -> list[float]:
    """Unit vector with the given leading components, e.g. vector(1, 1) = (e0+e1)/√2.

    Cosine between such vectors is known in advance, so tests can state the
    exact expected ranking without a model.
    """
    values = list(weights) + [0.0] * (dim - len(weights))
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]
