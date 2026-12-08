"""Small builders for API and repository tests.

Each test creates exactly the rows it needs, so the data a test depends on is
visible in the test itself. Only the fields a test cares about need passing;
the rest get valid defaults.
"""

from itertools import count

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Author, Book, BookAuthor, BookEmotions, Category

_isbn = count(1)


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
    **fields,
) -> Book:
    """Create a book; authors are reused by name and keep the given order."""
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
        session.add(
            BookEmotions(book_id=book.id, model_version="test", **emotions)
        )

    session.flush()
    return book
