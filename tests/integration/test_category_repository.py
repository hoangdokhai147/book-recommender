"""Query logic of the category repository (no HTTP)."""

import pytest

from backend.repositories import category as category_repo
from tests.integration.factories import make_book, make_category

pytestmark = pytest.mark.db


def test_counts_books_per_category_ordered_by_name(db_session):
    fiction = make_category(db_session, "Fiction")
    nonfiction = make_category(db_session, "Nonfiction")
    make_book(db_session, fiction)
    make_book(db_session, fiction)
    make_book(db_session, nonfiction)

    rows = category_repo.list_with_book_count(db_session)

    assert [(r.name, r.book_count) for r in rows] == [
        ("Fiction", 2),
        ("Nonfiction", 1),
    ]


def test_category_without_books_counts_zero(db_session):
    # Catches an inner join (category disappears) and COUNT(*) (counts 1).
    make_category(db_session, "Poetry")

    rows = category_repo.list_with_book_count(db_session)

    assert [(r.name, r.book_count) for r in rows] == [("Poetry", 0)]


def test_authors_do_not_inflate_the_count(db_session):
    # A join through book_authors would count this book twice.
    fiction = make_category(db_session, "Fiction")
    make_book(db_session, fiction, authors=["Zed", "Adam"])

    rows = category_repo.list_with_book_count(db_session)

    assert rows[0].book_count == 1
