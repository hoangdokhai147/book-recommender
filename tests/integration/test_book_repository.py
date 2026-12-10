"""Query logic of the book repository (no HTTP)."""

import pytest

from backend.ml.embedder import MODEL_NAME
from backend.models.books import BookEmbedding
from backend.repositories import book as book_repo
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db


def test_filters_by_category_id(db_session):
    fiction = make_category(db_session, "Fiction")
    nonfiction = make_category(db_session, "Nonfiction")
    b1 = make_book(db_session, fiction, title="Dune")
    make_book(db_session, nonfiction, title="Sapiens")

    items, total = book_repo.list_books(db_session, category_id=fiction.id)

    assert total == 1
    assert [b.id for b in items] == [b1.id]


def test_filters_by_title_case_insensitively(db_session):
    fiction = make_category(db_session, "Fiction")
    b1 = make_book(db_session, fiction, title="The Hobbit")
    b2 = make_book(db_session, fiction, title="HOBBITON Tales")
    make_book(db_session, fiction, title="Dune")

    items, total = book_repo.list_books(db_session, q="hobbit")

    assert total == 2
    assert [b.id for b in items] == [b2.id, b1.id]  # ordered by title, id


def test_orders_stably_by_title_then_id_across_pages(db_session):
    fiction = make_category(db_session, "Fiction")
    b1 = make_book(db_session, fiction, title="Same Title")
    b2 = make_book(db_session, fiction, title="Same Title")
    b3 = make_book(db_session, fiction, title="Zebra")

    page1, total1 = book_repo.list_books(db_session, limit=1, offset=0)
    page2, total2 = book_repo.list_books(db_session, limit=1, offset=1)
    page3, total3 = book_repo.list_books(db_session, limit=1, offset=2)

    assert total1 == total2 == total3 == 3
    seen_ids = [b.id for b in (*page1, *page2, *page3)]
    assert seen_ids == [b1.id, b2.id, b3.id]
    assert len(set(seen_ids)) == 3


def test_total_counts_all_matching_books_not_page_size(db_session):
    fiction = make_category(db_session, "Fiction")
    nonfiction = make_category(db_session, "Nonfiction")
    make_book(db_session, fiction, title="Alpha")
    make_book(db_session, fiction, title="Beta")
    make_book(db_session, fiction, title="Gamma")
    make_book(db_session, nonfiction, title="Other")

    items, total = book_repo.list_books(
        db_session, category_id=fiction.id, limit=2, offset=0
    )

    assert len(items) == 2
    assert total == 3


def test_preserves_author_order(db_session):
    fiction = make_category(db_session, "Fiction")
    make_book(db_session, fiction, title="Collab", authors=["Zed", "Adam", "Mona"])

    items, _ = book_repo.list_books(db_session)

    assert [link.author.name for link in items[0].author_links] == [
        "Zed",
        "Adam",
        "Mona",
    ]


def test_escapes_like_wildcards_in_q(db_session):
    fiction = make_category(db_session, "Fiction")
    percent_book = make_book(db_session, fiction, title="100% Pure")
    make_book(db_session, fiction, title="Pure Python")

    pct_items, pct_total = book_repo.list_books(db_session, q="%")
    underscore_items, underscore_total = book_repo.list_books(db_session, q="_")

    assert pct_total == 1
    assert [b.id for b in pct_items] == [percent_book.id]
    assert underscore_total == 0
    assert list(underscore_items) == []


def test_get_book_returns_book_with_authors_and_emotions(db_session):
    fiction = make_category(db_session, "Fiction")
    emotions = {
        "anger": 0.1,
        "disgust": 0.05,
        "fear": 0.15,
        "joy": 0.4,
        "neutral": 0.2,
        "sadness": 0.05,
        "surprise": 0.05,
    }
    book = make_book(
        db_session,
        fiction,
        title="Dune",
        authors=["Zed", "Adam"],
        emotions=emotions,
    )
    db_session.expire_all()

    found = book_repo.get_book(db_session, book.id)

    assert found is not None
    assert found.id == book.id
    assert [link.author.name for link in found.author_links] == ["Zed", "Adam"]
    assert found.emotions is not None
    assert found.emotions.joy == 0.4


def test_get_book_returns_none_when_missing(db_session):
    assert book_repo.get_book(db_session, 999999) is None


def test_get_embedding_filters_by_model_in_one_query(db_session, count_queries):
    fiction = make_category(db_session)
    book = make_book(db_session, fiction, embedding=vector(1))
    other_model = "other-model"
    other_vector = vector(0, 1)
    db_session.add(
        BookEmbedding(book_id=book.id, model=other_model, embedding=other_vector)
    )
    book_id = book.id
    db_session.commit()
    db_session.expire_all()

    with count_queries() as sql_primary:
        primary_embedding = book_repo.get_embedding(
            db_session, book_id, model=MODEL_NAME
        )
    with count_queries() as sql_other:
        secondary_embedding = book_repo.get_embedding(
            db_session, book_id, model=other_model
        )

    assert primary_embedding == pytest.approx(vector(1))
    assert secondary_embedding == pytest.approx(other_vector)
    assert len(sql_primary) == len(sql_other) == 1


def test_get_embedding_returns_none_when_model_or_book_is_missing(db_session):
    fiction = make_category(db_session)
    book = make_book(db_session, fiction, embedding=vector(1))

    assert book_repo.get_embedding(db_session, book.id, model="other-model") is None
    assert book_repo.get_embedding(db_session, 999999, model=MODEL_NAME) is None
