"""Exact nearest-neighbour search in pgvector (DEC-16), with designed vectors.

Vectors come from `vector()`: unit vectors whose cosines are known, so the
expected order is stated without a model. Query = e0 throughout:
    vector(1)     similarity  1.0
    vector(1, 1)  similarity  0.707
    vector(0, 1)  similarity  0.0
    vector(-1)    similarity -1.0
"""

import pytest

from backend.ml.embedder import MODEL_NAME
from backend.models import BookEmbedding
from backend.repositories import book as book_repo
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db

QUERY = vector(1)


def _titles(rows) -> list[str]:
    return [row.Book.title for row in rows]


def test_orders_by_similarity_and_returns_it(db_session):
    fiction = make_category(db_session)
    make_book(db_session, fiction, title="Orthogonal", embedding=vector(0, 1))
    make_book(db_session, fiction, title="Same", embedding=vector(1))
    make_book(db_session, fiction, title="Opposite", embedding=vector(-1))
    make_book(db_session, fiction, title="Close", embedding=vector(1, 1))

    rows = book_repo.nearest_books(db_session, QUERY, model=MODEL_NAME, limit=10)

    assert _titles(rows) == ["Same", "Close", "Orthogonal", "Opposite"]
    assert [row.similarity for row in rows] == pytest.approx(
        [1, 0.7071, 0, -1], abs=1e-4
    )


def test_limit_keeps_the_nearest(db_session):
    fiction = make_category(db_session)
    make_book(db_session, fiction, title="Far", embedding=vector(0, 1))
    make_book(db_session, fiction, title="Near", embedding=vector(1))

    rows = book_repo.nearest_books(db_session, QUERY, model=MODEL_NAME, limit=1)

    assert _titles(rows) == ["Near"]


def test_category_filter_applies_before_the_limit(db_session):
    # Pre-filter: the only Kids book is the farthest of all, and must still come
    # back with limit=1. A post-filter (nearest first, then keep Kids) returns [].
    fiction = make_category(db_session, "Fiction")
    kids = make_category(db_session, "Kids")
    for i in range(3):
        make_book(
            db_session, fiction, title=f"Fiction {i}", embedding=vector(1, 0.1 * i)
        )
    make_book(db_session, kids, title="Kids", embedding=vector(-1))

    rows = book_repo.nearest_books(
        db_session, QUERY, model=MODEL_NAME, limit=1, category_id=kids.id
    )

    assert _titles(rows) == ["Kids"]


def test_exclude_id_drops_that_book(db_session):
    fiction = make_category(db_session)
    seed_book = make_book(db_session, fiction, title="Seed", embedding=vector(1))
    make_book(db_session, fiction, title="Other", embedding=vector(1, 1))

    rows = book_repo.nearest_books(
        db_session, QUERY, model=MODEL_NAME, limit=10, exclude_id=seed_book.id
    )

    assert _titles(rows) == ["Other"]


def test_uses_only_vectors_of_the_requested_model(db_session):
    fiction = make_category(db_session)
    both = make_book(db_session, fiction, title="Both models", embedding=vector(1))
    db_session.add(
        BookEmbedding(book_id=both.id, model="other/model", embedding=vector(-1))
    )
    make_book(
        db_session,
        fiction,
        title="Other model only",
        embedding=vector(1),
        embedding_model="other/model",
    )
    make_book(db_session, fiction, title="No vector")

    rows = book_repo.nearest_books(db_session, QUERY, model=MODEL_NAME, limit=10)

    # Once (no duplicate row per model) and with this model's similarity.
    assert _titles(rows) == ["Both models"]
    assert rows[0].similarity == pytest.approx(1.0, abs=1e-4)


def test_loads_category_emotions_and_authors_in_a_fixed_number_of_queries(
    db_session, count_queries
):
    fiction = make_category(db_session, "Fiction")
    kids = make_category(db_session, "Kids")
    for i in range(6):
        make_book(
            db_session,
            fiction if i % 2 else kids,
            title=f"Book {i}",
            authors=[f"Author {i}", "Shared"],
            emotions=dict.fromkeys(
                ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
                0.1 * i,
            ),
            embedding=vector(1, 0.1 * i),
        )
    db_session.commit()
    db_session.expire_all()  # like a fresh request: nothing preloaded

    with count_queries() as sql:
        rows = book_repo.nearest_books(db_session, QUERY, model=MODEL_NAME, limit=6)
        loaded = [
            (
                r.Book.category.name,
                r.Book.emotions.joy,
                [a.author.name for a in r.Book.author_links],
            )
            for r in rows
        ]

    assert len(loaded) == 6
    assert loaded[0] == ("Kids", 0.0, ["Author 0", "Shared"])
    # (1) books + embeddings + categories + emotions, (2) book_authors, (3) authors
    assert len(sql) == 3
