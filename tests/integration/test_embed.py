"""Integration tests for backend.pipeline.embed against real Postgres.

A fake encoder stands in for the model: the tests check what the pipeline
decides to embed and how it writes, not the model itself (that is the job of
scripts/check_embedding_parity.py).
"""

import numpy as np
import pytest
from sqlalchemy import delete, func, insert, select

from backend.models import Book, BookEmbedding, Category
from backend.models.books import EMBEDDING_DIM
from backend.pipeline.embed import MODEL_NAME, embed_books

pytestmark = pytest.mark.db


class FakeEncoder:
    """Returns a constant vector per call and records every text it was given."""

    def __init__(self, value: float = 0.5):
        self.value = value
        self.texts: list[str] = []
        self.kwargs: list[dict] = []

    def encode(self, texts, **kwargs):
        self.texts.extend(texts)
        self.kwargs.append(kwargs)
        return np.full((len(texts), EMBEDDING_DIM), self.value, dtype=np.float32)


@pytest.fixture
def books(migrated) -> dict[str, int]:
    """Three books in a freshly migrated database: {isbn13: id}."""
    with migrated.begin() as conn:
        category_id = conn.execute(
            insert(Category).values(name="Fiction").returning(Category.id)
        ).scalar_one()
        rows = conn.execute(
            insert(Book).returning(Book.isbn13, Book.id),
            [
                {
                    "isbn13": f"978000000000{i}",
                    "title": f"Book {i}",
                    "description": f"Description {i}",
                    "category_id": category_id,
                }
                for i in range(1, 4)
            ],
        ).all()
    return dict(rows)


def _embeddings(engine, model: str = MODEL_NAME) -> dict[int, np.ndarray]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(BookEmbedding.book_id, BookEmbedding.embedding).where(
                BookEmbedding.model == model
            )
        ).all()
    return {book_id: np.asarray(vec) for book_id, vec in rows}


def test_embeds_every_book_with_the_text_format_and_model_name(migrated, books):
    encoder = FakeEncoder()

    count = embed_books(migrated, encoder, MODEL_NAME)

    assert count == 3
    assert sorted(encoder.texts) == [
        "9780000000001 Description 1",
        "9780000000002 Description 2",
        "9780000000003 Description 3",
    ]
    stored = _embeddings(migrated)
    assert set(stored) == set(books.values())
    assert all(vec.shape == (EMBEDDING_DIM,) for vec in stored.values())


def test_asks_the_encoder_for_unit_length_vectors(migrated, books):
    # pgvector ranks by cosine; Chroma ranked by L2. They agree only on
    # normalized vectors, so the pipeline must not rely on the model doing it.
    encoder = FakeEncoder()

    embed_books(migrated, encoder, MODEL_NAME)

    assert all(kw.get("normalize_embeddings") is True for kw in encoder.kwargs)


def test_second_run_embeds_nothing(migrated, books):
    embed_books(migrated, FakeEncoder(), MODEL_NAME)
    encoder = FakeEncoder()

    count = embed_books(migrated, encoder, MODEL_NAME)

    assert count == 0
    assert encoder.texts == []


def test_rerun_resumes_with_only_the_missing_books(migrated, books):
    embed_books(migrated, FakeEncoder(), MODEL_NAME)
    missing_id = books["9780000000002"]
    with migrated.begin() as conn:
        conn.execute(delete(BookEmbedding).where(BookEmbedding.book_id == missing_id))
    encoder = FakeEncoder()

    count = embed_books(migrated, encoder, MODEL_NAME)

    assert count == 1
    assert encoder.texts == ["9780000000002 Description 2"]
    assert set(_embeddings(migrated)) == set(books.values())


def test_force_reembeds_and_overwrites_in_place(migrated, books):
    embed_books(migrated, FakeEncoder(value=0.1), MODEL_NAME)

    count = embed_books(migrated, FakeEncoder(value=0.9), MODEL_NAME, force=True)

    assert count == 3
    stored = _embeddings(migrated)
    assert len(stored) == 3
    assert all(np.allclose(vec, 0.9) for vec in stored.values())


def test_small_batches_cover_every_book(migrated, books):
    encoder = FakeEncoder()

    count = embed_books(migrated, encoder, MODEL_NAME, batch_size=2)

    assert count == 3
    assert len(encoder.kwargs) == 2  # batches of 2 + 1
    assert len(_embeddings(migrated)) == 3


def test_vectors_of_different_models_coexist(migrated, books):
    embed_books(migrated, FakeEncoder(), MODEL_NAME)

    count = embed_books(migrated, FakeEncoder(), "other/model")

    assert count == 3
    with migrated.connect() as conn:
        total = conn.execute(
            select(func.count()).select_from(BookEmbedding)
        ).scalar_one()
    assert total == 6
