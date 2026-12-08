"""Integration tests for backend.pipeline.seed against real Postgres."""

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from backend.models.author import Author, BookAuthor
from backend.models.books import Book, BookEmotions
from backend.models.category import Category
from backend.pipeline.seed import DEFAULT_CSV_PATH, EMOTION_COLUMNS, seed

pytestmark = pytest.mark.db

CSV_COLUMNS = [
    "isbn13",
    "isbn10",
    "title",
    "authors",
    "categories",
    "thumbnail",
    "description",
    "published_year",
    "average_rating",
    "num_pages",
    "ratings_count",
    "simple_categories",
    *EMOTION_COLUMNS,
]


def _write_sample_csv(path: Path, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_rows() -> list[dict]:
    base_emotions = {
        "anger": 0.1,
        "disgust": 0.05,
        "fear": 0.05,
        "joy": 0.5,
        "neutral": 0.2,
        "sadness": 0.05,
        "surprise": 0.05,
    }
    return [
        {
            "isbn13": "9780000000001",
            "isbn10": "0000000001",
            "title": "First Book",
            "authors": "Zed;Adam",
            "categories": "Fiction / General",
            "thumbnail": "https://example.com/1.jpg",
            "description": "First description",
            "published_year": 2001,
            "average_rating": 4.1,
            "num_pages": 200,
            "ratings_count": 10,
            "simple_categories": "Fiction",
            **base_emotions,
        },
        {
            "isbn13": "9780000000002",
            "isbn10": "0000000002",
            "title": "No Author No Cover",
            "authors": None,
            "categories": None,
            "thumbnail": None,
            "description": "Second description",
            "published_year": 2002,
            "average_rating": 3.8,
            "num_pages": 150,
            "ratings_count": 5,
            "simple_categories": "Nonfiction",
            **base_emotions,
        },
        {
            "isbn13": "9780000000003",
            "isbn10": "080442957X",
            "title": "Shared Author With X",
            "authors": "Adam",
            "categories": "Juvenile Fiction",
            "thumbnail": "https://example.com/3.jpg",
            "description": "Third description",
            "published_year": 2003,
            "average_rating": 4.5,
            "num_pages": 120,
            "ratings_count": 30,
            "simple_categories": "Children's Fiction",
            **base_emotions,
        },
        {
            "isbn13": "9780000000004",
            "isbn10": "0002005883",
            "title": "Leading Zero ISBN10",
            "authors": "Solo",
            "categories": "Juvenile Nonfiction",
            "thumbnail": "https://example.com/4.jpg",
            "description": "Fourth description",
            "published_year": 2004,
            "average_rating": 4.0,
            "num_pages": 180,
            "ratings_count": 15,
            "simple_categories": "Children's Nonfiction",
            **base_emotions,
        },
    ]


def _table_count(conn, model) -> int:
    return conn.execute(select(func.count()).select_from(model)).scalar_one()


def _snapshot(conn) -> dict[str, list[tuple]]:
    books = conn.execute(
        select(
            Book.id,
            Book.isbn13,
            Book.isbn10,
            Book.title,
            Book.subtitle,
            Book.thumbnail,
            Book.description,
            Book.published_year,
            Book.average_rating,
            Book.num_pages,
            Book.ratings_count,
            Book.category_id,
            Book.source_categories,
        ).order_by(Book.isbn13)
    ).all()
    categories = conn.execute(
        select(Category.id, Category.name).order_by(Category.name)
    ).all()
    authors = conn.execute(
        select(Author.id, Author.name).order_by(Author.name)
    ).all()
    links = conn.execute(
        select(
            BookAuthor.book_id, BookAuthor.author_id, BookAuthor.position
        ).order_by(BookAuthor.book_id, BookAuthor.position)
    ).all()
    emotions = conn.execute(
        select(
            BookEmotions.book_id,
            *(getattr(BookEmotions, c) for c in EMOTION_COLUMNS),
            BookEmotions.model_version,
        ).order_by(BookEmotions.book_id)
    ).all()
    return {
        "books": [tuple(r) for r in books],
        "categories": [tuple(r) for r in categories],
        "authors": [tuple(r) for r in authors],
        "book_authors": [tuple(r) for r in links],
        "book_emotions": [tuple(r) for r in emotions],
    }


def test_seed_row_counts_match_csv(migrated, tmp_path, sample_rows):
    csv_path = _write_sample_csv(tmp_path / "books.csv", sample_rows)

    counts = seed(migrated, csv_path)

    assert counts == {
        "categories": 4,
        "authors": 3,
        "books": 4,
        "book_authors": 4,
        "book_emotions": 4,
    }
    with migrated.connect() as conn:
        assert _table_count(conn, Category) == 4
        assert _table_count(conn, Author) == 3
        assert _table_count(conn, Book) == 4
        assert _table_count(conn, BookAuthor) == 4
        assert _table_count(conn, BookEmotions) == 4


def test_seed_preserves_author_order(migrated, tmp_path, sample_rows):
    csv_path = _write_sample_csv(tmp_path / "books.csv", sample_rows)
    seed(migrated, csv_path)

    with migrated.connect() as conn:
        rows = conn.execute(
            select(Author.name, BookAuthor.position)
            .join(BookAuthor, Author.id == BookAuthor.author_id)
            .join(Book, Book.id == BookAuthor.book_id)
            .where(Book.isbn13 == "9780000000001")
            .order_by(BookAuthor.position)
        ).all()

    assert rows == [("Zed", 0), ("Adam", 1)]


def test_seed_is_idempotent(migrated, tmp_path, sample_rows):
    csv_path = _write_sample_csv(tmp_path / "books.csv", sample_rows)

    seed(migrated, csv_path)
    with migrated.connect() as conn:
        first = _snapshot(conn)

    seed(migrated, csv_path)
    with migrated.connect() as conn:
        second = _snapshot(conn)

    assert first == second


def test_seed_updates_title_and_emotions_in_place_without_changing_book_id(
    migrated, tmp_path, sample_rows
):
    csv_path = _write_sample_csv(tmp_path / "books.csv", sample_rows)
    seed(migrated, csv_path)

    with migrated.connect() as conn:
        original_id = conn.execute(
            select(Book.id).where(Book.isbn13 == "9780000000001")
        ).scalar_one()

    sample_rows[0]["title"] = "Updated First Book"
    sample_rows[0]["joy"] = 0.9
    _write_sample_csv(csv_path, sample_rows)
    seed(migrated, csv_path)

    with migrated.connect() as conn:
        book_id, title = conn.execute(
            select(Book.id, Book.title).where(Book.isbn13 == "9780000000001")
        ).one()
        joy = conn.execute(
            select(BookEmotions.joy).where(BookEmotions.book_id == original_id)
        ).scalar_one()

    assert book_id == original_id
    assert title == "Updated First Book"
    assert joy == pytest.approx(0.9)


def test_seed_replaces_book_authors_when_author_is_removed(
    migrated, tmp_path, sample_rows
):
    csv_path = _write_sample_csv(tmp_path / "books.csv", sample_rows)
    seed(migrated, csv_path)

    sample_rows[0]["authors"] = "Adam"
    _write_sample_csv(csv_path, sample_rows)
    seed(migrated, csv_path)

    with migrated.connect() as conn:
        rows = conn.execute(
            select(Author.name, BookAuthor.position)
            .join(BookAuthor, Author.id == BookAuthor.author_id)
            .join(Book, Book.id == BookAuthor.book_id)
            .where(Book.isbn13 == "9780000000001")
            .order_by(BookAuthor.position)
        ).all()

    assert rows == [("Adam", 0)]


def test_seed_rolls_back_on_error(migrated, tmp_path, sample_rows):
    sample_rows[2]["description"] = None  # violates NOT NULL on books.description
    csv_path = _write_sample_csv(tmp_path / "bad.csv", sample_rows)

    with pytest.raises(IntegrityError):
        seed(migrated, csv_path)

    with migrated.connect() as conn:
        assert _table_count(conn, Category) == 0
        assert _table_count(conn, Author) == 0
        assert _table_count(conn, Book) == 0
        assert _table_count(conn, BookAuthor) == 0
        assert _table_count(conn, BookEmotions) == 0


@pytest.mark.slow
def test_seed_real_catalog(migrated):
    counts = seed(migrated, DEFAULT_CSV_PATH)

    assert counts["categories"] == 4
    assert counts["authors"] == 3569
    assert counts["books"] == 5197
    assert counts["book_emotions"] == 5197
    with migrated.connect() as conn:
        assert _table_count(conn, Book) == 5197
        assert _table_count(conn, Category) == 4
        assert _table_count(conn, Author) == 3569  # 3,571 raw names; 2 differ only by whitespace
        assert _table_count(conn, BookEmotions) == 5197
