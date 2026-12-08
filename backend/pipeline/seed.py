import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from backend.models.author import Author, BookAuthor
from backend.models.books import Book, BookEmotions
from backend.models.category import Category

EMOTION_MODEL_VERSION = "j-hartmann/emotion-english-distilroberta-base"
EMOTION_COLUMNS = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]
DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parents[2] / "data/processed/books_with_emotions.csv"
)


def _none_if_na(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    return value


def _to_int(value: Any) -> int | None:
    cleaned = _none_if_na(value)
    return None if cleaned is None else int(cleaned)


def _to_float(value: Any) -> float | None:
    cleaned = _none_if_na(value)
    return None if cleaned is None else float(cleaned)


# --- Read ---


def read_catalog(path: Path) -> pd.DataFrame:
    """Read processed CSV with string ISBNs and Python None instead of NaN."""
    df = pd.read_csv(path, dtype={"isbn13": str, "isbn10": str})
    return df.astype(object).where(df.notna(), None)


# --- Transform ---


def parse_authors(raw: str | None) -> list[str]:
    """Split 'A;B' into stripped, deduplicated author names preserving order."""
    if raw is None or pd.isna(raw):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for part in str(raw).split(";"):
        name = part.strip()
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return result


def to_book_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Map catalog DataFrame rows to `books` table dicts (without category_id)."""
    rows: list[dict[str, Any]] = []
    for record in df.to_dict(orient="records"):
        rows.append(
            {
                "isbn13": _none_if_na(record["isbn13"]),
                "isbn10": _none_if_na(record.get("isbn10")),
                "title": _none_if_na(record["title"]),
                "subtitle": _none_if_na(record.get("subtitle")),
                "thumbnail": _none_if_na(record.get("thumbnail")),
                "description": _none_if_na(record["description"]),
                "published_year": _to_int(record.get("published_year")),
                "average_rating": _to_float(record.get("average_rating")),
                "num_pages": _to_int(record.get("num_pages")),
                "ratings_count": _to_int(record.get("ratings_count")),
                "source_categories": _none_if_na(record.get("categories")),
            }
        )
    return rows


# --- Load  ---


def _upsert_named_lookup(conn, model, names: Iterable[str]) -> dict[str, int]:
    unique_names = list(dict.fromkeys(n for n in names if n))
    if not unique_names:
        return {}

    stmt = insert(model).on_conflict_do_nothing(index_elements=[model.name])
    conn.execute(stmt, [{"name": name} for name in unique_names])

    rows = conn.execute(
        select(model.id, model.name).where(model.name.in_(unique_names))
    ).all()
    return {name: row_id for row_id, name in rows}


def upsert_categories(conn, names: Iterable[str]) -> dict[str, int]:
    """Insert missing categories and return {name: id}."""
    return _upsert_named_lookup(conn, Category, names)


def upsert_authors(conn, names: Iterable[str]) -> dict[str, int]:
    """Insert missing authors and return {name: id}."""
    return _upsert_named_lookup(conn, Author, names)


def upsert_books(conn, rows: list[dict[str, Any]]) -> dict[str, int]:
    """Upsert books on isbn13 and return {isbn13: id}."""
    if not rows:
        return {}

    stmt = insert(Book)
    update_keys = [k for k in rows[0] if k != "isbn13"]
    set_clause = {k: stmt.excluded[k] for k in update_keys}
    set_clause["updated_at"] = func.now()
    upsert_stmt = stmt.on_conflict_do_update(
        index_elements=[Book.isbn13], set_=set_clause
    ).returning(Book.id, Book.isbn13)
    return {
        isbn13: book_id for book_id, isbn13 in conn.execute(upsert_stmt, rows).all()
    }


def replace_book_authors(
    conn,
    authors_by_isbn: dict[str, list[str]],
    book_ids: dict[str, int],
    author_ids: dict[str, int],
) -> None:
    """Replace book_authors links for the given books so removed authors are pruned."""
    target_book_ids = [book_ids[isbn] for isbn in authors_by_isbn if isbn in book_ids]
    if target_book_ids:
        conn.execute(delete(BookAuthor).where(BookAuthor.book_id.in_(target_book_ids)))

    links = [
        {
            "book_id": book_ids[isbn],
            "author_id": author_ids[author_name],
            "position": pos,
        }
        for isbn, names in authors_by_isbn.items()
        if isbn in book_ids
        for pos, author_name in enumerate(names)
    ]
    if links:
        conn.execute(insert(BookAuthor), links)


def upsert_emotions(
    conn,
    df: pd.DataFrame,
    book_ids: dict[str, int],
    model_version: str = EMOTION_MODEL_VERSION,
) -> None:
    """Upsert 7-emotion scores per book."""
    if df.empty:
        return

    payload = [
        {
            "book_id": book_ids[record["isbn13"]],
            **{col: float(record[col]) for col in EMOTION_COLUMNS},
            "model_version": model_version,
        }
        for record in df.to_dict(orient="records")
    ]
    stmt = insert(BookEmotions)
    set_clause = {col: stmt.excluded[col] for col in EMOTION_COLUMNS}
    set_clause["model_version"] = stmt.excluded.model_version
    set_clause["updated_at"] = func.now()
    upsert_stmt = stmt.on_conflict_do_update(
        index_elements=[BookEmotions.book_id], set_=set_clause
    )
    conn.execute(upsert_stmt, payload)


# --- Orchestration ---


def seed(engine, csv_path: Path) -> dict[str, int]:
    """Load catalog CSV into Postgres inside a single transaction."""
    df = read_catalog(csv_path)
    authors_by_isbn = {
        record["isbn13"]: parse_authors(record.get("authors"))
        for record in df.to_dict(orient="records")
    }
    all_author_names = [name for names in authors_by_isbn.values() for name in names]
    raw_book_rows = to_book_rows(df)
    categories_col = df["simple_categories"].tolist()

    with engine.begin() as conn:
        category_ids = upsert_categories(conn, categories_col)
        author_ids = upsert_authors(conn, all_author_names)
        book_rows = [
            {**row, "category_id": category_ids[cat]}
            for row, cat in zip(raw_book_rows, categories_col, strict=True)
        ]
        book_ids = upsert_books(conn, book_rows)
        replace_book_authors(conn, authors_by_isbn, book_ids, author_ids)
        upsert_emotions(conn, df, book_ids, EMOTION_MODEL_VERSION)

    return {
        "categories": len(category_ids),
        "authors": len(author_ids),
        "books": len(book_ids),
        "book_authors": sum(len(names) for names in authors_by_isbn.values()),
        "book_emotions": len(df),
    }


def main() -> None:
    from backend.db.session import engine

    parser = argparse.ArgumentParser(description="Seed Postgres from catalog CSV.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    args = parser.parse_args()
    counts = seed(engine, args.csv)
    print(f"Seeded: {counts}")


if __name__ == "__main__":
    main()
