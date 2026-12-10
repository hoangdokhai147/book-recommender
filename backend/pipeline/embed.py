"""Embed book descriptions into book_embeddings (pgvector).

Run after seed: uv run python -m backend.pipeline.embed [--force]

Idempotent by skipping: books that already have a vector for the model are left
alone, so an interrupted run resumes where it stopped. Each batch commits on its
own for that reason (unlike seed, which is all-or-nothing).
"""

import argparse
import time
from typing import Any, Protocol

import numpy as np
from sqlalchemy import Engine, and_, func, select
from sqlalchemy.dialects.postgresql import insert

from backend.ml.embedder import MODEL_NAME
from backend.models import Book, BookEmbedding

__all__ = ["MODEL_NAME", "build_embedding_text", "embed_books"]
DEFAULT_BATCH_SIZE = 256


class Encoder(Protocol):
    """What the pipeline needs from a model; SentenceTransformer satisfies it."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray: ...


def build_embedding_text(isbn13: str, description: str) -> str:
    """Same text as the CSV's tagged_description (without the .txt quoting bug)."""
    return f"{isbn13} {description}"


def select_books_to_embed(conn, model: str, force: bool) -> list[tuple[int, str]]:
    """Return (book_id, text) for books without a vector for `model` (all if force)."""
    stmt = select(Book.id, Book.isbn13, Book.description).order_by(Book.id)
    if not force:
        stmt = stmt.outerjoin(
            BookEmbedding,
            and_(BookEmbedding.book_id == Book.id, BookEmbedding.model == model),
        ).where(BookEmbedding.book_id.is_(None))
    return [
        (book_id, build_embedding_text(isbn13, description))
        for book_id, isbn13, description in conn.execute(stmt)
    ]


def upsert_embeddings(conn, rows: list[dict[str, Any]], model: str) -> None:
    """Write {book_id, embedding} rows for `model`, overwriting existing vectors."""
    stmt = insert(BookEmbedding)
    stmt = stmt.on_conflict_do_update(
        index_elements=[BookEmbedding.book_id, BookEmbedding.model],
        set_={"embedding": stmt.excluded.embedding, "updated_at": func.now()},
    )
    conn.execute(stmt, [{**row, "model": model} for row in rows])


def embed_books(
    engine: Engine,
    encoder: Encoder,
    model: str,
    force: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Embed the books that need it; return how many were embedded."""
    with engine.connect() as conn:
        todo = select_books_to_embed(conn, model, force)

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        vectors = encoder.encode(
            [text for _, text in batch],
            # Cosine (pgvector) and L2 (Chroma) rank alike only on unit vectors.
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        with engine.begin() as conn:
            upsert_embeddings(
                conn,
                [
                    {"book_id": book_id, "embedding": vector}
                    for (book_id, _), vector in zip(batch, vectors, strict=True)
                ],
                model,
            )
        print(f"  {min(start + batch_size, len(todo))}/{len(todo)}", flush=True)

    return len(todo)


def main() -> None:
    # Heavy imports stay here so tests and the API never load torch.
    from sentence_transformers import SentenceTransformer

    from backend.db.session import engine

    parser = argparse.ArgumentParser(description="Embed book descriptions.")
    parser.add_argument("--force", action="store_true", help="re-embed every book")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    started = time.perf_counter()
    encoder = SentenceTransformer(MODEL_NAME)
    print(f"Loaded {MODEL_NAME} on {encoder.device}")
    count = embed_books(engine, encoder, MODEL_NAME, args.force, args.batch_size)
    print(f"Embedded {count} books in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
