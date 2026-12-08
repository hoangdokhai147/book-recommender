"""Compare the pgvector embeddings with the prototype's Chroma store.

Usage (from the repo root, after seed + embed on the dev database):
    uv run python scripts/check_embedding_parity.py

Two checks:
1. Per-book cosine between the Chroma vector and the pgvector vector, split by
   whether the embedded text is identical. Chroma embedded the lines of
   tagged_description.txt, 861 of which carry CSV quoting ('"isbn ""text""');
   pgvector embeds the clean text. Identical-text books are the control group:
   their cosine must be ~1, proving same model and same normalization.
2. Top-50 overlap on the 30 eval queries. The same query vector is used
   everywhere, and three rankings are compared so each difference has one cause:
     chroma_hnsw  what the prototype returns (approximate HNSW index)
     chroma_exact brute force over the Chroma vectors
     pgvector     brute force (no index yet) over the new vectors
   chroma_hnsw vs chroma_exact isolates the ANN index;
   chroma_exact vs pgvector isolates the text change.
"""

import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy import select

sys.path.append(str(Path(__file__).resolve().parents[1]))

from backend.db.session import engine  # noqa: E402
from backend.models import Book, BookEmbedding  # noqa: E402
from backend.pipeline.embed import MODEL_NAME, build_embedding_text  # noqa: E402
from src import config, evaluation  # noqa: E402

TOP_K = 50
QUERIES = Path(__file__).resolve().parents[1] / "data" / "eval" / "queries.csv"


def parse_isbn(document: str) -> str:
    return document.strip().strip('"').split()[0]


def load_chroma():
    collection = chromadb.PersistentClient(config.DB_DIR).get_collection("langchain")
    data = collection.get(include=["embeddings", "documents"])
    isbns = [parse_isbn(doc) for doc in data["documents"]]
    vectors = dict(zip(isbns, np.asarray(data["embeddings"]), strict=True))
    texts = dict(zip(isbns, data["documents"], strict=True))
    return collection, vectors, texts


def load_pgvector():
    with engine.connect() as conn:
        rows = conn.execute(
            select(Book.isbn13, Book.description, BookEmbedding.embedding)
            .join(BookEmbedding, BookEmbedding.book_id == Book.id)
            .where(BookEmbedding.model == MODEL_NAME)
        ).all()
    vectors = {isbn: np.asarray(vec) for isbn, _, vec in rows}
    texts = {isbn: build_embedding_text(isbn, desc) for isbn, desc, _ in rows}
    return vectors, texts


def describe(values: np.ndarray) -> str:
    return (
        f"n={len(values):5d}  min={values.min():.6f}  p1={np.percentile(values, 1):.6f}"
        f"  median={np.median(values):.6f}"
    )


def top_k(matrix: np.ndarray, isbns: list[str], query: np.ndarray) -> list[str]:
    # Unit vectors: highest dot product = highest cosine = lowest L2.
    order = np.argsort(-(matrix @ query))[:TOP_K]
    return [isbns[i] for i in order]


def main() -> None:
    collection, chroma_vec, chroma_text = load_chroma()
    pg_vec, pg_text = load_pgvector()
    assert set(chroma_vec) == set(pg_vec), "Chroma and pgvector hold different books"
    isbns = sorted(pg_vec)

    # 1. Per-book cosine, control group vs changed text
    same = [i for i in isbns if chroma_text[i] == pg_text[i]]
    changed = [i for i in isbns if chroma_text[i] != pg_text[i]]
    cosine = {i: float(chroma_vec[i] @ pg_vec[i]) for i in isbns}
    print(f"1. Per-book cosine (Chroma vs pgvector), {len(isbns)} books")
    print(f"   identical text: {describe(np.array([cosine[i] for i in same]))}")
    print(f"   changed text  : {describe(np.array([cosine[i] for i in changed]))}")

    # 2. Top-50 overlap on the eval queries
    model = SentenceTransformer(MODEL_NAME)
    queries = evaluation.load_queries(QUERIES)
    query_vecs = model.encode(queries["query"].tolist(), normalize_embeddings=True)
    chroma_matrix = np.stack([chroma_vec[i] for i in isbns])
    pg_matrix = np.stack([pg_vec[i] for i in isbns])
    changed_set = set(changed)

    ann, text = [], []
    swapped_changed = swapped_total = 0
    for qid, qvec in zip(queries["id"], query_vecs, strict=True):
        hnsw = collection.query(query_embeddings=[qvec.tolist()], n_results=TOP_K)
        hnsw_isbns = {parse_isbn(d) for d in hnsw["documents"][0]}
        exact = top_k(chroma_matrix, isbns, qvec)
        new = top_k(pg_matrix, isbns, qvec)
        ann.append(len(hnsw_isbns & set(exact)) / TOP_K)
        text.append(len(set(exact) & set(new)) / TOP_K)
        swapped = set(exact) ^ set(new)
        swapped_total += len(swapped)
        swapped_changed += len(swapped & changed_set)
        if swapped:
            print(f"   {qid}: {len(swapped) // 2} swapped in/out of top-{TOP_K}")

    print(f"2. Top-{TOP_K} overlap on {len(queries)} eval queries")
    print(
        f"   chroma_hnsw vs chroma_exact (index) : mean={np.mean(ann):.3f}  "
        f"min={np.min(ann):.3f}"
    )
    print(
        f"   chroma_exact vs pgvector    (text)  : mean={np.mean(text):.3f}  "
        f"min={np.min(text):.3f}"
    )
    print(
        f"   books swapped by the text change: {swapped_total}, "
        f"of which in the changed-text group: {swapped_changed}"
    )


if __name__ == "__main__":
    main()
