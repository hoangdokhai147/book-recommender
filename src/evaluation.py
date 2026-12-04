"""Offline evaluation of recommendation quality (roadmap task 0.3).

The evaluation only depends on a ``Recommend`` function, so the same queries,
judgments and metrics can later be pointed at the FastAPI service (Phase 3).
"""

import csv
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

# (query, category, tone, k) -> isbn13 list, best first
Recommend = Callable[[str, str | None, str | None, int], list[int]]

TOP_K = 16  # books shown in the UI
TONE_TOP = 5

# Intended mapping (P2 spec). TODO(task 0.5): replace with the shared constant.
TONE_TO_COLUMN = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}

JUDGMENT_COLUMNS = ["query_id", "isbn13", "relevant", "title", "snippet"]


# --- Metrics: pure functions -------------------------------------------------


def precision_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Relevant books in the first k, divided by k (missing slots count as misses)."""
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(isbn in relevant for isbn in ranked[:k]) / k


def reciprocal_rank(ranked: Sequence[int], relevant: set[int]) -> float:
    """1 / rank of the first relevant book, 0.0 if none is relevant."""
    for rank, isbn in enumerate(ranked, start=1):
        if isbn in relevant:
            return 1 / rank
    return 0.0


def fill_rate(ranked: Sequence[int], k: int) -> float:
    """Share of the k result slots that were filled."""
    if k <= 0:
        raise ValueError("k must be positive")
    return min(len(ranked), k) / k


def tone_lift(with_tone: Sequence[float], without_tone: Sequence[float]) -> float:
    """Mean emotion score of the top books with the tone vs. the same query without.

    Same query, same k: only the tone differs, so 1.0 means the tone changed
    nothing. NaN when there is nothing to compare.
    """
    if not with_tone or not without_tone:
        return float("nan")
    baseline = sum(without_tone) / len(without_tone)
    if baseline == 0:
        return float("nan")
    return (sum(with_tone) / len(with_tone)) / baseline


# --- Files --------------------------------------------------------------------


def load_queries(path: Path) -> pd.DataFrame:
    queries = pd.read_csv(path, dtype=str, keep_default_na=False)
    if queries.empty:
        raise ValueError(f"No queries in {path}")
    if queries["id"].duplicated().any():
        raise ValueError(f"Duplicate query ids in {path}")
    unknown = set(queries["tone"]) - set(TONE_TO_COLUMN) - {""}
    if unknown:
        raise ValueError(f"Unknown tones in {path}: {sorted(unknown)}")
    return queries


def load_judgments(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=JUDGMENT_COLUMNS).astype(
            {"isbn13": "int64", "relevant": "Int64"}
        )
    judgments = pd.read_csv(
        path, dtype={"query_id": str, "isbn13": "int64", "relevant": "Int64"}
    )
    bad = judgments["relevant"].dropna().loc[lambda s: ~s.isin([0, 1])]
    if not bad.empty:
        raise ValueError(f"'relevant' must be 0 or 1, got {sorted(set(bad))}")
    if judgments.duplicated(["query_id", "isbn13"]).any():
        raise ValueError(f"Duplicate (query_id, isbn13) pairs in {path}")
    return judgments


def save_judgments(judgments: pd.DataFrame, path: Path) -> None:
    # Quote every field so commas and quotes in snippets survive manual editing.
    judgments.to_csv(path, index=False, quoting=csv.QUOTE_NONNUMERIC)


# --- Running and scoring ------------------------------------------------------


def _none_if_empty(value: str) -> str | None:
    return value or None


def run_queries(queries: pd.DataFrame, recommend: Recommend) -> dict[str, list[int]]:
    """Ranked isbn13 list per query id, as the user would see it."""
    return {
        q.id: recommend(
            q.query, _none_if_empty(q.category), _none_if_empty(q.tone), TOP_K
        )
        for q in queries.itertuples()
    }


def add_unjudged(
    results: dict[str, list[int]], judgments: pd.DataFrame, catalog: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Append returned (query, book) pairs that have no row yet, label left empty.

    Returns the updated judgments and how many returned pairs still need a label.
    """
    known = set(zip(judgments["query_id"], judgments["isbn13"], strict=True))
    books = catalog.set_index("isbn13")
    new_rows = [
        {
            "query_id": query_id,
            "isbn13": isbn,
            "relevant": pd.NA,
            "title": books.at[isbn, "title"],
            "snippet": " ".join(str(books.at[isbn, "description"]).split()[:40]),
        }
        for query_id, ranked in results.items()
        for isbn in ranked
        if (query_id, isbn) not in known
    ]
    if new_rows:
        # Columns added by hand (e.g. 'note') are kept and left empty in new rows.
        key_dtypes = {"isbn13": "int64", "relevant": "Int64"}
        new = pd.DataFrame(new_rows).astype(key_dtypes)
        judgments = pd.concat([judgments, new], ignore_index=True)
    done = judgments[judgments["relevant"].notna()]
    labelled = set(zip(done["query_id"], done["isbn13"], strict=True))
    missing = sum(
        (query_id, isbn) not in labelled
        for query_id, ranked in results.items()
        for isbn in ranked
    )
    return judgments, missing


def score(
    queries: pd.DataFrame,
    results: dict[str, list[int]],
    judgments: pd.DataFrame,
    catalog: pd.DataFrame,
    recommend: Recommend,
) -> pd.DataFrame:
    """One row of metrics per query. Assumes every returned pair is labelled."""
    relevant_by_query = (
        judgments[judgments["relevant"] == 1].groupby("query_id")["isbn13"].apply(set)
    )
    emotions = catalog.set_index("isbn13")
    rows = []
    for q in queries.itertuples():
        ranked = results[q.id]
        relevant = relevant_by_query.get(q.id, set())
        lift = float("nan")
        # With <= TONE_TOP results both runs show the same books: lift is 1.0
        # by construction and says nothing about the tone.
        if q.tone and len(ranked) > TONE_TOP:
            column = TONE_TO_COLUMN[q.tone]
            no_tone = recommend(q.query, _none_if_empty(q.category), None, TOP_K)
            lift = tone_lift(
                emotions.loc[ranked[:TONE_TOP], column].tolist(),
                emotions.loc[no_tone[:TONE_TOP], column].tolist(),
            )
        rows.append(
            {
                "id": q.id,
                "p@5": precision_at_k(ranked, relevant, 5),
                f"p@{TOP_K}": precision_at_k(ranked, relevant, TOP_K),
                "rr": reciprocal_rank(ranked, relevant),
                "fill": fill_rate(ranked, TOP_K),
                "tone_lift": lift,
            }
        )
    return pd.DataFrame(rows).set_index("id")
