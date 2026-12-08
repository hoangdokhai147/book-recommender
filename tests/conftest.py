"""Shared fixtures for the test suite.

The fixtures are *designed* (not sampled) so that known bugs become visible:
the DataFrame order differs from the similarity order returned by the fake
vector store, so any code that loses the ranking produces a different result.

    DF position  label  category    joy  fear   similarity rank
    0            A      Fiction     0.1  0.9    3
    1            B      Nonfiction  0.9  0.1    5
    2            C      Nonfiction  0.5  0.5    2
    3            D      Fiction     0.2  0.2    (never returned)
    4            E      Nonfiction  0.3  0.7    1
    5            F      Fiction     0.8  0.3    4
"""

import pandas as pd
import pytest

from tests.doubles import (
    EMOTION_COLUMNS,
    ISBN,
    LABEL,
    SIMILARITY_ORDER,
    FakeVectorStore,
    make_page_content,
)


@pytest.fixture
def books_df() -> pd.DataFrame:
    rows = [
        # label, category,     joy, fear, authors
        ("A", "Fiction", 0.1, 0.9, "Author A"),
        ("B", "Nonfiction", 0.9, 0.1, "Author B1;Author B2"),
        ("C", "Nonfiction", 0.5, 0.5, "Author C1;Author C2;Author C3"),
        ("D", "Fiction", 0.2, 0.2, "Author D"),
        ("E", "Nonfiction", 0.3, 0.7, "Author E"),
        ("F", "Fiction", 0.8, 0.3, "Author F"),
    ]
    records = []
    for label, category, joy, fear, authors in rows:
        record = {
            "isbn13": ISBN[label],
            "title": f"Title {label}",
            "authors": authors,
            "description": f"Description of book {label}.",
            "simple_categories": category,
            "large_thumbnail": f"http://example.com/{label}.jpg",
        }
        record.update({emotion: 0.0 for emotion in EMOTION_COLUMNS})
        record.update({"joy": joy, "fear": fear})
        records.append(record)
    return pd.DataFrame(records)


@pytest.fixture
def fake_store() -> FakeVectorStore:
    return FakeVectorStore([make_page_content(label) for label in SIMILARITY_ORDER])


@pytest.fixture
def labels():
    """Convert a result DataFrame into a list of book labels, e.g. ['E', 'C', 'A']."""

    def _labels(df: pd.DataFrame) -> list[str]:
        return [LABEL[isbn] for isbn in df["isbn13"]]

    return _labels
