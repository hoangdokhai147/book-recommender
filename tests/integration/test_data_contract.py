"""Contract tests between the code and the processed data files.

They read the real files in data/processed/ (no model, ~1s) and fail when the
data and the code disagree: renamed columns, new category values, or derived
artifacts (CSV vs tagged_description.txt) that drifted apart.
"""

import pandas as pd
import pytest

from src import config
from src.recommender import BookRecommender
from tests.doubles import EMOTION_COLUMNS, FakeVectorStore

KNOWN_CATEGORIES = {
    "Fiction",
    "Nonfiction",
    "Children's Fiction",
    "Children's Nonfiction",
}

# Columns the recommender and the Gradio app read from the catalog.
REQUIRED_COLUMNS = {
    "isbn13",
    "title",
    "authors",
    "description",
    "thumbnail",
    "simple_categories",
    *EMOTION_COLUMNS,
}

# Spec: tone shown in the UI (app.py) -> emotion column it must sort by.
TONE_TO_COLUMN = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}


@pytest.fixture(scope="module")
def catalog() -> pd.DataFrame:
    return pd.read_csv(config.BOOKS_FILE)


def parse_isbn(line: str) -> int:
    """Same parsing rule the recommender applies to vector store documents."""
    return int(line.strip().strip('"').split()[0])


def test_catalog_has_all_columns_the_code_reads(catalog):
    missing = REQUIRED_COLUMNS - set(catalog.columns)

    assert not missing, f"missing columns: {sorted(missing)}"


def test_every_book_has_a_known_category(catalog):
    assert catalog["simple_categories"].notna().all()
    assert set(catalog["simple_categories"]) <= KNOWN_CATEGORIES


def test_isbn13_is_unique(catalog):
    assert catalog["isbn13"].is_unique


def test_tagged_descriptions_match_catalog(catalog):
    with open(config.TAGGED_DESC_FILE, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    assert len(lines) == len(catalog)
    assert {parse_isbn(line) for line in lines} == set(catalog["isbn13"])


@pytest.mark.parametrize(
    ("tone", "column"),
    [
        pytest.param(
            "Happy",
            "joy",
            marks=pytest.mark.xfail(
                raises=AssertionError, reason="P2: 'Happy' maps to 'happy', not 'joy'"
            ),
        ),
        *[(t, c) for t, c in TONE_TO_COLUMN.items() if t != "Happy"],
    ],
)
def test_each_ui_tone_sorts_by_its_emotion_column(catalog, tone, column):
    sample = catalog.head(20)
    store = FakeVectorStore([f"{isbn} description" for isbn in sample["isbn13"]])

    result = BookRecommender(store, catalog).retrieve_recommendations(
        "q", tone=tone, final_top_k=20
    )

    assert column in catalog.columns
    assert result[column].is_monotonic_decreasing
