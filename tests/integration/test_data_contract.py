"""Contract tests between the code and the processed data files.

They read the real files in data/processed/ and fail when the
data and the code disagree: renamed columns, new category values, or derived
artifacts that drifted apart.
"""

import pandas as pd
import pytest

from backend.core.tones import TONE_TO_COLUMN
from backend.pipeline.embed import build_embedding_text
from backend.pipeline.seed import DEFAULT_CSV_PATH
from tests.doubles import EMOTION_COLUMNS

KNOWN_CATEGORIES = {
    "Fiction",
    "Nonfiction",
    "Children's Fiction",
    "Children's Nonfiction",
}

# Columns the seed, the embedding pipeline and the eval read from the catalog.
REQUIRED_COLUMNS = {
    "isbn13",
    "title",
    "authors",
    "description",
    "thumbnail",
    "simple_categories",
    "tagged_description",
    *EMOTION_COLUMNS,
}


@pytest.fixture(scope="module")
def catalog() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_CSV_PATH)


def test_catalog_has_all_columns_the_code_reads(catalog):
    missing = REQUIRED_COLUMNS - set(catalog.columns)

    assert not missing, f"missing columns: {sorted(missing)}"


def test_every_book_has_a_known_category(catalog):
    assert catalog["simple_categories"].notna().all()
    assert set(catalog["simple_categories"]) <= KNOWN_CATEGORIES


def test_isbn13_is_unique(catalog):
    assert catalog["isbn13"].is_unique


def test_every_tone_maps_to_an_emotion_column(catalog):
    # A typo like 'happy' instead of 'joy' (P2) fails here.
    assert set(TONE_TO_COLUMN.values()) <= set(catalog.columns)


def test_embedding_text_rebuilt_from_db_columns_matches_csv(catalog):
    # embed.py rebuilds the text from books.isbn13 + books.description instead of
    # storing tagged_description: this pins that the two are the same thing.
    rebuilt = [
        build_embedding_text(str(isbn13), description)
        for isbn13, description in zip(
            catalog["isbn13"], catalog["description"], strict=True
        )
    ]

    assert rebuilt == catalog["tagged_description"].tolist()
