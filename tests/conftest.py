"""Shared fixtures for the test suite.

`books_df` is a small catalog in the shape of the processed CSV, for the
evaluation tests. Labels A–F map to fixed ISBNs (tests/doubles.py); joy and
fear differ per book so tone metrics have something to measure.

    label  joy  fear
    A      0.1  0.9
    B      0.9  0.1
    C      0.5  0.5
    D      0.2  0.2
    E      0.3  0.7
    F      0.8  0.3
"""

import pandas as pd
import pytest

from tests.doubles import EMOTION_COLUMNS, ISBN


@pytest.fixture
def books_df() -> pd.DataFrame:
    rows = [
        # label, joy, fear
        ("A", 0.1, 0.9),
        ("B", 0.9, 0.1),
        ("C", 0.5, 0.5),
        ("D", 0.2, 0.2),
        ("E", 0.3, 0.7),
        ("F", 0.8, 0.3),
    ]
    records = []
    for label, joy, fear in rows:
        record = {
            "isbn13": ISBN[label],
            "title": f"Title {label}",
            "description": f"Description of book {label}.",
        }
        record.update({emotion: 0.0 for emotion in EMOTION_COLUMNS})
        record.update({"joy": joy, "fear": fear})
        records.append(record)
    return pd.DataFrame(records)
