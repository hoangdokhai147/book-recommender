"""Unit tests for pure transform and CSV reading helpers in backend.pipeline.seed."""

import pandas as pd
import pytest

from backend.pipeline.seed import parse_authors, read_catalog, to_book_rows


def test_parse_authors_basic():
    assert parse_authors("A;B") == ["A", "B"]


def test_parse_authors_strips_whitespace():
    assert parse_authors(" A ; B ") == ["A", "B"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        (float("nan"), []),
        ("", []),
        ("A;;B", ["A", "B"]),
        ("A;A", ["A"]),
        ("Zed;Adam;Zed ", ["Zed", "Adam"]),
    ],
)
def test_parse_authors_edge_cases(raw, expected):
    assert parse_authors(raw) == expected


def test_read_catalog_preserves_isbn_leading_zeros_and_x(tmp_path):
    csv_path = tmp_path / "catalog.csv"
    csv_path.write_text(
        "isbn13,isbn10,title,authors,categories,thumbnail,description,"
        "published_year,average_rating,num_pages,ratings_count,simple_categories,"
        "anger,disgust,fear,joy,neutral,sadness,surprise\n"
        "9780002005883,0002005883,Book A,Author A,Fiction,,Desc A,"
        "2004,4.0,200,10,Fiction,0.1,0.1,0.1,0.5,0.1,0.05,0.05\n"
        "9780804429573,080442957X,Book B,,Nonfiction,,Desc B,"
        "2005,4.2,300,20,Nonfiction,0.1,0.1,0.1,0.5,0.1,0.05,0.05\n",
        encoding="utf-8",
    )

    df = read_catalog(csv_path)

    assert df["isbn13"].tolist() == ["9780002005883", "9780804429573"]
    assert df["isbn10"].tolist() == ["0002005883", "080442957X"]
    assert df.loc[0, "thumbnail"] is None
    assert df.loc[1, "authors"] is None


def test_to_book_rows_converts_nan_to_none_and_maps_columns():
    df = pd.DataFrame(
        [
            {
                "isbn13": "9780002005883",
                "isbn10": "0002005883",
                "title": "Gilead",
                "categories": float("nan"),
                "thumbnail": float("nan"),
                "description": "A novel.",
                "published_year": 2004.0,
                "average_rating": 3.85,
                "num_pages": 247.0,
                "ratings_count": 361.0,
            }
        ]
    )

    rows = to_book_rows(df)

    assert len(rows) == 1
    row = rows[0]
    assert row["thumbnail"] is None
    assert row["source_categories"] is None
    assert row["subtitle"] is None
    assert row["published_year"] == 2004
    assert isinstance(row["published_year"], int)
    assert row["num_pages"] == 247
    assert row["ratings_count"] == 361
