"""Characterization tests for src.data_loader.load_books_data."""

from src import config
from src.data_loader import load_books_data


def test_load_books_data_appends_fife_param_to_thumbnail(tmp_path, monkeypatch):
    csv_path = tmp_path / "books.csv"
    csv_path.write_text(
        "isbn13,title,thumbnail\n"
        "9780000000001,Title A,http://example.com/cover.jpg\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "BOOKS_FILE", str(csv_path))

    df = load_books_data()

    assert df["large_thumbnail"].tolist() == [
        "http://example.com/cover.jpg&fife=w800"
    ]


def test_load_books_data_replaces_missing_thumbnail_with_placeholder(
    tmp_path, monkeypatch
):
    # Include a string row so pandas keeps object/str dtype (all-NaN becomes float64).
    csv_path = tmp_path / "books.csv"
    csv_path.write_text(
        "isbn13,title,thumbnail\n"
        "9780000000001,Title A,http://example.com/cover.jpg\n"
        "9780000000002,Title B,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "BOOKS_FILE", str(csv_path))

    df = load_books_data()

    assert df["large_thumbnail"].iloc[1] == "cover-not-found.jpg"
