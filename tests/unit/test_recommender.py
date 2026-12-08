"""Characterization tests for BookRecommender.

Covers retrieve_recommendations (retrieval, category filter, tone re-ranking)
and format_for_gradio (thumbnail/caption output).

Two kinds of tests live here:
- Passing tests record current behaviour. Most of it is correct and must be
  preserved; a few record behaviour not yet judged right or wrong (marked
  "Characterization" in a comment).
- xfail tests describe the *correct* behaviour for known bugs (codes from
  docs/codebase-review.md). `xfail_strict = true` makes them turn red once the
  bug is fixed, so the marker must be removed in the same change.
"""

import pandas as pd
import pytest

from src.recommender import BookRecommender
from tests.doubles import ISBN, FakeVectorStore, make_page_content

ALL_RETURNED = {
    "A",
    "B",
    "C",
    "E",
    "F",
}  # everything the fake store returns ("D" never is)


@pytest.fixture
def recommender(fake_store, books_df) -> BookRecommender:
    return BookRecommender(fake_store, books_df)


# --- Querying the vector store -------------------------------------------------


def test_queries_store_with_user_query_and_default_initial_top_k(
    recommender, fake_store
):
    recommender.retrieve_recommendations("a story about a dog")

    assert fake_store.calls == [("a story about a dog", 50)]


def test_queries_store_with_custom_initial_top_k(recommender, fake_store):
    recommender.retrieve_recommendations("q", initial_top_k=10)

    assert fake_store.calls == [("q", 10)]


# --- Mapping vector store results to books --------------------------------------


def test_parses_isbn_from_page_content_wrapped_in_quotes(books_df, labels):
    # Some lines of tagged_description.txt start with a double quote (CSV quoting).
    store = FakeVectorStore([f'"{ISBN["A"]} A description, with a comma.'])

    result = BookRecommender(store, books_df).retrieve_recommendations("q")

    assert labels(result) == ["A"]


def test_ignores_isbns_that_are_not_in_the_catalog(books_df, labels):
    store = FakeVectorStore(["9789999999999 Unknown book.", make_page_content("A")])

    result = BookRecommender(store, books_df).retrieve_recommendations("q")

    assert labels(result) == ["A"]


def test_results_follow_similarity_order(recommender, labels):
    # P1 (fixed): most similar first, not catalog order.
    result = recommender.retrieve_recommendations("q", final_top_k=3)

    assert labels(result) == ["E", "C", "A"]


def test_book_returned_twice_by_the_store_appears_once(books_df, labels):
    store = FakeVectorStore([make_page_content(label) for label in ["C", "A", "C"]])

    result = BookRecommender(store, books_df).retrieve_recommendations("q")

    assert labels(result) == ["C", "A"]


@pytest.mark.parametrize(("final_top_k", "expected_len"), [(1, 1), (3, 3), (10, 5)])
def test_returns_at_most_final_top_k_books(recommender, final_top_k, expected_len):
    result = recommender.retrieve_recommendations("q", final_top_k=final_top_k)

    assert len(result) == expected_len


# --- Category filter -------------------------------------------------------------


@pytest.mark.parametrize("category", [None, "All"])
def test_no_category_filter_when_category_is_none_or_all(recommender, labels, category):
    result = recommender.retrieve_recommendations(
        "q", category=category, final_top_k=10
    )

    assert set(labels(result)) == ALL_RETURNED


# --- Tone re-ranking ----------------------------------------------------------------


@pytest.mark.parametrize("tone", ["All", "Nonexistent tone"])
def test_unknown_or_all_tone_keeps_order(recommender, labels, tone):
    baseline = recommender.retrieve_recommendations("q", tone=None, final_top_k=10)

    result = recommender.retrieve_recommendations("q", tone=tone, final_top_k=10)

    assert labels(result) == labels(baseline)


def test_suspenseful_tone_sorts_by_fear_descending(recommender, labels):
    result = recommender.retrieve_recommendations(
        "q", tone="Suspenseful", final_top_k=10
    )

    assert set(labels(result)) == ALL_RETURNED
    assert result["fear"].is_monotonic_decreasing


def test_does_not_mutate_the_catalog(recommender, books_df):
    before = books_df.copy()

    recommender.retrieve_recommendations("q", category="Fiction", tone="Suspenseful")

    pd.testing.assert_frame_equal(books_df, before)


# --- Known bugs (correct behaviour, expected to fail until fixed) -------------------


@pytest.mark.xfail(
    raises=AssertionError,
    reason="P3: category filter runs after truncating to final_top_k",
)
def test_category_filter_applies_to_all_candidates_before_truncation(
    recommender, labels
):
    result = recommender.retrieve_recommendations(
        "q", category="Fiction", final_top_k=3
    )

    assert labels(result) == ["A", "F"]


@pytest.mark.xfail(
    raises=AssertionError,
    reason="P2: 'Happy' maps to column 'happy' but the column is 'joy'",
)
def test_happy_tone_sorts_by_joy_descending(recommender):
    result = recommender.retrieve_recommendations("q", tone="Happy", final_top_k=10)

    assert result["joy"].is_monotonic_decreasing


# --- Formatting for Gradio ------------------------------------------------------
def _make_recs_df(**overrides) -> pd.DataFrame:
    row = {
        "title": "Title X",
        "authors": "Author X",
        "description": "Short description",
        "large_thumbnail": "http://example.com/X.jpg",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_format_for_gradio_returns_thumbnail_caption_tuples(recommender, books_df):
    result = recommender.format_for_gradio(books_df.iloc[[0, 1]])
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(isinstance(item, tuple) and len(item) == 2 for item in result)
    assert [thumb for thumb, _ in result] == [
        "http://example.com/A.jpg",
        "http://example.com/B.jpg",
    ]
    assert all(isinstance(caption, str) for _, caption in result)


def test_format_for_gradio_truncates_description_to_30_words(recommender):
    long_desc = " ".join(f"word{i}" for i in range(40))
    df = _make_recs_df(description=long_desc)

    [(_, caption)] = recommender.format_for_gradio(df)

    expected_30 = " ".join(f"word{i}" for i in range(30))
    assert caption == f"Title X by Author X: {expected_30}..."


@pytest.mark.parametrize(
    ("authors", "expected_authors"),
    [
        ("Author A", "Author A"),
        ("Author B1;Author B2", "Author B1 and Author B2"),
    ],
)
def test_format_for_gradio_formats_one_or_two_authors(
    recommender, authors, expected_authors
):
    df = _make_recs_df(authors=authors)

    [(_, caption)] = recommender.format_for_gradio(df)

    assert caption == f"Title X by {expected_authors}: Short description..."


# Characterization: '....' (period + ellipsis) is current behaviour, not a spec.
def test_format_for_gradio_appends_ellipsis_even_for_short_description(recommender):
    df = _make_recs_df(description="Short description.")

    [(_, caption)] = recommender.format_for_gradio(df)

    assert caption == "Title X by Author X: Short description...."


@pytest.mark.xfail(
    raises=AssertionError,
    reason="P7: >2 authors joined with space instead of ', '",
)
def test_format_for_gradio_joins_three_or_more_authors_with_commas(recommender):
    df = _make_recs_df(authors="Author C1;Author C2;Author C3")

    [(_, caption)] = recommender.format_for_gradio(df)

    assert "by Author C1, Author C2 and Author C3:" in caption


# Characterization (P11): desired output for missing authors is not decided yet.
def test_format_for_gradio_renders_nan_authors_as_nan_string(recommender):
    df = _make_recs_df(authors=float("nan"))

    [(_, caption)] = recommender.format_for_gradio(df)

    assert "by nan:" in caption
