"""Tests for src/evaluation.py: the metrics and the judgments bookkeeping.

If the ruler is wrong, every conclusion drawn from the baseline is wrong too.
"""

import math

import pandas as pd
import pytest

from backend import evaluation
from backend.evaluation import (
    fill_rate,
    precision_at_k,
    reciprocal_rank,
    tone_delta,
)
from tests.doubles import ISBN

A, B, C, D, E, F = (ISBN[label] for label in "ABCDEF")


# --- Metrics -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "expected"),
    [
        ([A, B, C], {A, B, C}, 3, 1.0),
        ([A, B, C], set(), 3, 0.0),
        ([A, B, C, D], {B, D}, 4, 0.5),
        ([A, B, C, D], {C, D}, 2, 0.0),  # relevant books below the cut-off
        ([A, B], {A, B}, 4, 0.5),  # short list: empty slots count as misses
        ([], {A}, 5, 0.0),
    ],
)
def test_precision_at_k(ranked, relevant, k, expected):
    assert precision_at_k(ranked, relevant, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("ranked", "relevant", "expected"),
    [
        ([A, B, C], {A}, 1.0),
        ([A, B, C], {C, B}, 0.5),  # only the first relevant book counts
        ([A, B, C], {D}, 0.0),
        ([], {A}, 0.0),
    ],
)
def test_reciprocal_rank(ranked, relevant, expected):
    assert reciprocal_rank(ranked, relevant) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("ranked", "k", "expected"),
    [([A, B, C, D], 4, 1.0), ([A], 4, 0.25), ([A, B, C], 2, 1.0), ([], 4, 0.0)],
)
def test_fill_rate(ranked, k, expected):
    assert fill_rate(ranked, k) == pytest.approx(expected)


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        precision_at_k([A], {A}, 0)
    with pytest.raises(ValueError):
        fill_rate([A], 0)


@pytest.mark.parametrize(
    ("with_tone", "without_tone", "expected"),
    [
        ([0.1, 0.9], [0.9, 0.1], 0.0),  # same books reordered: tone had no effect
        ([0.8, 0.6], [0.4, 0.3], 0.35),
        ([0.3, 0.1], [0.0, 0.0], 0.2),  # a near-zero baseline does not blow up
    ],
)
def test_tone_delta(with_tone, without_tone, expected):
    assert tone_delta(with_tone, without_tone) == pytest.approx(expected)


@pytest.mark.parametrize(("with_tone", "without_tone"), [([], [0.5]), ([0.5], [])])
def test_tone_delta_is_nan_when_undefined(with_tone, without_tone):
    assert math.isnan(tone_delta(with_tone, without_tone))


# --- Files ---------------------------------------------------------------------


def write(path, text):
    path.write_text(text)
    return path


def test_load_queries_treats_empty_cells_as_no_filter(tmp_path):
    path = write(tmp_path / "q.csv", "id,query,category,tone,note\nq1,dogs,,,\n")

    query = evaluation.load_queries(path).iloc[0]

    assert (query["category"], query["tone"]) == ("", "")


@pytest.mark.parametrize(
    "rows",
    [
        "q1,dogs,,Joyful,\n",  # typo in tone would silently mean "no tone"
        "q1,dogs,,,\nq1,cats,,,\n",  # duplicate id would mix up judgments
    ],
)
def test_load_queries_rejects_invalid_rows(tmp_path, rows):
    path = write(tmp_path / "q.csv", "id,query,category,tone,note\n" + rows)

    with pytest.raises(ValueError):
        evaluation.load_queries(path)


def test_load_judgments_rejects_labels_other_than_0_or_1(tmp_path):
    path = write(
        tmp_path / "j.csv", f"query_id,isbn13,relevant,title,snippet\nq1,{A},2,T,S\n"
    )

    with pytest.raises(ValueError):
        evaluation.load_judgments(path)


def test_judgments_survive_save_and_load(tmp_path, books_df):
    """Blank labels stay blank, isbn13 stays int, commas in snippets survive."""
    books_df.loc[books_df["isbn13"] == A, "description"] = 'Has, commas and "quotes"'
    judgments, _ = evaluation.add_unjudged(
        {"q1": [A, B]}, evaluation.load_judgments(tmp_path / "none.csv"), books_df
    )
    judgments.loc[judgments["isbn13"] == A, "relevant"] = 1
    path = tmp_path / "j.csv"

    evaluation.save_judgments(judgments, path)
    reloaded = evaluation.load_judgments(path)

    pd.testing.assert_frame_equal(reloaded, judgments)


# --- Bookkeeping and scoring ---------------------------------------------------


def make_judgments(rows):
    """rows: (query_id, isbn13, relevant or None)."""
    return pd.DataFrame(
        [(q, isbn, rel, "t", "s") for q, isbn, rel in rows],
        columns=evaluation.JUDGMENT_COLUMNS,
    ).astype({"isbn13": "int64", "relevant": "Int64"})


def test_add_unjudged_appends_only_new_pairs_and_keeps_labels(books_df):
    judgments = make_judgments([("q1", A, 1), ("q1", B, None), ("q2", A, 0)])

    updated, missing = evaluation.add_unjudged(
        {"q1": [A, B, C], "q2": [A]}, judgments, books_df
    )

    assert list(zip(updated["query_id"], updated["isbn13"], strict=True)) == [
        ("q1", A),
        ("q1", B),
        ("q2", A),
        ("q1", C),
    ]
    assert updated["relevant"].tolist()[:3] == [1, pd.NA, 0]
    assert missing == 2  # B still blank, C new
    assert updated.loc[3, "title"] == "Title C"


def test_add_unjudged_keeps_extra_columns_added_by_hand(books_df):
    judgments = make_judgments([("q1", A, 0)]).assign(note=["off-topic"])

    updated, missing = evaluation.add_unjudged({"q1": [A, B]}, judgments, books_df)

    assert missing == 1
    assert updated["note"].tolist()[0] == "off-topic"
    assert pd.isna(updated["note"].tolist()[1])
    assert updated["isbn13"].dtype == "int64"
    assert str(updated["relevant"].dtype) == "Int64"


def test_add_unjudged_reports_nothing_missing_when_all_labelled(books_df):
    judgments = make_judgments([("q1", A, 1), ("q1", B, 0)])

    updated, missing = evaluation.add_unjudged({"q1": [B, A]}, judgments, books_df)

    assert missing == 0
    assert len(updated) == 2


def make_queries(*rows):
    """rows: (id, tone)."""
    return pd.DataFrame(
        [(qid, f"query {qid}", "", tone, "") for qid, tone in rows],
        columns=["id", "query", "category", "tone", "note"],
    )


def test_score_computes_metrics_per_query(books_df):
    queries = make_queries(("q1", ""), ("q2", "Happy"))
    # joy: A .1, B .9, C .5, D .2, E .3, F .8
    results = {"q1": [A, B, C, D, E, F], "q2": [B, F, C, E, D, A]}
    judgments = make_judgments(
        [("q1", isbn, int(isbn in {C, E})) for isbn in results["q1"]]
    )
    calls = []

    def recommend(query, category, tone, k):  # only called for the no-tone run
        calls.append((query, category, tone, k))
        return [A, D, E, C, F, B]

    scores = evaluation.score(queries, results, judgments, books_df, recommend)

    q1, q2 = scores.loc["q1"], scores.loc["q2"]
    assert q1["p@5"] == pytest.approx(2 / 5)
    assert q1["p@16"] == pytest.approx(2 / 16)
    assert q1["rr"] == pytest.approx(1 / 3)
    assert q1["fill"] == pytest.approx(6 / 16)
    assert math.isnan(q1["tone_delta"])  # no tone requested
    # Happy is read from 'joy': top 5 with tone vs. top 5 without
    assert q2["tone_delta"] == pytest.approx(0.54 - 0.38)
    assert calls == [("query q2", None, None, evaluation.TOP_K)]


def test_score_skips_tone_delta_when_top_5_cannot_change(books_df):
    """With <= 5 results, both runs show the same books: the delta would be 0 by
    construction, whether the tone works or not (q19 in the baseline)."""
    queries = make_queries(("q1", "Suspenseful"))

    def recommend(query, category, tone, k):
        raise AssertionError("no-tone run is not needed")

    scores = evaluation.score(
        queries, {"q1": [A, E, C, F, B]}, make_judgments([]), books_df, recommend
    )

    assert math.isnan(scores.loc["q1", "tone_delta"])
