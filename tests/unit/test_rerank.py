import pytest

from backend.models.books import Book, BookEmotions
from backend.services.recommendation import rerank


def _candidate(
    title: str, similarity: float, emotions: dict[str, float] | None
) -> tuple[Book, float]:
    book_id = ord(title[0])
    book = Book(
        id=book_id,
        isbn13=f"978000000{book_id:04d}",
        title=title,
        description="",
        category_id=1,
        emotions=BookEmotions(**emotions) if emotions is not None else None,
    )
    return book, similarity


def _titles(candidates):
    return [book.title for book, _, _ in candidates]


def test_rerank_without_tone_preserves_similarity_order():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.1}),
        _candidate("B", 0.6, {"joy": 0.9}),
        _candidate("C", 0.3, {"joy": 0.5}),
    ]

    without_tone = rerank(candidates, tone=None, lam=0.5)
    zero_lambda = rerank(candidates, tone="joy", lam=0)

    assert _titles(without_tone) == ["A", "B", "C"]
    assert [item.score for item in without_tone] == pytest.approx(
        [item.score for item in zero_lambda]
    )


def test_rerank_with_zero_lambda_preserves_similarity_order():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.1}),
        _candidate("B", 0.6, {"joy": 0.9}),
        _candidate("C", 0.3, {"joy": 0.5}),
    ]

    result = rerank(candidates, tone="joy", lam=0)

    assert _titles(result) == ["A", "B", "C"]


def test_rerank_with_one_lambda_sorts_by_emotion():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.1}),
        _candidate("B", 0.6, {"joy": 0.9}),
        _candidate("C", 0.3, {"joy": 0.5}),
    ]

    result = rerank(candidates, tone="joy", lam=1)

    assert _titles(result) == ["B", "C", "A"]


def test_rerank_with_half_lambda_blends_similarity_and_emotion():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.1}),
        _candidate("B", 0.6, {"joy": 0.9}),
        _candidate("C", 0.3, {"joy": 0.5}),
    ]

    result = rerank(candidates, tone="joy", lam=0.5)

    assert _titles(result) == ["B", "A", "C"]


def test_rerank_normalizes_narrow_similarity_and_wide_emotion_ranges():
    candidates = [
        _candidate("A", 0.60, {"joy": 0.95}),
        _candidate("B", 0.50, {"joy": 0.05}),
        _candidate("C", 0.40, {"joy": 0.25}),
    ]

    result = rerank(candidates, tone="joy", lam=0.5)

    assert _titles(result) == ["A", "B", "C"]
    assert [item.score for item in result] == pytest.approx(
        [1.0, 0.25, 1 / 9]
    )


def test_rerank_equal_emotions_preserves_similarity_order():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.4}),
        _candidate("B", 0.6, {"joy": 0.4}),
        _candidate("C", 0.3, {"joy": 0.4}),
    ]

    result = rerank(candidates, tone="joy", lam=1)

    assert _titles(result) == ["A", "B", "C"]
    assert [item.score for item in result] == [0.5, 0.5, 0.5]


def test_rerank_missing_emotions_uses_similarity_only_for_that_candidate():
    candidates = [
        _candidate("A", 0.9, {"joy": 0.1}),
        _candidate("B", 0.6, None),
        _candidate("C", 0.3, {"joy": 0.9}),
    ]

    result = rerank(candidates, tone="joy", lam=1)

    assert _titles(result) == ["C", "B", "A"]
    assert [item.score for item in result] == pytest.approx([1.0, 0.5, 0.0])
