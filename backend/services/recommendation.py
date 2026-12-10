"""Recommendation ranking and service orchestration."""

from collections.abc import Sequence
from typing import NamedTuple

from sqlalchemy.orm import Session

from backend.core.tones import TONE_TO_COLUMN, EmotionColumn, Tone
from backend.ml.embedder import Embedder
from backend.models.books import Book
from backend.repositories import book as book_repo


class Ranked(NamedTuple):
    book: Book
    similarity: float
    score: float


class SimilarBook(NamedTuple):
    book: Book
    similarity: float


INITIAL_CANDIDATE_LIMIT = 50
TONE_LAMBDA = 0.5


class RecommendationService:
    def __init__(
        self, session: Session, embedder: Embedder, tone_lambda: float = TONE_LAMBDA
    ):
        # tone_lambda is a parameter only so the eval script can compare values;
        # the API always uses the default.
        self.session = session
        self.embedder = embedder
        self.tone_lambda = tone_lambda

    def recommend(
        self,
        query: str,
        *,
        category_id: int | None = None,
        tone: Tone | None = None,
        limit: int = 16,
    ) -> list[Ranked]:
        vector = self.embedder.embed(query)
        rows = book_repo.nearest_books(
            self.session,
            vector,
            model=self.embedder.model_name,
            limit=INITIAL_CANDIDATE_LIMIT,
            category_id=category_id,
        )
        candidates = [(row.Book, row.similarity) for row in rows]
        emotion_column = TONE_TO_COLUMN[tone] if tone is not None else None
        ranked = rerank(candidates, emotion_column, self.tone_lambda)
        return ranked[:limit]

    def similar(self, book_id: int, *, limit: int = 8) -> list[SimilarBook] | None:
        vector = book_repo.get_embedding(
            self.session, book_id, model=self.embedder.model_name
        )
        if vector is None:
            return None

        rows = book_repo.nearest_books(
            self.session,
            vector,
            model=self.embedder.model_name,
            limit=limit,
            exclude_id=book_id,
        )
        return [SimilarBook(book=row.Book, similarity=row.similarity) for row in rows]


def _scale(value: float, low: float, high: float) -> float:
    if low == high:
        return 0.5
    return (value - low) / (high - low)


def _min_max(values: Sequence[float]) -> list[float]:
    low = min(values)
    high = max(values)
    return [_scale(value, low, high) for value in values]


def rerank(
    candidates: Sequence[tuple[Book, float]], tone: EmotionColumn | None, lam: float
) -> list[Ranked]:
    """Rank candidates by a weighted, min-max-normalized score.

    `tone` is an emotion column name, such as "joy". A returned `score` is
    relative to this candidate group and cannot be compared across queries;
    `similarity` remains the original cosine similarity. With no tone, the
    score is normalized similarity (equivalent to `lam=0`). Missing emotion
    data contributes the candidate's normalized similarity, not a penalty.
    """
    if not candidates:
        return []

    normalized_similarities = _min_max([similarity for _, similarity in candidates])
    if tone is None:
        normalized_emotions = normalized_similarities
    else:
        emotion_values = [
            getattr(book.emotions, tone) if book.emotions is not None else None
            for book, _ in candidates
        ]
        present_emotions = [value for value in emotion_values if value is not None]
        if present_emotions:
            low = min(present_emotions)
            high = max(present_emotions)
            normalized_emotions = [
                _scale(value, low, high) if value is not None else norm_similarity
                for value, norm_similarity in zip(
                    emotion_values, normalized_similarities, strict=True
                )
            ]
        else:
            normalized_emotions = normalized_similarities

    ranked = [
        Ranked(
            book=book,
            similarity=similarity,
            score=(1 - lam) * norm_similarity + lam * normalized_emotion,
        )
        for (book, similarity), norm_similarity, normalized_emotion in zip(
            candidates, normalized_similarities, normalized_emotions, strict=True
        )
    ]
    return sorted(ranked, key=lambda candidate: candidate.score, reverse=True)
