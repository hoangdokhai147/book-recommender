from types import SimpleNamespace

from backend.models.books import Book, BookEmotions
from backend.services import recommendation as recommendation_service
from tests.doubles import FakeEmbedder


def _book(title: str, joy: float) -> Book:
    book_id = ord(title[0])
    return Book(
        id=book_id,
        isbn13=f"978000000{book_id:04d}",
        title=title,
        description="",
        category_id=1,
        emotions=BookEmotions(joy=joy),
    )


def test_service_embeds_and_fetches_50_candidates_before_reranking(
    monkeypatch,
):
    candidates = [
        SimpleNamespace(Book=_book("A", 0.0), similarity=0.9),
        SimpleNamespace(Book=_book("B", 1.0), similarity=0.6),
        SimpleNamespace(Book=_book("C", 0.5), similarity=0.3),
    ]
    calls = []

    def fake_nearest_books(session, vector, *, model, limit, category_id):
        calls.append((session, vector, model, limit, category_id))
        return candidates

    monkeypatch.setattr(
        recommendation_service.book_repo, "nearest_books", fake_nearest_books
    )
    session = object()
    embedder = FakeEmbedder()

    result = recommendation_service.RecommendationService(
        session, embedder
    ).recommend("query", category_id=12, tone="Happy", limit=1)

    assert embedder.texts == ["query"]
    assert calls == [
        (session, embedder.vector, embedder.model_name, 50, 12),
    ]
    assert [item.book.title for item in result] == ["B"]


def test_service_uses_the_tone_lambda_it_was_given(monkeypatch):
    # A has the best similarity, B the most joy: lambda decides the order.
    candidates = [
        SimpleNamespace(Book=_book("A", 0.0), similarity=0.9),
        SimpleNamespace(Book=_book("B", 1.0), similarity=0.6),
    ]
    monkeypatch.setattr(
        recommendation_service.book_repo,
        "nearest_books",
        lambda *args, **kwargs: candidates,
    )

    def top_title(tone_lambda):
        service = recommendation_service.RecommendationService(
            object(), FakeEmbedder(), tone_lambda=tone_lambda
        )
        return service.recommend("query", tone="Happy", limit=1)[0].book.title

    assert top_title(0.0) == "A"
    assert top_title(1.0) == "B"
