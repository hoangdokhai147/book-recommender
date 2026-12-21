"""HTTP contract of GET /recommendations."""

import pytest

from tests.doubles import EMOTION_COLUMNS
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db


def _emotions(joy: float) -> dict[str, float]:
    return {**dict.fromkeys(EMOTION_COLUMNS, 0.0), "joy": joy}


def test_recommendations_strip_query_rerank_and_return_book_fields(
    client, db_session, embedder, count_queries
):
    fiction = make_category(db_session, "Fiction")
    nonfiction = make_category(db_session, "Nonfiction")
    closest = make_book(
        db_session,
        fiction,
        title="Closest",
        authors=["Author A"],
        emotions=_emotions(0.0),
        embedding=vector(1),
    )
    tone_match = make_book(
        db_session,
        fiction,
        title="Tone match",
        authors=["Author B"],
        emotions=_emotions(1.0),
        embedding=vector(1, 1),
    )
    orthogonal = make_book(
        db_session,
        fiction,
        title="Orthogonal",
        authors=["Author C"],
        emotions=_emotions(0.5),
        embedding=vector(0, 1),
    )
    make_book(
        db_session,
        nonfiction,
        title="Filtered category",
        authors=["Author D"],
        emotions=_emotions(1.0),
        embedding=vector(1, 0.1),
    )
    db_session.commit()
    embedder.vector = vector(1)
    params = {
        "q": "  books about animals  ",
        "category_id": fiction.id,
        "tone": "Happy",
        "limit": 3,
    }

    with count_queries() as sql_three:
        response = client.get("/recommendations", params=params)
    with count_queries() as sql_one:
        one_result = client.get("/recommendations", params={**params, "limit": 1})

    assert response.status_code == 200
    items = response.json()
    assert [item["book"]["title"] for item in items] == [
        "Tone match",
        "Closest",
        "Orthogonal",
    ]
    assert [item["book"]["id"] for item in items] == [
        tone_match.id,
        closest.id,
        orthogonal.id,
    ]
    assert [item["similarity"] for item in items] == pytest.approx([2**-0.5, 1.0, 0.0])
    assert [item["score"] for item in items] == pytest.approx(
        [(1 + 2**-0.5) / 2, 0.5, 0.25]
    )
    assert set(items[0]) == {"book", "similarity", "score"}
    assert set(items[0]["book"]) == {
        "id",
        "isbn13",
        "isbn10",
        "title",
        "subtitle",
        "thumbnail",
        "published_year",
        "average_rating",
        "num_pages",
        "ratings_count",
        "category",
        "authors",
    }
    assert one_result.status_code == 200
    assert [item["book"]["title"] for item in one_result.json()] == ["Tone match"]
    assert embedder.texts == ["books about animals", "books about animals"]
    assert len(sql_three) == len(sql_one) == 3


def test_invalid_tone_returns_422(client):
    response = client.get("/recommendations", params={"q": "books", "tone": "joyful"})

    assert response.status_code == 422


def test_whitespace_only_query_returns_422(client, embedder):
    response = client.get("/recommendations", params={"q": "   \t\n  "})

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "string_too_short"
    assert embedder.texts == []


def test_query_over_500_characters_returns_422(client, embedder):
    response = client.get("/recommendations", params={"q": "x" * 501})

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "string_too_long"
    assert embedder.texts == []


@pytest.mark.parametrize("q", ["\x00", "books\x00"])
def test_nul_byte_in_q_returns_422(client, embedder, q):
    response = client.get("/recommendations", params={"q": q})

    assert response.status_code == 422
    assert embedder.texts == []


def test_default_limit_is_16_and_maximum_limit_is_50(client, db_session):
    fiction = make_category(db_session, "Fiction")
    for i in range(17):
        make_book(
            db_session,
            fiction,
            title=f"Book {i}",
            embedding=vector(1),
        )
    db_session.commit()

    default_response = client.get("/recommendations", params={"q": "books"})
    maximum_response = client.get(
        "/recommendations", params={"q": "books", "limit": 50}
    )

    assert default_response.status_code == 200
    assert len(default_response.json()) == 16
    assert maximum_response.status_code == 200
    assert len(maximum_response.json()) == 17


@pytest.mark.parametrize("limit", [0, 51])
def test_limit_outside_range_returns_422(client, limit):
    response = client.get("/recommendations", params={"q": "books", "limit": limit})

    assert response.status_code == 422
