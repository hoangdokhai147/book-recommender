"""HTTP contract of GET /books."""

import pytest

from backend.models.books import BookEmbedding
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db


@pytest.mark.parametrize("limit", [0, 101])
def test_invalid_limit_returns_422(client, limit):
    response = client.get("/api/books", params={"limit": limit})

    assert response.status_code == 422


def test_returns_paginated_envelope_and_book_fields(client, db_session):
    fiction = make_category(db_session, "Fiction")
    book = make_book(
        db_session,
        fiction,
        title="Dune",
        authors=["Frank Herbert"],
        thumbnail="http://example.com/dune.jpg",
        published_year=1965,
    )
    db_session.commit()

    response = client.get("/api/books", params={"limit": 20, "offset": 0})

    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {
                "id": book.id,
                "isbn13": book.isbn13,
                "isbn10": None,
                "title": "Dune",
                "subtitle": None,
                "thumbnail": "http://example.com/dune.jpg",
                "published_year": 1965,
                "average_rating": None,
                "num_pages": None,
                "ratings_count": None,
                "category": {"id": fiction.id, "name": "Fiction"},
                "authors": ["Frank Herbert"],
            }
        ],
        "total": 1,
        "limit": 20,
        "offset": 0,
    }


def test_query_count_is_constant_regardless_of_page_size(
    client, db_session, count_queries
):
    # First 2 books share cat 0, remaining 8 span cats 1..3 so lazy-loading
    # Book.category would issue 1 query on page 2 vs 4 queries on page 10.
    categories = [make_category(db_session, f"Cat {i}") for i in range(4)]
    for i in range(10):
        cat = categories[0] if i < 2 else categories[1 + (i % 3)]
        make_book(
            db_session,
            cat,
            title=f"Book {i:02d}",
            authors=[f"Author {i}A", f"Author {i}B"],
        )
    db_session.commit()

    with count_queries() as sql_page_2:
        resp_2 = client.get("/api/books", params={"limit": 2, "offset": 0})
    with count_queries() as sql_page_10:
        resp_10 = client.get("/api/books", params={"limit": 10, "offset": 0})

    assert resp_2.status_code == 200
    assert resp_10.status_code == 200
    assert len(resp_2.json()["items"]) == 2
    assert len(resp_10.json()["items"]) == 10
    assert len(sql_page_2) == len(sql_page_10)


def test_forwards_category_id_and_q_filters(client, db_session):
    fiction = make_category(db_session, "Fiction")
    nonfiction = make_category(db_session, "Nonfiction")
    target = make_book(db_session, fiction, title="Dune Messiah")
    make_book(db_session, fiction, title="Foundation")
    make_book(db_session, nonfiction, title="Dune Encyclopedia")
    db_session.commit()

    response = client.get("/api/books", params={"category_id": fiction.id, "q": "dune"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert [item["id"] for item in body["items"]] == [target.id]


def test_get_book_returns_full_detail_without_embedding(client, db_session):
    fiction = make_category(db_session, "Fiction")
    emotions = {
        "anger": 0.1,
        "disgust": 0.05,
        "fear": 0.15,
        "joy": 0.4,
        "neutral": 0.2,
        "sadness": 0.05,
        "surprise": 0.05,
    }
    book = make_book(
        db_session,
        fiction,
        title="Dune",
        description="Desert planet.",
        source_categories="Science Fiction",
        authors=["Zed", "Adam"],
        emotions=emotions,
    )
    db_session.commit()

    response = client.get(f"/api/books/{book.id}")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "id": book.id,
        "isbn13": book.isbn13,
        "isbn10": None,
        "title": "Dune",
        "subtitle": None,
        "thumbnail": None,
        "published_year": None,
        "average_rating": None,
        "num_pages": None,
        "ratings_count": None,
        "category": {"id": fiction.id, "name": "Fiction"},
        "authors": ["Zed", "Adam"],
        "description": "Desert planet.",
        "source_categories": "Science Fiction",
        "emotions": emotions,
    }
    assert "embedding" not in body
    assert "embeddings" not in body


def test_get_book_returns_null_emotions_when_absent(client, db_session):
    fiction = make_category(db_session, "Fiction")
    book = make_book(db_session, fiction, title="No Emotions")
    db_session.commit()

    response = client.get(f"/api/books/{book.id}")

    assert response.status_code == 200
    assert response.json()["emotions"] is None


def test_get_book_404_and_422(client):
    missing = client.get("/api/books/999999")
    invalid = client.get("/api/books/abc")

    assert missing.status_code == 404
    assert missing.json() == {"detail": "Book not found"}
    assert invalid.status_code == 422


def test_integer_overflow_params_return_422(client):
    assert client.get("/api/books/2147483648").status_code == 422
    assert (
        client.get("/api/books", params={"category_id": 2147483648}).status_code == 422
    )
    assert (
        client.get("/api/books", params={"offset": 9223372036854775808}).status_code
        == 422
    )


@pytest.mark.parametrize("q", ["\x00", "dune\x00"])
def test_nul_byte_in_q_returns_422(client, q):
    response = client.get("/api/books", params={"q": q})

    assert response.status_code == 422


def test_get_book_query_count_is_constant_regardless_of_author_count(
    client, db_session, count_queries
):
    fiction = make_category(db_session, "Fiction")
    one_author = make_book(db_session, fiction, title="Solo", authors=["A1"])
    five_authors = make_book(
        db_session, fiction, title="Group", authors=["A1", "A2", "A3", "A4", "A5"]
    )
    one_id = one_author.id
    five_id = five_authors.id
    db_session.commit()

    with count_queries() as sql_one:
        r1 = client.get(f"/api/books/{one_id}")
    with count_queries() as sql_five:
        r5 = client.get(f"/api/books/{five_id}")

    assert r1.status_code == 200
    assert r5.status_code == 200
    # 3 queries: (1) books LEFT JOIN categories, book_emotions; (2) book_authors; (3) authors.
    assert len(sql_one) == 3
    assert len(sql_five) == 3


def test_similar_books_use_saved_vector_exclude_source_and_do_not_embed(
    client, db_session, embedder, count_queries
):
    fiction = make_category(db_session)
    source = make_book(
        db_session,
        fiction,
        title="Source",
        authors=["Source author"],
        embedding=vector(1),
    )
    closest = make_book(
        db_session,
        fiction,
        title="Closest",
        authors=["Closest author"],
        embedding=vector(1, 1),
    )
    farther = make_book(
        db_session,
        fiction,
        title="Farther",
        authors=["Farther author"],
        embedding=vector(0, 1),
    )
    db_session.add(
        BookEmbedding(
            book_id=source.id, model="aaa-other-model", embedding=vector(0, 1)
        )
    )
    source_id = source.id
    db_session.commit()

    with count_queries() as sql:
        response = client.get(f"/api/books/{source_id}/similar")

    assert response.status_code == 200
    items = response.json()
    assert [item["book"]["id"] for item in items] == [closest.id, farther.id]
    assert [item["similarity"] for item in items] == pytest.approx([2**-0.5, 0.0])
    assert all(set(item) == {"book", "similarity"} for item in items)
    assert source_id not in [item["book"]["id"] for item in items]
    assert embedder.texts == []
    # 4 SQL statements: stored embedding, nearest_books, book-author links, authors.
    assert len(sql) == 4


@pytest.mark.parametrize("has_book", [False, True])
def test_similar_books_returns_404_when_book_or_embedding_is_missing(
    client, db_session, has_book
):
    if has_book:
        book = make_book(db_session, make_category(db_session))
        book_id = book.id
        db_session.commit()
    else:
        book_id = 999999

    response = client.get(f"/api/books/{book_id}/similar")

    assert response.status_code == 404
    assert response.json() == {"detail": "Book or embedding not found"}


def test_similar_books_default_limit_is_8_and_respects_requested_limit(
    client, db_session
):
    fiction = make_category(db_session)
    source = make_book(db_session, fiction, embedding=vector(1))
    for i in range(9):
        make_book(
            db_session,
            fiction,
            title=f"Similar {i}",
            embedding=vector(1, i + 1),
        )
    db_session.commit()

    default_response = client.get(f"/api/books/{source.id}/similar")
    one_result = client.get(f"/api/books/{source.id}/similar", params={"limit": 1})
    max_response = client.get(f"/api/books/{source.id}/similar", params={"limit": 50})

    assert default_response.status_code == 200
    assert len(default_response.json()) == 8
    assert one_result.status_code == 200
    assert len(one_result.json()) == 1
    assert max_response.status_code == 200
    assert len(max_response.json()) == 9


@pytest.mark.parametrize("limit", [0, 51])
def test_similar_books_rejects_limit_outside_range(client, limit):
    response = client.get("/api/books/1/similar", params={"limit": limit})

    assert response.status_code == 422
