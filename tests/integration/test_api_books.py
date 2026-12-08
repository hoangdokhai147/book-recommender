"""HTTP contract of GET /books."""

import pytest

from tests.integration.factories import make_book, make_category

pytestmark = pytest.mark.db


@pytest.mark.parametrize("limit", [0, 101])
def test_invalid_limit_returns_422(client, limit):
    response = client.get("/books", params={"limit": limit})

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

    response = client.get("/books", params={"limit": 20, "offset": 0})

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
        resp_2 = client.get("/books", params={"limit": 2, "offset": 0})
    with count_queries() as sql_page_10:
        resp_10 = client.get("/books", params={"limit": 10, "offset": 0})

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

    response = client.get("/books", params={"category_id": fiction.id, "q": "dune"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert [item["id"] for item in body["items"]] == [target.id]
