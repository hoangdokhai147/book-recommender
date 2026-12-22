"""HTTP contract of GET /categories."""

import pytest

from tests.integration.factories import make_book, make_category

pytestmark = pytest.mark.db


def test_lists_categories_with_book_count_in_one_query(
    client, db_session, count_queries
):
    fiction = make_category(db_session, "Fiction")
    make_book(db_session, fiction)
    db_session.commit()

    with count_queries() as sql:
        response = client.get("/api/categories")

    assert response.status_code == 200
    assert response.json() == [{"id": fiction.id, "name": "Fiction", "book_count": 1}]
    assert len(sql) == 1


def test_empty_catalog_is_an_empty_list(client):
    response = client.get("/api/categories")

    assert response.status_code == 200
    assert response.json() == []
