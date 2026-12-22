"""HTTP contract of GET /me and /favorites (task 5.3)."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from backend.core.events import EventType
from backend.core.oauth import GoogleIdentity
from backend.models import Event, Favorite, User
from tests.integration.factories import make_book, make_category

pytestmark = pytest.mark.db

USER_A = GoogleIdentity(
    google_sub="sub-a",
    email="a@example.com",
    display_name="Reader A",
)
USER_B = GoogleIdentity(
    google_sub="sub-b",
    email="b@example.com",
    display_name="Reader B",
)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/me"),
        ("GET", "/api/favorites"),
        ("POST", "/api/favorites/1"),
        ("DELETE", "/api/favorites/1"),
    ],
)
def test_anonymous_requests_return_401(client, method, path):
    response = client.request(method, path)

    assert response.status_code == 401


def test_me_returns_signed_in_profile(sign_in):
    browser = sign_in(USER_A)

    response = browser.get("/api/me")

    assert response.status_code == 200
    assert response.json() == {
        "id": 1,
        "email": "a@example.com",
        "display_name": "Reader A",
    }


def test_favorites_are_isolated_between_users(sign_in, db_session):
    fiction = make_category(db_session, "Fiction")
    book_a = make_book(db_session, fiction, title="Book A", authors=["Author A"])
    book_b = make_book(db_session, fiction, title="Book B", authors=["Author B"])
    db_session.commit()

    client_a = sign_in(USER_A)
    client_b = sign_in(USER_B)

    assert client_a.post(f"/api/favorites/{book_a.id}").status_code == 204
    assert client_b.post(f"/api/favorites/{book_b.id}").status_code == 204

    list_a = client_a.get("/api/favorites")
    list_b = client_b.get("/api/favorites")

    assert list_a.status_code == 200
    assert list_a.json()["total"] == 1
    assert [item["id"] for item in list_a.json()["items"]] == [book_a.id]

    assert list_b.status_code == 200
    assert list_b.json()["total"] == 1
    assert [item["id"] for item in list_b.json()["items"]] == [book_b.id]


def test_deleting_another_users_favorite_leaves_it_intact(sign_in, db_session):
    fiction = make_category(db_session, "Fiction")
    book_b = make_book(db_session, fiction, title="Book B")
    db_session.commit()

    client_a = sign_in(USER_A)
    client_b = sign_in(USER_B)
    assert client_b.post(f"/api/favorites/{book_b.id}").status_code == 204

    delete_by_a = client_a.delete(f"/api/favorites/{book_b.id}")
    assert delete_by_a.status_code == 204

    list_b = client_b.get("/api/favorites")
    assert list_b.json()["total"] == 1
    assert [item["id"] for item in list_b.json()["items"]] == [book_b.id]

    removed_events = db_session.scalars(
        select(Event).where(Event.event_type == EventType.FAVORITE_REMOVED)
    ).all()
    assert removed_events == []


def test_add_and_remove_favorites_are_idempotent_and_log_events_once(
    sign_in, db_session
):
    fiction = make_category(db_session, "Fiction")
    book = make_book(db_session, fiction, title="Dune", authors=["Frank Herbert"])
    db_session.commit()

    browser = sign_in(USER_A)

    assert browser.post(f"/api/favorites/{book.id}").status_code == 204
    assert browser.post(f"/api/favorites/{book.id}").status_code == 204

    added_events = db_session.scalars(
        select(Event).where(Event.event_type == EventType.FAVORITE_ADDED)
    ).all()
    assert len(added_events) == 1
    assert (added_events[0].user_id, added_events[0].payload) == (
        1,
        {"book_id": book.id},
    )

    assert browser.delete(f"/api/favorites/{book.id}").status_code == 204
    assert browser.delete(f"/api/favorites/{book.id}").status_code == 204

    removed_events = db_session.scalars(
        select(Event).where(Event.event_type == EventType.FAVORITE_REMOVED)
    ).all()
    assert len(removed_events) == 1
    assert (removed_events[0].user_id, removed_events[0].payload) == (
        1,
        {"book_id": book.id},
    )
    assert browser.get("/api/favorites").json()["total"] == 0


def test_add_missing_book_returns_404(sign_in):
    browser = sign_in(USER_A)

    response = browser.post("/api/favorites/999999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Book not found"}


def test_favorites_query_count_is_constant_regardless_of_page_size(
    sign_in, db_session, count_queries
):
    categories = [make_category(db_session, f"Cat {i}") for i in range(4)]
    books = [
        make_book(
            db_session,
            categories[0] if i < 2 else categories[1 + (i % 3)],
            title=f"Book {i:02d}",
            authors=[f"Author {i}A", f"Author {i}B"],
        )
        for i in range(10)
    ]
    db_session.commit()

    browser = sign_in(USER_A)
    for book in books:
        assert browser.post(f"/api/favorites/{book.id}").status_code == 204

    with count_queries() as sql_page_2:
        resp_2 = browser.get("/api/favorites", params={"limit": 2, "offset": 0})
    with count_queries() as sql_page_10:
        resp_10 = browser.get("/api/favorites", params={"limit": 10, "offset": 0})

    assert resp_2.status_code == 200
    assert resp_10.status_code == 200
    assert len(resp_2.json()["items"]) == 2
    assert len(resp_10.json()["items"]) == 10
    assert resp_10.json()["total"] == 10
    assert len(sql_page_2) == len(sql_page_10)


def test_favorites_invalid_params_return_422(sign_in):
    browser = sign_in(USER_A)

    assert browser.get("/api/favorites", params={"limit": 0}).status_code == 422
    assert browser.get("/api/favorites", params={"limit": 101}).status_code == 422
    assert browser.post("/api/favorites/2147483648").status_code == 422
    assert browser.delete("/api/favorites/2147483648").status_code == 422


def test_favorites_are_ordered_newest_first_and_paginated(sign_in, db_session):
    fiction = make_category(db_session, "Fiction")
    oldest = make_book(db_session, fiction, title="Oldest")
    middle = make_book(db_session, fiction, title="Middle")
    newest = make_book(db_session, fiction, title="Newest")
    db_session.commit()

    browser = sign_in(USER_A)
    user = db_session.scalar(select(User).where(User.google_sub == USER_A.google_sub))
    db_session.add_all(
        [
            Favorite(
                user_id=user.id,
                book_id=oldest.id,
                created_at=datetime(2025, 1, 1, tzinfo=UTC),
            ),
            Favorite(
                user_id=user.id,
                book_id=middle.id,
                created_at=datetime(2025, 1, 2, tzinfo=UTC),
            ),
            Favorite(
                user_id=user.id,
                book_id=newest.id,
                created_at=datetime(2025, 1, 3, tzinfo=UTC),
            ),
        ]
    )
    db_session.commit()

    page_1 = browser.get("/api/favorites", params={"limit": 2, "offset": 0})
    page_2 = browser.get("/api/favorites", params={"limit": 2, "offset": 2})

    assert page_1.status_code == 200
    assert page_1.json()["total"] == 3
    assert [item["id"] for item in page_1.json()["items"]] == [newest.id, middle.id]

    assert page_2.status_code == 200
    assert page_2.json()["total"] == 3
    assert [item["id"] for item in page_2.json()["items"]] == [oldest.id]
