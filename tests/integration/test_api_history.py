"""HTTP contract of GET /me/history and DELETE /me/history."""

from datetime import UTC, datetime

import pytest

from backend.core.events import EventType
from backend.core.oauth import GoogleIdentity
from backend.models import Event
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db

USER_A = GoogleIdentity(
    google_sub="sub-hist-a",
    email="a@example.com",
    display_name="Reader A",
)
USER_B = GoogleIdentity(
    google_sub="sub-hist-b",
    email="b@example.com",
    display_name="Reader B",
)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/me/history"),
        ("DELETE", "/api/me/history"),
    ],
)
def test_anonymous_history_requests_return_401(client, method, path):
    response = client.request(method, path)

    assert response.status_code == 401


def test_history_is_isolated_between_users(sign_in, db_session):
    fiction = make_category(db_session, "Fiction")
    make_book(db_session, fiction, title="Dune", embedding=vector(1))
    db_session.commit()

    client_a = sign_in(USER_A)
    client_b = sign_in(USER_B)

    assert (
        client_a.get("/api/recommendations", params={"q": "query a"}).status_code == 200
    )
    assert (
        client_b.get("/api/recommendations", params={"q": "query b"}).status_code == 200
    )

    hist_a = client_a.get("/api/me/history")
    hist_b = client_b.get("/api/me/history")

    assert hist_a.status_code == 200
    assert [(item["event_type"], item["query"]) for item in hist_a.json()["items"]] == [
        (EventType.SEARCHED, "query a"),
        (EventType.SIGNED_IN, None),
    ]

    assert hist_b.status_code == 200
    assert [(item["event_type"], item["query"]) for item in hist_b.json()["items"]] == [
        (EventType.SEARCHED, "query b"),
        (EventType.SIGNED_IN, None),
    ]


def test_history_is_ordered_newest_first_and_paginated(sign_in, db_session):
    client_a = sign_in(USER_A)
    # Remove the sign-in event so we control every timestamp and tie-break.
    assert client_a.delete("/api/me/history").status_code == 200

    same_time = datetime(2025, 1, 2, tzinfo=UTC)
    oldest = Event(
        user_id=1,
        event_type=EventType.SEARCHED,
        query="oldest",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    earlier_same_tx = Event(
        user_id=1,
        event_type=EventType.SEARCHED,
        query="second",
        created_at=same_time,
    )
    later_same_tx = Event(
        user_id=1,
        event_type=EventType.SEARCHED,
        query="newest",
        created_at=same_time,
    )
    db_session.add_all([oldest, earlier_same_tx, later_same_tx])
    db_session.commit()

    page_1 = client_a.get("/api/me/history", params={"limit": 2, "offset": 0})
    page_2 = client_a.get("/api/me/history", params={"limit": 2, "offset": 2})

    assert page_1.status_code == 200
    assert page_1.json()["total"] == 3
    assert [item["query"] for item in page_1.json()["items"]] == ["newest", "second"]

    assert page_2.status_code == 200
    assert page_2.json()["total"] == 3
    assert [item["query"] for item in page_2.json()["items"]] == ["oldest"]


def test_delete_history_returns_count_and_only_deletes_own_events(sign_in):
    client_a = sign_in(USER_A)
    client_b = sign_in(USER_B)

    assert client_a.get("/api/recommendations", params={"q": "a1"}).status_code == 200
    assert client_a.get("/api/recommendations", params={"q": "a2"}).status_code == 200
    assert client_b.get("/api/recommendations", params={"q": "b1"}).status_code == 200

    # User A has 1 signed_in + 2 searched = 3 events.
    deleted = client_a.delete("/api/me/history")

    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": 3}
    assert client_a.delete("/api/me/history").json() == {"deleted": 0}
    assert client_a.get("/api/me/history").json()["total"] == 0
    assert client_b.get("/api/me/history").json()["total"] == 2


def test_history_query_count_is_constant_regardless_of_page_size(
    sign_in, db_session, count_queries
):
    browser = sign_in(USER_A)
    db_session.add_all(
        [
            Event(user_id=1, event_type=EventType.SEARCHED, query=f"q{i}")
            for i in range(10)
        ]
    )
    db_session.commit()

    with count_queries() as sql_page_2:
        resp_2 = browser.get("/api/me/history", params={"limit": 2, "offset": 0})
    with count_queries() as sql_page_10:
        resp_10 = browser.get("/api/me/history", params={"limit": 10, "offset": 0})

    assert resp_2.status_code == 200
    assert resp_10.status_code == 200
    assert len(resp_2.json()["items"]) == 2
    assert len(resp_10.json()["items"]) == 10
    assert len(sql_page_2) == len(sql_page_10)
