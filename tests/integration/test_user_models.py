"""The ORM mapping for user data (task 5.1).

`test_migrations.py` pins the constraints the database enforces; these tests
pin the mapping the application works through — relationships, cascades and
server-side defaults — because task 5.3 builds its endpoints on them.
"""

import pytest
from sqlalchemy import select

from backend.core.events import EventType
from backend.models import Event, Favorite, User
from tests.integration.factories import make_book, make_category, make_user

pytestmark = pytest.mark.db


def test_favorites_relationship_reaches_the_book(db_session):
    user = make_user(db_session)
    category = make_category(db_session)
    # Two books so the favorited one has an id of its own: with a single book
    # its id equals the user's and a join on the wrong column would still pass.
    make_book(db_session, category, title="Decoy")
    book = make_book(db_session, category, title="Dune")
    db_session.add(Favorite(user_id=user.id, book_id=book.id))
    db_session.commit()
    db_session.expunge_all()

    stored = db_session.scalar(select(User))
    assert [favorite.book.title for favorite in stored.favorites] == ["Dune"]


def test_deleting_a_user_through_the_orm_removes_their_favorites(db_session):
    user = make_user(db_session)
    book = make_book(db_session, make_category(db_session))
    db_session.add(Favorite(user_id=user.id, book_id=book.id))
    db_session.commit()

    # passive_deletes=True: the ORM issues one DELETE and lets Postgres cascade,
    # instead of loading every favorite to null its user_id (which is NOT NULL).
    db_session.delete(user)
    db_session.commit()

    assert db_session.scalars(select(Favorite)).all() == []


def test_an_event_can_be_stored_without_a_user(db_session):
    """DEC-23: an anonymous query is still kept as evaluation data."""
    db_session.add(
        Event(event_type=EventType.SEARCHED, query="books about grief", payload=None)
    )
    db_session.commit()
    db_session.expunge_all()

    event = db_session.scalar(select(Event))
    assert (event.user_id, event.query) == (None, "books about grief")
    # Set by the database, so the application never has to agree on a clock.
    assert event.created_at is not None


def test_payload_round_trips_as_json(db_session):
    db_session.add(
        Event(
            event_type=EventType.FAVORITE_ADDED,
            payload={"book_id": 42, "from": "search"},
        )
    )
    db_session.commit()
    db_session.expunge_all()

    assert db_session.scalar(select(Event)).payload == {"book_id": 42, "from": "search"}
