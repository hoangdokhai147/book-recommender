"""Signing in with Google, and what the session cookie is worth (task 5.2).

The provider is a fake (`FakeGoogleOAuth`), so these tests exercise our half of
the flow — state, the cookie, the user row — without a Google project. The
tests run against an app carrying the auth router plus one protected probe
route, because nothing in production requires a user until task 5.3; one test
checks the real app is wired the same way.
"""

from typing import Annotated

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.dependency import get_db, get_oauth, require_user
from backend.api.endpoints import auth
from backend.core.events import EventType
from backend.core.oauth import GoogleIdentity
from backend.core.security import csrf_token
from backend.main import add_session_middleware
from backend.models import Event, User
from tests.doubles import FakeGoogleOAuth

pytestmark = pytest.mark.db


@pytest.fixture
def app(migrated, oauth) -> FastAPI:
    app = FastAPI()
    add_session_middleware(app)
    app.include_router(auth.router, prefix="/auth")

    @app.get("/probe")
    def probe(user: Annotated[User, Depends(require_user)]):
        return {"id": user.id, "email": user.email}

    @app.get("/token")
    def token(request: Request):
        """What rendering any page does: mint this session's CSRF token."""
        return {"csrf_token": csrf_token(request)}

    def fresh_session():
        with Session(migrated) as session:
            yield session

    app.dependency_overrides[get_db] = fresh_session
    app.dependency_overrides[get_oauth] = lambda: oauth
    return app


@pytest.fixture
def visitor(app) -> TestClient:
    """A browser: keeps cookies between requests, never follows redirects."""
    return TestClient(app, follow_redirects=False, raise_server_exceptions=False)


def csrf_token_of(visitor: TestClient) -> str:
    return visitor.get("/token").json()["csrf_token"]


def sign_in(visitor: TestClient) -> None:
    """Walk the whole flow the way a browser would."""
    login = visitor.get("/auth/google/login")
    state = login.headers["location"].split("state=")[1]
    visitor.get(f"/auth/google/callback?code=the-code&state={state}")


# --- The flow ---


def test_login_sends_the_visitor_to_the_provider(visitor):
    response = visitor.get("/auth/google/login")

    assert response.status_code == 303
    assert response.headers["location"].startswith("https://accounts.example/authorize")


def test_a_completed_flow_signs_the_person_in(visitor, db_session, oauth):
    sign_in(visitor)

    assert visitor.get("/probe").json() == {"id": 1, "email": oauth.identity.email}
    # The code reached the provider rather than being trusted as-is.
    assert oauth.codes == ["the-code"]


def test_first_sign_in_creates_the_user_row(visitor, db_session, oauth):
    sign_in(visitor)

    user = db_session.scalar(select(User))
    assert (user.google_sub, user.email, user.display_name) == (
        oauth.identity.google_sub,
        oauth.identity.email,
        oauth.identity.display_name,
    )


def test_sign_in_is_recorded_as_an_event(visitor, db_session):
    sign_in(visitor)

    event = db_session.scalar(select(Event))
    assert (event.event_type, event.user_id, event.query) == (
        EventType.SIGNED_IN,
        1,
        None,
    )


def test_signing_in_again_reuses_the_row_and_refreshes_the_profile(
    visitor, db_session, oauth
):
    """A changed email follows the same account: `google_sub` is the identity."""
    sign_in(visitor)
    oauth.identity = GoogleIdentity(
        google_sub=oauth.identity.google_sub,
        email="moved@example.com",
        display_name="Renamed",
    )
    sign_in(visitor)

    users = db_session.scalars(select(User)).all()
    assert len(users) == 1
    assert (users[0].email, users[0].display_name) == ("moved@example.com", "Renamed")


def test_two_identities_are_two_users(visitor, app, oauth, db_session):
    sign_in(visitor)
    app.dependency_overrides[get_oauth] = lambda: FakeGoogleOAuth(
        GoogleIdentity(
            google_sub="google-sub-2", email="other@example.com", display_name=None
        )
    )
    sign_in(TestClient(app, follow_redirects=False))

    assert len(db_session.scalars(select(User)).all()) == 2


# --- Refusing what should be refused ---


def test_a_callback_without_state_is_refused(visitor, db_session):
    """The `state` cannot be skipped: it is the flow's CSRF defence."""
    response = visitor.get("/auth/google/callback?code=the-code")

    assert response.status_code == 400
    assert db_session.scalars(select(User)).all() == []


def test_a_callback_with_a_forged_state_is_refused(visitor, db_session):
    visitor.get("/auth/google/login")  # stores the real state in the session

    response = visitor.get("/auth/google/callback?code=the-code&state=forged")

    assert response.status_code == 400
    assert db_session.scalars(select(User)).all() == []


@pytest.mark.parametrize("state", ["é", "🐍", "state\x00"])
def test_a_state_outside_ascii_is_refused_not_a_crash(visitor, state):
    """`secrets.compare_digest` raises TypeError on non-ASCII str input.

    The value comes straight from the query string, so comparing it as text
    turned a forged callback into a 500. Comparing the UTF-8 bytes keeps the
    comparison constant-time and accepts anything a client can send.
    """
    visitor.get("/auth/google/login")  # stores a real state to compare against

    response = visitor.get(
        "/auth/google/callback", params={"code": "c", "state": state}
    )

    assert response.status_code == 400


def test_a_state_cannot_be_replayed(visitor):
    """It is popped on use, so a captured callback URL is worth one attempt."""
    login = visitor.get("/auth/google/login")
    state = login.headers["location"].split("state=")[1]
    callback = f"/auth/google/callback?code=the-code&state={state}"

    assert visitor.get(callback).status_code == 303
    assert visitor.get(callback).status_code == 400


def test_a_callback_without_a_code_is_refused(visitor):
    login = visitor.get("/auth/google/login")
    state = login.headers["location"].split("state=")[1]

    assert visitor.get(f"/auth/google/callback?state={state}").status_code == 400


def test_pressing_cancel_sends_the_visitor_back_signed_out(visitor, db_session):
    visitor.get("/auth/google/login")

    response = visitor.get("/auth/google/callback?error=access_denied")

    assert (response.status_code, response.headers["location"]) == (303, "/")
    assert visitor.get("/probe").status_code == 401
    assert db_session.scalars(select(User)).all() == []


def test_a_provider_failure_is_a_502_not_a_500(visitor, oauth, db_session):
    oauth.fails = True
    login = visitor.get("/auth/google/login")
    state = login.headers["location"].split("state=")[1]

    response = visitor.get(f"/auth/google/callback?code=the-code&state={state}")

    assert response.status_code == 502
    assert db_session.scalars(select(User)).all() == []


def test_login_is_unavailable_without_a_configured_provider(app):
    app.dependency_overrides[get_oauth] = lambda: FakeGoogleOAuth(configured=False)

    response = TestClient(app, follow_redirects=False).get("/auth/google/login")

    assert response.status_code == 503


# --- The session cookie ---


def test_an_anonymous_request_is_refused_by_require_user(visitor):
    assert visitor.get("/probe").status_code == 401


def test_a_tampered_cookie_does_not_sign_anyone_in(visitor, app):
    sign_in(visitor)
    signed = visitor.cookies["session"]

    # A second client carrying nothing but the edited cookie. Editing the jar in
    # place does not work: TestClient files the server's cookie under
    # "testserver.local" (http.cookiejar appends .local to a dotless domain), so
    # a `set` without that exact domain adds a cookie instead of replacing one
    # and the untouched original keeps being sent.
    forged = TestClient(
        app, cookies={"session": signed[:-4] + "AAAA"}, follow_redirects=False
    )

    assert forged.get("/probe").status_code == 401


def test_logout_ends_the_session(visitor):
    sign_in(visitor)
    # Signing out is a form POST, so it carries this session's CSRF token
    # (task 5.5); the token itself is covered in test_hardening.py.
    token = csrf_token_of(visitor)

    assert visitor.post("/auth/logout", data={"csrf_token": token}).status_code == 303
    assert visitor.get("/probe").status_code == 401


def test_a_deleted_user_is_signed_out_at_once(visitor, db_session):
    """The row is loaded per request, not trusted from the cookie alone."""
    sign_in(visitor)
    db_session.execute(select(User))
    db_session.delete(db_session.scalar(select(User)))
    db_session.commit()

    assert visitor.get("/probe").status_code == 401


def test_the_session_cookie_is_lax_and_http_only(visitor):
    """`strict` would withhold the cookie on Google's callback and break login.

    Nothing here enforces SameSite the way a browser does, so the attribute
    itself is the contract; `httponly` keeps the cookie away from JavaScript.
    """
    response = visitor.get("/auth/google/login")
    attributes = [
        part.strip() for part in response.headers["set-cookie"].split(";")[1:]
    ]

    assert "samesite=lax" in attributes
    assert "httponly" in attributes
    # Dev runs over http, so `secure` would make the cookie unusable here; in
    # production it is on, derived from the https redirect URI.
    assert "secure" not in attributes


def test_the_real_app_signs_its_session_cookie(client):
    """The production wiring, not the probe app: middleware and router are on."""
    response = client.get("/auth/google/login", follow_redirects=False)

    assert response.status_code == 303
    assert "session" in response.cookies
