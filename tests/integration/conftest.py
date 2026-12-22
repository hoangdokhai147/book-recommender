"""Fixtures for tests that need the real Postgres database (marker `db`, DEC-12)."""

import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, make_url, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from backend.api.dependency import (
    _caller_limiter,  # the app's own instances
    _global_limiter,
    get_db,
    get_embedder,
    get_oauth,
)
from backend.core.config import settings
from backend.core.oauth import GoogleIdentity
from backend.main import app
from tests.doubles import FakeEmbedder, FakeGoogleOAuth

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+psycopg://book:book@localhost:5432/book_recommender_test"
)
ROOT = Path(__file__).resolve().parents[2]


def reset_schema(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    # Pooled connections cache state tied to the old schema: psycopg prepares a
    # statement after 5 runs, and the prepared plan keeps the OID of the dropped
    # `vector` type ("cache lookup failed for type"). Start from fresh ones.
    engine.dispose()


@pytest.fixture(scope="session")
def db_engine():
    url = make_url(os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL))
    shown = url.render_as_string(hide_password=True)

    # Tests create and drop tables: never let them run against a real database.
    if not (url.database or "").endswith("_test"):
        pytest.fail(f"Refusing to run DB tests on {shown}: name must end in _test")

    engine = create_engine(url)
    try:
        with engine.connect():
            pass
    except OperationalError as exc:
        # Fail loudly instead of skipping: a skipped DB test looks like a pass.
        pytest.fail(
            f"Postgres is not reachable at {shown}.\n"
            "Start it with: docker compose up -d --wait\n"
            f"({type(exc).__name__}: {str(exc).splitlines()[0]})",
            pytrace=False,
        )
    yield engine
    engine.dispose()


@pytest.fixture
def alembic_config(db_engine, monkeypatch) -> Config:
    # env.py reads the URL from settings, so point it at the test database.
    url = db_engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(settings, "DATABASE_URL", url)
    reset_schema(db_engine)
    return Config(str(ROOT / "alembic.ini"))


@pytest.fixture
def migrated(alembic_config, db_engine):
    command.upgrade(alembic_config, "head")
    return db_engine


@pytest.fixture
def db_session(migrated) -> Iterator[Session]:
    """A session on the freshly migrated test database (schema reset per test)."""
    with Session(migrated) as session:
        yield session


@pytest.fixture
def embedder() -> FakeEmbedder:
    """The embedder `client` serves; tests can set its `vector` before a request."""
    return FakeEmbedder()


@pytest.fixture
def oauth() -> FakeGoogleOAuth:
    """The identity provider `client` serves: no network, no Google project."""
    return FakeGoogleOAuth()


@pytest.fixture
def client(migrated, embedder, oauth) -> Iterator[TestClient]:
    """HTTP client on the test database, one fresh session per request.

    Like production: a request never sees objects loaded by the test or by an
    earlier request (identity map), so query counts and lazy loads are real.
    Test data must therefore be committed (`db_session.commit()`) to be visible.

    The app's lifespan is not run (no `with TestClient(...)`), so the real model
    is never loaded; `get_embedder` serves the fake `embedder` fixture instead.

    Server errors become 500 responses instead of being re-raised in the test,
    so the error handler itself can be tested.
    """

    def fresh_session() -> Iterator[Session]:
        with Session(migrated) as session:
            yield session

    app.dependency_overrides[get_db] = fresh_session
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_oauth] = lambda: oauth
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


@pytest.fixture
def sign_in(
    client: TestClient, oauth: FakeGoogleOAuth
) -> Callable[[GoogleIdentity | None], TestClient]:
    """Return a factory that signs in as a given identity with its own cookie jar."""
    # `client` is requested for its side effect: it installs and tears down
    # app.dependency_overrides (get_db, get_embedder, get_oauth).

    def _sign_in(identity: GoogleIdentity | None = None) -> TestClient:
        browser = TestClient(app, raise_server_exceptions=False)
        if identity is not None:
            app.dependency_overrides[get_oauth] = lambda: FakeGoogleOAuth(identity)
        try:
            login = browser.get("/auth/google/login", follow_redirects=False)
            state = login.headers["location"].split("state=")[1]
            browser.get(
                f"/auth/google/callback?code=the-code&state={state}",
                follow_redirects=False,
            )
        finally:
            app.dependency_overrides[get_oauth] = lambda: oauth
        return browser

    return _sign_in


@pytest.fixture
def count_queries(migrated):
    """Record the SQL statements run inside a `with count_queries() as sql:` block.

    Used to pin "no N+1": a list endpoint must run a fixed number of queries
    whatever the page size.
    """

    @contextmanager
    def _count() -> Iterator[list[str]]:
        statements: list[str] = []

        def record(conn, cursor, statement, *args):
            statements.append(statement)

        event.listen(migrated, "before_cursor_execute", record)
        try:
            yield statements
        finally:
            event.remove(migrated, "before_cursor_execute", record)

    return _count


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    """Give each test the whole search budget.

    The limiters are one object each for the process (they guard one
    instance), so without this the tests would spend each other's budget and
    fail in whatever order they happened to run. Tests that care about a limit
    set their own.
    """
    _caller_limiter.reset()
    _global_limiter.reset()
    yield
    _caller_limiter.reset()
    _global_limiter.reset()


@pytest.fixture
def form_token():
    """Read a form's CSRF token off a rendered page, the way a browser does."""

    def _token(browser, path: str = "/") -> str:
        page = browser.get(path)
        assert page.status_code == 200, f"{path} returned {page.status_code}"
        match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
        assert match is not None, f"no CSRF token rendered on {path}"
        return match.group(1)

    return _token
