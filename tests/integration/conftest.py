"""Fixtures for tests that need the real Postgres database (marker `db`, DEC-12)."""

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.exc import OperationalError

from backend.core.config import settings

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+psycopg://book:book@localhost:5432/book_recommender_test"
)
ROOT = Path(__file__).resolve().parents[2]


def reset_schema(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))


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
