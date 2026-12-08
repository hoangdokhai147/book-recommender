"""The Postgres + pgvector database from compose.yaml is reachable and usable."""

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.db


def test_connects_to_postgres_17(db_engine):
    with db_engine.connect() as conn:
        version = conn.execute(text("SHOW server_version")).scalar_one()

    assert version.startswith("17.")


def test_pgvector_extension_is_available(db_engine):
    with db_engine.connect() as conn:
        available = conn.execute(
            text("SELECT default_version FROM pg_available_extensions WHERE name = :n"),
            {"n": "vector"},
        ).scalar_one_or_none()

    assert available is not None
