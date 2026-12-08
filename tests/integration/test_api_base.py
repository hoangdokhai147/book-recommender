"""Cross-cutting API behaviour: health check and error handling."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.api.dependency import get_db
from backend.main import app

pytestmark = pytest.mark.db


def test_health_ok_runs_one_query(client, count_queries):
    with count_queries() as sql:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert len(sql) == 1


def test_health_503_when_database_unreachable(client):
    # Port 1 refuses connections: the session fails on its first query.
    dead = create_engine("postgresql+psycopg://x:x@localhost:1/x?connect_timeout=1")
    app.dependency_overrides[get_db] = lambda: Session(dead)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}


def test_unexpected_error_is_json_500_without_internals(client):
    def broken_db():
        raise RuntimeError("secret connection string leaked")

    app.dependency_overrides[get_db] = broken_db

    response = client.get("/categories/")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "secret" not in response.text


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)

    assert response.status_code in (307, 308)
    assert response.headers["location"] == "/docs"
