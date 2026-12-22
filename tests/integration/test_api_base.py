"""Cross-cutting API behaviour: health check and error handling."""

import json
import logging

import pytest
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.api.dependency import get_db
from backend.core.logging import JsonFormatter
from backend.main import app, route_paths

pytestmark = pytest.mark.db


def _request_records(caplog):
    return [record for record in caplog.records if record.name == "backend.request"]


def test_health_live_is_ok_without_running_sql(client, count_queries, caplog):
    caplog.set_level(logging.INFO, logger="backend.request")

    with count_queries() as sql:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert sql == []
    assert not _request_records(caplog)


def test_health_live_accepts_head(client):
    response = client.head("/health/live")

    assert response.status_code == 200


def test_health_live_stays_ok_when_database_is_unreachable(client):
    dead = create_engine("postgresql+psycopg://x:x@localhost:1/x?connect_timeout=1")
    app.dependency_overrides[get_db] = lambda: Session(dead)

    try:
        response = client.get("/health/live")
    finally:
        dead.dispose()

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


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

    response = client.get("/api/categories")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "secret" not in response.text


def test_request_is_logged_once_with_route_template(client, caplog):
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get("/api/books/987654321")

    records = _request_records(caplog)
    assert response.status_code == 404
    assert len(records) == 1
    assert records[0].method == "GET"
    assert records[0].route == "/api/books/{book_id}"
    assert records[0].status == 404
    assert records[0].duration_ms >= 0


def test_request_log_does_not_include_query_string(client, caplog):
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get("/api/recommendations", params={"q": "secret-xyz"})

    records = _request_records(caplog)
    assert response.status_code == 200
    assert len(records) == 1
    assert "secret-xyz" not in JsonFormatter().format(records[0])


def test_request_error_is_logged_as_500_and_reraised(client, caplog):
    def broken_db():
        raise RuntimeError("database unavailable")

    app.dependency_overrides[get_db] = broken_db
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get("/api/categories")

    records = _request_records(caplog)
    assert response.status_code == 500
    assert len(records) == 1
    assert records[0].route == "/api/categories"
    assert records[0].status == 500


def test_unmatched_request_is_logged_without_its_path(client, caplog):
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get("/scanner/probe-123")

    records = _request_records(caplog)
    assert response.status_code == 404
    assert len(records) == 1
    assert records[0].route == "unmatched"


def test_root_serves_the_search_page_and_logs_its_route(client, caplog):
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get("/")

    records = _request_records(caplog)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert len(records) == 1
    assert records[0].route == "/"


@pytest.mark.parametrize("path", ["/api/docs", "/api/redoc", "/api/openapi.json"])
def test_documentation_routes_are_logged(client, caplog, path):
    caplog.set_level(logging.INFO, logger="backend.request")

    response = client.get(path)

    records = _request_records(caplog)
    assert response.status_code == 200
    assert len(records) == 1
    assert records[0].route == path


def test_mount_does_not_break_request_logging(client, tmp_path):
    route_paths.cache_clear()
    app.mount("/__test_static", StaticFiles(directory=tmp_path))
    mounted_route = app.routes[-1]

    try:
        response = client.get("/api/docs")
    finally:
        app.router.routes.remove(mounted_route)
        route_paths.cache_clear()

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("header", "expected"),
    [(None, 0), ("203.0.113.7", 1), ("203.0.113.7, 10.0.0.1", 2)],
    ids=["none", "one", "two"],
)
def test_the_log_records_how_many_hops_wrote_to_forwarded_for(
    client, caplog, header, expected
):
    """A count, never the addresses. The rate limit has to find the caller in
    that header, and a guess about its shape has been wrong in production
    twice; this is what turns the next decision into a measurement."""
    caplog.set_level(logging.INFO, logger="backend.request")

    client.get("/api/categories", headers={"X-Forwarded-For": header} if header else {})

    record = _request_records(caplog)[0]
    assert record.xff_count == expected
    # "testclient", not an address: TestClient opens no socket, so this says
    # nothing about production -- the point of measuring it there.
    assert record.client_addr_kind == "unknown"
    # Nothing in the log line may carry an address.
    assert "203.0.113.7" not in str(record.__dict__)


def test_the_request_log_carries_exactly_these_fields(client, caplog):
    """A whitelist, deliberately: this log must not grow a field holding a
    visitor's address. Adding one should take a conscious edit here, not slip
    in beside a count that was added to avoid logging addresses.
    """
    caplog.set_level(logging.INFO, logger="backend.request")

    client.get("/api/categories", headers={"X-Forwarded-For": "203.0.113.7"})

    # Asserted on the line the formatter emits, not on the record's attributes:
    # the file is what would carry the address.
    line = json.loads(JsonFormatter().format(_request_records(caplog)[0]))

    assert set(line) == {
        "time",
        "level",
        "logger",
        "message",
        "method",
        "route",
        "status",
        "duration_ms",
        "xff_count",
        "client_addr_kind",
    }
    assert "203.0.113.7" not in json.dumps(line)
