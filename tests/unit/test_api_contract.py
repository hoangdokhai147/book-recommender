"""Contract of the public API surface (no database needed)."""

from backend.main import app

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


def test_api_is_read_only():
    # DEC-13: the catalog is written by the pipeline only. A write endpoint
    # added by mistake would be overwritten by the next seed, and would be
    # open to anyone once deployed without auth.
    writes = [
        f"{method.upper()} {path}"
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method in HTTP_METHODS - {"get"}
    ]

    assert writes == []
