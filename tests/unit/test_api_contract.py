"""Contract of the public API surface (no database needed)."""

from backend.main import app

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}

# What the pipeline owns (CSV -> seed -> embed). Everything else the API serves
# is user data, which the API is allowed to write (Phase 5).
CATALOG_PREFIXES = ("/api/books", "/api/categories", "/api/recommendations")


def write_operations() -> list[str]:
    return [
        f"{method.upper()} {path}"
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method in HTTP_METHODS - {"get"}
    ]


def test_the_catalog_is_read_only():
    # DEC-13: the catalog is written by the pipeline only. A write endpoint here
    # would be overwritten by the next seed, and it would let anyone change the
    # catalog of a public deployment.
    #
    # Narrowed in task 5.1: this used to forbid every write endpoint, which also
    # ruled out the user data of Phase 5. DEC-13 is about the catalog, not about
    # the API never writing anything.
    catalog_writes = [
        operation
        for operation in write_operations()
        if operation.split(" ", 1)[1].startswith(CATALOG_PREFIXES)
    ]

    assert catalog_writes == []
