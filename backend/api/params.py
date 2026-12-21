"""Validated parameter types shared by the routers."""

from typing import Annotated

from pydantic import AfterValidator, Field

# Postgres INTEGER (32-bit) upper bound: our id columns. Change with the
# columns if they ever move to BIGINT. Larger values would reach the database
# and come back as a 500 ("integer out of range").
MAX_PG_INT = 2_147_483_647

# A primary key of one of our tables, e.g. book_id, category_id.
DbId = Annotated[int, Field(ge=1, le=MAX_PG_INT)]


def _no_nul(value: str) -> str:
    """Reject NUL bytes before a query string reaches Postgres (which rejects 0x00 with 500)."""
    if "\x00" in value:
        raise ValueError("must not contain NUL bytes")
    return value


NO_NUL = AfterValidator(_no_nul)

# Free-text query parameter safe for Postgres text/ILIKE filters and embeddings.
SearchQuery = Annotated[str, NO_NUL]
