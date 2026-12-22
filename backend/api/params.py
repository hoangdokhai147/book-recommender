"""Validated parameter types shared by the routers."""

from typing import Annotated

from pydantic import AfterValidator, BeforeValidator, Field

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


def _empty_to_none(value: object) -> object:
    """Treat an empty string as "not given".

    An HTML GET form submits every control that has a name, so leaving a
    `<select>` on its "Any ..." option sends `category_id=` -- and parsing that
    as an integer fails, which answered 422 to the most ordinary search there
    is. Only the pages need this; a JSON client that sends `category_id=` has a
    bug worth hearing about, so the API keeps rejecting it.
    """
    return None if value == "" else value


EMPTY_AS_NONE = BeforeValidator(_empty_to_none)
