"""Validated parameter types shared by the routers."""

from typing import Annotated

from pydantic import Field

# Postgres INTEGER (32-bit) upper bound: our id columns. Change with the
# columns if they ever move to BIGINT. Larger values would reach the database
# and come back as a 500 ("integer out of range").
MAX_PG_INT = 2_147_483_647

# A primary key of one of our tables, e.g. book_id, category_id.
DbId = Annotated[int, Field(ge=1, le=MAX_PG_INT)]
