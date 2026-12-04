"""Integration tests against the real Chroma DB and embedding model.

Slow (loads MiniLM), so excluded by default. Run with: uv run pytest -m slow

They check that FakeVectorStore in tests/doubles.py mimics the real store's
output format. They assert structure only, never which book ranks first:
ranking depends on the model version and would make the tests flaky.
"""

import pandas as pd
import pytest

from src import config

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def db():
    # Imported here, not at module level: importing my_chroma pulls in LangChain,
    # Chroma and torch (~2.5s), which would slow down collection of the fast suite
    # even though these tests are deselected by default.
    from src import my_chroma

    return my_chroma.load_db()


@pytest.fixture(scope="module")
def catalog_isbns() -> set[int]:
    return set(pd.read_csv(config.BOOKS_FILE, usecols=["isbn13"])["isbn13"])


def test_vector_store_indexes_every_book(db, catalog_isbns):
    assert db._collection.count() == len(catalog_isbns)


def test_search_results_parse_to_isbns_in_catalog(db, catalog_isbns):
    docs = db.similarity_search("a story about a dog", k=10)

    isbns = [int(doc.page_content.strip('"').split()[0]) for doc in docs]

    assert len(isbns) == 10
    assert set(isbns) <= catalog_isbns
