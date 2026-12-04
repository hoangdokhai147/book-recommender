"""Test doubles and fixed test data shared by the test suite.

Kept in a regular module (not conftest.py) so tests can import names from it:
conftest.py is for fixtures and is not meant to be imported directly.
"""

from dataclasses import dataclass

EMOTION_COLUMNS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

ISBN = {
    "A": 9780000000001,
    "B": 9780000000002,
    "C": 9780000000003,
    "D": 9780000000004,
    "E": 9780000000005,
    "F": 9780000000006,
}
LABEL = {isbn: label for label, isbn in ISBN.items()}

# Order in which the fake vector store returns documents (most similar first).
SIMILARITY_ORDER = ["E", "C", "A", "F", "B"]


@dataclass
class FakeDocument:
    """Mimics langchain's Document: only `page_content` is used by the recommender."""

    page_content: str


class FakeVectorStore:
    """Test double for the Chroma vector store.

    Returns a fixed, pre-ranked list of documents and records every call so tests
    can check how the recommender queries the store.
    """

    def __init__(self, page_contents: list[str]):
        self._docs = [FakeDocument(content) for content in page_contents]
        self.calls: list[tuple[str, int]] = []

    def similarity_search(self, query: str, k: int) -> list[FakeDocument]:
        self.calls.append((query, k))
        return self._docs[:k]


def make_page_content(label: str) -> str:
    """Same format as data/processed/tagged_description.txt: '<isbn13> <description>'."""
    return f"{ISBN[label]} Description of book {label}."
