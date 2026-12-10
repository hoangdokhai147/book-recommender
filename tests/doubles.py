"""Test doubles and fixed test data shared by the test suite.

Kept in a regular module (not conftest.py) so tests can import names from it:
conftest.py is for fixtures and is not meant to be imported directly.
"""

from backend.ml.embedder import MODEL_NAME

EMOTION_COLUMNS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

ISBN = {
    "A": 9780000000001,
    "B": 9780000000002,
    "C": 9780000000003,
    "D": 9780000000004,
    "E": 9780000000005,
    "F": 9780000000006,
}


class FakeEmbedder:
    """Stands in for backend.ml.embedder.Embedder: no model, no torch.

    Returns `vector` for every text (default: unit vector on the first axis)
    and records the texts it was asked to embed.
    """

    # Same name as the real model: test vectors are stored under MODEL_NAME.
    model_name = MODEL_NAME

    def __init__(self, vector: list[float] | None = None, dim: int = 384):
        self.vector = vector if vector is not None else [1.0] + [0.0] * (dim - 1)
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return list(self.vector)
