"""Query embedder for the API.

The pipeline stores book vectors under MODEL_NAME; queries must be embedded
with the same model and the same normalization, or similarities are meaningless.
"""

from typing import Protocol

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    model_name: str

    def embed(self, text: str) -> list[float]:
        """Unit-length vector for `text`."""
        ...


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 on torch. Loading takes seconds: create it once per process."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        # Imported here so importing the app (tests, tooling) never loads torch.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def embed(self, text: str) -> list[float]:
        # Same call as the pipeline: unit vectors, so cosine ranks like L2.
        return self._model.encode(text, normalize_embeddings=True).tolist()
