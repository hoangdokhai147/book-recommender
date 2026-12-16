"""Text embedder shared by the API (queries) and the pipeline (books).

Book vectors are stored under MODEL_NAME; queries must be embedded with the
same model and the same normalization, or similarities are meaningless.
"""

from typing import Protocol

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    model_name: str

    def embed(self, text: str) -> list[float]:
        """Unit-length vector for `text`."""
        ...


class FastEmbedEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime via fastembed: no torch (DEC-19).

    Loading takes seconds: create it once per process. The model files are
    downloaded once into FASTEMBED_CACHE_PATH (default: a temporary directory).
    """

    def __init__(self, model_name: str = MODEL_NAME):
        # Imported here so importing the app (tests, tooling) never loads ONNX Runtime.
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name)

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0].tolist()

    def embed_many(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
        """Unit vectors, one row per text, in input order.

        A batch is padded to its longest text, and descriptions vary a lot in length
        """
        vectors = np.array(
            list(self._model.embed(texts, batch_size=batch_size)), dtype=np.float32
        )
        # Cosine ranking assumes unit vectors: do not rely on the model for it.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
