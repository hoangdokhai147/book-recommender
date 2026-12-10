"""The query embedder must produce the same vectors as the pipeline (DEC-17)."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main
from backend.api.dependency import get_embedder
from backend.ml.embedder import MODEL_NAME
from backend.models.books import EMBEDDING_DIM
from backend.pipeline import embed as pipeline_embed
from tests.doubles import FakeEmbedder


def test_pipeline_and_api_share_one_model_name():
    # Book vectors are stored per model name; a query embedded with another
    # model would be compared against vectors from a different space.
    assert pipeline_embed.MODEL_NAME == MODEL_NAME


def test_startup_loads_the_embedder_once_and_serves_it(monkeypatch):
    created = []

    def fake_factory(*args, **kwargs):
        created.append(FakeEmbedder())
        return created[-1]

    monkeypatch.setattr(backend.main, "SentenceTransformerEmbedder", fake_factory)

    with TestClient(backend.main.app) as client:
        client.get("/docs")
        client.get("/docs")
        served = get_embedder(SimpleNamespace(app=backend.main.app))

    assert len(created) == 1
    assert served is created[0]


@pytest.mark.slow
def test_real_embedder_matches_the_pipeline_encoding():
    from sentence_transformers import SentenceTransformer

    from backend.ml.embedder import SentenceTransformerEmbedder

    text = "a story about a dog and loyalty"
    embedder = SentenceTransformerEmbedder(device="cpu")
    pipeline_vector = SentenceTransformer(MODEL_NAME, device="cpu").encode(
        [text], normalize_embeddings=True
    )[0]

    vector = np.asarray(embedder.embed(text))

    assert embedder.model_name == MODEL_NAME
    assert vector.shape == (EMBEDDING_DIM,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)
    assert float(vector @ pipeline_vector) == pytest.approx(1.0, abs=1e-5)
