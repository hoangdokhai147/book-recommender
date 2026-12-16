"""The query embedder must produce the same vectors as the stored catalog.

Book vectors in the database were made by the pipeline; a query embedded any
other way would be compared against vectors from a different space (DEC-19).
"""

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main
from backend.api.dependency import get_embedder
from backend.ml.embedder import MODEL_NAME, FastEmbedEmbedder
from backend.models.books import EMBEDDING_DIM
from backend.pipeline import embed as pipeline_embed
from tests.doubles import FakeEmbedder


def test_pipeline_and_api_share_one_model_name():
    # Book vectors are stored per model name; a query embedded with another
    # model would be compared against vectors from a different space.
    assert pipeline_embed.MODEL_NAME == MODEL_NAME


def test_dockerfile_preloads_the_application_model():
    dockerfile = (Path(__file__).parents[2] / "Dockerfile").read_text()

    assert MODEL_NAME in dockerfile


def test_startup_loads_the_embedder_once_and_serves_it(monkeypatch):
    created = []

    def fake_factory(*args, **kwargs):
        created.append(FakeEmbedder())
        return created[-1]

    monkeypatch.setattr(backend.main, "FastEmbedEmbedder", fake_factory)

    with TestClient(backend.main.app) as client:
        client.get("/docs")
        client.get("/docs")
        served = get_embedder(SimpleNamespace(app=backend.main.app))

    assert len(created) == 1
    assert served is created[0]


def test_startup_logs_model_name_and_load_duration(monkeypatch, caplog):
    monkeypatch.setattr(backend.main, "FastEmbedEmbedder", lambda: FakeEmbedder())
    caplog.set_level(logging.INFO, logger="backend.main")

    with TestClient(backend.main.app):
        pass

    records = [record for record in caplog.records if record.name == "backend.main"]
    assert len(records) == 1
    assert records[0].model == FakeEmbedder.model_name
    assert records[0].load_time_ms >= 0


class _NotUnitTextEmbedding:
    """Stands in for fastembed.TextEmbedding: vectors of length 2, not 1."""

    def __init__(self, model_name, **kwargs):
        self.model_name = model_name

    def embed(self, texts, **kwargs):
        return (np.full(EMBEDDING_DIM, 2 / EMBEDDING_DIM**0.5) for _ in texts)


def test_embedder_returns_unit_vectors_whatever_the_runtime_returns(monkeypatch):
    # pgvector ranks by cosine distance; the service and the pipeline both
    # assume unit vectors, so the embedder must not rely on the model for it.
    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_NotUnitTextEmbedding)
    )
    embedder = FastEmbedEmbedder()

    single = np.asarray(embedder.embed("one"))
    many = embedder.embed_many(["one", "two"])

    assert single.shape == (EMBEDDING_DIM,)
    assert np.linalg.norm(single) == pytest.approx(1.0)
    assert many.shape == (2, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(many, axis=1), 1.0)


@pytest.mark.slow
def test_real_embedder_reproduces_the_stored_catalog_vectors():
    # The catalog vectors were made with sentence-transformers on torch; this
    # vector was saved from that setup (see "produced_by" in the file).
    golden = json.loads(
        (Path(__file__).parents[1] / "data" / "golden_embedding.json").read_text()
    )
    embedder = FastEmbedEmbedder()

    vector = np.asarray(embedder.embed(golden["text"]))

    assert embedder.model_name == golden["model"] == MODEL_NAME
    assert vector.shape == (EMBEDDING_DIM,)
    assert float(vector @ np.asarray(golden["vector"])) == pytest.approx(1.0, abs=1e-5)
    # The pipeline path (batches) gives the same vector as the API path.
    assert np.allclose(embedder.embed_many([golden["text"]])[0], vector, atol=1e-6)
