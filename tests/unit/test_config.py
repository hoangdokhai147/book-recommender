"""Settings come from the environment (12-factor), with a local-dev default."""

import pytest
from pydantic import ValidationError

from backend.core.config import Settings

LOCAL_DEV_URL = "postgresql+psycopg://book:book@localhost:5432/book_recommender"


def test_database_url_comes_from_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.example:5432/x")

    assert Settings(_env_file=None).DATABASE_URL == (
        "postgresql+psycopg://u:p@db.example:5432/x"
    )


def test_default_database_url_points_to_the_compose_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert Settings(_env_file=None).DATABASE_URL == LOCAL_DEV_URL


def test_log_level_comes_from_environment(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    assert Settings(_env_file=None).LOG_LEVEL == "DEBUG"


def test_env_file_may_contain_keys_the_app_does_not_use(tmp_path, monkeypatch):
    # The real .env also holds e.g. a Hugging Face token: that must not crash.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=secret\nDATABASE_URL=postgresql+psycopg://a@b/c\n")

    assert Settings(_env_file=env_file).DATABASE_URL == "postgresql+psycopg://a@b/c"


def test_invalid_log_level_is_rejected():
    with pytest.raises(ValidationError):
        Settings(LOG_LEVEL="VERBOSE", _env_file=None)
