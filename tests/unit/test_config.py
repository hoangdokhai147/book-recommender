"""Settings come from the environment (12-factor), with a local-dev default.

`SESSION_SECRET` has no default on purpose, so every `Settings(_env_file=None, **SECRET)`
here has to supply one: that is the design, not boilerplate.
"""

import pytest
from pydantic import ValidationError

from backend.core.config import Settings

SECRET = {"SESSION_SECRET": "test-secret"}
LOCAL_DEV_URL = "postgresql+psycopg://book:book@localhost:5432/book_recommender"


def test_database_url_comes_from_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.example:5432/x")

    assert Settings(_env_file=None, **SECRET).DATABASE_URL == (
        "postgresql+psycopg://u:p@db.example:5432/x"
    )


def test_default_database_url_points_to_the_compose_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert Settings(_env_file=None, **SECRET).DATABASE_URL == LOCAL_DEV_URL


def test_log_level_comes_from_environment(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    assert Settings(_env_file=None, **SECRET).LOG_LEVEL == "DEBUG"


def test_env_file_may_contain_keys_the_app_does_not_use(tmp_path, monkeypatch):
    # The real .env also holds e.g. a Hugging Face token: that must not crash.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "HF_TOKEN=secret\n"
        "DATABASE_URL=postgresql+psycopg://a@b/c\n"
        "SESSION_SECRET=from-the-file\n"
    )

    assert Settings(_env_file=env_file).DATABASE_URL == "postgresql+psycopg://a@b/c"


def test_invalid_log_level_is_rejected():
    with pytest.raises(ValidationError):
        Settings(LOG_LEVEL="VERBOSE", _env_file=None, **SECRET)


def test_the_session_secret_has_no_default(monkeypatch):
    """The app must refuse to start rather than sign cookies with a known key.

    A default that works in dev is a default that reaches production, where it
    lets anyone forge a session cookie for any user.
    """
    monkeypatch.delenv("SESSION_SECRET", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_the_session_cookie_is_https_only_when_the_redirect_uri_is():
    """One knob, so the cookie can never be laxer than the deployment.

    A separate flag could be left false on an https deployment, and the session
    would then travel in clear.
    """

    def settings_with(redirect_uri: str) -> Settings:
        return Settings(_env_file=None, GOOGLE_REDIRECT_URI=redirect_uri, **SECRET)

    assert settings_with("https://example.com/auth/google/callback").session_https_only
    assert not settings_with(
        "http://localhost:8000/auth/google/callback"
    ).session_https_only
