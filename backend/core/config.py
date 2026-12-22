from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables, then `.env` (12-factor).

    Run from the repo root so `.env` is found. Keys the app does not use
    (e.g. a Hugging Face token) are ignored.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Book Recommender API"

    LOG_LEVEL: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"] = (
        "INFO"
    )

    # Default = the local database from compose.yaml (dev only).
    DATABASE_URL: str = "postgresql+psycopg://book:book@localhost:5432/book_recommender"

    # Signs the session cookie. Required on purpose: a default that works in dev
    # is a default that ships to production, where it lets anyone forge a
    # session. Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"
    SESSION_SECRET: str
    SESSION_MAX_AGE: int = 7 * 24 * 60 * 60  # 7 days

    # Empty until a Google OAuth client exists: the catalog must still run
    # without one, so /auth/login answers 503 instead of the app refusing to boot.
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    # Declared, never derived from the request: behind Render's TLS proxy the app
    # sees http:// and would build a URI Google rejects (redirect_uri_mismatch).
    # It must match an Authorized redirect URI in the Google console byte for byte.
    GOOGLE_REDIRECT_URI: str = "http://localhost:8000/auth/google/callback"

    # Searching costs an embedding plus a vector scan over every book, which is
    # the only expensive thing this app does; the plain reads are cheap enough
    # that limiting them would only inconvenience real visitors.
    # Two limits, because neither alone does the job. The per-caller one is
    # fair but only as reliable as the caller's address, which behind a proxy
    # that appends to X-Forwarded-For can be shifted by the caller. The global
    # one cannot be shifted by anyone: it is what actually keeps the instance
    # standing, and it is sized well above what real traffic needs.
    SEARCH_RATE_LIMIT: int = 15
    SEARCH_RATE_LIMIT_GLOBAL: int = 60
    SEARCH_RATE_WINDOW_SECONDS: float = 60.0

    # How many entries the platform appends to X-Forwarded-For after the
    # caller's own address. 0 means no proxy, i.e. use the connection address
    # -- right for local runs and tests. The Dockerfile sets the value measured
    # on Render; see client_ip() for why a count, and why it is only the weaker
    # of the two limits that depends on it.
    PROXY_HOPS: int = 0

    @property
    def session_https_only(self) -> bool:
        """Whether the session cookie may only travel over HTTPS.

        Derived from the redirect URI rather than configured separately: one
        knob cannot then disagree with the other and leave the cookie sent in
        clear over a production deployment.
        """
        return self.GOOGLE_REDIRECT_URI.startswith("https://")


settings = Settings()
