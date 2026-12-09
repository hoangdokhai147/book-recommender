from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables, then `.env` (12-factor).

    Run from the repo root so `.env` is found. Keys the app does not use
    (e.g. a Hugging Face token) are ignored.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Book Recommender API"

    # Default = the local database from compose.yaml (dev only).
    DATABASE_URL: str = "postgresql+psycopg://book:book@localhost:5432/book_recommender"

    # Device for the query embedder: None = auto, "cpu"
    # to match the deploy target when measuring latency.
    EMBEDDER_DEVICE: str | None = None


settings = Settings()
