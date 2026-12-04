from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

try:
    from ..core.config import settings
except ImportError:  # Support top-level imports when running from backend/
    from core.config import settings

engine = create_engine(
    settings.SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
    if settings.SQLALCHEMY_DATABASE_URL.startswith("sqlite")
    else {},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
