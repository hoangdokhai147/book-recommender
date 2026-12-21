from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.oauth import GoogleOAuth, OAuthClient
from backend.db.session import SessionLocal
from backend.ml.embedder import Embedder
from backend.models import User

SESSION_USER_KEY = "user_id"

_google_oauth = GoogleOAuth(
    client_id=settings.GOOGLE_CLIENT_ID,
    client_secret=settings.GOOGLE_CLIENT_SECRET,
    redirect_uri=settings.GOOGLE_REDIRECT_URI,
)


def get_db() -> Iterator[Session]:
    """One session per request, always closed (returned to the pool)."""
    with SessionLocal() as session:
        yield session


def get_embedder(request: Request) -> Embedder:
    """The embedder loaded once at startup."""
    return request.app.state.embedder


def get_oauth() -> OAuthClient:
    """The provider client; tests override this with a fake."""
    return _google_oauth


def get_current_user(
    request: Request, db: Annotated[Session, Depends(get_db)]
) -> User | None:
    """The signed-in user, or None when the request is anonymous.

    Anonymous costs no query: without the cookie there is no id to look up.
    When there is one the row is loaded rather than trusted blindly, so a user
    deleted between two requests is signed out at once.
    """
    user_id = request.session.get(SESSION_USER_KEY)
    if user_id is None:
        return None
    return db.get(User, user_id)


def require_user(
    user: Annotated[User | None, Depends(get_current_user)],
) -> User:
    """Same, but 401 when the request is anonymous: for endpoints that write."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required"
        )
    return user
