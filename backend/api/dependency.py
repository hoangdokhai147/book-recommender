import logging
import math
import time
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.oauth import GoogleOAuth, OAuthClient
from backend.core.rate_limit import SlidingWindowLimiter
from backend.core.security import client_ip, unexpected_proxy_shape
from backend.db.session import SessionLocal
from backend.ml.embedder import Embedder
from backend.models import User

logger = logging.getLogger("backend.rate_limit")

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


# Per caller: fairness, so one visitor cannot spend everyone else's budget.
_caller_limiter = SlidingWindowLimiter(
    limit=settings.SEARCH_RATE_LIMIT,
    window_seconds=settings.SEARCH_RATE_WINDOW_SECONDS,
)
# For the instance as a whole: the limit that actually protects it, because it
# needs nothing from the request to be correct. One key, so one budget.
_global_limiter = SlidingWindowLimiter(
    limit=settings.SEARCH_RATE_LIMIT_GLOBAL,
    window_seconds=settings.SEARCH_RATE_WINDOW_SECONDS,
    max_keys=1,
)
_GLOBAL_KEY = "all"

# Shapes already reported. Bounded, and small: there are only a few kinds of
# address, so this cannot grow with traffic. Without it a changed proxy chain
# would write one warning per search.
_reported_shapes: set[str] = set()


def _warn_once(shape: str) -> None:
    if shape in _reported_shapes:
        return
    if len(_reported_shapes) < 10:
        _reported_shapes.add(shape)
    logger.warning(
        "forwarded header is not the shape the per-caller limit assumes",
        extra={"xff_shape": shape, "proxy_hops": settings.PROXY_HOPS},
    )


def enforce_search_limit(request: Request) -> None:
    """Refuse a search when the caller, or the instance, has had enough.

    Called from the handlers rather than declared as a route dependency: the
    search page answers plain visits too, and a dependency would count those
    against the same budget -- refreshing the home page would get a visitor
    locked out of a search they never ran. This way the limit sits exactly
    where the cost is.

    The caller's budget is checked first, so a caller who is already over it
    cannot spend the global budget on requests that are refused anyway.
    """
    shape = unexpected_proxy_shape(request, proxy_hops=settings.PROXY_HOPS)
    if shape is not None:
        _warn_once(shape)

    now = time.monotonic()
    caller = client_ip(request, proxy_hops=settings.PROXY_HOPS)
    retry_after = _caller_limiter.hit(caller, now) or _global_limiter.hit(
        _GLOBAL_KEY, now
    )
    if retry_after is None:
        return
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Too many searches. Try again shortly.",
        # Seconds, rounded up: a client that waits this long is let back in.
        headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
    )
