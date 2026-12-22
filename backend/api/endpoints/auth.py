"""Signing in with Google (DEC-21) and the session cookie it sets.

The flow in three hops: this app redirects to Google with a `state`; Google
sends the person back to the callback with a one-time `code`; the callback
trades that code for an identity over a channel Google can trust, then stores
only the user's id in a signed cookie.
"""

import logging
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from backend.api.dependency import SESSION_USER_KEY, get_db, get_oauth
from backend.core.events import EventType
from backend.core.oauth import OAuthClient, OAuthError
from backend.core.security import verify_csrf
from backend.models import Event
from backend.repositories import user as user_repo

logger = logging.getLogger("backend.auth")
router = APIRouter()

SESSION_STATE_KEY = "oauth_state"
# 303 after the callback and after logout: the browser must follow with GET,
# never by repeating the request it just made.
SEE_OTHER = status.HTTP_303_SEE_OTHER


@router.get("/google/login", include_in_schema=False)
def google_login(request: Request, oauth: Annotated[OAuthClient, Depends(get_oauth)]):
    """Send the person to Google, remembering a `state` for the way back."""
    if not oauth.configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google sign-in is not configured",
        )
    state = secrets.token_urlsafe(32)
    request.session[SESSION_STATE_KEY] = state
    return RedirectResponse(oauth.authorization_url(state), status_code=SEE_OTHER)


@router.get("/google/callback", include_in_schema=False)
def google_callback(
    request: Request,
    oauth: Annotated[OAuthClient, Depends(get_oauth)],
    db: Annotated[Session, Depends(get_db)],
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    """Finish the flow: verify `state`, trade `code`, start the session."""
    expected = request.session.pop(SESSION_STATE_KEY, None)

    # The person pressed Cancel on Google's consent screen. Not an error of
    # ours: send them back to the app, still signed out.
    if error:
        logger.info("sign-in abandoned", extra={"reason": error})
        return RedirectResponse("/", status_code=SEE_OTHER)

    # Without this check anyone could hand a victim's browser a callback URL
    # carrying their own code and sign the victim into the attacker's account
    # (login CSRF). compare_digest keeps the comparison constant-time.
    #
    # Compared as UTF-8 bytes, not as text: `state` comes straight from the
    # query string, and compare_digest raises TypeError on a str holding any
    # character outside ASCII, which would turn a forged callback into a 500.
    if (
        not expected
        or not state
        or not secrets.compare_digest(expected.encode(), state.encode())
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid OAuth state"
        )
    if not code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Missing OAuth code"
        )

    try:
        identity = oauth.fetch_identity(code)
    except OAuthError as exc:
        # Log the cause for the operator; the visitor gets no provider internals.
        logger.warning("sign-in failed", extra={"reason": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail="Sign-in failed"
        ) from exc

    user = user_repo.upsert_by_google_sub(db, identity)
    db.add(Event(user_id=user.id, event_type=EventType.SIGNED_IN))
    db.commit()

    request.session[SESSION_USER_KEY] = user.id
    logger.info("signed in", extra={"user_id": user.id})
    return RedirectResponse("/", status_code=SEE_OTHER)


@router.post(
    "/logout",
    include_in_schema=False,
    # The pages router covers its own forms; this one lives here, so it says so.
    dependencies=[Depends(verify_csrf)],
)
def logout(request: Request):
    """Drop the session cookie.

    A signed cookie is not revocable server-side: this clears the browser's
    copy, and a copy stolen beforehand stays valid until it expires
    (SESSION_MAX_AGE). Revoking would need a sessions table, which would cost a
    database read on every request.
    """
    request.session.clear()
    return RedirectResponse("/", status_code=SEE_OTHER)
