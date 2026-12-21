"""Reading and writing the signed-in person's row."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.oauth import GoogleIdentity
from backend.models import User


def upsert_by_google_sub(session: Session, identity: GoogleIdentity) -> User:
    """Return the user behind this Google identity, creating them on first login.

    Keyed on `google_sub`, never on email: an address can move to another Google
    account, and keying on it would hand a stranger the previous owner's
    favorites. Email and display name are refreshed on every login, so a changed
    address follows the same row (DEC-21).

    A plain SELECT-then-INSERT, not INSERT ... ON CONFLICT: two simultaneous
    first logins by the same person would need a retry, which at this scale has
    never happened and would cost a reader more than it saves.
    """
    user = session.scalar(select(User).where(User.google_sub == identity.google_sub))
    if user is None:
        user = User(
            google_sub=identity.google_sub,
            email=identity.email,
            display_name=identity.display_name,
        )
        session.add(user)
    else:
        user.email = identity.email
        user.display_name = identity.display_name
    session.flush()
    return user
