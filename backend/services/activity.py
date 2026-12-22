"""Recording what visitors do, as a side concern of the thing they asked for.

Both the JSON endpoint and the page that serve a search go through here, so
the decision about what a failed write may and may not break is made once.
"""

import logging

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.events import EventType
from backend.core.tones import Tone
from backend.repositories import event as event_repo

logger = logging.getLogger(__name__)


def record_search(
    session: Session,
    *,
    query: str,
    category_id: int | None,
    tone: Tone | None,
    result_count: int,
    user_id: int | None,
) -> None:
    """Append a `searched` event, and never let its failure lose the search.

    Unlike a favourite, this event is incidental to a read that has already
    succeeded: the caller holds the results in hand. A read-only database (a
    Neon storage quota, say) fails the write while the search itself worked, so
    the failure is logged and swallowed.

    The rollback is not optional. Without it the session is left needing one,
    and anything the caller does with it afterwards raises instead.

    Callers must turn their results into plain objects *before* calling this:
    the commit expires every ORM instance, and reading one afterwards reloads
    it a row at a time.
    """
    try:
        event_repo.record(
            session,
            event_type=EventType.SEARCHED,
            user_id=user_id,
            query=query,
            payload={
                "category_id": category_id,
                "tone": tone.value if tone is not None else None,
                "result_count": result_count,
            },
        )
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        logger.warning("Failed to record search event", exc_info=True)
