import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import StringConstraints
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.api.dependency import get_current_user, get_db, get_embedder
from backend.api.params import NO_NUL, DbId
from backend.core.events import EventType
from backend.core.tones import Tone
from backend.ml.embedder import Embedder
from backend.models import User
from backend.repositories import event as event_repo
from backend.schemas.recommendation import RecommendationItem
from backend.services.recommendation import (
    INITIAL_CANDIDATE_LIMIT,
    RecommendationService,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("", response_model=list[RecommendationItem])
def recommend(
    q: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
        NO_NUL,
        Query(),
    ],
    category_id: DbId | None = None,
    tone: Tone | None = Query(default=None),
    limit: int = Query(default=16, ge=1, le=INITIAL_CANDIDATE_LIMIT),
    db: Session = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    user: User | None = Depends(get_current_user),
):
    """Recommend books for a free-text query."""
    # Materialize Pydantic items before db.commit() so expire_on_commit=True
    # does not trigger lazy-load N+1 queries during response serialization.
    items = [
        RecommendationItem.model_validate(item)
        for item in RecommendationService(db, embedder).recommend(
            q,
            category_id=category_id,
            tone=tone,
            limit=limit,
        )
    ]
    try:
        event_repo.record(
            db,
            event_type=EventType.SEARCHED,
            user_id=user.id if user is not None else None,
            query=q,
            payload={
                "category_id": category_id,
                "tone": tone.value if tone is not None else None,
                "result_count": len(items),
            },
        )
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.warning("Failed to record search event", exc_info=True)
    return items
