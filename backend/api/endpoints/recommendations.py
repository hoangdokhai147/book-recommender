from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import StringConstraints
from sqlalchemy.orm import Session

from backend.api.dependency import (
    enforce_search_limit,
    get_current_user,
    get_db,
    get_embedder,
)
from backend.api.params import NO_NUL, DbId
from backend.core.tones import Tone
from backend.ml.embedder import Embedder
from backend.models import User
from backend.schemas.recommendation import RecommendationItem
from backend.services.activity import record_search
from backend.services.recommendation import (
    INITIAL_CANDIDATE_LIMIT,
    RecommendationService,
)

router = APIRouter()


@router.get("", response_model=list[RecommendationItem])
def recommend(
    request: Request,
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
    enforce_search_limit(request)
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
    record_search(
        db,
        query=q,
        category_id=category_id,
        tone=tone,
        result_count=len(items),
        user_id=user.id if user is not None else None,
    )
    return items
