from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import StringConstraints
from sqlalchemy.orm import Session

from backend.api.dependency import get_db, get_embedder
from backend.api.params import NO_NUL, DbId
from backend.core.tones import Tone
from backend.ml.embedder import Embedder
from backend.schemas.recommendation import RecommendationItem
from backend.services.recommendation import (
    INITIAL_CANDIDATE_LIMIT,
    RecommendationService,
)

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
):
    """Recommend books for a free-text query."""
    return RecommendationService(db, embedder).recommend(
        q,
        category_id=category_id,
        tone=tone,
        limit=limit,
    )
