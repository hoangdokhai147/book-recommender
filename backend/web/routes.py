"""The pages a person visits, rendered on the server (DEC-22).

These handlers call the same services and repositories as the JSON API; they
never make an HTTP request back into this app. What differs from the API is how
they answer: a signed-out visitor is sent to the sign-in page rather than being
handed a 401.
"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from backend.api.dependency import (
    enforce_search_limit,
    get_current_user,
    get_db,
    get_embedder,
)
from backend.api.params import EMPTY_AS_NONE, MAX_PG_INT, NO_NUL, DbId
from backend.core.security import csrf_token
from backend.core.tones import Tone
from backend.ml.embedder import Embedder
from backend.models import User
from backend.repositories import category as category_repo
from backend.repositories import event as event_repo
from backend.repositories import favorite as favorite_repo
from backend.schemas.recommendation import RecommendationItem
from backend.services.activity import record_search
from backend.services.recommendation import RecommendationService


def https_url(url: str | None) -> str | None:
    """Upgrade a cover URL to https.

    Every thumbnail in the catalog is an http:// Google Books URL, and a
    browser blocks those as mixed content on an https page -- so on production
    every cover would simply not load. Google serves the same bytes over https.
    Done here rather than in the data because it is a rendering concern: a
    re-seed from the same CSV would put http:// back.
    """
    if url and url.startswith("http://"):
        return "https://" + url[len("http://") :]
    return url


TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")
TEMPLATES.env.filters["https_url"] = https_url
# A global, not a per-page context value: a page added later cannot forget it
# and ship a form whose token is empty.
TEMPLATES.env.globals["csrf_token"] = csrf_token
STATIC_DIR = Path(__file__).parent / "static"

PAGE_SIZE = 12
SIGN_IN_PATH = "/auth/google/login"

router = APIRouter(include_in_schema=False)

CurrentUser = Annotated[User | None, Depends(get_current_user)]
Db = Annotated[Session, Depends(get_db)]


def _sign_in_first() -> RedirectResponse:
    """Pages send a signed-out visitor to Google; only the API answers 401."""
    return RedirectResponse(SIGN_IN_PATH, status_code=303)


@router.get("/")
def search_page(
    request: Request,
    user: CurrentUser,
    db: Db,
    embedder: Annotated[Embedder, Depends(get_embedder)],
    q: Annotated[str | None, NO_NUL, Query(max_length=500)] = None,
    # EMPTY_AS_NONE: the filters arrive as `category_id=` and `tone=` when left
    # on "Any ...", because that is what a GET form submits.
    #
    # DbId | None, not Query(ge=..., le=...): a constraint written on the
    # parameter is applied to the whole union, and pydantic raises a TypeError
    # -- a 500 -- when it meets None. DbId carries the bounds on the int alone,
    # which is how the JSON endpoints already declare this parameter.
    category_id: Annotated[DbId | None, EMPTY_AS_NONE, Query()] = None,
    tone: Annotated[Tone | None, EMPTY_AS_NONE, Query()] = None,
):
    """The search form, and its results when there is a query."""
    query = (q or "").strip()
    items: list[RecommendationItem] = []
    if query:
        enforce_search_limit(request)
        items = [
            RecommendationItem.model_validate(item)
            for item in RecommendationService(db, embedder).recommend(
                query, category_id=category_id, tone=tone, limit=PAGE_SIZE
            )
        ]
        # After record_search commits, every ORM row above would reload one at a
        # time; the models are already plain objects, so nothing does.
        record_search(
            db,
            query=query,
            category_id=category_id,
            tone=tone,
            result_count=len(items),
            user_id=user.id if user else None,
        )

    saved = (
        favorite_repo.saved_book_ids(db, user.id, [item.book.id for item in items])
        if user
        else set()
    )
    return TEMPLATES.TemplateResponse(
        request,
        "search.html",
        {
            "user": user,
            "categories": category_repo.list_with_book_count(db),
            "q": query,
            "category_id": category_id,
            "tone": tone.value if tone else None,
            "tones": [t.value for t in Tone],
            "items": items,
            "saved": saved,
        },
    )


@router.get("/saved")
def saved_page(
    request: Request,
    user: CurrentUser,
    db: Db,
    page: int = Query(default=1, ge=1, le=MAX_PG_INT),
):
    """The books this visitor saved."""
    if user is None:
        return _sign_in_first()

    offset = (page - 1) * PAGE_SIZE
    books, total = favorite_repo.list_for_user(
        db, user.id, limit=PAGE_SIZE, offset=offset
    )
    return TEMPLATES.TemplateResponse(
        request,
        "saved.html",
        {
            "user": user,
            "books": books,
            "total": total,
            "page": page,
            "has_next": offset + len(books) < total,
        },
    )


@router.get("/history")
def history_page(
    request: Request,
    user: CurrentUser,
    db: Db,
    page: int = Query(default=1, ge=1, le=MAX_PG_INT),
):
    """Everything this app has recorded about this visitor (DEC-23)."""
    if user is None:
        return _sign_in_first()

    offset = (page - 1) * PAGE_SIZE
    events, total = event_repo.list_for_user(
        db, user.id, limit=PAGE_SIZE, offset=offset
    )
    return TEMPLATES.TemplateResponse(
        request,
        "history.html",
        {
            "user": user,
            "events": events,
            "total": total,
            "page": page,
            "has_next": offset + len(events) < total,
        },
    )


@router.post("/history/delete")
def delete_history(user: CurrentUser, db: Db):
    """Erase this visitor's history, from a plain form.

    A page action, not a second copy of the API: a browser form cannot send
    DELETE, and a destructive action is better as a form with a confirmation
    than as a fetch that fires on one click.
    """
    if user is None:
        return _sign_in_first()
    event_repo.delete_for_user(db, user.id)
    db.commit()
    return RedirectResponse("/history", status_code=303)
