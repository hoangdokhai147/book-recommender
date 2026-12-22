from typing import Annotated

from fastapi import APIRouter, Depends

from backend.api.dependency import require_user
from backend.models import User
from backend.schemas.user import Me

router = APIRouter()


@router.get("", response_model=Me)
def get_me(user: Annotated[User, Depends(require_user)]):
    """Return the signed-in user's profile."""
    return user
