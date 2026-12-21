"""Test doubles and fixed test data shared by the test suite.

Kept in a regular module (not conftest.py) so tests can import names from it:
conftest.py is for fixtures and is not meant to be imported directly.
"""

from backend.core.oauth import GoogleIdentity, OAuthError
from backend.ml.embedder import MODEL_NAME

EMOTION_COLUMNS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

ISBN = {
    "A": 9780000000001,
    "B": 9780000000002,
    "C": 9780000000003,
    "D": 9780000000004,
    "E": 9780000000005,
    "F": 9780000000006,
}


class FakeEmbedder:
    """Stands in for backend.ml.embedder.Embedder: no model, no torch.

    Returns `vector` for every text (default: unit vector on the first axis)
    and records the texts it was asked to embed.
    """

    # Same name as the real model: test vectors are stored under MODEL_NAME.
    model_name = MODEL_NAME

    def __init__(self, vector: list[float] | None = None, dim: int = 384):
        self.vector = vector if vector is not None else [1.0] + [0.0] * (dim - 1)
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return list(self.vector)


class FakeGoogleOAuth:
    """Stands in for GoogleOAuth: no network, no Google project.

    `identity` is what a successful exchange returns; set `fails` to make the
    exchange raise, as a provider outage or a reused code would.
    """

    def __init__(
        self, identity: GoogleIdentity | None = None, *, configured: bool = True
    ):
        self.identity = identity or GoogleIdentity(
            google_sub="google-sub-1",
            email="reader@example.com",
            display_name="A Reader",
        )
        self._configured = configured
        self.fails = False
        self.codes: list[str] = []

    @property
    def configured(self) -> bool:
        return self._configured

    def authorization_url(self, state: str) -> str:
        return f"https://accounts.example/authorize?state={state}"

    def fetch_identity(self, code: str) -> GoogleIdentity:
        self.codes.append(code)
        if self.fails:
            raise OAuthError("provider refused the code")
        return self.identity
