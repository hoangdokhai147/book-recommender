"""The Google client's own logic: the URL it builds and the token it reads."""

import base64
import json
from urllib.parse import parse_qs, urlparse

import pytest

from backend.core import oauth as oauth_module
from backend.core.oauth import (
    SCOPES,
    GoogleOAuth,
    OAuthError,
    claims_from_id_token,
)


def id_token(claims: dict) -> str:
    """A JWT shaped like Google's: base64url, padding stripped, dummy signature."""
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    return f"eyJhbGciOiJSUzI1NiJ9.{payload.decode()}.signature-we-never-check"


@pytest.fixture
def client() -> GoogleOAuth:
    return GoogleOAuth(
        client_id="client-123",
        client_secret="secret-456",
        redirect_uri="http://localhost:8000/auth/google/callback",
    )


class StubResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


# --- claims_from_id_token ---


@pytest.mark.parametrize("sub", ["4", "44", "444"])
def test_claims_are_read_from_an_unpadded_payload(sub):
    """Google strips the base64 padding; decoding must put it back.

    The three subjects make the payload need 0, 2 and 1 padding characters, so
    a decoder that ignores padding fails on two of them.
    """
    claims = {"sub": sub}

    assert claims_from_id_token(id_token(claims)) == claims


@pytest.mark.parametrize(
    "token",
    ["not-a-jwt", "only.two", "a.b.c.d", "header.!!!not-base64!!!.signature"],
)
def test_a_malformed_token_is_an_oauth_error_not_a_crash(token):
    with pytest.raises(OAuthError):
        claims_from_id_token(token)


# --- authorization_url ---


def test_the_authorization_url_carries_the_state_and_nothing_extra(client):
    url = urlparse(client.authorization_url("state-abc"))
    query = parse_qs(url.query)

    assert (
        f"{url.scheme}://{url.netloc}{url.path}" == oauth_module.AUTHORIZATION_ENDPOINT
    )
    assert query == {
        "client_id": ["client-123"],
        "redirect_uri": ["http://localhost:8000/auth/google/callback"],
        "response_type": ["code"],
        "scope": [SCOPES],
        "state": ["state-abc"],
    }


def test_the_requested_scopes_stay_non_sensitive(client):
    """Anything beyond these would force Google's verification review."""
    assert sorted(SCOPES.split()) == ["email", "openid", "profile"]


@pytest.mark.parametrize(
    ("client_id", "client_secret", "expected"),
    [("id", "secret", True), ("", "secret", False), ("id", "", False)],
)
def test_configured_needs_both_halves(client_id, client_secret, expected):
    client = GoogleOAuth(client_id, client_secret, "http://localhost/cb")
    assert client.configured is expected


# --- fetch_identity ---


def test_fetch_identity_posts_the_code_with_the_client_secret(client, monkeypatch):
    sent = {}

    def stub_post(url, **kwargs):
        sent["url"] = url
        sent["data"] = kwargs["data"]
        return StubResponse(
            200, {"id_token": id_token({"sub": "42", "email": "a@b.c", "name": "A"})}
        )

    monkeypatch.setattr(oauth_module.httpx2, "post", stub_post)

    identity = client.fetch_identity("the-code")

    assert sent["url"] == oauth_module.TOKEN_ENDPOINT
    assert sent["data"] == {
        "code": "the-code",
        "client_id": "client-123",
        "client_secret": "secret-456",
        "redirect_uri": "http://localhost:8000/auth/google/callback",
        "grant_type": "authorization_code",
    }
    assert (identity.google_sub, identity.email, identity.display_name) == (
        "42",
        "a@b.c",
        "A",
    )


def test_an_account_without_a_profile_name_still_signs_in(client, monkeypatch):
    monkeypatch.setattr(
        oauth_module.httpx2,
        "post",
        lambda url, **kw: StubResponse(
            200, {"id_token": id_token({"sub": "42", "email": "a@b.c"})}
        ),
    )

    assert client.fetch_identity("the-code").display_name is None


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (400, {"error": "invalid_grant"}),  # a reused or expired code
        (200, {"access_token": "x"}),  # no id_token at all
        (200, {"id_token": "header.e30.sig"}),  # no sub, no email
    ],
)
def test_a_refused_exchange_raises_oauth_error(
    client, monkeypatch, status_code, payload
):
    monkeypatch.setattr(
        oauth_module.httpx2,
        "post",
        lambda url, **kw: StubResponse(status_code, payload),
    )

    with pytest.raises(OAuthError):
        client.fetch_identity("the-code")


def test_the_error_never_repeats_the_code(client, monkeypatch):
    """The authorization code must not reach the logs through an error message."""
    monkeypatch.setattr(
        oauth_module.httpx2,
        "post",
        lambda url, **kw: StubResponse(400, {"error": "invalid_grant"}),
    )

    with pytest.raises(OAuthError) as caught:
        client.fetch_identity("secret-code-value")

    assert "secret-code-value" not in str(caught.value)
