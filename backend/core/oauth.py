"""The Google end of the OAuth flow: the only module that knows the provider.

Everything else works with `GoogleIdentity`, so tests replace this whole object
(`get_oauth`) instead of intercepting HTTP, the same way `FakeEmbedder` stands
in for the model.
"""

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlencode

import httpx2

AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
# Nothing beyond identity: `openid email profile` are non-sensitive, so the
# consent screen can be published without Google's verification review.
SCOPES = "openid email profile"
TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class GoogleIdentity:
    """Who signed in, as the rest of the app needs them (DEC-21)."""

    google_sub: str
    email: str
    display_name: str | None


class OAuthError(Exception):
    """The provider's answer could not be turned into an identity."""


class OAuthClient(Protocol):
    """What the auth endpoints need; `FakeGoogleOAuth` implements it too."""

    @property
    def configured(self) -> bool: ...

    def authorization_url(self, state: str) -> str: ...

    def fetch_identity(self, code: str) -> GoogleIdentity: ...


def claims_from_id_token(id_token: str) -> dict:
    """Read a JWT's payload **without verifying its signature**.

    Safe here, and only here: this token arrived in the body of a TLS response
    from Google's token endpoint, to a request authenticated with our client
    secret. The channel already proves the sender, so the signature adds
    nothing. A token that reached us any other way (from a browser, a query
    string) would have to be verified against Google's JWKS.
    """
    parts = id_token.split(".")
    if len(parts) != 3:
        raise OAuthError("id_token is not a JWT")
    payload = parts[1]
    # JWTs use base64url with the padding stripped; put it back before decoding.
    payload += "=" * (-len(payload) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(payload))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OAuthError(f"id_token payload is not readable: {exc}") from exc


class GoogleOAuth:
    """Authorization-code flow for a confidential (server-side) client.

    No PKCE: that protects clients which cannot keep a secret. Ours exchanges
    the code with its own client secret, which an attacker holding a stolen code
    does not have.
    """

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def authorization_url(self, state: str) -> str:
        query = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": SCOPES,
                "state": state,
            }
        )
        return f"{AUTHORIZATION_ENDPOINT}?{query}"

    def fetch_identity(self, code: str) -> GoogleIdentity:
        """Exchange the one-time code for the signed-in user's identity."""
        response = httpx2.post(
            TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": self.redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=TIMEOUT_SECONDS,
        )
        if response.status_code != 200:
            # The body repeats the code and would land in the logs; say only what
            # the operator needs.
            raise OAuthError(f"token endpoint returned {response.status_code}")

        id_token = response.json().get("id_token")
        if not id_token:
            raise OAuthError("token response carried no id_token")

        claims = claims_from_id_token(id_token)
        if not claims.get("sub") or not claims.get("email"):
            raise OAuthError("id_token carried no sub or email")
        return GoogleIdentity(
            google_sub=claims["sub"],
            email=claims["email"],
            # `name` is absent when the account has no profile name.
            display_name=claims.get("name"),
        )
