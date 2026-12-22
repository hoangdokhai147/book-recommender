"""Header policy and client identification, without an app around them."""

import pytest
from fastapi import Request

from backend.core.security import (
    CONTENT_SECURITY_POLICY,
    STRICT_TRANSPORT_SECURITY,
    client_ip,
    security_headers,
)

DOCS = frozenset({"/api/docs", "/api/redoc"})


def headers(path: str = "/", https: bool = False) -> dict:
    return security_headers(path=path, csp_exempt=DOCS, https=https)


def test_every_response_carries_the_three_always_on_headers():
    assert headers() == {
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    }


@pytest.mark.parametrize("path", sorted(DOCS))
def test_the_docs_go_without_a_csp_but_keep_everything_else(path):
    sent = headers(path)

    assert "Content-Security-Policy" not in sent
    # Framing is denied by a header rather than only by frame-ancestors for
    # exactly this reason: the docs would otherwise be frameable.
    assert sent["X-Frame-Options"] == "DENY"
    assert sent["X-Content-Type-Options"] == "nosniff"


def test_hsts_is_sent_only_over_https():
    assert "Strict-Transport-Security" not in headers(https=False)
    assert headers(https=True)["Strict-Transport-Security"] == STRICT_TRANSPORT_SECURITY


def test_the_policy_allows_covers_and_nothing_inline():
    assert "img-src 'self' https://books.google.com" in CONTENT_SECURITY_POLICY
    assert "unsafe-inline" not in CONTENT_SECURITY_POLICY
    assert "unsafe-eval" not in CONTENT_SECURITY_POLICY


def request_with(*, client: tuple[str, int] | None, forwarded: str | None) -> Request:
    headers_ = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "headers": headers_, "client": client})


def test_the_socket_address_is_used_when_no_proxy_is_trusted():
    request = request_with(client=("10.0.0.9", 1234), forwarded="1.2.3.4")

    assert client_ip(request, trust_proxy=False) == "10.0.0.9"


def test_a_spoofed_forwarded_header_is_ignored_without_a_proxy():
    """The whole reason TRUST_PROXY_HEADER defaults to off."""
    request = request_with(client=("10.0.0.9", 1234), forwarded="9.9.9.9, 8.8.8.8")

    assert client_ip(request, trust_proxy=False) == "10.0.0.9"


def test_the_left_most_forwarded_entry_is_the_client_behind_a_proxy():
    request = request_with(client=("10.0.0.9", 1234), forwarded="203.0.113.7, 10.0.0.1")

    assert client_ip(request, trust_proxy=True) == "203.0.113.7"


def test_a_proxy_that_sent_no_header_falls_back_to_the_socket():
    request = request_with(client=("10.0.0.9", 1234), forwarded=None)

    assert client_ip(request, trust_proxy=True) == "10.0.0.9"


def test_a_request_with_no_client_is_still_countable():
    """One bucket for all of them beats raising inside the limiter."""
    request = request_with(client=None, forwarded=None)

    assert client_ip(request, trust_proxy=False) == "unknown"
