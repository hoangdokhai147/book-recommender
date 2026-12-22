"""Header policy and client identification, without an app around them."""

import pytest
from fastapi import Request

from backend.core.security import (
    CONTENT_SECURITY_POLICY,
    STRICT_TRANSPORT_SECURITY,
    client_addr_kind,
    client_ip,
    forwarded_entries,
    forwarded_shape,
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


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, []),
        ("", []),
        (" , ,", []),
        ("203.0.113.7", ["203.0.113.7"]),
        ("203.0.113.7, 10.0.0.1", ["203.0.113.7", "10.0.0.1"]),
        ("  203.0.113.7 ,10.0.0.1  ", ["203.0.113.7", "10.0.0.1"]),
    ],
    ids=["absent", "empty", "separators-only", "one", "two", "padded"],
)
def test_the_forwarded_entries_are_read_in_order(header, expected):
    """What the log counts and what the limit keys on come from this one
    function, so the count can never describe a different header."""
    assert forwarded_entries(request_with(client=None, forwarded=header)) == expected


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("8.8.8.8", "public"),
        ("1.1.1.1", "public"),
        ("2606:4700::1111", "public"),
        ("10.0.0.1", "private"),
        ("127.0.0.1", "private"),
        ("192.168.1.4", "private"),
        ("172.16.0.1", "private"),
        ("fd00::1", "private"),
        # The documentation ranges this suite uses elsewhere are not routable
        # either, so they are not a real caller's address: Python agrees.
        ("203.0.113.7", "private"),
        ("not-an-ip", "unknown"),
    ],
)
def test_the_socket_address_is_reported_as_public_or_private(host, expected):
    """ "public" means uvicorn's own proxy middleware already resolved the
    caller, and the header does not need parsing at all."""
    assert client_addr_kind(request_with(client=(host, 1), forwarded=None)) == expected


def test_a_request_with_no_socket_address_is_unknown():
    assert client_addr_kind(request_with(client=None, forwarded=None)) == "unknown"


def test_the_kind_never_reveals_the_address():
    kind = client_addr_kind(request_with(client=("8.8.8.8", 1), forwarded=None))

    assert "8.8.8.8" not in kind


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, ""),
        ("8.8.8.8", "public"),
        ("8.8.8.8, 10.0.0.1", "public,private"),
        # What production actually sends: the caller, then Render's two hops.
        ("8.8.8.8, 10.0.0.1, 10.0.0.2", "public,private,private"),
        ("1.2.3.4, 8.8.8.8, 10.0.0.1, 10.0.0.2", "public,public,private,private"),
        ("not-an-ip, 10.0.0.1", "unknown,private"),
    ],
    ids=["absent", "one", "two", "render-today", "forged-prefix", "garbage"],
)
def test_the_shape_reports_kinds_in_order(header, expected):
    assert forwarded_shape(request_with(client=None, forwarded=header)) == expected


def test_the_shape_never_reveals_an_address():
    shape = forwarded_shape(request_with(client=None, forwarded="8.8.8.8, 10.0.0.1"))

    assert "8.8.8.8" not in shape and "10.0.0.1" not in shape


def test_the_counted_address_is_the_connection_uvicorn_resolved():
    """`client_ip` no longer reads X-Forwarded-For at all: uvicorn's own
    middleware has already walked it and rewritten the connection address.
    Whatever a caller writes into that header is therefore irrelevant here --
    which is the point, after two readings of it were wrong in production."""
    honest = request_with(client=("203.0.113.7", 1234), forwarded=None)
    forged = request_with(client=("203.0.113.7", 1234), forwarded="9.9.9.9, 1.2.3.4")

    assert client_ip(honest) == "203.0.113.7"
    assert client_ip(forged) == "203.0.113.7"


def test_a_request_with_no_client_is_still_countable():
    """One bucket for all of them beats raising inside the limiter."""
    assert client_ip(request_with(client=None, forwarded=None)) == "unknown"
