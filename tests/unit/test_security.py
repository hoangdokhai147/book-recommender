"""Header policy and client identification, without an app around them."""

import pytest
from fastapi import Request

from backend.core.security import (
    CONTENT_SECURITY_POLICY,
    STRICT_TRANSPORT_SECURITY,
    client_addr_kind,
    client_ip,
    forwarded_entries,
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


def test_the_socket_address_is_used_when_no_proxy_is_trusted():
    request = request_with(client=("10.0.0.9", 1234), forwarded="1.2.3.4")

    assert client_ip(request, trust_proxy=False) == "10.0.0.9"


def test_a_forwarded_header_is_ignored_entirely_without_a_proxy():
    """The whole reason TRUST_PROXY_HEADER defaults to off: with nothing
    appending to the header, every entry in it came from the caller."""
    request = request_with(client=("10.0.0.9", 1234), forwarded="9.9.9.9, 8.8.8.8")

    assert client_ip(request, trust_proxy=False) == "10.0.0.9"


def test_the_last_forwarded_entry_is_the_client_behind_a_proxy():
    """The proxy appends the address it received the request from, so the last
    entry is the only one the caller could not have written."""
    request = request_with(client=("10.0.0.9", 1234), forwarded="10.0.0.1, 203.0.113.7")

    assert client_ip(request, trust_proxy=True) == "203.0.113.7"


def test_a_forged_prefix_cannot_change_who_is_counted():
    """Production found this one: with the budget spent, a request carrying
    `X-Forwarded-For: 203.0.113.99` was served again, because Render appends to
    the header instead of replacing it and the first entry was being read."""
    honest = request_with(client=("10.0.0.9", 1234), forwarded="203.0.113.7")
    forged = request_with(client=("10.0.0.9", 1234), forwarded="9.9.9.9, 203.0.113.7")

    assert client_ip(forged, trust_proxy=True) == client_ip(honest, trust_proxy=True)


def test_a_header_of_nothing_but_separators_falls_back_to_the_socket():
    request = request_with(client=("10.0.0.9", 1234), forwarded=" , ,")

    assert client_ip(request, trust_proxy=True) == "10.0.0.9"


def test_a_proxy_that_sent_no_header_falls_back_to_the_socket():
    request = request_with(client=("10.0.0.9", 1234), forwarded=None)

    assert client_ip(request, trust_proxy=True) == "10.0.0.9"


def test_a_request_with_no_client_is_still_countable():
    """One bucket for all of them beats raising inside the limiter."""
    request = request_with(client=None, forwarded=None)

    assert client_ip(request, trust_proxy=False) == "unknown"
