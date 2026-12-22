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
    unexpected_proxy_shape,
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
    """Logged per request so a change in the proxy chain is visible without
    ever writing a visitor's address to the log."""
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
        # What production actually sends: the caller, then Render's two hops,
        # the first of which is a public address.
        ("8.8.8.8, 1.1.1.1, 10.0.0.1", "public,public,private"),
        ("1.2.3.4, 8.8.8.8, 1.1.1.1, 10.0.0.1", "public,public,public,private"),
        ("not-an-ip, 10.0.0.1", "unknown,private"),
    ],
    ids=["absent", "one", "two", "render-today", "forged-prefix", "garbage"],
)
def test_the_shape_reports_kinds_in_order(header, expected):
    assert forwarded_shape(request_with(client=None, forwarded=header)) == expected


def test_the_shape_never_reveals_an_address():
    shape = forwarded_shape(request_with(client=None, forwarded="8.8.8.8, 10.0.0.1"))

    assert "8.8.8.8" not in shape and "10.0.0.1" not in shape


# What Render sends: the caller, then a public hop, then a private one.
RENDER = "8.8.8.8, 1.1.1.1, 10.0.0.1"


def test_the_caller_is_read_from_in_front_of_the_platform_hops():
    """Three readings of this header were wrong in production before this one;
    `client_ip` now counts positions from the right, which is what Render's
    chain actually permits. Two trailing hops, so the caller is entries[-3]."""
    request = request_with(client=("10.0.0.9", 1234), forwarded=RENDER)

    assert client_ip(request, proxy_hops=2) == "8.8.8.8"


def test_an_entry_the_caller_adds_does_not_change_who_is_counted():
    """Render appends, so anything a caller writes lands to the left of its
    own address -- and counting from the right walks past it."""
    padded = request_with(client=("10.0.0.9", 1), forwarded="9.9.9.9, " + RENDER)

    assert client_ip(padded, proxy_hops=2) == "8.8.8.8"


def test_without_a_proxy_the_connection_address_is_counted():
    """How the app runs locally and under the test client: no header to read,
    and no reason to trust one if it arrives."""
    request = request_with(client=("8.8.8.8", 1234), forwarded="9.9.9.9, 1.2.3.4")

    assert client_ip(request, proxy_hops=0) == "8.8.8.8"


def test_a_header_shorter_than_the_promised_hops_falls_back_to_the_connection():
    """Fewer entries than hops means the chain is not what it should be. The
    connection address is wrong in that case too, but it is at least not an
    address the caller chose."""
    request = request_with(client=("10.0.0.9", 1), forwarded="9.9.9.9, 1.2.3.4")

    assert client_ip(request, proxy_hops=2) == "10.0.0.9"


def test_a_request_with_no_client_is_still_countable():
    """One bucket for all of them beats raising inside the limiter."""
    assert (
        client_ip(request_with(client=None, forwarded=None), proxy_hops=0) == "unknown"
    )


@pytest.mark.parametrize(
    ("header", "hops"),
    [(RENDER, 2), ("9.9.9.9, " + RENDER, 2), ("8.8.8.8, 10.0.0.1", 1), (None, 0)],
    ids=["render-today", "padded-by-caller", "unmeasured-hop-count", "no-proxy"],
)
def test_nothing_is_reported_while_the_chain_looks_as_measured(header, hops):
    """A hop count other than the measured one has no recorded shape to check,
    so it is left alone rather than reported on every request."""
    request = request_with(client=("10.0.0.9", 1), forwarded=header)

    assert unexpected_proxy_shape(request, proxy_hops=hops) is None


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        # A third hop appended: the limit is now keying on a hop, not a caller.
        ("8.8.8.8, 1.1.1.1, 10.0.0.1, 10.0.0.2", "public,public,private,private"),
        # The hops swapped order.
        ("8.8.8.8, 10.0.0.1, 1.1.1.1", "public,private,public"),
        # The header vanished, so client_ip is silently back on the connection.
        (None, ""),
        ("8.8.8.8, 1.1.1.1", "public,public"),
        # Exactly the hops and no caller in front of them: client_ip has
        # quietly fallen back to the connection address.
        ("1.1.1.1, 10.0.0.1", "public,private"),
    ],
    ids=["extra-hop", "hops-reordered", "header-gone", "too-short", "caller-missing"],
)
def test_a_changed_chain_is_reported_with_its_shape(header, expected):
    """The failure this guards against was silent: the limit went on answering
    while counting the wrong entry. A shape in the log is how it stops being."""
    request = request_with(client=("10.0.0.9", 1), forwarded=header)

    assert unexpected_proxy_shape(request, proxy_hops=2) == expected


def test_what_is_reported_never_reveals_an_address():
    request = request_with(client=("10.0.0.9", 1), forwarded="8.8.8.8, 1.1.1.1")

    assert unexpected_proxy_shape(request, proxy_hops=2) == "public,public"
