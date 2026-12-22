"""Does the proxy configuration actually resolve the caller?

The rest of the suite drives the app through TestClient, which never runs
uvicorn -- so nothing there touches the middleware that decides who a request
is counted against. These tests drive it directly, with the chains production
was measured to send.
"""

import asyncio
import re
from pathlib import Path

import pytest
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from backend.core.security import TRUSTED_PROXY_HOPS

DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"


def resolved_client(forwarded: str | None, *, peer: str = "10.0.0.2") -> str | None:
    """The address uvicorn would hand the app, given this header and peer."""
    seen: dict = {}

    async def app(scope, receive, send):
        seen["client"] = scope.get("client")

    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    scope = {
        "type": "http",
        "headers": headers,
        "client": (peer, 1234),
    }
    asyncio.run(
        ProxyHeadersMiddleware(app, trusted_hosts=TRUSTED_PROXY_HOPS)(scope, None, None)
    )
    return seen["client"][0] if seen["client"] else None


# The chain measured on production: the caller, then Render's two hops.
RENDER_HOPS = "10.0.0.1, 10.0.0.2"


def test_the_caller_is_resolved_through_the_platform_hops():
    assert resolved_client(f"203.0.113.7, {RENDER_HOPS}") == "203.0.113.7"


def test_a_forged_entry_cannot_displace_the_caller():
    """The attack that worked on production: a caller's own value lands to the
    left of the address the outermost proxy wrote, and the walk from the right
    stops before it."""
    assert resolved_client(f"9.9.9.9, 203.0.113.7, {RENDER_HOPS}") == "203.0.113.7"


def test_several_forged_entries_cannot_either():
    chain = f"9.9.9.9, 1.2.3.4, 8.8.8.8, 203.0.113.7, {RENDER_HOPS}"

    assert resolved_client(chain) == "203.0.113.7"


def test_a_forged_private_entry_cannot_either():
    """Writing a private address does not let a caller be skipped over."""
    assert resolved_client(f"10.9.9.9, 203.0.113.7, {RENDER_HOPS}") == "203.0.113.7"


def test_one_more_platform_hop_still_resolves_the_caller():
    """Why ranges and not a count: this is the day a fixed index breaks."""
    assert resolved_client(f"203.0.113.7, {RENDER_HOPS}, 10.0.0.3") == "203.0.113.7"


def test_an_untrusted_peer_is_left_alone():
    """Uvicorn only reads the header when the connection itself is a hop we
    named; a direct caller cannot talk its way into being someone else."""
    assert resolved_client("9.9.9.9", peer="203.0.113.50") == "203.0.113.50"


def test_no_header_leaves_the_peer_in_place():
    assert resolved_client(None) == "10.0.0.2"


def test_the_dockerfile_and_the_code_name_the_same_hops():
    """Two copies of this list that disagreed would be worse than one."""
    env = re.search(r'FORWARDED_ALLOW_IPS="([^"]+)"', DOCKERFILE.read_text())

    assert env is not None, "Dockerfile no longer sets FORWARDED_ALLOW_IPS"
    assert env.group(1) == TRUSTED_PROXY_HOPS


@pytest.mark.parametrize(
    "private", ["10.0.0.1", "172.16.5.5", "192.168.1.1", "fd00::1"]
)
def test_each_named_range_is_treated_as_a_hop(private):
    assert resolved_client(f"203.0.113.7, {private}") == "203.0.113.7"
