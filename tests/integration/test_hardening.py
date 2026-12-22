"""Hardening as the app actually serves it (task 5.5).

The unit tests pin the policy; these pin that it reaches real responses, that
the CSRF check refuses what it should and lets through what it must, and that
the rate limit guards the expensive path and only that path.
"""

import logging

import pytest

from backend.api.dependency import _caller_limiter, _global_limiter, _reported_shapes
from backend.core.config import settings
from backend.core.oauth import GoogleIdentity
from backend.core.security import CONTENT_SECURITY_POLICY

pytestmark = pytest.mark.db

USER = GoogleIdentity(
    google_sub="sub-hardening", email="h@example.com", display_name="Hardy"
)


# --- headers ---


@pytest.mark.parametrize("path", ["/", "/api/categories", "/static/app.css", "/nope"])
def test_every_response_is_hardened(client, path):
    """Including a 404 and a static file: a header policy with holes in it is
    a policy an attacker picks the holes out of."""
    response = client.get(path)

    assert response.headers["content-security-policy"] == CONTENT_SECURITY_POLICY
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_the_api_docs_are_served_without_a_csp(client):
    """Swagger UI loads its assets from a CDN and runs inline scripts, so the
    strict policy would leave the page blank."""
    response = client.get("/api/docs")

    assert response.status_code == 200
    assert "content-security-policy" not in response.headers
    assert response.headers["x-frame-options"] == "DENY"


def test_hsts_is_absent_in_a_plain_http_deployment(client):
    assert "strict-transport-security" not in client.get("/").headers


def test_the_pages_carry_nothing_the_policy_forbids(client, db_session):
    """A page that needed 'unsafe-inline' would quietly stop working."""
    page = client.get("/").text

    assert "<script>" not in page
    assert "onsubmit=" not in page and "onclick=" not in page
    assert "<style" not in page


# --- CSRF ---


def test_a_form_post_without_the_token_is_refused(sign_in):
    browser = sign_in(USER)

    response = browser.post("/history/delete", follow_redirects=False)

    assert response.status_code == 403


def test_a_form_post_with_another_token_is_refused(sign_in, form_token):
    browser, other = sign_in(USER), sign_in(USER)
    # Mint this browser's own token first. Without it the request would be
    # refused for having no token to compare against, and the comparison --
    # the thing under test -- would never run.
    assert form_token(browser, "/") != form_token(other, "/")
    stolen = form_token(other, "/")

    response = browser.post(
        "/history/delete", data={"csrf_token": stolen}, follow_redirects=False
    )

    assert response.status_code == 403


def test_a_form_post_with_this_sessions_token_goes_through(sign_in, form_token):
    browser = sign_in(USER)

    response = browser.post(
        "/history/delete",
        data={"csrf_token": form_token(browser, "/")},
        follow_redirects=False,
    )

    assert (response.status_code, response.headers["location"]) == (303, "/history")


def test_signing_out_needs_the_token_too(sign_in, form_token):
    """It lives outside the pages router, so it is easy to leave uncovered."""
    browser = sign_in(USER)

    assert browser.post("/auth/logout", follow_redirects=False).status_code == 403
    allowed = browser.post(
        "/auth/logout",
        data={"csrf_token": form_token(browser, "/")},
        follow_redirects=False,
    )
    assert allowed.status_code == 303


def test_the_token_may_also_arrive_as_a_header(sign_in, form_token):
    """So a fetch, which cannot post a form field, can still carry it."""
    browser = sign_in(USER)
    token = form_token(browser, "/")

    response = browser.post(
        "/history/delete", headers={"X-CSRF-Token": token}, follow_redirects=False
    )

    assert response.status_code == 303


def test_the_same_token_is_reused_across_pages_of_one_session(sign_in, form_token):
    browser = sign_in(USER)

    assert form_token(browser, "/") == form_token(browser, "/history")


def test_an_anonymous_write_still_answers_401_not_403(client):
    """No session, no authority to forge: the check must not get in the way of
    the answer the endpoint owes an unauthenticated caller."""
    assert client.post("/api/favorites/1").status_code == 401


def test_the_json_api_is_not_asked_for_a_token(sign_in, db_session):
    """It is reached only by our own same-origin fetch, and a cross-site POST
    gets no cookie (SameSite=Lax, DEC-24). Asking would break app.js."""
    browser = sign_in(USER)

    # 404 because the book does not exist -- the point is that it is not 403.
    assert browser.post("/api/favorites/999999").status_code == 404


# --- rate limit ---


def test_searches_are_refused_once_the_window_is_full(client, monkeypatch):
    monkeypatch.setattr(_caller_limiter, "limit", 2)

    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200
    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200
    refused = client.get("/api/recommendations", params={"q": "sea"})

    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) >= 1


def test_the_page_and_the_api_spend_one_budget(client, monkeypatch):
    """Otherwise the cheaper-looking door is the one an abuser uses."""
    monkeypatch.setattr(_caller_limiter, "limit", 2)

    assert client.get("/", params={"q": "sea"}).status_code == 200
    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200

    assert client.get("/", params={"q": "sea"}).status_code == 429


def test_reading_the_search_page_without_searching_costs_nothing(client, monkeypatch):
    """Refreshing the home page must not lock a visitor out of searching."""
    monkeypatch.setattr(_caller_limiter, "limit", 2)
    for _ in range(5):
        assert client.get("/").status_code == 200

    assert client.get("/", params={"q": "sea"}).status_code == 200


def test_the_cheap_reads_are_not_limited(client, monkeypatch):
    monkeypatch.setattr(_caller_limiter, "limit", 1)
    client.get("/api/recommendations", params={"q": "sea"})

    for _ in range(4):
        assert client.get("/api/books", params={"limit": 1}).status_code == 200
        assert client.get("/api/categories").status_code == 200


def test_the_configured_limits_are_the_ones_in_force(client):
    """A limiter built from a stale default would pass every test above."""
    assert _caller_limiter.limit == settings.SEARCH_RATE_LIMIT
    assert _caller_limiter.window_seconds == settings.SEARCH_RATE_WINDOW_SECONDS
    assert _global_limiter.limit == settings.SEARCH_RATE_LIMIT_GLOBAL
    assert _global_limiter.window_seconds == settings.SEARCH_RATE_WINDOW_SECONDS


def search_as(client, caller: str, padding: str = ""):
    """A search arriving the way Render delivers one, from a chosen caller.

    `padding` is whatever the caller wrote into the header themselves, which
    Render keeps and appends to.
    """
    chain = f"{padding}{caller}, 1.1.1.1, 10.0.0.1"
    return client.get(
        "/api/recommendations",
        params={"q": "sea"},
        headers={"X-Forwarded-For": chain},
    )


@pytest.fixture
def behind_render(monkeypatch):
    """Count callers the way the deployed image does."""
    monkeypatch.setattr(settings, "PROXY_HOPS", 2)


def test_each_caller_behind_the_proxy_gets_their_own_budget(
    client, behind_render, monkeypatch
):
    monkeypatch.setattr(_caller_limiter, "limit", 2)

    assert search_as(client, "8.8.8.8").status_code == 200
    assert search_as(client, "8.8.8.8").status_code == 200
    assert search_as(client, "8.8.8.8").status_code == 429
    # A different visitor is not refused for what the first one spent.
    assert search_as(client, "1.0.0.9").status_code == 200


def test_padding_the_header_does_not_buy_a_fresh_budget(
    client, behind_render, monkeypatch
):
    """The first two attempts at this header were bypassable exactly here: a
    caller wrote one entry and got their limit back."""
    monkeypatch.setattr(_caller_limiter, "limit", 2)
    assert search_as(client, "8.8.8.8").status_code == 200
    assert search_as(client, "8.8.8.8").status_code == 200

    assert search_as(client, "8.8.8.8", padding="9.9.9.9, ").status_code == 429
    assert search_as(client, "8.8.8.8", padding="9.9.9.9, 7.7.7.7, ").status_code == 429


def test_the_global_limit_refuses_what_the_per_caller_one_allows(
    client, behind_render, monkeypatch
):
    """The layer that does not depend on reading the header: enough distinct
    callers, each within their own budget, still cannot exhaust the instance."""
    monkeypatch.setattr(_caller_limiter, "limit", 5)
    monkeypatch.setattr(_global_limiter, "limit", 2)

    assert search_as(client, "8.8.8.8").status_code == 200
    assert search_as(client, "1.0.0.9").status_code == 200

    refused = search_as(client, "2.2.2.2")
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) >= 1


def test_a_caller_over_their_own_limit_does_not_spend_the_global_budget(
    client, behind_render, monkeypatch
):
    """Order matters: were the global budget charged first, one noisy caller
    would lock everyone out with requests that are refused anyway."""
    monkeypatch.setattr(_caller_limiter, "limit", 1)
    monkeypatch.setattr(_global_limiter, "limit", 3)

    assert search_as(client, "8.8.8.8").status_code == 200
    for _ in range(5):
        assert search_as(client, "8.8.8.8").status_code == 429

    assert search_as(client, "1.0.0.9").status_code == 200
    assert search_as(client, "2.2.2.2").status_code == 200


def test_a_changed_proxy_chain_is_reported_once(client, behind_render, caplog):
    """The per-caller layer rests on a measured hop count. If that stops
    holding it must say so, and not once per request."""
    _reported_shapes.clear()
    with caplog.at_level(logging.WARNING, logger="backend.rate_limit"):
        for _ in range(3):
            client.get(
                "/api/recommendations",
                params={"q": "sea"},
                headers={"X-Forwarded-For": "8.8.8.8, 1.1.1.1, 10.0.0.1, 10.0.0.2"},
            )

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].xff_shape == "public,public,private,private"


def test_the_chain_production_sends_is_not_reported(client, behind_render, caplog):
    """Otherwise the warning is noise and nobody reads the next one."""
    _reported_shapes.clear()
    with caplog.at_level(logging.WARNING, logger="backend.rate_limit"):
        assert search_as(client, "8.8.8.8").status_code == 200

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
