"""Hardening as the app actually serves it (task 5.5).

The unit tests pin the policy; these pin that it reaches real responses, that
the CSRF check refuses what it should and lets through what it must, and that
the rate limit guards the expensive path and only that path.
"""

import pytest

from backend.api.dependency import _search_limiter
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
    monkeypatch.setattr(_search_limiter, "limit", 2)

    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200
    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200
    refused = client.get("/api/recommendations", params={"q": "sea"})

    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) >= 1


def test_the_page_and_the_api_spend_one_budget(client, monkeypatch):
    """Otherwise the cheaper-looking door is the one an abuser uses."""
    monkeypatch.setattr(_search_limiter, "limit", 2)

    assert client.get("/", params={"q": "sea"}).status_code == 200
    assert client.get("/api/recommendations", params={"q": "sea"}).status_code == 200

    assert client.get("/", params={"q": "sea"}).status_code == 429


def test_reading_the_search_page_without_searching_costs_nothing(client, monkeypatch):
    """Refreshing the home page must not lock a visitor out of searching."""
    monkeypatch.setattr(_search_limiter, "limit", 2)
    for _ in range(5):
        assert client.get("/").status_code == 200

    assert client.get("/", params={"q": "sea"}).status_code == 200


def test_the_cheap_reads_are_not_limited(client, monkeypatch):
    monkeypatch.setattr(_search_limiter, "limit", 1)
    client.get("/api/recommendations", params={"q": "sea"})

    for _ in range(4):
        assert client.get("/api/books", params={"limit": 1}).status_code == 200
        assert client.get("/api/categories").status_code == 200


def test_the_configured_limit_is_the_one_in_force(client):
    """A limiter built from a stale default would pass every test above."""
    from backend.core.config import settings

    assert _search_limiter.limit == settings.SEARCH_RATE_LIMIT
    assert _search_limiter.window_seconds == settings.SEARCH_RATE_WINDOW_SECONDS
