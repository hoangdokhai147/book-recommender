"""The rendered pages (task 5.4).

These assert behaviour, not markup: that the right data reaches the page, that
a signed-out visitor is sent to sign in rather than handed a 401, and that the
notice DEC-23 requires is actually on the page. Asserting class names or tag
order would turn every restyle red without catching a single bug.
"""

import logging

import pytest
from sqlalchemy import select

from backend.core.events import EventType
from backend.core.oauth import GoogleIdentity
from backend.models import Event
from tests.integration.factories import make_book, make_category, vector

pytestmark = pytest.mark.db

USER_A = GoogleIdentity(
    google_sub="sub-web-a", email="a@example.com", display_name="Reader A"
)
USER_B = GoogleIdentity(
    google_sub="sub-web-b", email="b@example.com", display_name="Reader B"
)


@pytest.fixture
def catalog(db_session):
    fiction = make_category(db_session, "Fiction")
    books = [
        make_book(
            db_session,
            fiction,
            title=f"Book {i}",
            authors=[f"Author {i}"],
            embedding=vector(1),
        )
        for i in range(3)
    ]
    db_session.commit()
    return books


# --- the search page ---


def test_the_search_page_opens_without_a_query(client):
    response = client.get("/")

    assert response.status_code == 200
    assert 'name="q"' in response.text


def test_the_search_page_warns_that_queries_are_stored(client):
    """DEC-23: the notice is a condition of storing the query, not a footnote."""
    assert "Searches are stored" in client.get("/").text


def test_a_query_renders_results_and_records_the_search(client, db_session, catalog):
    response = client.get("/", params={"q": "  a story about the sea  "})

    assert response.status_code == 200
    for book in catalog:
        assert book.title in response.text

    event = db_session.scalar(
        select(Event).where(Event.event_type == EventType.SEARCHED)
    )
    # Same event the JSON endpoint writes, from the same helper.
    assert event.query == "a story about the sea"
    assert event.user_id is None
    assert event.payload["result_count"] == len(catalog)


def test_a_query_that_matches_nothing_says_so(client, db_session):
    make_category(db_session, "Fiction")
    db_session.commit()

    response = client.get("/", params={"q": "nothing here"})

    assert response.status_code == 200
    assert "Nothing matched" in response.text


@pytest.mark.parametrize(
    "params",
    [
        {"q": "sea", "category_id": "", "tone": "Happy"},
        {"q": "sea", "category_id": "", "tone": ""},
        {"q": "sea", "category_id": "1", "tone": ""},
        {"q": "", "category_id": "", "tone": ""},
    ],
    ids=["any-category", "any-both", "any-tone", "nothing-filled-in"],
)
def test_the_form_submits_empty_filters_and_the_page_accepts_them(
    client, catalog, params
):
    """A GET form submits every named control, so "Any category" arrives as
    `category_id=`. Rejecting that as an unparseable integer broke searching
    from the home page with the filters left alone -- which is the common case,
    and the one no curl in the test suite had sent."""
    response = client.get("/", params=params)

    assert response.status_code == 200


@pytest.mark.parametrize(
    "params",
    [
        {"category_id": "0"},
        {"category_id": "-1"},
        {"category_id": "2147483648"},
        {"category_id": "abc"},
        {"category_id": "1.5"},
        {"tone": "Nonsense"},
    ],
    ids=["zero", "negative", "over-int32", "not-a-number", "fractional", "bad-tone"],
)
def test_a_filter_that_is_wrong_rather_than_empty_is_still_refused(client, params):
    """Accepting "" must not slide into accepting anything: an id of 0 or one
    past INTEGER would otherwise reach Postgres and come back as a 500."""
    response = client.get("/", params={"q": "sea", **params})

    assert response.status_code == 422


def test_the_json_api_still_refuses_an_empty_filter(client):
    """Deliberately unlike the page: no form posts to the API, so
    `category_id=` there is a caller's bug and worth saying so."""
    response = client.get(
        "/api/recommendations", params={"q": "sea", "category_id": ""}
    )

    assert response.status_code == 422


def test_the_search_page_refuses_a_nul_byte(client):
    """Same rule as the API: the page shares the validated parameter type."""
    assert client.get("/", params={"q": "a\x00b"}).status_code == 422


def test_an_anonymous_visitor_is_offered_sign_in(client):
    page = client.get("/").text

    assert "/auth/google/login" in page
    assert "Sign out" not in page


def test_a_signed_in_visitor_sees_their_name_and_a_sign_out(sign_in):
    page = sign_in(USER_A).get("/").text

    assert "Reader A" in page
    assert "Sign out" in page


def test_hearts_show_which_books_are_already_saved(sign_in, db_session, catalog):
    browser = sign_in(USER_A)
    assert browser.post(f"/api/favorites/{catalog[0].id}").status_code == 204

    page = browser.get("/", params={"q": "sea"}).text

    # One filled heart for the saved book, empty hearts for the rest.
    assert page.count('aria-pressed="true"') == 1
    assert page.count('aria-pressed="false"') == len(catalog) - 1


def test_cover_images_are_requested_over_https(client, db_session):
    """An http:// image on an https page is blocked as mixed content, so a page
    of covers would render as a page of gaps."""
    fiction = make_category(db_session, "Fiction")
    make_book(
        db_session,
        fiction,
        title="Covered",
        embedding=vector(1),
        thumbnail="http://books.google.com/books/content?id=X&img=1",
    )
    db_session.commit()

    page = client.get("/", params={"q": "sea"}).text

    assert "https://books.google.com/books/content?id=X&amp;img=1" in page
    assert "http://books.google.com" not in page


def test_an_anonymous_visitor_gets_no_hearts(client, catalog):
    """Nothing to save to: offering the button would be a dead end."""
    assert "aria-pressed" not in client.get("/", params={"q": "sea"}).text


# --- saved and history need a session ---


@pytest.mark.parametrize("path", ["/saved", "/history"])
def test_private_pages_send_a_signed_out_visitor_to_sign_in(client, path):
    response = client.get(path, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/auth/google/login"


def test_the_saved_page_lists_only_this_visitors_books(sign_in, db_session, catalog):
    browser_a, browser_b = sign_in(USER_A), sign_in(USER_B)
    assert browser_a.post(f"/api/favorites/{catalog[0].id}").status_code == 204
    assert browser_b.post(f"/api/favorites/{catalog[1].id}").status_code == 204

    page_a = browser_a.get("/saved").text
    page_b = browser_b.get("/saved").text

    assert catalog[0].title in page_a and catalog[1].title not in page_a
    assert catalog[1].title in page_b and catalog[0].title not in page_b


def test_the_saved_page_is_empty_before_anything_is_saved(sign_in):
    assert "Nothing saved yet" in sign_in(USER_A).get("/saved").text


def test_the_history_page_shows_only_this_visitors_searches(sign_in, catalog):
    browser_a, browser_b = sign_in(USER_A), sign_in(USER_B)
    browser_a.get("/", params={"q": "a quiet novel"})
    browser_b.get("/", params={"q": "a loud novel"})

    page = browser_a.get("/history").text

    assert "a quiet novel" in page
    assert "searched" in page
    # Someone else's search is someone else's: it must not reach this page.
    assert "a loud novel" not in page


def test_erasing_history_removes_only_this_visitors_rows(
    sign_in, db_session, catalog, form_token
):
    browser_a, browser_b = sign_in(USER_A), sign_in(USER_B)
    browser_a.get("/", params={"q": "mine"})
    browser_b.get("/", params={"q": "theirs"})

    response = browser_a.post(
        "/history/delete",
        data={"csrf_token": form_token(browser_a, "/history")},
        follow_redirects=False,
    )

    assert (response.status_code, response.headers["location"]) == (303, "/history")
    assert "mine" not in browser_a.get("/history").text
    assert "theirs" in browser_b.get("/history").text


def test_erasing_history_signed_out_sends_the_visitor_to_sign_in(client):
    """No session, so no CSRF token to carry: the check stands aside and the
    page does what it would have done anyway."""
    response = client.post("/history/delete", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/auth/google/login"


# --- static files ---


def test_the_stylesheet_is_served(client):
    response = client.get("/static/app.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")


def test_a_static_request_is_logged_under_the_mount_not_as_unmatched(client, caplog):
    """A mount sets no route. Logging it as "unmatched" would hide real 404
    probes in static noise, so it is logged under the mount's own prefix --
    the prefix, never the requested file, to keep one label per mount.
    """
    caplog.set_level(logging.INFO, logger="backend.request")

    assert client.get("/static/app.js").status_code == 200

    records = [r for r in caplog.records if r.name == "backend.request"]
    assert [(r.route, r.status) for r in records] == [("/static", 200)]
