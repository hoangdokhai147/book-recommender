"""Rendering helpers that do not need a request or a database."""

import pytest

from backend.web.routes import https_url

GOOGLE = "books.google.com/books/content?id=X&printsec=frontcover"


def test_an_http_cover_is_upgraded():
    """Every thumbnail in the catalog is http://, and a browser blocks those as
    mixed content on an https page -- so production would show no covers."""
    assert https_url(f"http://{GOOGLE}") == f"https://{GOOGLE}"


def test_an_https_cover_is_left_alone():
    assert https_url(f"https://{GOOGLE}") == f"https://{GOOGLE}"


@pytest.mark.parametrize("value", [None, ""])
def test_a_missing_cover_stays_missing(value):
    """The template tests the value for truth, so it must survive unchanged."""
    assert https_url(value) == value


def test_only_the_scheme_changes():
    """A blunt replace would also rewrite an http:// inside the query string."""
    url = "http://books.google.com/c?next=http://example.test/x"

    assert https_url(url) == "https://books.google.com/c?next=http://example.test/x"
