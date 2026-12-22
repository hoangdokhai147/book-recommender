"""The shared parameter helpers."""

import pytest

from backend.api.params import _empty_to_none, _no_nul


@pytest.mark.parametrize(
    "value",
    [
        "",
    ],
)
def test_an_empty_string_means_not_given(value):
    assert _empty_to_none(value) is None


@pytest.mark.parametrize("value", ["0", "false", " ", "abc"])
def test_anything_else_is_passed_through(value):
    """Only the empty string, not every falsy value: this helper is shared, and
    a future `limit=` would be silently dropped by a `not value` test."""
    assert _empty_to_none(value) == value


@pytest.mark.parametrize("value", [0, False])
def test_a_falsy_non_string_is_not_treated_as_missing(value):
    assert _empty_to_none(value) == value


def test_a_nul_byte_is_rejected():
    with pytest.raises(ValueError, match="NUL"):
        _no_nul("a\x00b")


def test_text_without_a_nul_byte_passes():
    assert _no_nul("a love story") == "a love story"
