"""Unit tests for the pure helpers in backend.pipeline.embed."""

from backend.pipeline.embed import build_embedding_text


def test_build_embedding_text_prefixes_isbn13():
    # Same format as tagged_description: the prototype parses the ISBN back
    # out of the first token, so the format must not drift.
    assert build_embedding_text("9780002005883", "A novel.") == "9780002005883 A novel."
