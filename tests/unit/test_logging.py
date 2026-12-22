"""JSON logging contract."""

import json
import logging
import sys

from backend.core.logging import JsonFormatter, configure_logging


def test_json_formatter_includes_standard_and_extra_fields():
    record = logging.LogRecord(
        "backend.request",
        logging.INFO,
        __file__,
        1,
        "request complete",
        (),
        None,
    )
    record.method = "GET"
    record.route = "/api/books/{book_id}"
    record.status = 200
    record.duration_ms = 1.25

    formatted = json.loads(JsonFormatter().format(record))

    assert formatted["level"] == "INFO"
    assert formatted["logger"] == "backend.request"
    assert formatted["message"] == "request complete"
    assert formatted["method"] == "GET"
    assert formatted["route"] == "/api/books/{book_id}"
    assert formatted["status"] == 200
    assert formatted["duration_ms"] == 1.25
    assert "time" in formatted


def test_json_formatter_includes_exception_traceback():
    try:
        raise ZeroDivisionError("division by zero")
    except ZeroDivisionError:
        record = logging.LogRecord(
            "backend",
            logging.ERROR,
            __file__,
            1,
            "operation failed",
            (),
            sys.exc_info(),
        )

    formatted = json.loads(JsonFormatter().format(record))

    assert "ZeroDivisionError" in formatted["exception"]
    assert "Traceback" in formatted["exception"]


def test_configure_logging_does_not_duplicate_its_handler():
    root_logger = logging.getLogger()
    previous_level = root_logger.level
    existing = [
        handler
        for handler in root_logger.handlers
        if getattr(handler, "_book_recommender_json_handler", False)
    ]

    try:
        configure_logging("INFO")
        configure_logging("DEBUG")
        configured = [
            handler
            for handler in root_logger.handlers
            if getattr(handler, "_book_recommender_json_handler", False)
        ]

        assert len(configured) == 1
        assert configured[0].level == logging.NOTSET
        assert root_logger.level == logging.DEBUG
    finally:
        for handler in root_logger.handlers:
            if (
                getattr(handler, "_book_recommender_json_handler", False)
                and handler not in existing
            ):
                root_logger.removeHandler(handler)
        root_logger.setLevel(previous_level)
