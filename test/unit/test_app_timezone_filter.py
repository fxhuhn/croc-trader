"""Unit tests for the to_local_tz Jinja template filter in app/__init__.py."""

from unittest.mock import patch

import pytest

from app import create_app


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("2026-01-15 10:00:00", "2026-01-15 11:00:00"),
        ("2026-06-04 11:30:01+00:00", "2026-06-04 13:30:01"),
        ("2026-06-04T11:30:01Z", "2026-06-04 13:30:01"),
        (None, "-"),
        ("", "-"),
        ("not-a-timestamp", "not-a-timestamp"),
    ],
)
def test_to_local_tz_filter(raw_value: str | None, expected: str) -> None:
    """Verifies CET/CEST conversion and fallback handling for to_local_tz."""
    with (
        patch("app.register_services"),
        patch("app.configure_scheduler"),
    ):
        flask_app = create_app()
        to_local_tz = flask_app.jinja_env.filters["to_local_tz"]
        assert to_local_tz(raw_value) == expected
