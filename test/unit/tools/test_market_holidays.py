"""Unit tests for MarketHolidayChecker in app/tools/market_holidays.py."""

import datetime
from pathlib import Path
from unittest.mock import mock_open, patch

import pandas as pd
import pytest
import yaml

from app.tools.market_holidays import MarketHolidayChecker


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset singleton instance before and after each test."""
    MarketHolidayChecker._instance = None
    MarketHolidayChecker._initialized = False
    yield
    MarketHolidayChecker._instance = None
    MarketHolidayChecker._initialized = False


def test_market_holiday_checker_singleton(tmp_path: Path) -> None:
    yaml_file = tmp_path / "holidays.yaml"
    data = {"holidays": {"2026-01-01": "New Year's Day"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    checker1 = MarketHolidayChecker(yaml_path=yaml_file)
    checker2 = MarketHolidayChecker(yaml_path=yaml_file)
    assert checker1 is checker2


def test_market_holiday_checker_valid(tmp_path: Path) -> None:
    yaml_file = tmp_path / "holidays.yaml"
    data = {"holidays": {"2026-07-04": "Independence Day", "2026-12-25": "Christmas"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    checker = MarketHolidayChecker(yaml_path=yaml_file)

    # Date string
    assert checker.is_holiday("2026-07-04") is True
    assert checker.get_holiday_name("2026-07-04") == "Independence Day"

    # datetime.date
    d = datetime.date(2026, 12, 25)
    assert checker.is_holiday(d) is True
    assert checker.get_holiday_name(d) == "Christmas"

    # Non holiday
    assert checker.is_holiday("2026-07-05") is False
    assert checker.get_holiday_name("2026-07-05") is None


def test_market_holiday_checker_parse_date_types(tmp_path: Path) -> None:
    yaml_file = tmp_path / "holidays.yaml"
    data = {"holidays": {"2026-01-01": "New Year"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    checker = MarketHolidayChecker(yaml_path=yaml_file)

    # datetime.datetime
    dt = datetime.datetime(2026, 1, 1, 10, 0, 0)
    assert checker.is_holiday(dt) is True

    # pd.Timestamp
    ts = pd.Timestamp("2026-01-01")
    assert checker.is_holiday(ts) is True

    # Invalid date string format
    with pytest.raises(ValueError, match="Invalid date string provided"):
        checker.is_holiday("01-01-2026")

    # Unsupported type
    with pytest.raises(TypeError, match="Unsupported date type"):
        checker.is_holiday(12345)  # type: ignore[arg-type]


def test_market_holiday_checker_missing_file(tmp_path: Path) -> None:
    missing_file = tmp_path / "non_existent.yaml"
    with pytest.raises(
        FileNotFoundError, match="Critical: Holidays configuration file missing"
    ):
        MarketHolidayChecker(yaml_path=missing_file)


def test_market_holiday_checker_empty_yaml(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")

    checker = MarketHolidayChecker(yaml_path=empty_file)
    assert checker.is_holiday("2026-01-01") is False


def test_market_holiday_checker_invalid_date_in_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad_dates.yaml"
    data = {"holidays": {"BAD-DATE": "Invalid", "2026-01-01": "Valid"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    checker = MarketHolidayChecker(yaml_path=yaml_file)
    # BAD-DATE is skipped during load
    assert checker.is_holiday("2026-01-01") is True
    assert checker.is_holiday("2026-01-02") is False


def test_market_holiday_checker_default_path() -> None:
    yaml_content = yaml.dump({"holidays": {"2026-01-01": "New Year"}})
    m = mock_open(read_data=yaml_content)

    with (
        patch("pathlib.Path.exists", return_value=True),
        patch("builtins.open", m),
    ):
        checker = MarketHolidayChecker()
        assert checker.is_holiday("2026-01-01") is True


def test_is_expiring_soon_boundary(tmp_path: Path) -> None:
    """Checks 90-day boundary: 89 days remaining warns, 90 days remaining does not."""
    yaml_file = tmp_path / "holidays.yaml"
    data = {"holidays": {"2028-12-25": "Christmas"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    checker = MarketHolidayChecker(yaml_path=yaml_file)

    assert checker.get_latest_holiday_date() == datetime.date(2028, 12, 25)
    assert checker.is_expiring_soon(datetime.date(2028, 9, 26)) is False  # 90 days
    assert checker.is_expiring_soon(datetime.date(2028, 9, 27)) is True  # 89 days
    assert checker.is_expiring_soon(datetime.date(2029, 1, 1)) is True  # expired


def test_startup_warns_when_calendar_expiring_soon(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Logs a warning at initialization when the latest holiday is < 90 days away."""
    yaml_file = tmp_path / "holidays.yaml"
    near_expiry = datetime.date.today() + datetime.timedelta(days=30)
    data = {"holidays": {near_expiry.isoformat(): "Upcoming Holiday"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    with caplog.at_level("WARNING", logger="app.tools.market_holidays"):
        MarketHolidayChecker(yaml_path=yaml_file)

    assert any("expires soon" in record.message for record in caplog.records)
    assert any("update_holidays.py" in record.message for record in caplog.records)


def test_startup_does_not_warn_when_calendar_has_sufficient_horizon(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Does not log an expiry warning when holidays extend >= 90 days ahead."""
    yaml_file = tmp_path / "holidays.yaml"
    far_future = datetime.date.today() + datetime.timedelta(days=180)
    data = {"holidays": {far_future.isoformat(): "Future Holiday"}}
    yaml_file.write_text(yaml.dump(data), encoding="utf-8")

    with caplog.at_level("WARNING", logger="app.tools.market_holidays"):
        MarketHolidayChecker(yaml_path=yaml_file)

    assert not any("expires soon" in record.message for record in caplog.records)


def test_startup_warns_when_calendar_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Logs a warning when no holidays were loaded."""
    yaml_file = tmp_path / "empty.yaml"
    yaml_file.write_text("holidays: {}\n", encoding="utf-8")

    with caplog.at_level("WARNING", logger="app.tools.market_holidays"):
        checker = MarketHolidayChecker(yaml_path=yaml_file)

    assert checker.get_latest_holiday_date() is None
    assert checker.is_expiring_soon(datetime.date(2026, 12, 28)) is True
    assert any("contains no holidays" in record.message for record in caplog.records)
