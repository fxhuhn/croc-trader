"""Regression and invariant tests for AP-06 explicit trading-date handling."""

import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from app.models import CandleIntegrityError, MarketPrice, Order
from app.tools.trading_calendar import (
    get_current_us_trading_timestamp,
    get_last_completed_us_trading_date,
)


@pytest.mark.tier1
@pytest.mark.parametrize("bad_date", [None, "", "   "])
def test_market_price_from_yahoo_rejects_missing_date(bad_date: object) -> None:
    """Missing date in Yahoo rows must raise CandleIntegrityError instead of fabricating today."""
    row = {
        "date": bad_date,
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 1000,
    }
    with pytest.raises(CandleIntegrityError, match="Missing date"):
        MarketPrice.from_yahoo("AAPL", row)


@pytest.mark.tier1
@pytest.mark.parametrize("bad_date", [None, "", "   "])
def test_market_price_from_tradingview_rejects_missing_date(bad_date: object) -> None:
    """Missing date/datetime in TradingView rows must raise CandleIntegrityError."""
    row = {
        "date": bad_date,
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 1000,
    }
    with pytest.raises(CandleIntegrityError, match="Missing date"):
        MarketPrice.from_tradingview("AAPL", row)


@pytest.mark.tier1
def test_order_default_last_update_is_deterministic() -> None:
    """Order dataclass must not call datetime.now() on instantiation."""
    order_a = Order(id="1", symbol="AAPL", quantity=10, mode="LONG")
    order_b = Order(id="1", symbol="AAPL", quantity=10, mode="LONG")
    assert order_a.last_update == ""
    assert order_a == order_b


@pytest.mark.tier1
def test_get_current_us_trading_timestamp_matches_us_trading_date() -> None:
    """get_current_us_trading_timestamp wraps get_current_us_trading_date at midnight."""
    fixed_date = datetime.date(2026, 7, 15)
    with patch(
        "app.tools.trading_calendar.get_current_us_trading_date",
        return_value=fixed_date,
    ):
        timestamp = get_current_us_trading_timestamp()
    assert timestamp == pd.Timestamp("2026-07-15")
    assert timestamp.hour == 0
    assert timestamp.minute == 0


@pytest.mark.tier1
@pytest.mark.parametrize(
    "now_dt, expected_date",
    [
        # Friday 01:00 EST (07:00 CET) -> Thursday
        (
            datetime.datetime(2026, 12, 18, 1, 0, tzinfo=ZoneInfo("America/New_York")),
            datetime.date(2026, 12, 17),
        ),
        # Friday 16:15 EST (settlement window) -> Thursday
        (
            datetime.datetime(
                2026, 12, 18, 16, 15, tzinfo=ZoneInfo("America/New_York")
            ),
            datetime.date(2026, 12, 17),
        ),
        # Friday 16:30 EST (cutoff reached) -> Friday
        (
            datetime.datetime(
                2026, 12, 18, 16, 30, tzinfo=ZoneInfo("America/New_York")
            ),
            datetime.date(2026, 12, 18),
        ),
        # Friday 17:00 EST (23:00 CET) -> Friday
        (
            datetime.datetime(2026, 12, 18, 17, 0, tzinfo=ZoneInfo("America/New_York")),
            datetime.date(2026, 12, 18),
        ),
        # Saturday 01:00 EST (07:00 CET) -> Friday
        (
            datetime.datetime(2026, 12, 19, 1, 0, tzinfo=ZoneInfo("America/New_York")),
            datetime.date(2026, 12, 18),
        ),
        # Monday 01:00 EST (07:00 CET) -> Friday
        (
            datetime.datetime(2026, 12, 21, 1, 0, tzinfo=ZoneInfo("America/New_York")),
            datetime.date(2026, 12, 18),
        ),
        # Berlin tz-aware Friday 17:00 CET (= 11:00 EST < 16:30 EST) -> Thursday
        (
            datetime.datetime(2026, 12, 18, 17, 0, tzinfo=ZoneInfo("Europe/Berlin")),
            datetime.date(2026, 12, 17),
        ),
        # UTC tz-aware Friday 22:00 UTC (= 17:00 EST >= 16:30 EST) -> Friday
        (
            datetime.datetime(2026, 12, 18, 22, 0, tzinfo=datetime.UTC),
            datetime.date(2026, 12, 18),
        ),
    ],
)
def test_get_last_completed_us_trading_date_time_matrix(
    now_dt: datetime.datetime,
    expected_date: datetime.date,
) -> None:
    """Verifies US 16:30 ET settlement cutoff across timezones and weekdays."""
    result = get_last_completed_us_trading_date(now_us=now_dt)
    assert result == expected_date


@pytest.mark.tier1
def test_get_last_completed_us_trading_date_respects_holiday() -> None:
    """Holiday Friday after 16:30 ET must still resolve to Thursday."""

    class _HolidayFriday:
        def is_holiday(self, check_date: datetime.date) -> bool:
            return check_date == datetime.date(2026, 12, 18)

    friday_evening = datetime.datetime(
        2026, 12, 18, 17, 0, tzinfo=ZoneInfo("America/New_York")
    )
    assert get_last_completed_us_trading_date(
        now_us=friday_evening, holiday_checker=_HolidayFriday()
    ) == datetime.date(2026, 12, 17)
