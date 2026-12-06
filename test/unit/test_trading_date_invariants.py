"""Regression and invariant tests for AP-06 explicit trading-date handling."""

import datetime
from unittest.mock import patch

import pandas as pd
import pytest

from app.models import CandleIntegrityError, MarketPrice, Order
from app.tools.trading_calendar import get_current_us_trading_timestamp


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
