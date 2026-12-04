"""Unit tests for the Bounce Bandit screener strategy."""

from unittest.mock import MagicMock

import pandas as pd

from app.const import Strategies
from app.services.screener.strategies.bounce_bandit import BounceBanditStrategy


def test_bounce_bandit_screener_generates_signal_on_valid_setup() -> None:
    """Tests that BounceBanditStrategy creates a signal when all setup conditions match."""
    trade_repository = MagicMock()
    trade_repository.exists.return_value = False
    trade_repository.create_trade.return_value = 101

    data_provider = MagicMock()

    # Construct 250 trading days of history meeting all conditions on final bar
    dates = pd.date_range("2025-01-01", periods=250, freq="B")
    close_prices = [400.0 + (i * 0.5) for i in range(247)]
    # Bar t-2: 524.0, Bar t-1: 523.0, Bar t: 520.0 (strictly < min(524.0, 523.0))
    close_prices.extend([524.0, 523.0, 500.0])

    records = [
        {"date": d, "open": p, "high": p + 1.0, "low": p - 1.0, "close": p}
        for d, p in zip(dates, close_prices, strict=True)
    ]
    df_history = pd.DataFrame(records)

    data_provider.get_batch_history.return_value = {"QQQ": df_history}

    strategy = BounceBanditStrategy(
        trade_repository=trade_repository,
        data_provider=data_provider,
    )

    last_date_str = dates[-1].strftime("%Y-%m-%d")
    hits = strategy.run(analysis_date=last_date_str)

    assert hits == 1
    trade_repository.create_trade.assert_called_once()
    kwargs = trade_repository.create_trade.call_args.kwargs
    assert kwargs["symbol"] == "QQQ"
    assert kwargs["strategy"] == Strategies.BounceBandit.value
    assert "sma_8" in kwargs["context"]
    assert "target" in kwargs["context"]


def test_bounce_bandit_screener_fails_when_below_sma_200() -> None:
    """Tests that no signal is generated if Close <= SMA(200)."""
    trade_repository = MagicMock()
    data_provider = MagicMock()

    # Construct history where price drops below 200 SMA
    dates = pd.date_range("2025-01-01", periods=250, freq="B")
    close_prices = [500.0 - (i * 0.5) for i in range(250)]
    records = [
        {"date": d, "open": p, "high": p + 1.0, "low": p - 1.0, "close": p}
        for d, p in zip(dates, close_prices, strict=True)
    ]
    df_history = pd.DataFrame(records)
    data_provider.get_batch_history.return_value = {"QQQ": df_history}

    strategy = BounceBanditStrategy(
        trade_repository=trade_repository,
        data_provider=data_provider,
    )

    last_date_str = dates[-1].strftime("%Y-%m-%d")
    hits = strategy.run(analysis_date=last_date_str)

    assert hits == 0
    trade_repository.create_trade.assert_not_called()


def test_bounce_bandit_screener_handles_missing_holiday_data() -> None:
    """Tests that screening skips when target date is a holiday/weekend with missing data."""
    trade_repository = MagicMock()
    data_provider = MagicMock()

    # Latest candle in DB is 2026-07-03, but analysis_date is 2026-07-04 (Holiday)
    dates = pd.date_range("2025-01-01", periods=200, freq="B")
    records = [
        {"date": d, "open": 500.0, "high": 505.0, "low": 495.0, "close": 500.0}
        for d in dates
    ]
    df_history = pd.DataFrame(records)
    data_provider.get_batch_history.return_value = {"QQQ": df_history}

    strategy = BounceBanditStrategy(
        trade_repository=trade_repository,
        data_provider=data_provider,
    )

    # Ask for a date that does not match latest candle in df_history
    hits = strategy.run(analysis_date="2026-07-04")

    assert hits == 0
    trade_repository.create_trade.assert_not_called()


def test_evaluate_bounce_bandit_setup_pure_core() -> None:
    """Tests evaluate_bounce_bandit_setup Functional Core logic directly without side effects."""
    from app.services.screener.strategies.bounce_bandit import (
        evaluate_bounce_bandit_setup,
    )

    # Insufficient data returns None
    short_series = pd.Series([100.0] * 50)
    assert (
        evaluate_bounce_bandit_setup(short_series, short_series, short_series) is None
    )

    # Valid data
    close_list = [400.0 + (i * 0.5) for i in range(247)]
    close_list.extend([524.0, 523.0, 515.0])
    close_s = pd.Series(close_list)
    high_s = close_s + 1.0
    low_s = close_s - 1.0

    result = evaluate_bounce_bandit_setup(
        close_series=close_s,
        high_series=high_s,
        low_series=low_s,
    )
    assert result is not None
    assert result.is_signal is True
    assert result.current_close == 515.0
    assert result.target_price > 0.0


def test_evaluate_bounce_bandit_setup_exact_fields_and_boundaries() -> None:
    """Verifies exact calculated fields, length guard, and every rejection boundary."""
    import pytest

    from app.services.screener.strategies.bounce_bandit import (
        BounceBanditConfiguration,
        BounceBanditStrategy,
        evaluate_bounce_bandit_setup,
    )
    from app.tools.indicators import (
        calculate_atr,
        calculate_rsi,
        calculate_rsi_exit_target,
        calculate_sma,
    )

    cfg = BounceBanditConfiguration(
        trend_sma_len=10,
        atr_len=3,
        max_atr_pct=2.5,
        rsi_entry_threshold=20.0,
        exit_sma_len=4,
        rsi_window=2,
        rsi_exit_target=75.0,
        lookback_buffer_bars=2,
    )

    # Length boundary: trend_sma_len + buffer - 1 = 11 -> None
    short_close = pd.Series([100.0] * 11)
    assert (
        evaluate_bounce_bandit_setup(
            short_close, short_close + 0.5, short_close - 0.5, cfg
        )
        is None
    )

    # Exact minimum length 12 with valid signal (RSI(2) < 20, ATR% < 2.5%, Close > SMA10)
    closes_list = [
        100.0,
        101.0,
        102.0,
        103.0,
        104.0,
        105.0,
        106.0,
        107.0,
        108.0,
        109.0,
        108.5,
        106.5,
    ]
    close_s = pd.Series(closes_list)
    high_s = close_s + 0.2
    low_s = close_s - 0.2

    res = evaluate_bounce_bandit_setup(close_s, high_s, low_s, cfg)
    assert res is not None
    assert res.is_signal is True
    assert res.current_close == pytest.approx(106.5)
    assert res.prev_close_1 == pytest.approx(108.5)
    assert res.prev_close_2 == pytest.approx(109.0)
    assert res.current_sma_200 == pytest.approx(
        float(calculate_sma(close_s, 10).iloc[-1])
    )
    assert res.current_sma_8 == pytest.approx(float(calculate_sma(close_s, 4).iloc[-1]))
    expected_atr = float(calculate_atr(high_s, low_s, close_s, 3).iloc[-1])
    assert res.current_atr_10 == pytest.approx(expected_atr)
    assert res.current_atr_pct == pytest.approx((expected_atr / 106.5) * 100.0)
    assert res.current_rsi_2 == pytest.approx(float(calculate_rsi(close_s, 2).iloc[-1]))
    expected_sma_exit = float(close_s.iloc[-3:].mean()) + 0.01
    expected_rsi_exit = calculate_rsi_exit_target(close_s, window=2, rsi_target=75.0)
    assert res.required_sma_exit == pytest.approx(expected_sma_exit)
    assert res.required_rsi_exit == pytest.approx(expected_rsi_exit)
    assert res.target_price == pytest.approx(min(expected_sma_exit, expected_rsi_exit))

    # Pullback failure: close equals prev_close_1 -> is_signal False
    no_pullback = pd.Series(closes_list[:-1] + [108.5])
    res_no_pb = evaluate_bounce_bandit_setup(
        no_pullback, no_pullback + 0.3, no_pullback - 0.3, cfg
    )
    assert res_no_pb is not None and res_no_pb.is_signal is False

    # High volatility failure: ATR% >= max_atr_pct -> is_signal False
    res_hi_vol = evaluate_bounce_bandit_setup(
        close_s, close_s + 5.0, close_s - 5.0, cfg
    )
    assert res_hi_vol is not None and res_hi_vol.is_signal is False

    # Zero close guard: safe_close replaces 0.0 with NaN -> atr_pct is NaN and is_signal False
    zero_close = pd.Series(closes_list[:-1] + [0.0])
    res_zero = evaluate_bounce_bandit_setup(
        zero_close, zero_close + 0.3, zero_close - 0.3, cfg
    )
    assert res_zero is not None
    assert pd.isna(res_zero.current_atr_pct)
    assert res_zero.is_signal is False

    # BounceBanditStrategy.__init__ custom configuration injection
    custom_strategy = BounceBanditStrategy(
        trade_repository=MagicMock(),
        data_provider=MagicMock(),
        configuration=cfg,
    )
    assert custom_strategy.configuration is cfg
