import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.database.repositories.market_data_provider import MarketDataProvider
from app.database.repositories.trade import TradeRepository
from app.services.screener.strategies.ndx_momentum import (
    MomentumTradeContext,
    NDXMomentumScreener,
)


@pytest.fixture
def mock_trade_repository():
    return MagicMock(spec=TradeRepository)


@pytest.fixture
def mock_market_data_provider():
    return MagicMock(spec=MarketDataProvider)


@pytest.fixture
def strategy(mock_trade_repository, mock_market_data_provider):
    return NDXMomentumScreener(
        trade_repository=mock_trade_repository,
        market_data_provider=mock_market_data_provider,
    )


def test_calculate_analysis_last_trading_day_success(
    strategy, mock_market_data_provider
):
    """Verifies that calculate_analysis performs technical analysis correctly on the last trading day."""
    # Arrange
    analysis_date = "2026-01-30"  # Friday, last trading day of Jan 2026
    symbols = ["AAPL", "MSFT", "QQQ"]

    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_exchange:
        mock_inst = MagicMock()
        mock_inst.nasdaq_100 = ["AAPL", "MSFT"]
        mock_exchange.return_value = mock_inst

        # Create mock history for each symbol
        dates = pd.date_range(end=analysis_date, periods=300, freq="B")
        history_map = {}
        for s in symbols:
            df = pd.DataFrame(
                {
                    "date": dates,
                    "close": np.linspace(100, 150, 300)
                    if s != "QQQ"
                    else np.linspace(200, 250, 300),
                    "high": np.linspace(105, 155, 300),
                    "low": np.linspace(95, 145, 300),
                    "volume": 1000000,
                }
            )
            history_map[s] = df

        mock_market_data_provider.get_batch_history.return_value = history_map

        # Act
        result = strategy.calculate_analysis(analysis_date=analysis_date)

        # Assert
        assert result["triggered"] is True
        assert result["date"] == analysis_date
        assert "regime_indicators" in result
        assert "top_symbols" in result
        assert len(result["top_symbols"]) <= 5


def test_calculate_analysis_not_last_trading_day(strategy):
    """Verifies that calculate_analysis returns triggered=False for non-last-trading days."""
    analysis_date = "2026-01-15"
    result = strategy.calculate_analysis(analysis_date=analysis_date)
    assert result["triggered"] is False
    assert result["is_rebalance_day"] is False


def test_calculate_analysis_empty_universe(strategy):
    """Tests handling of an empty universe."""
    analysis_date = "2026-01-30"
    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_ex:
        mock_ex.return_value.nasdaq_100 = []
        result = strategy.calculate_analysis(analysis_date=analysis_date)
        assert result["triggered"] is False
        assert "error" in result


def test_calculate_analysis_missing_qqq(strategy, mock_market_data_provider):
    """Tests handling of missing QQQ data."""
    analysis_date = "2026-01-30"
    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_ex:
        mock_ex.return_value.nasdaq_100 = ["AAPL"]
        # Must provide high/low as well for pivot
        mock_market_data_provider.get_batch_history.return_value = {
            "AAPL": pd.DataFrame(
                {
                    "date": [pd.Timestamp(analysis_date)],
                    "close": [100.0],
                    "high": [105.0],
                    "low": [95.0],
                }
            )
        }
        result = strategy.calculate_analysis(analysis_date=analysis_date)
        assert result["triggered"] is False
        assert "QQQ" in result["error"]


def test_calculate_analysis_force_run(strategy, mock_market_data_provider):
    """Tests force_run logic on a non-rebalance day."""
    analysis_date = "2026-01-15"
    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_ex:
        mock_ex.return_value.nasdaq_100 = ["AAPL"]
        dates = pd.date_range(end=analysis_date, periods=300, freq="B")
        data = {
            "date": dates,
            "close": [100.0] * 300,
            "high": [110.0] * 300,
            "low": [90.0] * 300,
        }
        mock_market_data_provider.get_batch_history.return_value = {
            "AAPL": pd.DataFrame(data),
            "QQQ": pd.DataFrame(data),
        }

        result = strategy.calculate_analysis(
            analysis_date=analysis_date, force_run=True
        )
        assert result["triggered"] is True
        assert result["is_rebalance_day"] is False


def test_run_triggers_trade_creation(strategy, mock_trade_repository):
    """Verifies that run() leads to trade creation if triggered."""
    analysis_date = pd.Timestamp("2026-01-30")
    roc_df = pd.DataFrame({"AAPL": [5.0]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    with patch.object(strategy, "calculate_analysis") as mock_calc:
        mock_calc.return_value = {
            "triggered": True,
            "date": "2026-01-30",
            "top_symbols": ["AAPL"],
            "momentum_scores": pd.Series([10.0], index=["AAPL"]),
            "roc_matrices": roc_map,
            "price_data": {
                "close": pd.DataFrame({"AAPL": [100.0]}, index=[analysis_date])
            },
            "regime_indicators": {
                "bull": True,
                "qqq": 100,
                "qqq_sma": 90,
                "breadth_fast": 60,
                "breadth_slow": 50,
            },
        }

        count = strategy.run(analysis_date="2026-01-30")
        assert count == 1
        mock_trade_repository.create_trade.assert_called_once()


def test_create_trades_direct_error_handling(strategy, mock_trade_repository):
    """Tests that data-level errors in individual trade creation are logged and don't stop the process."""
    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["AAPL", "MSFT"]
    momentum_scores = pd.Series([10.0, 5.0], index=symbols)
    price_data = {
        "close": pd.DataFrame({"AAPL": [100.0], "MSFT": [50.0]}, index=[analysis_date])
    }
    regime = {
        "bull": True,
        "qqq": 100,
        "qqq_sma": 90,
        "breadth_fast": 60,
        "breadth_slow": 50,
    }

    roc_df = pd.DataFrame({"AAPL": [5.0], "MSFT": [2.0]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    # Mock create_trade to fail with a data-level ValueError for AAPL only
    def side_effect(symbol, **kwargs):
        if symbol == "AAPL":
            raise ValueError("Missing price data for symbol")
        return MagicMock()

    mock_trade_repository.create_trade.side_effect = side_effect

    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=momentum_scores,
        roc_matrices=roc_map,
        analysis_date=analysis_date,
        price_data=price_data,
        regime_indicators=regime,
    )
    count = strategy._create_trades_direct(context)
    assert count == 1
    assert mock_trade_repository.create_trade.call_count == 2


def test_run_not_triggered_returns_zero(strategy):
    """Verifies that run() returns 0 when analysis is not triggered."""
    with patch.object(strategy, "calculate_analysis") as mock_calc:
        mock_calc.return_value = {
            "triggered": False,
            "date": "2026-01-15",
            "is_rebalance_day": False,
        }
        assert strategy.run(analysis_date="2026-01-15") == 0


def test_calculate_analysis_without_date_defaults_today(strategy):
    """Verifies that calculate_analysis handles missing analysis_date."""
    with patch.object(strategy, "_is_last_trading_day", return_value=False):
        result = strategy.calculate_analysis(analysis_date=None)
        assert result["triggered"] is False
        assert "date" in result


def test_calculate_analysis_no_market_data(strategy, mock_market_data_provider):
    """Tests handling when market data batch history returns empty dictionary."""
    analysis_date = "2026-01-30"
    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_ex:
        mock_ex.return_value.nasdaq_100 = ["AAPL"]
        mock_market_data_provider.get_batch_history.return_value = {}

        result = strategy.calculate_analysis(analysis_date=analysis_date)
        assert result["triggered"] is False
        assert result["error"] == "No market data"


def test_calculate_analysis_effective_date_not_in_data_unforced(
    strategy, mock_market_data_provider
):
    """Tests handling when effective date does not match target date and force_run is False."""
    analysis_date = "2026-01-30"
    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_ex:
        mock_ex.return_value.nasdaq_100 = ["AAPL"]
        earlier_date = "2026-01-20"
        dates = pd.date_range(end=earlier_date, periods=20, freq="B")
        data = {
            "date": dates,
            "close": [100.0] * 20,
            "high": [110.0] * 20,
            "low": [90.0] * 20,
        }
        mock_market_data_provider.get_batch_history.return_value = {
            "AAPL": pd.DataFrame(data),
            "QQQ": pd.DataFrame(data),
        }

        with patch.object(strategy, "_is_last_trading_day", return_value=True):
            result = strategy.calculate_analysis(
                analysis_date=analysis_date, force_run=False
            )
            assert result["triggered"] is False
            assert "not in data" in result["error"]


def test_create_trades_direct_sends_telegram(strategy, mock_trade_repository):
    """Verifies that telegram notification is dispatched if telegram_bot is configured."""
    mock_bot = MagicMock()
    strategy.telegram_bot = mock_bot

    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["AAPL"]
    momentum_scores = pd.Series([10.0], index=symbols)
    price_data = {"close": pd.DataFrame({"AAPL": [150.0]}, index=[analysis_date])}
    regime = {
        "bull": True,
        "qqq": 200,
        "qqq_sma": 190,
        "breadth_fast": 60,
        "breadth_slow": 50,
    }
    roc_df = pd.DataFrame({"AAPL": [5.0]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=momentum_scores,
        roc_matrices=roc_map,
        analysis_date=analysis_date,
        price_data=price_data,
        regime_indicators=regime,
    )

    with patch.object(strategy, "_send_telegram_report") as mock_telegram:
        count = strategy._create_trades_direct(context)
        assert count == 1
        mock_telegram.assert_called_once()


def test_create_trades_direct_database_error_raises_runtime_error(
    strategy, mock_trade_repository
):
    """Verifies that a fatal sqlite3 error during trade creation raises RuntimeError."""
    import sqlite3

    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["AAPL"]
    momentum_scores = pd.Series([10.0], index=symbols)
    price_data = {"close": pd.DataFrame({"AAPL": [150.0]}, index=[analysis_date])}
    regime = {
        "bull": True,
        "qqq": 200,
        "qqq_sma": 190,
        "breadth_fast": 60,
        "breadth_slow": 50,
    }
    roc_df = pd.DataFrame({"AAPL": [5.0]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    mock_trade_repository.create_trade.side_effect = sqlite3.OperationalError(
        "database is locked"
    )

    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=momentum_scores,
        roc_matrices=roc_map,
        analysis_date=analysis_date,
        price_data=price_data,
        regime_indicators=regime,
    )

    with pytest.raises(RuntimeError, match="Database unavailable saving trade"):
        strategy._create_trades_direct(context)


def test_create_single_momentum_trade_fallback_price(strategy, mock_trade_repository):
    """Verifies that _create_single_momentum_trade fetches closing price from context when omitted."""
    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["MSFT"]
    momentum_scores = pd.Series([12.5], index=symbols)
    price_data = {"close": pd.DataFrame({"MSFT": [250.75]}, index=[analysis_date])}
    regime = {
        "bull": True,
        "qqq": 200,
        "qqq_sma": 190,
        "breadth_fast": 60,
        "breadth_slow": 50,
    }
    roc_df = pd.DataFrame({"MSFT": [8.2]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=momentum_scores,
        roc_matrices=roc_map,
        analysis_date=analysis_date,
        price_data=price_data,
        regime_indicators=regime,
    )

    entry_price = strategy._create_single_momentum_trade(
        "MSFT", context, "2026-01-30", closing_price=None
    )
    assert entry_price == 250.75
    mock_trade_repository.create_trade.assert_called_once()
    call_kwargs = mock_trade_repository.create_trade.call_args.kwargs
    assert call_kwargs["symbol"] == "MSFT"
    assert call_kwargs["entry"] == 250.75
    assert call_kwargs["context"]["roc_1"] == 8.2
    assert call_kwargs["context"]["momentum_score"] == 12.5
    assert call_kwargs["context"]["regime"] == "BULL"


def test_build_trade_context_bear_regime():
    """Verifies that _build_trade_context sets BEAR flags when regime indicators fall below thresholds."""
    from app.services.screener.strategies.ndx_momentum import _build_trade_context

    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["GOOGL"]
    momentum_scores = pd.Series([-5.5], index=symbols)
    price_data = {"close": pd.DataFrame({"GOOGL": [100.0]}, index=[analysis_date])}
    regime = {
        "bull": False,
        "qqq": 180,
        "qqq_sma": 190,
        "breadth_fast": 40,
        "breadth_slow": 50,
    }
    roc_df = pd.DataFrame({"GOOGL": [-2.0]}, index=[analysis_date])
    roc_map = {21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df}

    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=momentum_scores,
        roc_matrices=roc_map,
        analysis_date=analysis_date,
        price_data=price_data,
        regime_indicators=regime,
    )

    trade_ctx = _build_trade_context("GOOGL", context, "2026-01-30")
    assert trade_ctx["qqq_regime"] == "BEAR"
    assert trade_ctx["breadth_regime"] == "BEAR"
    assert trade_ctx["regime"] == "BEAR"
    assert trade_ctx["momentum_score"] == -5.5
    assert trade_ctx["roc_1"] == -2.0


def test_calculate_market_regime_excludes_nan_sma_from_denominator(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies that stocks with NaN in SMA100 are excluded from the denominator.

    If 2 stocks exist, 1 has valid SMA and is above SMA, while the other has
    fewer bars than lookback and has NaN SMA, the breadth percentage must be 100.0%,
    NOT 50.0%.
    """
    from app.services.screener.strategies.ndx_momentum import (
        NDXMomentumConfiguration,
        NDXMomentumScreener,
    )

    config = NDXMomentumConfiguration(
        breadth_sma_window=3,
        breadth_fast_sma_window=2,
        breadth_slow_sma_window=3,
    )
    screener = NDXMomentumScreener(
        trade_repository=MagicMock(),
        market_data_provider=MagicMock(),
        configuration=config,
    )

    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    nasdaq_closes = pd.DataFrame(
        {
            "AAPL": [100.0, 105.0, 110.0, 115.0, 120.0],
            "NEWCO": [float("nan"), float("nan"), float("nan"), float("nan"), 50.0],
        },
        index=dates,
    )
    qqq_closes = pd.Series([200.0, 205.0, 210.0, 215.0, 220.0], index=dates)
    effective_date = dates[-1]

    with caplog.at_level(logging.WARNING):
        is_bull, regime_dict = screener._calculate_market_regime(
            qqq_close_series=qqq_closes,
            nasdaq_closes=nasdaq_closes,
            effective_date=effective_date,
            current_qqq_price=220.0,
            index_moving_average=210.0,
        )

    # AAPL is above SMA3 on days 2, 3, 4 (100.0%). NEWCO has NaN SMA3 on day 4.
    # The breadth percentage on day 4 must be 1/1 = 100%, not 1/2 = 50%.
    assert regime_dict["breadth_fast"] == pytest.approx(100.0)
    assert regime_dict["breadth_slow"] == pytest.approx(100.0)
    assert "Market breadth calculation on" in caplog.text


def test_configuration_validates_capacity_and_hold_rank_invariants() -> None:
    """Verifies NDXMomentumConfiguration enforces hold_rank_threshold >= maximum_ticker_count >= 1."""
    from app.services.screener.strategies.ndx_momentum import NDXMomentumConfiguration

    with pytest.raises(ValueError, match="maximum_ticker_count must be >= 1"):
        NDXMomentumConfiguration(maximum_ticker_count=0)

    with pytest.raises(
        ValueError, match="hold_rank_threshold must be >= maximum_ticker_count"
    ):
        NDXMomentumConfiguration(maximum_ticker_count=5, hold_rank_threshold=4)


def test_calculate_analysis_selects_top_six_hold_band(
    strategy, mock_market_data_provider
) -> None:
    """Verifies screener selects top 6 momentum leaders (hold_rank_threshold = 6)."""
    analysis_date = "2026-01-30"
    constituents = [f"SYM{i}" for i in range(1, 9)]  # 8 constituents
    dates = pd.date_range(end=analysis_date, periods=300, freq="B")

    with patch(
        "app.services.screener.strategies.ndx_momentum.ExchangeSymbol"
    ) as mock_exchange:
        mock_exchange.return_value.nasdaq_100 = constituents
        history_map = {
            symbol: pd.DataFrame(
                {
                    "date": dates,
                    "close": np.linspace(100, 100 + idx * 15, 300),
                    "high": np.linspace(105, 105 + idx * 15, 300),
                    "low": np.linspace(95, 95 + idx * 15, 300),
                    "volume": 1_000_000,
                }
            )
            for idx, symbol in enumerate(constituents, start=1)
        }
        history_map["QQQ"] = pd.DataFrame(
            {
                "date": dates,
                "close": np.linspace(200, 260, 300),
                "high": np.linspace(205, 265, 300),
                "low": np.linspace(195, 255, 300),
                "volume": 1_000_000,
            }
        )
        mock_market_data_provider.get_batch_history.return_value = history_map

        result = strategy.calculate_analysis(analysis_date=analysis_date)

    assert result["triggered"] is True
    assert len(result["top_symbols"]) == 6
    assert result["top_symbols"] == ["SYM8", "SYM7", "SYM6", "SYM5", "SYM4", "SYM3"]


def test_create_trades_direct_telegram_uses_combined_bull_flag(
    strategy, mock_trade_repository
) -> None:
    """Verifies Telegram report marks BEAR / NO ENTRY when QQQ is BULL but combined regime is BEAR."""
    strategy.telegram_bot = MagicMock()
    analysis_date = pd.Timestamp("2026-01-30")
    symbols = ["AAPL"]
    roc_df = pd.DataFrame({"AAPL": [5.0]}, index=[analysis_date])
    context = MomentumTradeContext(
        symbols=symbols,
        momentum_scores=pd.Series([10.0], index=symbols),
        roc_matrices={21: roc_df, 63: roc_df, 126: roc_df, 252: roc_df},
        analysis_date=analysis_date,
        price_data={"close": pd.DataFrame({"AAPL": [150.0]}, index=[analysis_date])},
        regime_indicators={
            "bull": False,
            "qqq": 200.0,
            "qqq_sma": 190.0,
            "breadth_fast": 40.0,
            "breadth_slow": 55.0,
        },
    )

    with patch.object(strategy, "_send_telegram_report") as mock_telegram:
        strategy._create_trades_direct(context)

    mock_telegram.assert_called_once()
    report_items = mock_telegram.call_args[0][1]
    assert report_items[0].action == "BEAR / NO ENTRY"


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("regime_mode", "qqq_price", "qqq_sma", "expected_bull"),
    [
        # QQQ bull (200 > 190), breadth bear (fast < slow)
        ("combined", 200.0, 190.0, False),
        ("qqq_only", 200.0, 190.0, True),
        ("breadth_only", 200.0, 190.0, False),
        ("none", 200.0, 190.0, True),
        # QQQ bear (180 < 190), breadth bear (fast < slow)
        ("none", 180.0, 190.0, True),
        ("qqq_only", 180.0, 190.0, False),
    ],
)
def test_calculate_market_regime_honors_regime_mode(
    regime_mode: str,
    qqq_price: float,
    qqq_sma: float,
    expected_bull: bool,
) -> None:
    """Regression W5b_screener_strats-07: regime_mode configuration must control bull flag."""
    from app.services.screener.strategies.ndx_momentum import (
        NDXMomentumConfiguration,
        NDXMomentumScreener,
    )

    config = NDXMomentumConfiguration(
        regime_mode=regime_mode,  # type: ignore[arg-type]
        breadth_sma_window=2,
        breadth_fast_sma_window=2,
        breadth_slow_sma_window=3,
    )
    screener = NDXMomentumScreener(
        trade_repository=MagicMock(),
        market_data_provider=MagicMock(),
        configuration=config,
    )

    # Declining breadth so breadth_fast < breadth_slow on last day
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    nasdaq_closes = pd.DataFrame(
        {"AAPL": [100.0, 110.0, 120.0, 100.0, 90.0]}, index=dates
    )
    qqq_series = pd.Series([qqq_price] * 5, index=dates)

    is_bull, metrics = screener._calculate_market_regime(
        qqq_close_series=qqq_series,
        nasdaq_closes=nasdaq_closes,
        effective_date=dates[-1],
        current_qqq_price=qqq_price,
        index_moving_average=qqq_sma,
    )
    assert metrics["breadth_fast"] < metrics["breadth_slow"]
    assert is_bull is expected_bull


@pytest.mark.parametrize(
    (
        "is_bull_regime",
        "active_symbols",
        "expected_kept",
        "expected_exits",
        "expected_entries",
        "expected_blocked",
        "expected_open_slots",
    ),
    [
        (
            True,
            {"MRNA", "CRWD", "MU"},
            ["MRNA", "CRWD"],
            ["MU"],
            ["PANW", "FTNT", "CSCO"],
            [],
            3,
        ),
        (
            False,
            {"MRNA", "CRWD", "MU"},
            ["MRNA", "CRWD"],
            ["MU"],
            [],
            ["PANW", "FTNT", "CSCO"],
            3,
        ),
        (
            True,
            {"MRNA", "PANW", "FTNT", "CRWD", "CSCO"},
            ["MRNA", "PANW", "FTNT", "CRWD", "CSCO"],
            [],
            [],
            [],
            0,
        ),
    ],
)
def test_compute_ndx_rebalance_diff(
    is_bull_regime: bool,
    active_symbols: set[str],
    expected_kept: list[str],
    expected_exits: list[str],
    expected_entries: list[str],
    expected_blocked: list[str],
    expected_open_slots: int,
) -> None:
    from app.services.screener.strategies.ndx_momentum import (
        compute_ndx_rebalance_diff,
    )

    top_symbols = ["MRNA", "PANW", "FTNT", "CRWD", "CSCO", "REGN"]

    diff = compute_ndx_rebalance_diff(
        active_symbols,
        top_symbols,
        is_bull_regime=is_bull_regime,
        maximum_ticker_count=5,
    )

    assert diff["active_symbols"] == sorted(active_symbols)
    assert diff["kept"] == expected_kept
    assert diff["exits"] == expected_exits
    assert diff["entries"] == expected_entries
    assert diff["blocked_entries"] == expected_blocked
    assert diff["open_slots"] == expected_open_slots


def test_build_ndx_regime_summary() -> None:
    from app.services.screener.strategies.ndx_momentum import (
        build_ndx_regime_summary,
    )

    summary = build_ndx_regime_summary(
        {
            "bull": False,
            "qqq": 680.8,
            "qqq_sma": 687.9,
            "breadth_fast": 44.8,
            "breadth_slow": 50.1,
        }
    )

    assert summary["bull"] is False
    assert summary["qqq_regime"] == "BEAR"
    assert summary["breadth_regime"] == "BEAR"
    assert summary["combined_regime"] == "BEAR"


def test_get_regime_status_dry_check_includes_rebalance_and_scores(
    strategy: NDXMomentumScreener,
    mock_trade_repository: MagicMock,
) -> None:
    """Verifies get_regime_status runs force_run=True and returns scores + rebalance diff."""
    import datetime

    from app.const import TradeStatus

    analysis_date = pd.Timestamp("2026-12-24")
    symbols = ["MRNA", "PANW", "FTNT", "CRWD", "CSCO", "REGN", "MU"]
    scores = pd.Series(
        [986.27, 306.57, 253.26, 191.14, 159.02, 140.15, 133.59],
        index=symbols,
    )
    closes = pd.DataFrame(
        {sym: [100.0 + idx * 10.0] for idx, sym in enumerate(symbols)},
        index=[analysis_date],
    )
    roc_frame = pd.DataFrame(
        {sym: [10.0 + idx] for idx, sym in enumerate(symbols)},
        index=[analysis_date],
    )
    roc_map = {21: roc_frame, 63: roc_frame, 126: roc_frame, 252: roc_frame}

    mock_trade_repository.get_all_by_strategy.return_value = [
        {"symbol": "MU", "status": TradeStatus.ACTIVE},
        {"symbol": "MRNA", "status": TradeStatus.ACTIVE},
        {"symbol": "CRWD", "status": TradeStatus.ACTIVE},
        {"symbol": "NVDA", "status": TradeStatus.CLOSED},
    ]

    with patch.object(strategy, "calculate_analysis") as mock_calc:
        mock_calc.return_value = {
            "triggered": True,
            "date": "2026-12-24",
            "requested_date": "2026-12-24",
            "is_rebalance_day": False,
            "top_symbols": symbols[:6],
            "momentum_scores": scores,
            "roc_matrices": roc_map,
            "price_data": {"close": closes},
            "regime_indicators": {
                "bull": False,
                "qqq": 680.8,
                "qqq_sma": 687.9,
                "breadth_fast": 44.8,
                "breadth_slow": 50.1,
            },
        }

        status = strategy.get_regime_status(
            as_of_market_date=datetime.date(2026, 12, 24),
            ranking_limit=6,
        )

    mock_calc.assert_called_once_with(analysis_date="2026-12-24", force_run=True)
    assert status["triggered"] is True
    assert status["is_rebalance_day"] is False
    assert status["top_leaders"] == symbols[:6]
    assert status["scored_constituents"] == 7
    regime = status["regime"]
    assert isinstance(regime, dict)
    assert regime["combined_regime"] == "BEAR"
    rebalance = status["rebalance"]
    assert isinstance(rebalance, dict)
    assert rebalance["kept"] == ["MRNA", "CRWD"]
    assert rebalance["exits"] == ["MU"]
    assert rebalance["entries"] == []
    assert rebalance["blocked_entries"] == ["PANW", "FTNT", "CSCO"]
    # Lower-ranked active symbol (MU at rank 7) must still be included in leaders
    leaders = status["leaders"]
    assert isinstance(leaders, list)
    assert [row["symbol"] for row in leaders] == symbols
    assert leaders[-1]["rank"] == 7
    assert leaders[-1]["in_hold_band"] is False
    assert leaders[-1]["is_active"] is True


def test_get_regime_status_when_not_triggered(
    strategy: NDXMomentumScreener,
    mock_trade_repository: MagicMock,
) -> None:
    import datetime

    from app.const import TradeStatus

    mock_trade_repository.get_all_by_strategy.return_value = [
        {"symbol": "MU", "status": TradeStatus.ACTIVE},
    ]

    with patch.object(strategy, "calculate_analysis") as mock_calc:
        mock_calc.return_value = {
            "triggered": False,
            "date": "2026-12-24",
            "is_rebalance_day": False,
            "error": "No market data",
        }

        status = strategy.get_regime_status(
            as_of_market_date=datetime.date(2026, 12, 24)
        )

    assert status["triggered"] is False
    assert status["error"] == "No market data"
    assert status["top_leaders"] == []
    assert status["leaders"] == []
    assert status["rebalance"] == {
        "active_symbols": ["MU"],
        "kept": [],
        "exits": [],
        "entries": [],
        "blocked_entries": [],
        "open_slots": 4,
    }
