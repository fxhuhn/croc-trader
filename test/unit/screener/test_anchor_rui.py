"""Unit and integration tests for the Anchor RUI screening strategy."""

import datetime
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.const import Strategies, TradeStatus
from app.database.repositories.market import MarketRepository
from app.database.repositories.market_data_provider import MarketDataProvider
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession
from app.models import MarketPrice
from app.services.screener.strategies.anchor_rui import (
    AnchorRUICandidate,
    AnchorRUIConfiguration,
    AnchorRUIDependencies,
    AnchorRUIScreener,
    calculate_anchor_rui_rankings,
    compute_anchor_rui_rebalance_diff,
    evaluate_spy_market_filter,
    select_anchor_rui_leaders,
    serialize_anchor_rui_candidate,
)


def _build_constant_growth_series(
    dates: pd.DatetimeIndex,
    start_price: float,
    daily_multiplier: float,
) -> pd.Series:
    """Builds a deterministic price series with fixed daily growth."""
    values = [start_price * (daily_multiplier**step) for step in range(len(dates))]
    return pd.Series(values, index=dates, dtype=float)


def _build_oscillating_series(
    dates: pd.DatetimeIndex,
    base_price: float,
    amplitude: float,
) -> pd.Series:
    """Builds a deterministic oscillating positive price series."""
    values = [
        base_price * (1.0 + amplitude if step % 2 == 0 else 1.0 - amplitude)
        for step in range(len(dates))
    ]
    return pd.Series(values, index=dates, dtype=float)


class TestAnchorRUIConfiguration:
    """Validates configuration invariants."""

    @pytest.mark.parametrize(
        ("kwargs", "error_pattern"),
        [
            ({"maximum_ticker_count": 0}, "maximum_ticker_count"),
            ({"volatility_return_window": 1}, "volatility_return_window"),
            ({"annualization_trading_days": 0}, "annualization_trading_days"),
            ({"spy_sma_window": 0}, "spy_sma_window"),
        ],
    )
    def test_invalid_configuration_raises(
        self, kwargs: dict[str, int], error_pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=error_pattern):
            AnchorRUIConfiguration(**kwargs)


class TestSpyMarketFilter:
    """Tests pure SPY > SMA(200) market regime evaluation."""

    def test_invest_when_spy_strictly_above_sma(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=210)
        spy_series = pd.Series(np.linspace(100.0, 150.0, len(dates)), index=dates)

        status = evaluate_spy_market_filter(
            spy_series, dates[-1], enabled=True, sma_window=200
        )

        assert status is not None
        assert status.regime == "INVEST"
        assert status.invest_allowed is True
        assert status.spy_close > status.spy_sma_200

    def test_cash_when_spy_equal_or_below_sma(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=205)
        flat_spy = pd.Series([100.0] * len(dates), index=dates)

        status_equal = evaluate_spy_market_filter(
            flat_spy, dates[-1], enabled=True, sma_window=200
        )
        assert status_equal is not None
        assert status_equal.regime == "CASH"
        assert status_equal.invest_allowed is False

        falling_spy = pd.Series(np.linspace(150.0, 100.0, len(dates)), index=dates)
        status_below = evaluate_spy_market_filter(
            falling_spy, dates[-1], enabled=True, sma_window=200
        )
        assert status_below is not None
        assert status_below.regime == "CASH"

    def test_filter_disabled_always_invest(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=205)
        falling_spy = pd.Series(np.linspace(150.0, 100.0, len(dates)), index=dates)

        status = evaluate_spy_market_filter(
            falling_spy, dates[-1], enabled=False, sma_window=200
        )

        assert status is not None
        assert status.regime == "INVEST"
        assert status.filter_enabled is False

    def test_insufficient_history_returns_none(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=100)
        spy_series = pd.Series([100.0] * len(dates), index=dates)

        assert (
            evaluate_spy_market_filter(
                spy_series, dates[-1], enabled=True, sma_window=200
            )
            is None
        )

    def test_zero_lookahead_bias_in_market_filter(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=215)
        base_values = list(np.linspace(100.0, 140.0, 210))
        series_at_t = pd.Series(base_values, index=dates[:210])
        series_with_crash = pd.Series(base_values + [10.0] * 5, index=dates)

        signal_date = dates[209]
        status_t = evaluate_spy_market_filter(series_at_t, signal_date, enabled=True)
        status_future = evaluate_spy_market_filter(
            series_with_crash, signal_date, enabled=True
        )

        assert status_t == status_future


class TestAnchorRUIRankings:
    """Tests pure 756-day volatility calculation, exclusions, and tie-breaking."""

    def test_ranks_by_volatility_then_dollar_volume_then_symbol(self) -> None:
        dates = pd.bdate_range("2023-01-02", periods=20)
        analysis_date = dates[-1]

        close_matrix = pd.DataFrame(
            {
                "FLAT_B": [100.0] * len(dates),
                "FLAT_A": [100.0] * len(dates),
                "FLAT_HI_VOL": [100.0] * len(dates),
                "LOW_VOL": _build_oscillating_series(dates, 100.0, 0.01),
                "HIGH_VOL": _build_oscillating_series(dates, 100.0, 0.05),
            },
            index=dates,
        )
        volume_matrix = pd.DataFrame(
            {
                "FLAT_B": [1000.0] * len(dates),
                "FLAT_A": [1000.0] * len(dates),
                "FLAT_HI_VOL": [5000.0] * len(dates),
                "LOW_VOL": [2000.0] * len(dates),
                "HIGH_VOL": [9000.0] * len(dates),
            },
            index=dates,
        )

        ranked = calculate_anchor_rui_rankings(
            close_matrix,
            volume_matrix,
            dates,
            analysis_date,
            configuration=AnchorRUIConfiguration(
                volatility_return_window=10,
                annualization_trading_days=252,
            ),
        )

        symbols = [candidate.symbol for candidate in ranked]
        assert symbols == ["FLAT_HI_VOL", "FLAT_A", "FLAT_B", "LOW_VOL", "HIGH_VOL"]
        assert ranked[0].daily_volatility == 0.0
        assert ranked[0].annualized_volatility == 0.0
        assert math.isclose(
            ranked[3].annualized_volatility,
            ranked[3].daily_volatility * math.sqrt(252),
            rel_tol=1e-12,
        )

    def test_excludes_gaps_non_positive_closes_and_zero_volume(self) -> None:
        dates = pd.bdate_range("2023-01-02", periods=15)
        analysis_date = dates[-1]

        gap_series = _build_constant_growth_series(dates, 50.0, 1.001)
        gap_series.iloc[7] = np.nan

        non_positive_series = _build_constant_growth_series(dates, 50.0, 1.001)
        non_positive_series.iloc[6] = 0.0

        close_matrix = pd.DataFrame(
            {
                "VALID": _build_oscillating_series(dates, 50.0, 0.01),
                "GAP": gap_series,
                "ZERO_CLOSE": non_positive_series,
                "ZERO_VOL": _build_oscillating_series(dates, 50.0, 0.01),
            },
            index=dates,
        )
        volume_matrix = pd.DataFrame(
            {
                "VALID": [1000.0] * len(dates),
                "GAP": [1000.0] * len(dates),
                "ZERO_CLOSE": [1000.0] * len(dates),
                "ZERO_VOL": [1000.0] * (len(dates) - 1) + [0.0],
            },
            index=dates,
        )

        ranked = calculate_anchor_rui_rankings(
            close_matrix,
            volume_matrix,
            dates,
            analysis_date,
            configuration=AnchorRUIConfiguration(volatility_return_window=10),
        )

        assert [candidate.symbol for candidate in ranked] == ["VALID"]

    def test_returns_empty_when_spy_history_too_short(self) -> None:
        dates = pd.bdate_range("2023-01-02", periods=5)
        close_matrix = pd.DataFrame({"AAA": [10.0] * 5}, index=dates)
        volume_matrix = pd.DataFrame({"AAA": [100.0] * 5}, index=dates)

        assert (
            calculate_anchor_rui_rankings(
                close_matrix,
                volume_matrix,
                dates,
                dates[-1],
                configuration=AnchorRUIConfiguration(volatility_return_window=10),
            )
            == []
        )

    def test_zero_lookahead_bias_in_volatility_ranking(self) -> None:
        dates = pd.bdate_range("2023-01-02", periods=25)
        signal_date = dates[19]

        close_t = pd.DataFrame(
            {
                "AAA": _build_oscillating_series(dates[:20], 100.0, 0.01),
                "BBB": _build_oscillating_series(dates[:20], 100.0, 0.02),
            },
            index=dates[:20],
        )
        volume_t = pd.DataFrame(
            {"AAA": [1000.0] * 20, "BBB": [2000.0] * 20}, index=dates[:20]
        )

        close_future = pd.concat(
            [
                close_t,
                pd.DataFrame(
                    {"AAA": [1.0, 500.0, 1.0, 500.0, 1.0], "BBB": [100.0] * 5},
                    index=dates[20:],
                ),
            ]
        )
        volume_future = pd.concat(
            [
                volume_t,
                pd.DataFrame(
                    {"AAA": [999999.0] * 5, "BBB": [1.0] * 5}, index=dates[20:]
                ),
            ]
        )

        config = AnchorRUIConfiguration(volatility_return_window=10)
        ranked_t = calculate_anchor_rui_rankings(
            close_t, volume_t, dates[:20], signal_date, configuration=config
        )
        ranked_future = calculate_anchor_rui_rankings(
            close_future, volume_future, dates, signal_date, configuration=config
        )

        assert ranked_t == ranked_future

    def test_select_leaders_deduplicates_dual_class_via_symbol_filter(self) -> None:
        candidates = [
            AnchorRUICandidate("GOOGL", 0.010, 0.158, 100.0, 1000.0, 100_000.0),
            AnchorRUICandidate("GOOG", 0.011, 0.174, 100.0, 2000.0, 200_000.0),
            AnchorRUICandidate("KO", 0.012, 0.190, 60.0, 3000.0, 180_000.0),
            AnchorRUICandidate("JNJ", 0.013, 0.206, 150.0, 1500.0, 225_000.0),
        ]
        mock_filter = MagicMock()
        mock_filter.filter_symbols.return_value = ["GOOG", "KO", "JNJ"]

        leaders = select_anchor_rui_leaders(
            candidates, symbol_filter=mock_filter, max_positions=2
        )

        assert [(leader.symbol, leader.rank) for leader in leaders] == [
            ("GOOG", 1),
            ("KO", 2),
        ]


class TestAnchorRUIScreenerShell:
    """Tests Imperative Shell orchestration and Yahoo-only data fetching."""

    def test_run_persists_created_trades_on_month_end_with_yahoo_provider(
        self, tmp_path: Path
    ) -> None:
        dates = pd.bdate_range("2025-01-02", periods=30)
        month_end_date = pd.Timestamp("2025-02-28")
        dates = pd.DatetimeIndex(list(dates[:-1]) + [month_end_date])

        close_matrix = pd.DataFrame(
            {
                "SPY": np.linspace(400.0, 500.0, len(dates)),
                "KO": _build_oscillating_series(dates, 60.0, 0.01),
                "TSLA": _build_oscillating_series(dates, 200.0, 0.04),
            },
            index=dates,
        )
        volume_matrix = pd.DataFrame(
            {
                "SPY": [10_000_000.0] * len(dates),
                "KO": [5_000_000.0] * len(dates),
                "TSLA": [20_000_000.0] * len(dates),
            },
            index=dates,
        )

        mock_provider = MagicMock(spec=MarketDataProvider)
        mock_provider.get_universe_daily_data.return_value = {
            "close": close_matrix,
            "volume": volume_matrix,
        }

        signals_session = DatabaseSession(str(tmp_path / "signals.db"))
        trade_repo = TradeRepository(signals_session)
        trade_repo.init_schema()

        mock_filter = MagicMock()
        mock_filter.filter_symbols.side_effect = list

        mock_holidays = MagicMock()
        mock_holidays.is_holiday.return_value = False

        config = AnchorRUIConfiguration(
            maximum_ticker_count=2,
            volatility_return_window=10,
            spy_sma_window=10,
            market_filter_enabled=True,
        )

        with patch(
            "app.services.screener.strategies.base.ExchangeSymbol"
        ) as mock_exchange_cls:
            mock_exchange_cls.return_value.russell_1000 = ["KO", "TSLA"]
            screener = AnchorRUIScreener(
                trade_repository=trade_repo,
                data_provider=mock_provider,
                dependencies=AnchorRUIDependencies(
                    configuration=config,
                    holiday_checker=mock_holidays,
                    symbol_filter=mock_filter,
                ),
            )
            created_count = screener.run(analysis_date="2025-02-28")

        assert created_count == 2
        mock_provider.get_universe_daily_data.assert_called_once_with(
            ["KO", "SPY", "TSLA"],
            days=config.history_fetch_days,
            provider="yahoo",
        )

        trades = trade_repo.get_all_by_strategy(Strategies.AnchorRUI)
        assert len(trades) == 2
        by_symbol = {str(trade["symbol"]): trade for trade in trades}
        ko_ctx = by_symbol["KO"]["signal_context"]
        tsla_ctx = by_symbol["TSLA"]["signal_context"]
        assert isinstance(ko_ctx, dict)
        assert isinstance(tsla_ctx, dict)
        assert ko_ctx["rank"] == 1
        assert tsla_ctx["rank"] == 2
        assert ko_ctx["market_regime"] == "INVEST"
        assert ko_ctx["daily_volatility"] < tsla_ctx["daily_volatility"]

    def test_market_data_provider_filters_yahoo_only_without_tradingview_mix(
        self, tmp_path: Path
    ) -> None:
        stocks_session = DatabaseSession(str(tmp_path / "stocks.db"))
        market_repo = MarketRepository(stocks_session)
        market_repo.init_schema()

        today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        market_repo.save_bulk_prices(
            [
                MarketPrice(
                    symbol="KO",
                    date=today_str,
                    open=54.53,
                    high=55.00,
                    low=54.00,
                    close=54.57,
                    volume=1000,
                    provider="tradingview",
                ),
                MarketPrice(
                    symbol="KO",
                    date=today_str,
                    open=50.31,
                    high=50.80,
                    low=50.10,
                    close=50.35,
                    volume=1000,
                    provider="yahoo",
                ),
            ]
        )

        provider = MarketDataProvider(stocks_session)
        yahoo_data = provider.get_universe_daily_data(["KO"], days=30, provider="yahoo")

        assert yahoo_data is not None
        assert math.isclose(
            float(yahoo_data["close"]["KO"].iloc[-1]), 50.35, rel_tol=1e-6
        )

    def test_portfolio_config_parses_market_filter_enabled(self) -> None:
        from app.config import _parse_portfolio_config

        portfolio_off = _parse_portfolio_config(
            {
                "strategies": {
                    "anchor_rui": {
                        "budget": 6666.67,
                        "market_filter_enabled": False,
                    }
                }
            }
        )
        assert portfolio_off.anchor_rui.market_filter_enabled is False
        assert portfolio_off.dip_buyer.market_filter_enabled is True

    def test_view_service_sorts_anchor_rui_candidates_by_rank_ascending(self) -> None:
        from app.services.screener.view_service import _sort_candidates_by_score

        candidates = [
            {"symbol": "CCC", "context": {"rank": 3, "daily_volatility": 0.015}},
            {"symbol": "AAA", "context": {"rank": 1, "daily_volatility": 0.010}},
            {"symbol": "BBB", "context": {"rank": 2, "daily_volatility": 0.012}},
        ]

        sorted_candidates = _sort_candidates_by_score(
            candidates, Strategies.AnchorRUI.value
        )

        assert [item["symbol"] for item in sorted_candidates] == ["AAA", "BBB", "CCC"]

    def test_serialize_and_rebalance_diff_invest_and_cash(self) -> None:
        leaders = [
            AnchorRUICandidate(
                symbol="KO",
                daily_volatility=0.0081234,
                annualized_volatility=0.1289551,
                close_price=62.34567,
                volume=5_000_000.0,
                dollar_volume=311_728_350.0,
                rank=1,
            ),
            AnchorRUICandidate(
                symbol="PG",
                daily_volatility=0.0095,
                annualized_volatility=0.1508,
                close_price=165.0,
                volume=3_000_000.0,
                dollar_volume=495_000_000.0,
                rank=2,
            ),
        ]

        serialized = serialize_anchor_rui_candidate(leaders[0])
        assert serialized == {
            "rank": 1,
            "symbol": "KO",
            "close_price": 62.3457,
            "daily_volatility": 0.008123,
            "annualized_volatility": 0.128955,
            "volume": 5_000_000.0,
            "dollar_volume": 311_728_350.0,
        }

        invest_diff = compute_anchor_rui_rebalance_diff(
            {"PG", "OLD"}, leaders, "INVEST"
        )
        assert invest_diff == {
            "active_symbols": ["OLD", "PG"],
            "entries": ["KO"],
            "exits": ["OLD"],
            "kept": ["PG"],
        }

        cash_diff = compute_anchor_rui_rebalance_diff({"PG", "OLD"}, leaders, "CASH")
        assert cash_diff == {
            "active_symbols": ["OLD", "PG"],
            "entries": [],
            "exits": ["OLD", "PG"],
            "kept": [],
        }

    def test_get_regime_status_is_read_only_on_non_month_end_date(
        self, tmp_path: Path
    ) -> None:
        dates = pd.bdate_range("2025-01-02", periods=30)
        mid_month_date = pd.Timestamp("2025-02-14")
        dates = pd.DatetimeIndex(list(dates[:-1]) + [mid_month_date])

        close_matrix = pd.DataFrame(
            {
                "SPY": np.linspace(400.0, 500.0, len(dates)),
                "KO": _build_oscillating_series(dates, 60.0, 0.01),
                "PG": _build_oscillating_series(dates, 150.0, 0.02),
            },
            index=dates,
        )
        volume_matrix = pd.DataFrame(
            {
                "SPY": [10_000_000.0] * len(dates),
                "KO": [5_000_000.0] * len(dates),
                "PG": [4_000_000.0] * len(dates),
            },
            index=dates,
        )

        mock_provider = MagicMock(spec=MarketDataProvider)
        mock_provider.get_universe_daily_data.return_value = {
            "close": close_matrix,
            "volume": volume_matrix,
        }

        signals_session = DatabaseSession(str(tmp_path / "signals.db"))
        trade_repo = TradeRepository(signals_session)
        trade_repo.init_schema()
        trade_id = trade_repo.create_trade(
            symbol="OLD",
            strategy=Strategies.AnchorRUI,
            size=10,
            entry=100.0,
            stop_loss=0.0,
            target=0.0,
            context={"date": "2025-01-31"},
        )
        trade_repo.update_trade(trade_id, {"status": TradeStatus.ACTIVE})

        mock_filter = MagicMock()
        mock_filter.filter_symbols.side_effect = list
        mock_holidays = MagicMock()
        mock_holidays.is_holiday.return_value = False

        config = AnchorRUIConfiguration(
            maximum_ticker_count=2,
            volatility_return_window=10,
            spy_sma_window=10,
            market_filter_enabled=True,
        )

        with patch(
            "app.services.screener.strategies.base.ExchangeSymbol"
        ) as mock_exchange_cls:
            mock_exchange_cls.return_value.russell_1000 = ["KO", "PG"]
            screener = AnchorRUIScreener(
                trade_repository=trade_repo,
                data_provider=mock_provider,
                dependencies=AnchorRUIDependencies(
                    configuration=config,
                    holiday_checker=mock_holidays,
                    symbol_filter=mock_filter,
                ),
            )
            status = screener.get_regime_status(
                as_of_market_date=datetime.date(2025, 2, 14)
            )

        assert status["triggered"] is True
        assert status["is_rebalance_day"] is False
        assert status["market_regime"] == "INVEST"
        assert status["rebalance"] == {
            "active_symbols": ["OLD"],
            "entries": ["KO", "PG"],
            "exits": ["OLD"],
            "kept": [],
        }
        assert len(trade_repo.get_all_by_strategy(Strategies.AnchorRUI)) == 1

    def test_get_regime_status_handles_missing_market_data(
        self, tmp_path: Path
    ) -> None:
        mock_provider = MagicMock(spec=MarketDataProvider)
        mock_provider.get_universe_daily_data.return_value = None

        signals_session = DatabaseSession(str(tmp_path / "signals.db"))
        trade_repo = TradeRepository(signals_session)
        trade_repo.init_schema()

        with patch(
            "app.services.screener.strategies.base.ExchangeSymbol"
        ) as mock_exchange_cls:
            mock_exchange_cls.return_value.russell_1000 = ["KO"]
            screener = AnchorRUIScreener(
                trade_repository=trade_repo,
                data_provider=mock_provider,
            )
            status = screener.get_regime_status(
                as_of_market_date=datetime.date(2025, 2, 14)
            )

        assert status["triggered"] is False
        assert status["error"] == "No Yahoo market data"
        assert status["leaders"] == []

    def test_load_yahoo_universe_and_effective_date_error_paths(
        self, tmp_path: Path
    ) -> None:
        mock_provider = MagicMock(spec=MarketDataProvider)
        signals_session = DatabaseSession(str(tmp_path / "signals.db"))
        trade_repo = TradeRepository(signals_session)
        trade_repo.init_schema()

        with patch(
            "app.services.screener.strategies.base.ExchangeSymbol"
        ) as mock_exchange_cls:
            mock_exchange_cls.return_value.russell_1000 = []
            screener = AnchorRUIScreener(
                trade_repository=trade_repo,
                data_provider=mock_provider,
            )
            empty_uni = screener._load_yahoo_universe_data("2025-02-28")
            assert isinstance(empty_uni, dict)
            assert empty_uni["error"] == "Empty Russell 1000 universe"

            # Missing SPY column in loaded data
            mock_exchange_cls.return_value.russell_1000 = ["KO"]
            screener_no_spy = AnchorRUIScreener(
                trade_repository=trade_repo,
                data_provider=mock_provider,
            )
            idx = pd.to_datetime(["2025-02-28"])
            mock_provider.get_universe_daily_data.return_value = {
                "close": pd.DataFrame({"KO": [60.0]}, index=idx),
                "volume": pd.DataFrame({"KO": [1_000_000]}, index=idx),
            }
            missing_spy = screener_no_spy._load_yahoo_universe_data("2025-02-28")
            assert isinstance(missing_spy, dict)
            assert missing_spy["error"] == "Missing SPY benchmark history"

            # Effective date resolution edge cases
            assert (
                screener_no_spy._resolve_effective_date(
                    pd.DatetimeIndex([]), "2025-02-28", force_run=False
                )
                is None
            )
            assert (
                screener_no_spy._resolve_effective_date(
                    pd.to_datetime(["2025-03-03"]), "2025-02-28", force_run=False
                )
                is None
            )
            assert (
                screener_no_spy._resolve_effective_date(
                    pd.to_datetime(["2025-02-27"]), "2025-02-28", force_run=False
                )
                is None
            )

    def test_persist_created_trades_db_error_and_telegram_report(
        self, tmp_path: Path
    ) -> None:
        import sqlite3

        from app.services.screener.strategies.anchor_rui import (
            AnchorRUICandidate,
            MarketFilterStatus,
        )

        mock_repo = MagicMock(spec=TradeRepository)
        mock_provider = MagicMock(spec=MarketDataProvider)
        mock_telegram = MagicMock()
        mock_telegram.enabled = True

        with patch(
            "app.services.screener.strategies.base.ExchangeSymbol"
        ) as mock_exchange_cls:
            mock_exchange_cls.return_value.russell_1000 = ["KO"]
            screener = AnchorRUIScreener(
                trade_repository=mock_repo,
                data_provider=mock_provider,
                telegram_bot=mock_telegram,
            )

        candidate = AnchorRUICandidate(
            symbol="KO",
            daily_volatility=0.008,
            annualized_volatility=0.127,
            close_price=60.0,
            volume=2_000_000.0,
            dollar_volume=120_000_000.0,
            rank=1,
        )
        market_filter = MarketFilterStatus(
            regime="INVEST",
            spy_close=550.0,
            spy_sma_200=520.0,
            filter_enabled=True,
        )

        # Data error on single candidate logs warning and continues
        mock_repo.create_trade.side_effect = ValueError("bad value")
        assert (
            screener._persist_created_trades([candidate], market_filter, "2025-02-28")
            == 0
        )

        # SQLite OperationalError fails closed with RuntimeError
        mock_repo.create_trade.side_effect = sqlite3.OperationalError(
            "database is locked"
        )
        with pytest.raises(RuntimeError, match="Database unavailable saving trade"):
            screener._persist_created_trades([candidate], market_filter, "2025-02-28")

        # Happy path dispatches Telegram report
        mock_repo.create_trade.side_effect = None
        mock_repo.create_trade.return_value = 1
        assert (
            screener._persist_created_trades([candidate], market_filter, "2025-02-28")
            == 1
        )
        mock_telegram.send_dataframe.assert_called_once()
