"""Unit tests for Anchor RUI Trade Manager strategy and CSV export exclusion."""

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from app.const import Strategies, resolve_strategy_enum
from app.services.screener.strategies.anchor_rui import AnchorRUIConfiguration
from app.services.trade_manager.order_export import (
    _CSV_SUPPORTED_STRATEGIES,
    write_csv_orders_file,
)
from app.services.trade_manager.strategies.anchor_rui import (
    AnchorRUITradeStrategy,
    anchor_rui_created_trade_sort_key,
)
from app.types import TradeData, TradeStatus


def _make_trade(
    *,
    symbol: str,
    status: str = "CREATED",
    signal_date: str = "2026-01-30",
    rank: int = 1,
    daily_volatility: float = 0.01,
    market_regime: str = "INVEST",
    current_size: int = 0,
) -> TradeData:
    """Builds a minimal TradeData dictionary for Anchor RUI unit tests."""
    return {
        "id": 1,
        "symbol": symbol,
        "strategy": Strategies.AnchorRUI.value,
        "status": status,
        "current_size": current_size,
        "entry_price": 100.0,
        "signal_context": json.dumps(
            {
                "date": signal_date,
                "rank": rank,
                "daily_volatility": daily_volatility,
                "market_regime": market_regime,
            }
        ),
    }


def _make_history(
    dates: list[str], closes: list[float], opens: list[float]
) -> pd.DataFrame:
    """Builds a minimal OHLCV history DataFrame."""
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1_000_000] * len(dates),
        }
    )


class TestAnchorRUILeadersAndSorting:
    """Tests leader extraction and deterministic slot sorting."""

    def test_extract_latest_leaders_returns_invest_symbols_only(self) -> None:
        trades: list[dict[str, object]] = [
            dict(
                _make_trade(
                    symbol="OLD", signal_date="2025-12-31", market_regime="INVEST"
                )
            ),
            dict(
                _make_trade(
                    symbol="KO", signal_date="2026-01-30", market_regime="INVEST"
                )
            ),
            dict(
                _make_trade(
                    symbol="PG", signal_date="2026-01-30", market_regime="INVEST"
                )
            ),
        ]

        assert AnchorRUITradeStrategy.extract_latest_leaders(trades) == {"KO", "PG"}

    def test_extract_latest_leaders_returns_empty_set_in_cash_regime(self) -> None:
        trades: list[dict[str, object]] = [
            dict(
                _make_trade(
                    symbol="KO", signal_date="2025-12-31", market_regime="INVEST"
                )
            ),
            dict(
                _make_trade(symbol="KO", signal_date="2026-01-30", market_regime="CASH")
            ),
            dict(
                _make_trade(symbol="PG", signal_date="2026-01-30", market_regime="CASH")
            ),
        ]

        assert AnchorRUITradeStrategy.extract_latest_leaders(trades) == set()

    def test_created_trade_sort_key_orders_by_rank_then_volatility_then_symbol(
        self,
    ) -> None:
        trades: list[dict[str, object]] = [
            dict(_make_trade(symbol="BBB", rank=2, daily_volatility=0.015)),
            dict(_make_trade(symbol="AAA", rank=1, daily_volatility=0.012)),
            dict(_make_trade(symbol="CCC", rank=2, daily_volatility=0.014)),
        ]

        ordered = sorted(trades, key=anchor_rui_created_trade_sort_key)
        assert [trade["symbol"] for trade in ordered] == ["AAA", "CCC", "BBB"]


class TestAnchorRUITradeLifecycle:
    """Tests entry activation, rejection, monthly hold/exit, and order generation."""

    def test_check_entry_activates_next_day_open_in_invest_regime(self) -> None:
        strategy = AnchorRUITradeStrategy()
        trade = _make_trade(
            symbol="KO", signal_date="2026-01-30", market_regime="INVEST"
        )
        history = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.8, 60.5]
        )

        transition = strategy.check_entry(
            trade, history.iloc[-1], history, active_symbols=set()
        )

        assert transition is not None
        assert transition.updates["status"] == TradeStatus.ACTIVE
        assert transition.updates["entry_price"] == 60.5

    def test_check_entry_rejects_in_cash_regime(self) -> None:
        strategy = AnchorRUITradeStrategy()
        trade = _make_trade(symbol="KO", signal_date="2026-01-30", market_regime="CASH")
        history = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.8, 60.5]
        )

        transition = strategy.check_entry(
            trade, history.iloc[-1], history, active_symbols=set()
        )

        assert transition is not None
        assert transition.updates["status"] == TradeStatus.INVALIDATED

    def test_check_entry_allows_cash_regime_when_market_filter_disabled(self) -> None:
        config = AnchorRUIConfiguration(market_filter_enabled=False)
        strategy = AnchorRUITradeStrategy(configuration=config)
        trade = _make_trade(symbol="KO", signal_date="2026-01-30", market_regime="CASH")
        history = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.8, 60.5]
        )

        transition = strategy.check_entry(
            trade, history.iloc[-1], history, active_symbols=set()
        )

        assert transition is not None
        assert transition.updates["status"] == TradeStatus.ACTIVE
        assert transition.updates["entry_price"] == 60.5

    def test_check_entry_respects_zero_lookahead_and_max_positions(self) -> None:
        config = AnchorRUIConfiguration(maximum_ticker_count=2)
        strategy = AnchorRUITradeStrategy(configuration=config)
        trade = _make_trade(
            symbol="JNJ", signal_date="2026-01-30", market_regime="INVEST"
        )

        same_day_history = _make_history(["2026-01-30"], [150.0], [149.0])
        assert (
            strategy.check_entry(
                trade, same_day_history.iloc[-1], same_day_history, active_symbols=set()
            )
            is None
        )

        next_day_history = _make_history(
            ["2026-01-30", "2026-02-02"], [150.0, 151.0], [149.0, 150.5]
        )
        transition = strategy.check_entry(
            trade,
            next_day_history.iloc[-1],
            next_day_history,
            active_symbols={"KO", "PG"},
        )
        assert transition is not None
        assert transition.updates["status"] == TradeStatus.INVALIDATED

    def test_manage_active_trade_holds_leader_and_exits_dropped_or_cash(self) -> None:
        strategy = AnchorRUITradeStrategy()
        active_trade = _make_trade(
            symbol="KO", status="ACTIVE", signal_date="2025-12-31", current_size=100
        )
        month_switch_history = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.5, 60.25]
        )

        assert (
            strategy.manage_active_trade(
                active_trade, month_switch_history, latest_leaders={"KO", "PG"}
            )
            is None
        )

        exit_transition = strategy.manage_active_trade(
            active_trade, month_switch_history, latest_leaders=set()
        )
        assert exit_transition is not None
        assert exit_transition.updates["status"] == TradeStatus.CLOSED
        assert exit_transition.updates["exit_price"] == 60.25

    def test_entry_order_uses_full_slot_budget_floor_and_excludes_csv_export(
        self, tmp_path: Path
    ) -> None:
        strategy = AnchorRUITradeStrategy()
        trade = _make_trade(
            symbol="KO", signal_date="2026-01-30", market_regime="INVEST"
        )
        history = _make_history(["2026-01-30"], [60.0], [59.5])

        order = strategy.generate_orders(trade, history, budget=6666.67)

        assert order is not None
        assert order.entry is not None
        assert order.entry.type == "MKT"
        assert order.entry.time_in_force == "OPG"
        assert order.quantity == int(Decimal("6666.67") // Decimal("60.0"))
        assert order.quantity == 111

        assert Strategies.AnchorRUI not in _CSV_SUPPORTED_STRATEGIES
        exported_path = write_csv_orders_file(
            [(trade, order)],
            "2026-02-02",
            "DU123456",
            resolve_strategy_enum,
            output_directory=tmp_path,
        )
        assert exported_path is None
        assert list(tmp_path.glob("*.csv")) == []

    def test_sort_key_handles_corrupt_rank_and_volatility(self) -> None:
        from app.services.trade_manager.strategies.anchor_rui import (
            anchor_rui_created_trade_sort_key,
        )

        corrupt_trade = {
            "symbol": "BAD",
            "signal_context": json.dumps(
                {"rank": "not-an-int", "daily_volatility": "not-a-float"}
            ),
        }
        assert anchor_rui_created_trade_sort_key(corrupt_trade) == (
            10_000,
            float("inf"),
            "BAD",
        )

    def test_sort_key_orders_valid_ranks_volatilities_and_defaults(self) -> None:
        from app.services.trade_manager.strategies.anchor_rui import (
            anchor_rui_created_trade_sort_key,
        )

        trade_rank_2 = {
            "symbol": "MSFT",
            "signal_context": json.dumps({"rank": 2, "daily_volatility": 0.009}),
        }
        trade_rank_1_high_vol = {
            "symbol": "AAPL",
            "signal_context": json.dumps({"rank": 1, "daily_volatility": 0.012}),
        }
        trade_rank_1_low_vol = {
            "symbol": "KO",
            "signal_context": json.dumps({"rank": 1, "daily_volatility": 0.005}),
        }
        trade_missing = {"symbol": "Z", "signal_context": "{}"}

        assert anchor_rui_created_trade_sort_key(trade_rank_1_low_vol) == (
            1,
            0.005,
            "KO",
        )
        assert anchor_rui_created_trade_sort_key(trade_missing) == (
            10_000,
            float("inf"),
            "Z",
        )
        ordered = sorted(
            [trade_missing, trade_rank_2, trade_rank_1_high_vol, trade_rank_1_low_vol],
            key=anchor_rui_created_trade_sort_key,
        )
        assert [t["symbol"] for t in ordered] == ["KO", "AAPL", "MSFT", "Z"]

    def test_check_entry_guards_and_invalid_open(self) -> None:
        strategy = AnchorRUITradeStrategy()
        trade = _make_trade(
            symbol="KO", signal_date="2026-01-30", market_regime="INVEST"
        )
        history = _make_history(["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.5, 0.0])

        # Active symbol guard rejects duplicate
        dup_res = strategy.check_entry(
            trade, history.iloc[-1], history, active_symbols={"KO"}
        )
        assert dup_res is not None
        assert "Position already exists" in dup_res.reason

        # Invalid open price (0.0) returns None
        assert (
            strategy.check_entry(trade, history.iloc[-1], history, active_symbols=set())
            is None
        )

    def test_exit_and_entry_order_edge_cases(self) -> None:
        strategy = AnchorRUITradeStrategy()
        active_trade = _make_trade(
            symbol="KO",
            signal_date="2026-01-30",
            market_regime="INVEST",
            status=TradeStatus.ACTIVE,
        )
        active_trade["current_size"] = 10
        month_switch_history = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.5, 60.5]
        )
        same_month_history = _make_history(
            ["2026-01-29", "2026-01-30"], [60.0, 60.5], [59.5, 60.0]
        )

        # Not month switch -> no exit order
        assert (
            strategy.generate_orders(
                active_trade,
                same_month_history,
                budget=5000.0,
                created_symbols=set(),
                reference_date="2026-01-30",
            )
            is None
        )
        # Month switch order (history ends Jan 30, reference_date is Feb 2) -> MKT/OPG exit
        exit_order = strategy.generate_orders(
            active_trade,
            same_month_history,
            budget=5000.0,
            created_symbols={"PEP"},
            reference_date="2026-02-02",
        )
        assert exit_order is not None
        assert len(exit_order.exits) == 1
        assert exit_order.exits[0].type == "MKT"
        assert exit_order.exits[0].time_in_force == "OPG"
        assert exit_order.quantity == 10

        # Still in leaders -> no exit order
        assert (
            strategy.generate_orders(
                active_trade,
                same_month_history,
                budget=5000.0,
                created_symbols={"KO"},
                reference_date="2026-02-02",
            )
            is None
        )

        # Zero size -> no exit order
        active_trade["current_size"] = 0
        assert (
            strategy.generate_orders(
                active_trade,
                same_month_history,
                budget=5000.0,
                created_symbols=set(),
                reference_date="2026-02-02",
            )
            is None
        )

        # Entry order skipped in CASH regime, empty df, non-positive close, or tiny budget
        cash_trade = _make_trade(
            symbol="KO", signal_date="2026-01-30", market_regime="CASH"
        )
        assert (
            strategy.generate_orders(cash_trade, month_switch_history, budget=5000.0)
            is None
        )
        invest_trade = _make_trade(
            symbol="KO", signal_date="2026-01-30", market_regime="INVEST"
        )
        assert (
            strategy.generate_orders(invest_trade, pd.DataFrame(), budget=5000.0)
            is None
        )
        zero_close_df = _make_history(["2026-01-30"], [0.0], [0.0])
        assert (
            strategy.generate_orders(invest_trade, zero_close_df, budget=5000.0) is None
        )
        assert (
            strategy.generate_orders(invest_trade, month_switch_history, budget=10.0)
            is None
        )

        # Active trade with invalid open on month switch returns None
        bad_open_hist = _make_history(
            ["2026-01-30", "2026-02-02"], [60.0, 61.0], [59.5, 0.0]
        )
        assert (
            strategy.manage_active_trade(
                active_trade, bad_open_hist, latest_leaders=set()
            )
            is None
        )
