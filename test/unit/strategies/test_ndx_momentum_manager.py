# filename: test_ndx_momentum_manager.py
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.database.repositories.trade import TradeRepository
from app.services.screener.strategies.ndx_momentum import (
    NDXMomentumConfiguration,
    RegimeFilterMode,
)
from app.services.trade_manager.strategies.ndx_momentum import NDXMomentumTradeStrategy
from app.types import TradeStatus


@pytest.fixture
def mock_trade_repo() -> MagicMock:
    return MagicMock(spec=TradeRepository)


@pytest.fixture
def strategy() -> NDXMomentumTradeStrategy:
    return NDXMomentumTradeStrategy()


def test_check_entry_bull_regime(strategy, mock_trade_repo):
    """Tests entry when regime is BULL and at least one day has passed."""
    signal_date = pd.Timestamp("2026-01-30")
    trade = {
        "id": "N1",
        "symbol": "AAPL",
        "strategy": "ndx_momentum",
        "signal_context": (
            '{"qqq_regime": "BULL", "breadth_regime": "BULL", "regime": "BULL", "date": "2026-01-30"}'
        ),
    }
    # Signal Friday (30th) -> Candle Monday (Feb 2nd)
    candle = pd.Series(
        {"open": 100.0, "date": pd.Timestamp("2026-02-02")},
        name=pd.Timestamp("2026-02-02"),
    )
    history = pd.DataFrame(
        [
            {"date": signal_date, "open": 99.0, "close": 100.0},
            {"date": pd.Timestamp("2026-02-02"), "open": 100.0, "close": 101.0},
        ]
    )

    # Mock no active positions
    mock_trade_repo.get_by_status.return_value = []

    result = strategy.check_entry(trade, candle, history, mock_trade_repo)

    assert result is not None
    assert "FILLED" in result
    mock_trade_repo.update_trade.assert_called_once()
    assert mock_trade_repo.update_trade.call_args[0][1]["status"] == TradeStatus.ACTIVE


def test_check_entry_lookahead_rejection(strategy, mock_trade_repo):
    """Tests that entry is rejected on the same day as the signal."""
    signal_date = pd.Timestamp("2026-02-02")
    trade = {
        "id": "N1",
        "symbol": "AAPL",
        "strategy": "ndx_momentum",
        "signal_context": '{"qqq_regime": "BULL", "breadth_regime": "BULL", "date": "2026-02-02"}',
    }
    candle = pd.Series({"open": 100.0, "date": signal_date}, name=signal_date)
    history = pd.DataFrame([candle])

    result = strategy.check_entry(trade, candle, history, mock_trade_repo)

    assert result is None


def test_check_entry_bear_regime_rejection(strategy, mock_trade_repo):
    """Tests rejection when regime is not BULL."""
    trade = {
        "id": "N1",
        "signal_context": '{"qqq_regime": "BEAR", "regime": "BULL", "date": "2026-01-30"}',
    }
    candle = pd.Series(
        {"date": pd.Timestamp("2026-02-02")}, name=pd.Timestamp("2026-02-02")
    )
    history = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-01-30")},
            {"date": pd.Timestamp("2026-02-02")},
        ]
    )

    result = strategy.check_entry(trade, candle, history, mock_trade_repo)

    assert result is not None
    assert "Combined Regime" in result
    assert (
        mock_trade_repo.update_trade.call_args[0][1]["status"]
        == TradeStatus.INVALIDATED
    )


def test_manage_active_same_month_no_action(strategy, mock_trade_repo):
    """Tests that no rebalancing occurs mid-month."""
    trade = {"symbol": "AAPL"}
    # Feb 02 to Feb 03 (Same month)
    df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-02-02"), pd.Timestamp("2026-02-03")],
            "open": [100.0, 101.0],
        }
    )

    result = strategy.manage_active_trade(trade, df, mock_trade_repo)
    assert result is None


def test_manage_active_month_switch_dropped_symbol(strategy, mock_trade_repo):
    """Tests that a symbol is closed if it's no longer a leader on month switch."""
    trade = {"id": "N1", "symbol": "AAPL", "signal_context": '{"date": "2026-01-30"}'}
    # Jan 30 (Friday) -> Feb 02 (Monday)
    df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-30"), pd.Timestamp("2026-02-02")],
            "open": [100.0, 105.0],
        }
    )

    # Mock strategy trades: AAPL is from Jan, but new leaders are MSFT and GOOG from Feb 1st
    mock_trade_repo.get_all_by_strategy.return_value = [
        {"symbol": "AAPL", "signal_context": '{"date": "2026-01-30"}'},
        {"symbol": "MSFT", "signal_context": '{"date": "2026-02-01"}'},
        {"symbol": "GOOG", "signal_context": '{"date": "2026-02-01"}'},
    ]

    result = strategy.manage_active_trade(trade, df, mock_trade_repo)

    assert result is not None
    assert "REBALANCE_EXIT" in result
    assert mock_trade_repo.update_trade.call_args[0][1]["exit_price"] == 105.0


def test_manage_active_month_switch_keep_leader(strategy, mock_trade_repo):
    """Tests that a symbol is KEPT if it remains a leader across months."""
    trade = {"id": "N1", "symbol": "AAPL", "signal_context": '{"date": "2026-01-30"}'}
    # Jan 30 (Friday) -> Feb 02 (Monday)
    df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-30"), pd.Timestamp("2026-02-02")],
            "open": [100.0, 105.0],
        }
    )

    # Mock strategy trades: AAPL is from Jan, but ALSO a leader in Feb
    mock_trade_repo.get_all_by_strategy.return_value = [
        {"symbol": "AAPL", "signal_context": '{"date": "2026-01-30"}'},  # Old
        {
            "symbol": "AAPL",
            "signal_context": '{"date": "2026-02-01"}',
        },  # New leader entry
        {
            "symbol": "MSFT",
            "signal_context": '{"date": "2026-02-01"}',
        },  # New leader entry
    ]

    result = strategy.manage_active_trade(trade, df, mock_trade_repo)

    assert result is None  # Should NOT exit


def test_generate_orders(strategy, mock_trade_repo):
    """Tests order generation for rebalance."""
    trade = {
        "symbol": "AAPL",
        "budget": 2000.0,
        "signal_context": '{"qqq_regime": "BULL", "breadth_regime": "BULL"}',
    }
    df = pd.DataFrame({"close": [100.0]})

    orders = strategy.generate_orders(trade, df, 2000.0, mock_trade_repo)

    assert orders is not None
    assert orders.quantity == 20
    assert orders.entry.type == "MKT"
    assert orders.entry.time_in_force == "OPG"


@pytest.mark.parametrize(
    ("regime_mode", "signal_context", "expected_order"),
    [
        ("qqq_only", '{"qqq_regime": "BULL", "breadth_regime": "BEAR"}', True),
        ("qqq_only", '{"qqq_regime": "BEAR", "breadth_regime": "BULL"}', False),
        ("qqq_only", None, False),
        ("qqq_only", "{}", False),
        ("breadth_only", '{"qqq_regime": "BEAR", "breadth_regime": "BULL"}', True),
        ("breadth_only", '{"qqq_regime": "BULL", "breadth_regime": "BEAR"}', False),
        ("breadth_only", None, False),
        ("combined", '{"qqq_regime": "BULL", "breadth_regime": "BULL"}', True),
        ("combined", '{"qqq_regime": "BULL", "breadth_regime": "BEAR"}', False),
        ("combined", '{"qqq_regime": "BEAR", "breadth_regime": "BULL"}', False),
        ("combined", None, False),
        ("none", '{"qqq_regime": "BEAR", "breadth_regime": "BEAR"}', True),
        ("none", None, True),
    ],
)
def test_generate_entry_order_regime_gate(
    regime_mode: RegimeFilterMode,
    signal_context: str | None,
    expected_order: bool,
) -> None:
    """Verifies fail-closed regime gating in entry order generation across all modes."""
    configured_strategy = NDXMomentumTradeStrategy(
        configuration=NDXMomentumConfiguration(regime_mode=regime_mode)
    )
    trade: dict[str, object] = {
        "symbol": "AAPL",
        "status": TradeStatus.CREATED.value,
        "budget": 2000.0,
    }
    if signal_context is not None:
        trade["signal_context"] = signal_context
    price_history = pd.DataFrame({"close": [100.0]})

    order = configured_strategy.generate_orders(trade, price_history, 2000.0)

    if expected_order:
        assert order is not None
        assert order.quantity == 20
        assert order.entry is not None
        assert order.entry.type == "MKT"
        assert order.entry.time_in_force == "OPG"
    else:
        assert order is None


def test_generate_exit_order_ignores_bear_regime(strategy) -> None:
    """Verifies active positions still exit on month switch during BEAR regime."""
    trade = {
        "status": TradeStatus.ACTIVE.value,
        "symbol": "AAPL",
        "current_size": 50,
        "strategy": "ndx_momentum",
        "signal_context": '{"qqq_regime": "BEAR", "breadth_regime": "BEAR"}',
    }
    price_history = pd.DataFrame(
        {"date": [pd.Timestamp("2026-06-29"), pd.Timestamp("2026-06-30")]}
    )

    order = strategy.generate_orders(
        trade=trade,
        dataframe_history=price_history,
        budget=10000.0,
        created_symbols={"MSFT", "GOOG"},
        reference_date="2026-07-01",
    )

    assert order is not None
    assert order.mode == "Exit"
    assert order.quantity == 50
    assert order.exits[0].type == "MKT"
    assert order.exits[0].time_in_force == "OPG"


def test_generate_orders_exit_on_month_switch(strategy):
    """Tests that an exit order is generated on month switch if not in leaders."""
    trade = {
        "status": "ACTIVE",
        "symbol": "AAPL",
        "current_size": 50,
        "strategy": "ndx_momentum",
    }
    # History ends in June
    df = pd.DataFrame(
        {"date": [pd.Timestamp("2026-06-29"), pd.Timestamp("2026-06-30")]}
    )

    # Reference date is in July
    orders = strategy.generate_orders(
        trade=trade,
        dataframe_history=df,
        budget=10000.0,
        created_symbols={"MSFT", "GOOG"},  # AAPL is not in new leaders
        reference_date="2026-07-01",
    )

    assert orders is not None
    assert orders.symbol == "AAPL"
    assert orders.quantity == 50
    assert orders.mode == "Exit"
    assert orders.exits[0].action == "SELL"
    assert orders.exits[0].type == "MKT"
    assert orders.exits[0].time_in_force == "OPG"


def test_generate_orders_no_exit_same_month(strategy):
    """Tests that no exit order is generated when reference_date is in the same month."""
    trade = {
        "status": "ACTIVE",
        "symbol": "AAPL",
        "current_size": 50,
        "strategy": "ndx_momentum",
    }
    # History ends in June
    df = pd.DataFrame(
        {"date": [pd.Timestamp("2026-06-29"), pd.Timestamp("2026-06-30")]}
    )

    # Reference date is also in June
    orders = strategy.generate_orders(
        trade=trade,
        dataframe_history=df,
        budget=10000.0,
        created_symbols={"MSFT", "GOOG"},
        reference_date="2026-06-30",
    )

    assert orders is None


def test_check_entry_rejects_when_max_positions_reached_on_day_1(strategy) -> None:
    """Rejects entry on Day 1 when 5 NDX positions are already active."""
    signal_date = pd.Timestamp("2026-01-30")
    trade = {
        "id": "N6",
        "symbol": "NVDA",
        "strategy": "ndx_momentum",
        "signal_context": (
            '{"qqq_regime": "BULL", "breadth_regime": "BULL", "date": "2026-01-30"}'
        ),
    }
    candle = pd.Series(
        {"open": 100.0, "date": pd.Timestamp("2026-02-02")},
        name=pd.Timestamp("2026-02-02"),
    )
    history = pd.DataFrame(
        [
            {"date": signal_date, "open": 99.0, "close": 100.0},
            {"date": pd.Timestamp("2026-02-02"), "open": 100.0, "close": 101.0},
        ]
    )

    result = strategy.check_entry(
        trade,
        candle,
        history,
        active_symbols={"AAPL", "MSFT", "GOOG", "AMZN", "META"},
    )

    assert result is not None
    assert result.updates["status"] == TradeStatus.INVALIDATED
    assert "Max positions reached (5)" in result.reason


def test_check_entry_does_not_invalidate_for_capacity_on_signal_day_0(strategy) -> None:
    """Lookahead guard: capacity check must wait until Day 1 after exits settle."""
    signal_date = pd.Timestamp("2026-01-30")
    trade = {
        "id": "N6",
        "symbol": "NVDA",
        "strategy": "ndx_momentum",
        "signal_context": (
            '{"qqq_regime": "BULL", "breadth_regime": "BULL", "date": "2026-01-30"}'
        ),
    }
    candle = pd.Series({"open": 100.0, "date": signal_date}, name=signal_date)
    history = pd.DataFrame([candle])

    result = strategy.check_entry(
        trade,
        candle,
        history,
        active_symbols={"AAPL", "MSFT", "GOOG", "AMZN", "META"},
    )

    assert result is None


def test_ndx_created_trade_sort_key_orders_by_momentum_score_desc() -> None:
    """Orders CREATED NDX trades by momentum_score descending with symbol tie-breaker."""
    from app.services.trade_manager.strategies.ndx_momentum import (
        ndx_created_trade_sort_key,
    )

    trades = [
        {"symbol": "C", "signal_context": '{"momentum_score": 20.0}'},
        {"symbol": "B", "signal_context": '{"momentum_score": 50.0}'},
        {"symbol": "A", "signal_context": '{"momentum_score": 50.0}'},
        {"symbol": "D", "signal_context": "{}"},
    ]
    ordered = [t["symbol"] for t in sorted(trades, key=ndx_created_trade_sort_key)]
    assert ordered == ["A", "B", "C", "D"]


def test_manager_top6_hysteresis_keeps_rank6_and_blocks_new_entry(tmp_path) -> None:
    """Top-6 hold band: 5 active {A..E} with new Top 6 {A,B,C,D,F,E} -> 0 exits, 0 entries."""
    from app.const import Strategies
    from app.services.trade_manager.manager import TradeManager

    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        ibkr_account_id="DU12345",
    )
    active_trades = [
        {
            "id": i,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.ACTIVE.value,
            "current_size": 10,
            "signal_context": '{"date": "2025-12-31"}',
        }
        for i, sym in enumerate(["A", "B", "C", "D", "E"], start=1)
    ]
    top6_created = [
        {
            "id": 100 + idx,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.CREATED.value,
            "budget": 10000.0,
            "signal_context": (
                f'{{"date": "2026-01-30", "momentum_score": {score}, '
                '"qqq_regime": "BULL", "breadth_regime": "BULL"}'
            ),
        }
        for idx, (sym, score) in enumerate(
            [("A", 90), ("B", 80), ("C", 70), ("D", 60), ("F", 55), ("E", 50)]
        )
    ]

    history_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-29"), pd.Timestamp("2026-01-30")],
            "close": [100.0, 100.0],
        }
    )
    manager.trade_repository = MagicMock()
    manager.trade_repository.get_all_by_strategy.return_value = top6_created
    manager.market_repository = MagicMock()
    manager.market_repository.get_symbol_history_raw.return_value = history_df

    exit_orders, active_by_strat = manager._collect_exit_orders_for_active_trades(
        active_trades,
        created_symbols={t["symbol"] for t in top6_created},
        reference_date="2026-02-02",
    )
    assert exit_orders == []

    entry_orders = manager._collect_entry_orders_for_created_trades(
        top6_created,
        created_symbols={t["symbol"] for t in top6_created},
        active_symbols_by_strategy=active_by_strat,
        reference_date="2026-02-02",
        exiting_symbols_by_strategy={},
    )
    assert entry_orders == []


def test_manager_replaces_dropped_rank7_with_highest_scored_candidate_only(
    tmp_path,
) -> None:
    """When E drops out of Top 6, exit E and enter only F (higher score than G) -> max 5."""
    from app.const import Strategies
    from app.services.trade_manager.manager import TradeManager

    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        ibkr_account_id="DU12345",
    )
    active_trades = [
        {
            "id": i,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.ACTIVE.value,
            "current_size": 10,
            "signal_context": '{"date": "2025-12-31"}',
        }
        for i, sym in enumerate(["A", "B", "C", "D", "E"], start=1)
    ]
    # Intentionally unsorted CREATED list: G before F to verify score sorting
    top6_created = [
        {
            "id": 200 + idx,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.CREATED.value,
            "budget": 10000.0,
            "signal_context": (
                f'{{"date": "2026-01-30", "momentum_score": {score}, '
                '"qqq_regime": "BULL", "breadth_regime": "BULL"}'
            ),
        }
        for idx, (sym, score) in enumerate(
            [("G", 52), ("D", 50), ("F", 65), ("C", 70), ("B", 80), ("A", 90)]
        )
    ]

    history_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-29"), pd.Timestamp("2026-01-30")],
            "close": [100.0, 100.0],
        }
    )
    manager.trade_repository = MagicMock()
    manager.trade_repository.get_all_by_strategy.return_value = top6_created
    manager.market_repository = MagicMock()
    manager.market_repository.get_symbol_history_raw.return_value = history_df

    exit_orders, active_by_strat = manager._collect_exit_orders_for_active_trades(
        active_trades,
        created_symbols={t["symbol"] for t in top6_created},
        reference_date="2026-02-02",
    )
    assert [order.symbol for _, order in exit_orders] == ["E"]

    entry_orders = manager._collect_entry_orders_for_created_trades(
        top6_created,
        created_symbols={t["symbol"] for t in top6_created},
        active_symbols_by_strategy=active_by_strat,
        reference_date="2026-02-02",
        exiting_symbols_by_strategy={Strategies.NDXMomentum: {"E"}},
    )
    assert [order.symbol for _, order in entry_orders] == ["F"]


def test_manager_bear_regime_exits_dropped_symbol_and_opens_no_replacement(
    tmp_path,
) -> None:
    """In BEAR breadth regime, dropped symbol E exits, Top-6 active remain, 0 new entries."""
    from app.const import Strategies
    from app.services.trade_manager.manager import TradeManager

    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        ibkr_account_id="DU12345",
    )
    active_trades = [
        {
            "id": i,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.ACTIVE.value,
            "current_size": 10,
            "signal_context": '{"date": "2025-12-31"}',
        }
        for i, sym in enumerate(["A", "B", "C", "D", "E"], start=1)
    ]
    top6_created = [
        {
            "id": 300 + idx,
            "symbol": sym,
            "strategy": Strategies.NDXMomentum.value,
            "status": TradeStatus.CREATED.value,
            "budget": 10000.0,
            "signal_context": (
                f'{{"date": "2026-01-30", "momentum_score": {score}, '
                '"qqq_regime": "BULL", "breadth_regime": "BEAR"}'
            ),
        }
        for idx, (sym, score) in enumerate(
            [("A", 90), ("B", 80), ("C", 70), ("F", 65), ("G", 55), ("D", 50)]
        )
    ]

    history_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-29"), pd.Timestamp("2026-01-30")],
            "close": [100.0, 100.0],
        }
    )
    manager.trade_repository = MagicMock()
    manager.trade_repository.get_all_by_strategy.return_value = top6_created
    manager.market_repository = MagicMock()
    manager.market_repository.get_symbol_history_raw.return_value = history_df

    exit_orders, active_by_strat = manager._collect_exit_orders_for_active_trades(
        active_trades,
        created_symbols={t["symbol"] for t in top6_created},
        reference_date="2026-02-02",
    )
    assert [order.symbol for _, order in exit_orders] == ["E"]

    entry_orders = manager._collect_entry_orders_for_created_trades(
        top6_created,
        created_symbols={t["symbol"] for t in top6_created},
        active_symbols_by_strategy=active_by_strat,
        reference_date="2026-02-02",
        exiting_symbols_by_strategy={Strategies.NDXMomentum: {"E"}},
    )
    assert entry_orders == []


def test_ndx_created_trade_sort_key_exact_tuples_and_invalid_scores() -> None:
    """Verifies exact sort key tuples including negative, missing, and invalid scores."""
    from app.services.trade_manager.strategies.ndx_momentum import (
        ndx_created_trade_sort_key,
    )

    assert ndx_created_trade_sort_key(
        {"symbol": "AAPL", "signal_context": '{"momentum_score": 42.5}'}
    ) == (-42.5, "AAPL")
    assert ndx_created_trade_sort_key(
        {"symbol": "NEG", "signal_context": '{"momentum_score": -10.0}'}
    ) == (10.0, "NEG")
    assert ndx_created_trade_sort_key(
        {"symbol": "BAD", "signal_context": '{"momentum_score": "not-a-float"}'}
    ) == (float("inf"), "BAD")
    assert ndx_created_trade_sort_key({"signal_context": "{}"}) == (float("inf"), "")


def test_extract_latest_leaders_edge_cases() -> None:
    """Verifies leader extraction skips blank symbols, handles missing dates, and picks latest date."""
    from app.services.trade_manager.strategies.ndx_momentum import (
        NDXMomentumTradeStrategy,
    )

    assert NDXMomentumTradeStrategy.extract_latest_leaders([]) == set()

    trades: list[dict[str, object]] = [
        {"symbol": "", "signal_context": '{"date": "2026-03-01"}'},
        {"symbol": "OLD", "signal_context": '{"date": "2026-01-31"}'},
        {"symbol": "NO_DATE", "signal_context": "{}"},
        {"symbol": "NEW1", "signal_context": '{"date": "2026-02-28"}'},
        {"symbol": "NEW2", "signal_context": '{"date": "2026-02-28"}'},
        {"symbol": "STALE", "signal_context": '{"date": "2026-01-15"}'},
    ]
    assert NDXMomentumTradeStrategy.extract_latest_leaders(trades) == {"NEW1", "NEW2"}


def test_month_switch_order_and_year_rollover_edge_cases(strategy) -> None:
    """Verifies _is_month_switch_order empty/parse fallbacks and year-rollover detection."""
    assert strategy._is_month_switch_order(pd.DataFrame(), "2026-07-01") is False

    bad_history = pd.DataFrame({"date": ["not-a-date"]})
    assert strategy._is_month_switch_order(bad_history, "2026-07-01") is False

    # Same calendar month, different year -> True
    year_df = pd.DataFrame({"date": [pd.Timestamp("2025-06-30")]})
    assert strategy._is_month_switch_order(year_df, "2026-06-30") is True

    # Invalid reference_date falls back to candle-to-candle _is_month_switch
    switch_df = pd.DataFrame(
        {"date": [pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01")]}
    )
    assert strategy._is_month_switch_order(switch_df, "invalid-ref") is True

    # _is_month_switch detects same month across different years
    year_switch_df = pd.DataFrame(
        {"date": [pd.Timestamp("2025-06-30"), pd.Timestamp("2026-06-30")]}
    )
    assert strategy._is_month_switch(year_switch_df) is True
