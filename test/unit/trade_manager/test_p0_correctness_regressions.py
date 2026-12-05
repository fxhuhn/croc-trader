"""Tier-1 regression tests for P0 TradeManager correctness fixes (TM-01..TM-07)."""

import datetime
import sqlite3
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.const import Strategies, TradeStatus
from app.database.repositories.broker import BrokerRepository
from app.database.repositories.market import MarketRepository
from app.database.session import DatabaseSession
from app.services.trade_manager.broker_view import (
    build_broker_active_trades,
    build_broker_summary,
)
from app.services.trade_manager.manager import TradeManager, TradeManagerDependencies
from app.services.trade_manager.reality_check import (
    compute_broker_cost_breakdown,
    match_closed_history,
)
from app.services.trade_manager.strategies.bounce_bandit import (
    calculate_bounce_bandit_targets,
    calculate_required_rsi_exit,
    calculate_required_sma_exit,
)
from app.services.trade_manager.strategies.turnover_timing import (
    TurnoverTimingStrategy,
    calculate_consecutive_green_candles,
)
from app.services.trade_manager.strategies.two_percent_strategy import (
    TwoPercentStrategy,
)


class _FixedHolidayChecker:
    """Deterministic holiday checker stub for calendar boundary tests."""

    def __init__(self, holidays: set[datetime.date]) -> None:
        self._holidays = holidays

    def is_holiday(self, check_date: datetime.date) -> bool:
        return check_date in self._holidays


@pytest.mark.tier1
def test_get_ndx_momentum_leaders_fails_closed_on_sqlite_error(tmp_path: Path) -> None:
    """TM-01: Database errors loading NDX leaders must raise RuntimeError, not return empty set."""
    mock_trade_repo = MagicMock()
    mock_trade_repo.session = MagicMock()
    mock_trade_repo.get_all_by_strategy.side_effect = sqlite3.OperationalError(
        "database is locked"
    )
    mock_provider = MagicMock()
    mock_provider.session = MagicMock()

    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        dependencies=TradeManagerDependencies(
            market_data_provider=mock_provider,
            trade_repository=mock_trade_repo,
        ),
    )

    with pytest.raises(RuntimeError, match="NDX momentum leaders"):
        manager._get_ndx_momentum_leaders()


@pytest.mark.tier1
def test_execute_immediate_loss_sets_current_size_to_zero() -> None:
    """TM-02: CLOSED trade after immediate stop-loss must leave zero open size."""
    strategy = TwoPercentStrategy()
    trade = {
        "id": 1,
        "symbol": "AAPL",
        "entry_price": 150.0,
        "current_stop_loss": 140.0,
        "initial_size": 10,
        "current_size": 10,
    }

    transition = strategy._execute_immediate_loss(
        trade,  # type: ignore[arg-type]
        fill_price=150.0,
        reason="Gap Down",
        stop_loss=140.0,
        date_string="2026-07-20",
    )

    assert transition.updates["status"] == TradeStatus.CLOSED
    assert transition.updates["current_size"] == 0
    assert transition.updates["initial_size"] == 10


@pytest.mark.tier1
def test_broker_cost_breakdown_does_not_mix_usd_commissions_into_eur_all_in() -> None:
    """TM-03: USD settlement commissions must not be added to EUR secondary PnL."""
    rows = [
        {
            "category": "DIVIDEND",
            "is_trade_level": 1,
            "item_count": 2,
            "total_amount": 100.0,
        }
    ]
    breakdown = compute_broker_cost_breakdown(
        rows,
        commissions_amount=Decimal("25.00"),
        commissions_count=3,
        commissions_currency="$",
    )

    assert breakdown.total_secondary_pnl == Decimal("100.00")
    assert breakdown.total_all_in_costs == Decimal("100.00")


@pytest.mark.tier1
def test_history_total_slippage_accumulates_adverse_entry_and_exit() -> None:
    """TM-04: Adverse entry (+0.50) and adverse exit (-0.20) on 10 shares must total +$7.00 cost."""
    signals_closed = [
        {
            "id": 42,
            "symbol": "AAPL",
            "strategy": Strategies.DipBuyer.value,
            "initial_size": 10,
            "entry_price": 100.00,
            "exit_price": 110.00,
            "realized_pnl": 100.00,
            "exit_date": "2026-09-10",
        }
    ]
    broker_settlements = [
        {
            "trade_group_id": "42_DipBuyer_AAPL",
            "symbol": "AAPL",
            "quantity": 10,
            "avg_entry_price": 100.50,
            "avg_exit_price": 109.80,
            "net_pnl": 91.00,
            "total_commissions": 2.00,
            "settled_at": "2026-09-10",
            "executions": [],
        }
    ]

    matched = match_closed_history(signals_closed, broker_settlements)
    assert len(matched) == 1
    assert matched[0].entry_slippage == Decimal("0.50")
    assert matched[0].exit_slippage == Decimal("-0.20")
    assert matched[0].total_slippage == Decimal("7.00")


@pytest.mark.tier1
def test_build_broker_active_trades_short_equity_pnl_percentage() -> None:
    """TM-04: Profitable short equity position must report positive pnl_percentage."""
    broker_repo = MagicMock()
    broker_repo.get_active_positions.return_value = [
        {
            "symbol": "SPY",
            "strategy": "DipBuyer",
            "entry_price": 100.0,
            "current_price": 90.0,
            "current_size": -10,
            "entry_date": "2026-09-01",
        }
    ]
    market_repo = MagicMock()
    market_repo.get_latest_price.return_value = 90.0

    positions = build_broker_active_trades(broker_repo, market_repo)
    assert len(positions) == 1
    assert positions[0]["unrealized_pnl"] == 100.0
    assert positions[0]["pnl_percentage"] == pytest.approx(10.0)


@pytest.mark.tier1
def test_two_percent_zero_entry_price_does_not_trigger_target_hit() -> None:
    """TM-05: Zero entry_price must not trigger a false TARGET_HIT on positive high."""
    strategy = TwoPercentStrategy()
    trade = {
        "id": 1,
        "symbol": "SPY",
        "entry_price": 0.0,
        "entry_date": "2026-07-20",
        "current_size": 10,
    }
    history = pd.DataFrame(
        [
            {
                "date": "2026-07-21",
                "open": 100.0,
                "high": 105.0,
                "low": 99.0,
                "close": 102.0,
            }
        ]
    )

    assert strategy.manage_active_trade(trade, history) is None  # type: ignore[arg-type]


@pytest.mark.tier1
def test_bounce_bandit_boundary_guards_prevent_crash_and_nan() -> None:
    """TM-05: Empty/short series and invalid windows must return safe defaults, not raise or NaN."""
    empty = pd.Series(dtype=float)
    short = pd.Series([100.0, 101.0])

    assert calculate_required_sma_exit(empty, exit_sma_length=8) == 0.0
    assert calculate_required_sma_exit(short, exit_sma_length=1) == 0.0
    assert calculate_required_rsi_exit(empty, rsi_window=2) == 0.0
    assert calculate_required_rsi_exit(short, rsi_window=0) == 0.0
    assert calculate_bounce_bandit_targets(short, exit_sma_length=8) == {}


@pytest.mark.tier1
def test_turnover_timing_invalid_start_date_does_not_crash() -> None:
    """TM-05: Invalid start_date in green candle count must degrade gracefully instead of raising."""
    history = pd.DataFrame([{"date": "2026-07-20", "open": 10.0, "close": 11.0}])
    assert calculate_consecutive_green_candles(history, start_date="not-a-date") == 1


@pytest.mark.tier1
def test_time_stop_exit_order_skips_thursday_holiday_to_friday() -> None:
    """TM-07: On Wednesday before a Thursday holiday (Thanksgiving), next trading day is Friday -> MOC."""
    thanksgiving = datetime.date(2026, 11, 26)
    checker = _FixedHolidayChecker({thanksgiving})
    strategy = TurnoverTimingStrategy(holiday_checker=checker)
    trade = {"id": 1, "symbol": "AAPL", "current_size": 10}
    wednesday_history = pd.DataFrame(
        [
            {
                "date": "2026-11-25",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
            }
        ]
    )

    order = strategy._generate_time_stop_exit_order(
        trade,  # type: ignore[arg-type]
        wednesday_history,
        checker,
    )
    assert order is not None
    assert order.exits[0].type == "MOC"


@pytest.mark.tier1
def test_build_broker_summary_covers_all_active_strategies() -> None:
    """P1a Option A: build_broker_summary dynamically includes newer strategies like TGIM and WBS."""
    broker_repo = MagicMock()
    broker_repo.get_settlements.return_value = [
        {
            "trade_group_id": "10_TGIM_MES",
            "net_pnl": 120.0,
            "price_diff_slippage": 0.25,
            "total_commissions": 1.5,
        },
        {
            "trade_group_id": "11_WoundedBullSprint_AAPL",
            "net_pnl": -40.0,
            "price_diff_slippage": 0.1,
            "total_commissions": 1.0,
        },
    ]

    summary = build_broker_summary(broker_repo)
    assert summary["TGIM"]["pnl"] == 120.0
    assert summary["WoundedBullSprint"]["pnl"] == -40.0
    assert summary["all"]["pnl"] == 80.0


@pytest.mark.tier1
def test_market_repository_get_latest_prices_batch(tmp_path: Path) -> None:
    """P2: get_latest_prices_batch returns latest daily close per symbol respecting provider priority."""
    session = DatabaseSession(str(tmp_path / "stocks.db"))
    market_repo = MarketRepository(session)
    market_repo.init_schema()
    with session.connect() as connection:
        connection.executemany(
            """
            INSERT INTO market_prices (symbol, date, timeframe, provider, open, high, low, close, volume)
            VALUES (?, ?, '1D', ?, 100.0, 105.0, 95.0, ?, 1000)
            """,
            [
                ("AAPL", "2026-09-01", "yahoo", 150.0),
                ("AAPL", "2026-09-02", "yahoo", 155.0),
                ("AAPL", "2026-09-02", "tradingview", 156.5),
                ("MSFT", "2026-09-01", "yahoo", 410.0),
            ],
        )

    prices = market_repo.get_latest_prices_batch(["AAPL", "MSFT", "MISSING"])
    assert prices == {"AAPL": 156.5, "MSFT": 410.0}
    assert market_repo.get_latest_prices_batch([]) == {}


@pytest.mark.tier1
def test_broker_repository_batch_executions_and_latest_strategies(
    tmp_path: Path,
) -> None:
    """P2: BrokerRepository batch methods fetch executions and latest non-excluded strategies."""
    session = DatabaseSession(str(tmp_path / "trading.db"))
    with session.connect() as connection:
        connection.executescript(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                trade_group_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                strategy_name TEXT,
                action TEXT,
                bracket_role TEXT,
                order_type TEXT,
                target_price REAL
            );
            CREATE TABLE executions (
                exec_id TEXT PRIMARY KEY,
                order_id INTEGER NOT NULL,
                price REAL NOT NULL,
                qty REAL NOT NULL,
                executed_at TEXT
            );
            INSERT INTO orders VALUES
                (1, '10_DipBuyer_AAPL', 'AAPL', 'DipBuyer', 'BUY', 'ENTRY', 'LMT', 100.0),
                (2, '20_TGIM_MES', 'MES', 'TGIM', 'BUY', 'ENTRY', 'LOC', 5000.0),
                (3, '30_HoldTarget_AAPL', 'AAPL', 'HoldTarget', 'BUY', 'ENTRY', 'STP', 105.0);
            INSERT INTO executions VALUES
                ('e1', 1, 100.0, 10, '2026-09-01T10:00:00'),
                ('e2', 2, 5000.0, 1, '2026-09-02T15:59:00'),
                ('e3', 3, 105.0, 5, '2026-09-03T10:00:00');
            """
        )

    broker_repo = BrokerRepository(session)
    grouped = broker_repo.get_executions_for_trade_groups(
        ["10_DipBuyer_AAPL", "20_TGIM_MES", "99_Unknown_XYZ"]
    )
    assert len(grouped["10_DipBuyer_AAPL"]) == 1
    assert len(grouped["20_TGIM_MES"]) == 1
    assert grouped["99_Unknown_XYZ"] == []

    strategies_map = broker_repo.get_latest_strategy_for_symbols(["AAPL", "MES", "XYZ"])
    assert strategies_map == {"AAPL": "DipBuyer", "MES": "TGIM"}


@pytest.mark.tier1
def test_dip_buyer_exit_order_uses_current_size_over_initial_size() -> None:
    """Regression W6c_tm_strats-01: Active DipBuyer exit must sell current_size, not initial_size."""
    from app.services.trade_manager.strategies.dip_buyer import DipBuyerStrategy

    strategy = DipBuyerStrategy()
    trade = {
        "id": 77,
        "symbol": "AAPL",
        "status": "ACTIVE",
        "strategy": Strategies.DipBuyer.value,
        "initial_size": 10,
        "current_size": 4,
        "entry_price": 100.0,
        "entry_date": "2026-08-03",
        "current_target": 105.0,
        "signal_context": "{}",
    }
    history = pd.DataFrame(
        [
            {
                "date": "2026-08-03",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
            },
            {
                "date": "2026-08-04",
                "open": 101.0,
                "high": 103.0,
                "low": 100.0,
                "close": 102.0,
            },
        ]
    )

    order = strategy.generate_orders(trade, history, budget=10000.0)  # type: ignore[arg-type]
    assert order is not None
    assert order.quantity == 4
    assert all(leg.quantity == 4 for leg in order.exits)


@pytest.mark.tier1
@pytest.mark.parametrize("bad_open", [0.0, -5.0, float("nan"), float("inf")])
def test_ndx_momentum_check_entry_rejects_invalid_fill_price(bad_open: float) -> None:
    """Regression W6c_tm_strats-03: Non-finite or <=0 open price must not activate trade."""
    from app.services.trade_manager.strategies.ndx_momentum import (
        NDXMomentumTradeStrategy,
    )

    strategy = NDXMomentumTradeStrategy()
    signal_date = pd.Timestamp("2026-01-30")
    trade = {
        "id": "N9",
        "symbol": "NVDA",
        "strategy": Strategies.NDXMomentum.value,
        "signal_context": (
            '{"qqq_regime": "BULL", "breadth_regime": "BULL", "date": "2026-01-30"}'
        ),
    }
    candle = pd.Series(
        {"open": bad_open, "date": pd.Timestamp("2026-02-02")},
        name=pd.Timestamp("2026-02-02"),
    )
    history = pd.DataFrame(
        [
            {"date": signal_date, "open": 99.0, "close": 100.0},
            {"date": pd.Timestamp("2026-02-02"), "open": bad_open, "close": 101.0},
        ]
    )

    result = strategy.check_entry(trade, candle, history, active_symbols=set())  # type: ignore[arg-type]
    assert result is None


@pytest.mark.tier1
def test_trade_manager_forwards_caller_wbs_cache_without_instance_state(
    tmp_path: Path,
) -> None:
    """Regression W6a_tm_core-02: _process_active_trade must forward caller wbs_setups_cache."""
    import datetime
    from unittest.mock import patch

    from app.services.trade_manager.manager import (
        TradeManager,
        TradeManagerDependencies,
    )

    trade_repo = MagicMock()
    manager = TradeManager(
        tmp_path / "signals.db",
        tmp_path / "stocks.db",
        dependencies=TradeManagerDependencies(trade_repository=trade_repo),
    )

    assert not hasattr(manager, "_wbs_run_cache")

    caller_cache: dict[datetime.date, set[str]] = {datetime.date(2026, 8, 3): {"AAPL"}}
    history = pd.DataFrame(
        [
            {
                "date": "2026-08-03",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
            },
            {
                "date": "2026-08-04",
                "open": 101.0,
                "high": 103.0,
                "low": 100.0,
                "close": 102.0,
            },
        ]
    )
    trade = {
        "id": 99,
        "symbol": "AAPL",
        "strategy": Strategies.WoundedBullSprint.value,
        "status": "ACTIVE",
        "entry_date": "2026-08-01",
        "entry_price": 100.0,
        "current_size": 10,
        "signal_context": "{}",
    }
    mock_strategy = MagicMock()
    mock_strategy.manage_active_trade.return_value = None

    with (
        patch.object(manager, "_get_strategy", return_value=mock_strategy),
        patch.object(manager, "_load_trade_history", return_value=history),
        patch.object(
            manager, "_get_daily_updates_for_strategy", return_value={}
        ) as mock_daily,
    ):
        manager._process_active_trade(trade, wbs_setups_cache=caller_cache)

    mock_daily.assert_called_once()
    assert mock_daily.call_args[0][3] is caller_cache


@pytest.mark.tier1
def test_view_service_active_pnl_and_invested_use_current_size() -> None:
    """Regression W6b_tm_views_abstract-09: Active unrealized PnL and invested use current_size."""
    from app.services.trade_manager.view_service import TradeViewService

    trade_repo = MagicMock()
    market_repo = MagicMock()
    market_repo.get_batch_history_raw.return_value = pd.DataFrame()
    service = TradeViewService(trade_repo, market_repo)

    active_trade = {
        "id": 101,
        "symbol": "AAPL",
        "strategy": Strategies.DipBuyer.value,
        "status": "ACTIVE",
        "initial_size": 10.0,
        "current_size": 4.0,
        "entry_price": 100.0,
        "current_price": 110.0,
        "realized_pnl": 0.0,
        "signal_context": "{}",
    }
    prices = {
        "entry": 100.0,
        "current": 110.0,
        "exit": 0.0,
        "initial_size": 10.0,
        "current_size": 4.0,
    }
    metrics = service._compute_view_pnl_data(active_trade, {}, prices)
    assert metrics["unrealized_pnl"] == pytest.approx(40.0)

    active_view = dict(active_trade)
    active_view["unrealized_pnl"] = metrics["unrealized_pnl"]
    summary = service.get_portfolio_summary([active_view], closed_trades=[])  # type: ignore[list-item]
    assert summary["invested"] == pytest.approx(400.0)


@pytest.mark.tier1
def test_broker_view_aggregate_strategy_metrics_handles_corrupt_values() -> None:
    """Regression W6b_tm_views_abstract-03: Corrupt numeric fields must not raise InvalidOperation."""
    from app.services.trade_manager.broker_view import _aggregate_strategy_metrics

    corrupt_positions = [
        {
            "symbol": "AAPL",
            "strategy": "DipBuyer",
            "current_size": "not_a_number",
            "entry_price": "100.0",
            "current_price": "105.0",
        },
        {
            "symbol": "MSFT",
            "strategy": "DipBuyer",
            "current_size": "10",
            "entry_price": "bad_price",
            "current_price": "bad_price",
        },
    ]
    agg = _aggregate_strategy_metrics(corrupt_positions)
    assert agg.counts["DipBuyer"] == 2
    assert agg.totals["DipBuyer"] == Decimal("0.00")


@pytest.mark.tier1
def test_broker_view_reconciliation_detects_short_ghost_and_orphan_positions() -> None:
    """Regression W6b_tm_views_abstract-02: Negative broker positions must be flagged as ghosts."""
    from app.services.trade_manager.broker_view import (
        build_reconciliation_discrepancies,
    )

    trade_repo = MagicMock()
    trade_repo.get_by_status.side_effect = [
        [],  # ACTIVE
        [{"symbol": "SPY", "status": "CLOSED", "strategy": "DipBuyer"}],  # CLOSED
    ]
    broker_repo = MagicMock()
    broker_repo.get_net_positions_by_symbol.return_value = {
        "SPY": -10.0,  # Closed locally, short at broker -> ghost
        "QQQ": -5.0,  # Not in local DB, short at broker -> orphan ghost
    }
    broker_repo.get_latest_strategy_for_symbols.return_value = {"QQQ": "DipBuyer"}

    discrepancies = build_reconciliation_discrepancies(
        trade_repo, broker_repo, lambda t: str(t.get("strategy", ""))
    )
    flagged_symbols = {d["symbol"] for d in discrepancies}
    assert flagged_symbols == {"SPY", "QQQ"}
    assert all(d["discrepancy_type"] == "GHOST_POSITION" for d in discrepancies)


@pytest.mark.tier1
def test_broker_view_short_equity_valuation_reports_positive_invested_basis() -> None:
    """Regression W6b_tm_views_abstract-02: Short equity invested basis must be positive."""
    from app.services.trade_manager.broker_view import _compute_position_valuation

    val = _compute_position_valuation(
        symbol="SPY",
        raw_strategy="DipBuyer",
        size=Decimal("-10"),
        entry_price=Decimal("100.00"),
        current_price=Decimal("90.00"),
    )
    assert val.invested == Decimal("1000.00")
    assert val.unrealized_pnl == Decimal("100.00")
    assert val.pnl_percentage == pytest.approx(10.0)
