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
