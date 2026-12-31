"""Phase 2 tests for Short position support in BrokerRepository, BrokerView, and RealityCheck."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

from app.const import Strategies, TradeStatus
from app.database.repositories.broker import (
    BrokerRepository,
    ExecutionRecord,
    SettlementRecord,
)
from app.database.session import DatabaseSession
from app.services.trade_manager.broker_view import (
    _check_local_trade_discrepancy,
    _compute_position_valuation,
    _enrich_single_settlement,
    map_strategy_filter_key,
)
from app.services.trade_manager.reality_check_core.matching import (
    match_active_positions,
    match_closed_history,
)


def _create_trading_db(db_path: Path) -> None:
    """Creates a minimal trading.db schema for BrokerRepository Short tests."""
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                perm_id INTEGER,
                parent_id INTEGER,
                trade_group_id TEXT NOT NULL,
                account_id TEXT NOT NULL,
                bracket_role TEXT,
                symbol TEXT NOT NULL,
                sec_type TEXT,
                exchange TEXT,
                action TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                order_type TEXT NOT NULL,
                target_price REAL,
                tif TEXT,
                strategy_name TEXT,
                status TEXT NOT NULL,
                retry_count INTEGER DEFAULT 0,
                transmitted_at TEXT
            );
            CREATE TABLE executions (
                exec_id TEXT PRIMARY KEY,
                order_id INTEGER NOT NULL,
                price REAL NOT NULL,
                qty REAL NOT NULL,
                commission REAL,
                currency TEXT,
                executed_at TEXT
            );
            CREATE TABLE trades_settlement (
                account_id TEXT NOT NULL,
                trade_group_id TEXT NOT NULL,
                avg_entry_price REAL NOT NULL,
                avg_exit_price REAL NOT NULL,
                price_diff_slippage REAL NOT NULL,
                total_commissions REAL NOT NULL,
                net_pnl REAL NOT NULL,
                settled_at TEXT NOT NULL,
                PRIMARY KEY (account_id, trade_group_id)
            );
            """
        )
        # Open short position: SELL 50 @ 100.00 on 2026-06-01, partial BUY cover 10 @ 95.00 on 2026-06-02
        connection.execute(
            """
            INSERT INTO orders (
                order_id, trade_group_id, account_id, bracket_role, symbol,
                sec_type, exchange, action, quantity, order_type, target_price,
                tif, strategy_name, status, transmitted_at
            ) VALUES
            (1, '77_IkarusFade_NOW', 'DU1', 'ENTRY', 'NOW', 'STK', 'SMART', 'SELL', 50, 'LMT', 100.0, 'DAY', 'IkarusFade', 'Filled', '2026-06-01T14:35:00'),
            (2, '77_IkarusFade_NOW', 'DU1', 'EXIT',  'NOW', 'STK', 'SMART', 'BUY',  10, 'MKT', NULL,  'OPG', 'IkarusFade', 'Filled', '2026-06-02T13:30:00')
            """
        )
        connection.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, currency, executed_at)
            VALUES
            ('ex1', 1, 100.00, 50, 1.0, 'USD', '2026-06-01T14:35:00'),
            ('ex2', 2,  95.00, 10, 1.0, 'USD', '2026-06-02T13:30:00')
            """
        )
        connection.commit()


def test_broker_repository_detects_active_short_position_and_entry_vwap(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "trading.db"
    _create_trading_db(db_path)

    repository = BrokerRepository(DatabaseSession(str(db_path)))
    positions = repository.get_active_positions()

    assert len(positions) == 1
    short_pos = positions[0]
    assert short_pos["symbol"] == "NOW"
    assert short_pos["side"] == "SHORT"
    assert short_pos["current_size"] == pytest.approx(-40.0)
    assert short_pos["entry_price"] == Decimal("100")
    assert short_pos["entry_date"] == "2026-06-01"


def test_broker_view_valuation_and_settlement_for_short_equity() -> None:
    valuation = _compute_position_valuation(
        symbol="NOW",
        raw_strategy="IkarusFade",
        size=Decimal("-50"),
        entry_price=Decimal("100.00"),
        current_price=Decimal("90.00"),
    )
    assert valuation.invested == Decimal("5000.00")
    assert valuation.market_value == Decimal("4500.00")
    assert valuation.notional == Decimal("4500.00")
    assert valuation.unrealized_pnl == Decimal("500.00")
    assert valuation.pnl_percentage == pytest.approx(10.0)

    assert map_strategy_filter_key("ikarus_fade") == "IkarusFade"

    settlement: SettlementRecord = {
        "account_id": "DU1",
        "trade_group_id": "77_IkarusFade_NOW",
        "avg_entry_price": Decimal("100.00"),
        "avg_exit_price": Decimal("90.00"),
        "price_diff_slippage": Decimal("0.20"),
        "total_commissions": Decimal("2.00"),
        "net_pnl": Decimal("498.00"),
        "settled_at": "2026-06-03",
    }
    executions: list[ExecutionRecord] = [
        {
            "exec_id": "e1",
            "order_id": 1,
            "price": Decimal("100.00"),
            "qty": 50.0,
            "commission": Decimal("1.00"),
            "action": "SELL",
            "bracket_role": "ENTRY",
            "executed_at": "2026-06-01T14:35:00",
        },
        {
            "exec_id": "e2",
            "order_id": 2,
            "price": Decimal("90.00"),
            "qty": 50.0,
            "commission": Decimal("1.00"),
            "action": "BUY",
            "bracket_role": "EXIT",
            "executed_at": "2026-06-03T13:30:00",
        },
    ]
    _enrich_single_settlement(settlement, executions)
    assert settlement["quantity"] == 50
    assert settlement["pnl_percentage"] == pytest.approx(10.0)
    assert settlement["strategy_filter"] == "IkarusFade"


def test_broker_discrepancy_detects_short_direction_mismatch() -> None:
    local_short_trade: dict[str, object] = {
        "symbol": "NOW",
        "status": TradeStatus.ACTIVE,
        "strategy": Strategies.IkarusFade,
        "current_size": 50,
        "signal_context": json.dumps({"direction": "short"}),
    }

    # Matching short position in TWS -> no discrepancy
    assert (
        _check_local_trade_discrepancy(
            "NOW",
            [local_short_trade],
            {"NOW": -50.0},
            lambda trade: str(trade["strategy"]),
        )
        is None
    )

    # Opposite direction in TWS (+50 instead of -50) -> DIRECTION_MISMATCH
    mismatch = _check_local_trade_discrepancy(
        "NOW",
        [local_short_trade],
        {"NOW": 50.0},
        lambda trade: str(trade["strategy"]),
    )
    assert mismatch is not None
    assert mismatch["discrepancy_type"] == "DIRECTION_MISMATCH"


def test_reality_check_short_active_and_closed_slippage_and_pnl() -> None:
    # Active short: backtest entry 100, broker sold worse @ 99 (+1 adverse entry slippage), current 90
    bt_active = [
        {
            "id": 77,
            "symbol": "NOW",
            "strategy": Strategies.IkarusFade,
            "entry_date": "2026-06-01",
            "entry_price": 100.0,
            "current_price": 90.0,
            "current_size": 50,
            "signal_context": json.dumps({"direction": "short"}),
        }
    ]
    broker_active = [
        {
            "id": 77,
            "trade_group_id": "77_IkarusFade_NOW",
            "symbol": "NOW",
            "strategy": "IkarusFade",
            "strategy_filter": "IkarusFade",
            "entry_date": "2026-06-01",
            "entry_price": Decimal("99.00"),
            "current_size": -50.0,
            "side": "SHORT",
            "unrealized_pnl": Decimal("450.00"),
        }
    ]
    matched_active = match_active_positions(bt_active, broker_active)
    assert len(matched_active) == 1
    pos = matched_active[0]
    assert pos.has_quantity_diff is False
    assert pos.open_pnl_bt == Decimal("500.00")
    assert pos.entry_slippage == Decimal("1.00")  # adverse (+1.00)
    assert pos.slippage_cost == Decimal("50.00")
    assert pos.pnl_percentage == pytest.approx(450.0 / 4950.0 * 100.0)

    # Closed short: bt entry 100 / broker 99 (adverse +1), bt exit 90 / broker 92 (adverse -2)
    # total adverse slippage = (1 - (-2)) * 50 = +150.00
    bt_closed = [
        {
            "id": 77,
            "symbol": "NOW",
            "strategy": Strategies.IkarusFade,
            "entry_price": 100.0,
            "exit_price": 90.0,
            "initial_size": 50,
            "realized_pnl": 500.0,
            "exit_date": "2026-06-03",
            "signal_context": json.dumps({"direction": "short"}),
        }
    ]
    settlements = [
        {
            "trade_group_id": "77_IkarusFade_NOW",
            "symbol": "NOW",
            "strategy_name": "IkarusFade",
            "strategy_filter": "IkarusFade",
            "avg_entry_price": Decimal("99.00"),
            "avg_exit_price": Decimal("92.00"),
            "quantity": 50,
            "net_pnl": Decimal("348.00"),
            "total_commissions": Decimal("2.00"),
            "settled_at": "2026-06-03",
        }
    ]
    matched_history = match_closed_history(bt_closed, settlements)
    assert len(matched_history) == 1
    hist = matched_history[0]
    assert hist.entry_slippage == Decimal("1.00")
    assert hist.exit_slippage == Decimal("-2.00")
    assert hist.total_slippage == Decimal("150.00")
    assert hist.has_quantity_diff is False
