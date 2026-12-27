"""Unit tests for BrokerRepository in app/database/repositories/broker.py."""

from decimal import Decimal
from pathlib import Path

import pytest

from app.database.repositories.broker import BrokerRepository, ExecutionRecord
from app.database.session import DatabaseSession


@pytest.fixture
def broker_session(tmp_path: Path) -> DatabaseSession:
    db_file = tmp_path / "test_trading.db"
    session = DatabaseSession(str(db_file))
    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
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
                quantity REAL NOT NULL,
                order_type TEXT NOT NULL,
                target_price REAL DEFAULT 0,
                tif TEXT,
                strategy_name TEXT NOT NULL,
                status TEXT NOT NULL,
                retry_count INTEGER DEFAULT 0,
                transmitted_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS executions (
                exec_id TEXT PRIMARY KEY,
                order_id INTEGER NOT NULL,
                price REAL NOT NULL,
                qty REAL NOT NULL,
                commission REAL,
                currency TEXT,
                executed_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades_settlement (
                account_id TEXT NOT NULL,
                trade_group_id TEXT PRIMARY KEY,
                avg_entry_price REAL NOT NULL,
                avg_exit_price REAL NOT NULL,
                price_diff_slippage REAL NOT NULL,
                total_commissions REAL NOT NULL,
                net_pnl REAL NOT NULL,
                settled_at TEXT NOT NULL
            )
            """
        )
    return session


def test_orders_queries(broker_session: DatabaseSession) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status, transmitted_at)
            VALUES (101, '101_TurnoverTiming_AAPL', 'U12345', 'AAPL', 'BUY', 10, 'LMT', 'TurnoverTiming', 'Submitted', '2026-08-01T10:00:00Z'),
                   (102, '102_DipBuyer_MSFT', 'U12345', 'MSFT', 'BUY', 5, 'LMT', 'DipBuyer', 'Filled', '2026-08-01T11:00:00Z'),
                   (103, '101_TurnoverTiming_AAPL', 'U12345', 'AAPL', 'SELL', 10, 'STP', 'TurnoverTiming', 'Error', '2026-08-01T10:05:00Z')
            """
        )

    all_orders = repo.get_all_orders()
    assert len(all_orders) == 3

    submitted = repo.get_orders_by_status("Submitted")
    assert len(submitted) == 1
    assert submitted[0]["order_id"] == 101

    group_orders = repo.get_orders_by_local_trade_id(101)
    assert len(group_orders) == 2


def test_executions_queries(broker_session: DatabaseSession) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (201, '201_TGIM_NVDA', 'U12345', 'NVDA', 'BUY', 20, 'LMT', 'TGIM', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES ('exec-1', 201, 120.5, 10, 1.0, '2026-08-02T14:30:00Z'),
                   ('exec-2', 201, 121.0, 10, 1.0, '2026-08-02T14:31:00Z')
            """
        )

    execs_order = repo.get_executions_for_order(201)
    assert len(execs_order) == 2

    execs_group = repo.get_executions_for_trade_group("201_TGIM_NVDA")
    assert len(execs_group) == 2
    assert execs_group[0]["symbol"] == "NVDA"
    assert execs_group[0]["strategy_name"] == "TGIM"


def test_settlements_query(broker_session: DatabaseSession) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO trades_settlement (account_id, trade_group_id, avg_entry_price, avg_exit_price, price_diff_slippage, total_commissions, net_pnl, settled_at)
            VALUES ('U12345', '301_TwoPercent_AMZN', 180.0, 190.0, 0.1, 2.0, 98.0, '2026-08-03T16:00:00Z')
            """
        )

    settlements = repo.get_settlements()
    assert len(settlements) == 1
    assert settlements[0]["trade_group_id"] == "301_TwoPercent_AMZN"
    assert settlements[0]["net_pnl"] == 98.0


def test_net_positions_by_symbol_and_active_positions(
    broker_session: DatabaseSession,
) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (401, '401_DipBuyer_AAPL', 'U12345', 'AAPL', 'BUY', 50, 'LMT', 'DipBuyer', 'Filled'),
                   (402, '401_DipBuyer_AAPL', 'U12345', 'AAPL', 'SELL', 20, 'LMT', 'DipBuyer', 'Filled'),
                   (403, '402_HoldTarget_GOOG', 'U12345', 'GOOG', 'BUY', 100, 'LMT', 'HoldTarget', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES ('exec-401', 401, 200.0, 50, 1.5, '2026-08-04T09:30:00Z'),
                   ('exec-402', 402, 210.0, 20, 1.5, '2026-08-04T15:30:00Z'),
                   ('exec-403', 403, 150.0, 100, 1.0, '2026-08-04T09:31:00Z')
            """
        )

    net_positions = repo.get_net_positions_by_symbol()
    assert "GOOG" not in net_positions
    assert net_positions["AAPL"] == 30.0

    active_positions = repo.get_active_positions()
    assert len(active_positions) == 1
    pos = active_positions[0]
    assert pos["symbol"] == "AAPL"
    assert pos["current_size"] == 30.0
    assert pos["entry_price"] == 200.0
    assert pos["current_price"] == 210.0
    assert pos["tws_status"] == "Filled"


def test_tws_status_and_helpers_edge_cases(broker_session: DatabaseSession) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (501, '501_TGIM_TSLA', 'U12345', 'TSLA', 'SELL', 10, 'LMT', 'TGIM', 'Error'),
                   (502, '501_TGIM_TSLA', 'U12345', 'TSLA', 'BUY', 10, 'LMT', 'TGIM', 'Submitted')
            """
        )

    tws_status, tws_orders = repo._determine_tws_status("501_TGIM_TSLA")
    assert tws_status == "Error"
    assert len(tws_orders) == 2

    # Sell-only execution to test _resolve_latest_entry_execution fallback
    sell_exec: ExecutionRecord = {
        "exec_id": "exec-501",
        "order_id": 501,
        "price": 250.0,
        "qty": 10.0,
        "commission": 0.0,
        "action": "SELL",
    }
    latest_buy = repo._resolve_latest_entry_execution([sell_exec])
    assert latest_buy == sell_exec

    # Price fallback with empty database row
    price_fallback = repo._resolve_latest_price_fallback("UNKNOWN", [sell_exec])
    assert price_fallback == 250.0

    price_fallback_empty = repo._resolve_latest_price_fallback("UNKNOWN", [])
    assert price_fallback_empty == 0.0


def test_determine_tws_status_presubmitted_and_submitted(
    broker_session: DatabaseSession,
) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (601, '601_DipBuyer_META', 'U12345', 'META', 'BUY', 10, 'LMT', 'DipBuyer', 'PreSubmitted'),
                   (602, '602_Turnover_AMD', 'U12345', 'AMD', 'BUY', 15, 'LMT', 'TurnoverTiming', 'Submitted')
            """
        )

    status_meta, orders_meta = repo._determine_tws_status("601_DipBuyer_META")
    assert status_meta == "PreSubmitted"
    assert len(orders_meta) == 1

    status_amd, orders_amd = repo._determine_tws_status("602_Turnover_AMD")
    assert status_amd == "Submitted"
    assert len(orders_amd) == 1


def test_get_active_positions_non_numeric_trade_group_id(
    broker_session: DatabaseSession,
) -> None:
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (701, 'custom_group_NFLX', 'U12345', 'NFLX', 'BUY', 5, 'LMT', 'TurnoverTiming', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES ('exec-701', 701, 600.0, 5, 1.0, '2026-08-05T10:00:00Z')
            """
        )

    active = repo.get_active_positions()
    assert len(active) == 1
    assert active[0]["id"] == 0
    assert active[0]["symbol"] == "NFLX"
    assert active[0]["entry_price"] == 600.0


def test_trade_group_prefix_matching(
    broker_session: DatabaseSession,
) -> None:
    """Verifies that _determine_tws_status and get_executions_for_trade_group match via prefix."""
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, strategy_name, status)
            VALUES (801, '1563_TurnoverTiming_0.5_MU', 'U12345', 'MU', 'BUY', 10, 'LMT', 'TurnoverTiming', 'Filled'),
                   (802, '1563_TurnoverTiming_0.5_MU_SL', 'U12345', 'MU', 'SELL', 10, 'STP', 'TurnoverTiming', 'Submitted'),
                   (803, '15630_DipBuyer_XYZ', 'U12345', 'XYZ', 'BUY', 20, 'LMT', 'DipBuyer', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES ('exec-801', 801, 100.0, 10, 1.0, '2026-08-06T10:00:00Z'),
                   ('exec-802', 802, 95.0, 10, 1.0, '2026-08-06T11:00:00Z'),
                   ('exec-803', 803, 50.0, 20, 1.0, '2026-08-06T12:00:00Z')
            """
        )

    status, orders = repo._determine_tws_status("1563_TurnoverTiming_0.5_MU")
    assert status == "Submitted"
    assert len(orders) == 2
    order_ids = {o["order_id"] for o in orders}
    assert order_ids == {801, 802}
    assert 803 not in order_ids

    executions = repo.get_executions_for_trade_group("1563_TurnoverTiming_0.5_MU")
    assert len(executions) == 2
    exec_ids = {e["exec_id"] for e in executions}
    assert exec_ids == {"exec-801", "exec-802"}


def test_get_account_metrics(broker_session: DatabaseSession) -> None:
    """Verifies that get_account_metrics returns None if table missing,

    and returns the latest record when table exists.
    """
    repo = BrokerRepository(broker_session)

    # 1. Table does not exist in standard broker_session fixture yet
    assert repo.get_account_metrics() is None

    # 2. Create account_metrics table
    with broker_session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE account_metrics (
                account_id TEXT PRIMARY KEY,
                net_liquidation REAL NOT NULL,
                total_cash_value REAL NOT NULL,
                available_funds REAL NOT NULL,
                maint_margin_req REAL NOT NULL,
                cushion_pct REAL NOT NULL,
                buying_power REAL NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    # Table is empty
    assert repo.get_account_metrics() is None

    # 3. Insert records
    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO account_metrics (account_id, net_liquidation, total_cash_value, available_funds, maint_margin_req, cushion_pct, buying_power, updated_at)
            VALUES ('U111', 50000.0, 10000.0, 30000.0, 15000.0, 70.0, 120000.0, '2026-09-30 08:00:00'),
                   ('U222', 86923.63, 14779.08, 56974.83, 26736.74, 69.24, 379832.17, '2026-10-01 09:00:00')
            """
        )

    latest = repo.get_account_metrics()
    assert latest is not None
    assert latest["account_id"] == "U222"
    assert latest["net_liquidation"] == Decimal("86923.63")
    assert latest["total_cash_value"] == Decimal("14779.08")
    assert latest["available_funds"] == Decimal("56974.83")
    assert latest["maint_margin_req"] == Decimal("26736.74")
    assert latest["cushion_pct"] == 69.24
    assert latest["buying_power"] == Decimal("379832.17")


def test_broker_repository_degrades_gracefully_when_tables_missing(
    tmp_path: Path,
) -> None:
    """Verifies BrokerRepository degrades gracefully when optional trading.db lacks tables."""
    empty_session = DatabaseSession(str(tmp_path / "missing_trading.db"))
    repo = BrokerRepository(empty_session)

    assert repo.get_all_orders() == []
    assert repo.get_account_metrics() is None


def test_get_active_positions_excludes_settled_groups_with_duplicate_sell_executions(
    broker_session: DatabaseSession,
) -> None:
    """Settled groups in trades_settlement must never appear as ghost short positions."""
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, trade_group_id, account_id, bracket_role, symbol,
                action, quantity, order_type, target_price, strategy_name, status
            ) VALUES
                (19501, '1950_TwoPercent_SXRV.DE', 'U12345', 'ENTRY', 'SXRV.DE', 'BUY', 5, 'LMT', 500.0, 'TwoPercent', 'Filled'),
                (19502, '1950_TwoPercent_SXRV.DE', 'U12345', 'EXIT',  'SXRV.DE', 'SELL', 5, 'MKT', NULL, 'TwoPercent', 'Filled'),
                (7681,  '768_TurnoverTiming_0.5_TSLA', 'U12345', 'ENTRY', 'TSLA', 'BUY', 1, 'LMT', 300.0, 'TurnoverTiming_0.5', 'Filled'),
                (7682,  '768_TurnoverTiming_0.5_TSLA', 'U12345', 'EXIT',  'TSLA', 'SELL', 1, 'MKT', NULL, 'TurnoverTiming_0.5', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES
                ('ex-sxrv-buy',   19501, 500.0, 5, 1.0, '2026-11-01T09:00:00Z'),
                ('ex-sxrv-sell1', 19502, 510.0, 5, 1.0, '2026-11-02T09:00:00Z'),
                ('ex-sxrv-sell2', 19502, 510.0, 5, 1.0, '2026-11-02T09:00:01Z'),
                ('ex-tsla-buy',   7681,  300.0, 1, 1.0, '2026-11-03T14:30:00Z'),
                ('ex-tsla-sell1', 7682,  305.0, 1, 1.0, '2026-11-04T14:30:00Z'),
                ('ex-tsla-sell2', 7682,  305.0, 1, 1.0, '2026-11-04T14:30:01Z')
            """
        )
        conn.execute(
            """
            INSERT INTO trades_settlement (
                account_id, trade_group_id, avg_entry_price, avg_exit_price,
                price_diff_slippage, total_commissions, net_pnl, settled_at
            ) VALUES
                ('U12345', '1950_TwoPercent_SXRV.DE', 500.0, 510.0, 0.0, 2.0, 48.0, '2026-11-02T22:00:00Z'),
                ('U12345', '768_TurnoverTiming_0.5_TSLA', 300.0, 305.0, 0.0, 2.0, 3.0, '2026-11-04T22:00:00Z')
            """
        )

    assert repo.get_active_positions() == []
    assert repo.get_net_positions_by_symbol() == {}


def test_get_active_positions_excludes_orphaned_exit_when_entry_cancelled(
    broker_session: DatabaseSession,
) -> None:
    """Orphaned EXIT executions whose ENTRY order was Cancelled must be excluded."""
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, trade_group_id, account_id, bracket_role, symbol,
                action, quantity, order_type, target_price, strategy_name, status
            ) VALUES
                (1505, '1505_BounceBandit_QQQ', 'U12345', 'ENTRY', 'MNQZ6', 'BUY', 1, 'LMT', 20000.0, 'BounceBandit', 'Cancelled'),
                (-6,   '1505_BounceBandit_QQQ', 'U12345', 'EXIT',  'MNQZ6', 'SELL', 1, 'MKT', NULL, 'BounceBandit', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES ('ex-orphan-exit', -6, 20100.0, 1, 0.5, '2026-11-05T15:00:00Z')
            """
        )

    assert repo.get_active_positions() == []
    assert repo.get_net_positions_by_symbol() == {}


def test_get_active_positions_keeps_open_long_and_short_per_trade_group(
    broker_session: DatabaseSession,
) -> None:
    """Unsettled open long and genuine short groups must remain visible without cross-group mixing."""
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, trade_group_id, account_id, bracket_role, symbol,
                action, quantity, order_type, target_price, strategy_name, status
            ) VALUES
                -- Regular open LONG
                (1001, '1001_NDXMomentum_AMD', 'U12345', 'ENTRY', 'AMD', 'BUY', 25, 'LMT', 140.0, 'NDXMomentum', 'Filled'),
                -- Genuine open SHORT
                (1002, '1002_IkarusFade_FISV', 'U12345', 'ENTRY', 'FISV', 'SELL', 10, 'LMT', 210.0, 'IkarusFade', 'Filled'),
                -- Settled older group on same symbol AMD (must not leak into open AMD group)
                (900,  '900_DipBuyer_AMD',     'U12345', 'ENTRY', 'AMD', 'BUY', 10, 'LMT', 100.0, 'DipBuyer', 'Filled'),
                (901,  '900_DipBuyer_AMD',     'U12345', 'EXIT',  'AMD', 'SELL', 10, 'MKT', NULL, 'DipBuyer', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES
                ('ex-amd-open',    1001, 140.0, 25, 1.0, '2026-12-10T14:30:00Z'),
                ('ex-fisv-short',  1002, 210.0, 10, 1.0, '2026-12-11T14:35:00Z'),
                ('ex-amd-old-buy', 900,  100.0, 10, 1.0, '2026-10-01T14:30:00Z'),
                ('ex-amd-old-s1',  901,  110.0, 10, 1.0, '2026-10-02T14:30:00Z'),
                ('ex-amd-old-s2',  901,  110.0, 10, 1.0, '2026-10-02T14:30:01Z')
            """
        )
        conn.execute(
            """
            INSERT INTO trades_settlement (
                account_id, trade_group_id, avg_entry_price, avg_exit_price,
                price_diff_slippage, total_commissions, net_pnl, settled_at
            ) VALUES
                ('U12345', '900_DipBuyer_AMD', 100.0, 110.0, 0.0, 2.0, 98.0, '2026-10-02T22:00:00Z')
            """
        )

    positions = {pos["trade_group_id"]: pos for pos in repo.get_active_positions()}
    assert set(positions.keys()) == {"1001_NDXMomentum_AMD", "1002_IkarusFade_FISV"}

    long_pos = positions["1001_NDXMomentum_AMD"]
    assert long_pos["symbol"] == "AMD"
    assert long_pos["strategy"] == "NDXMomentum"
    assert long_pos["side"] == "LONG"
    assert long_pos["current_size"] == 25.0
    assert long_pos["entry_price"] == Decimal("140.0")
    assert long_pos["entry_date"] == "2026-12-10"

    short_pos = positions["1002_IkarusFade_FISV"]
    assert short_pos["symbol"] == "FISV"
    assert short_pos["strategy"] == "IkarusFade"
    assert short_pos["side"] == "SHORT"
    assert short_pos["current_size"] == -10.0
    assert short_pos["entry_price"] == Decimal("210.0")
    assert short_pos["entry_date"] == "2026-12-11"

    assert repo.get_net_positions_by_symbol() == {"AMD": 25.0, "FISV": -10.0}


def test_get_active_positions_accounts_for_pending_flex_exits(
    broker_session: DatabaseSession,
) -> None:
    """Filled EXIT orders with target_price IS NULL and no execution row yet close open qty."""
    repo = BrokerRepository(broker_session)

    with broker_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, trade_group_id, account_id, bracket_role, symbol,
                action, quantity, order_type, target_price, strategy_name, status
            ) VALUES
                -- Fully closed via pending Flex exit (no execution row on EXIT yet)
                (2001, '2001_DipBuyer_INTC', 'U12345', 'ENTRY', 'INTC', 'BUY', 15, 'LMT', 25.0, 'DipBuyer', 'Filled'),
                (2002, '2001_DipBuyer_INTC', 'U12345', 'EXIT',  'INTC', 'SELL', 15, 'MKT', NULL, 'DipBuyer', 'Filled'),
                -- Partially closed via pending Flex exit
                (2003, '2003_NDXMomentum_MU', 'U12345', 'ENTRY', 'MU', 'BUY', 20, 'LMT', 100.0, 'NDXMomentum', 'Filled'),
                (2004, '2003_NDXMomentum_MU', 'U12345', 'EXIT',  'MU', 'SELL', 5, 'MKT', NULL, 'NDXMomentum', 'Filled')
            """
        )
        conn.execute(
            """
            INSERT INTO executions (exec_id, order_id, price, qty, commission, executed_at)
            VALUES
                ('ex-intc-buy', 2001, 25.0, 15, 1.0, '2026-12-12T14:30:00Z'),
                ('ex-mu-buy',   2003, 100.0, 20, 1.0, '2026-12-12T14:30:00Z')
            """
        )

    positions = repo.get_active_positions()
    assert len(positions) == 1
    assert positions[0]["trade_group_id"] == "2003_NDXMomentum_MU"
    assert positions[0]["current_size"] == 15.0
    assert repo.get_net_positions_by_symbol() == {"MU": 15.0}
