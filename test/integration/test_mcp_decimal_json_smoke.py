"""Integration smoke tests verifying MCP tools serialize Decimal values to valid JSON."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from flask import Flask

from app.mcp import create_mcp_server
from app.routes.mcp import mcp_bp


@pytest.fixture
def mcp_decimal_app(tmp_path: Path) -> Flask:
    """Builds a minimal Flask app with /mcp blueprint and real seeded SQLite DBs."""
    app = Flask(__name__)
    app.config["TESTING"] = True

    signals_db = str(tmp_path / "signals.db")
    stocks_db = str(tmp_path / "stocks.db")
    trading_db = str(tmp_path / "trading.db")

    with closing(sqlite3.connect(signals_db)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                strategy TEXT NOT NULL,
                status TEXT DEFAULT 'CREATED',
                initial_size REAL DEFAULT 0,
                current_size REAL DEFAULT 0,
                entry_price REAL,
                entry_date TIMESTAMP,
                current_price REAL,
                current_stop_loss REAL,
                current_target REAL,
                avg_exit_price REAL,
                realized_pnl REAL DEFAULT 0,
                exit_price REAL,
                exit_date TIMESTAMP,
                exit_reason TEXT,
                signal_context TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id INTEGER,
                event_type TEXT,
                old_value TEXT,
                new_value TEXT,
                reason TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            INSERT INTO trades (
                id, symbol, strategy, status, initial_size, current_size,
                entry_price, entry_date, current_price, current_stop_loss,
                current_target, realized_pnl, exit_price, exit_date, exit_reason, signal_context
            )
            VALUES
                (1, 'AAPL', 'dip_buyer', 'ACTIVE', 10, 10, 150.25, '2026-08-20', 155.75, 145.10, 165.50, 0.0, NULL, NULL, NULL, '{"date": "2026-08-20"}'),
                (2, 'MSFT', 'tgim', 'CLOSED', 5, 0, 300.15, '2026-08-10', 310.45, 290.00, 320.00, 51.50, 310.45, '2026-08-18', 'TARGET', '{"date": "2026-08-10"}')
            """
        )
        conn.execute(
            """
            INSERT INTO trade_logs (trade_id, event_type, old_value, new_value, reason)
            VALUES (1, 'ENTRY', '0', '10', 'Seeded active entry')
            """
        )

    with closing(sqlite3.connect(stocks_db)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE market_prices (
                symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL,
                volume INTEGER, provider TEXT, timeframe TEXT, updated_at TIMESTAMP,
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO market_prices (symbol, date, open, high, low, close, volume, provider, timeframe)
            VALUES ('AAPL', '2026-08-20', 150.0, 156.0, 149.5, 155.75, 1000000, 'yahoo', '1d'),
                   ('MSFT', '2026-08-18', 305.0, 311.0, 304.0, 310.45, 1200000, 'yahoo', '1d')
            """
        )

    with closing(sqlite3.connect(trading_db)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                trade_group_id TEXT NOT NULL,
                account_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT,
                quantity REAL,
                order_type TEXT,
                target_price REAL,
                strategy_name TEXT,
                status TEXT,
                transmitted_at TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE trades_settlement (
                account_id TEXT,
                trade_group_id TEXT,
                avg_entry_price REAL,
                avg_exit_price REAL,
                price_diff_slippage REAL,
                total_commissions REAL,
                net_pnl REAL,
                settled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (account_id, trade_group_id)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO orders (order_id, trade_group_id, account_id, symbol, action, quantity, order_type, target_price, strategy_name, status, transmitted_at)
            VALUES (101, '1_DipBuyer_AAPL', 'DU12345', 'AAPL', 'BUY', 10, 'LMT', 150.25, 'dip_buyer', 'Submitted', '2026-08-20 14:30:00')
            """
        )
        conn.execute(
            """
            INSERT INTO trades_settlement (account_id, trade_group_id, avg_entry_price, avg_exit_price, price_diff_slippage, total_commissions, net_pnl)
            VALUES ('DU12345', '2_TGIM_MSFT', 300.15, 310.45, 0.05, 2.15, 49.35)
            """
        )

    mock_config = MagicMock()
    mock_config.get_db_path.side_effect = lambda name: {
        "signals": signals_db,
        "stocks": stocks_db,
        "trading": trading_db,
    }[name]
    mock_config.app.security.whitelist = ["127.0.0.1"]
    mock_config.app.security.mode = "block"
    app.config["APP_CONFIG"] = mock_config
    app.extensions["mcp_server"] = create_mcp_server()
    app.register_blueprint(mcp_bp)
    return app


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("get_active_positions", {}),
        ("get_portfolio_summary", {}),
        ("get_trade_history", {"limit": 10}),
        ("get_trade_detail", {"trade_id": 1}),
        ("get_broker_active_orders", {}),
        ("get_broker_settlements", {"limit": 10}),
    ],
)
def test_mcp_decimal_tools_serialize_cleanly_over_jsonrpc(
    mcp_decimal_app: Flask,
    tool_name: str,
    arguments: dict[str, object],
) -> None:
    """Verifies all monetary MCP tools return valid JSON-RPC 2.0 responses without Decimal errors."""
    client = mcp_decimal_app.test_client()
    response = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )
    assert response.status_code == 200, response.get_data(as_text=True)
    payload = response.get_json()
    assert payload is not None
    assert "error" not in payload, (
        f"Unexpected JSON-RPC error for {tool_name}: {payload}"
    )
    result = payload["result"]
    assert result.get("isError") is not True, f"Tool {tool_name} failed: {result}"

    # Verify content text itself is valid JSON
    text_chunks = [
        item["text"]
        for item in result.get("content", [])
        if isinstance(item, dict) and "text" in item
    ]
    assert text_chunks
    parsed = json.loads(text_chunks[0])
    assert parsed is not None
