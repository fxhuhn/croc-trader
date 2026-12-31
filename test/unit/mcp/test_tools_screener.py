"""Unit tests for MCP screener and webhook inspection tools."""

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from flask import Flask

from app.mcp.tools.screener import (
    get_screener_candidates,
    get_strategy_regime,
    get_turnover_candidates,
    get_webhook_signals,
)


@pytest.fixture
def screener_app(tmp_path: Path) -> Flask:
    """Configures test Flask app fixture with screener mock data."""
    app = Flask(__name__)
    app.config["TESTING"] = True

    signals_db = str(tmp_path / "signals.db")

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
            CREATE TABLE croc (
                symbol TEXT NOT NULL,
                timeframe TEXT,
                signal TEXT,
                timestamp TEXT,
                exchange TEXT,
                data TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(symbol, timeframe, signal, timestamp)
            )
            """
        )
        # Insert sample candidate in trades
        conn.execute(
            """
            INSERT INTO trades (id, symbol, strategy, status, entry_price, signal_context)
            VALUES (10, 'NVDA', 'dip_buyer', 'CREATED', 120.0, '{"date": "2026-08-28", "setup_score": 85.0}'),
                   (11, 'AMD', 'turnover_timing', 'CREATED', 140.0, '{"date": "2026-08-28", "setup_turnover_sma": 1000000.0}')
            """
        )
        # Insert sample webhook in croc
        conn.execute(
            """
            INSERT INTO croc (symbol, timeframe, signal, timestamp, exchange, data)
            VALUES ('TSLA', '1D', 'BUY', '2026-08-28T10:00:00', 'NASDAQ', '{"rsi": 28.5}')
            """
        )

    mock_config = MagicMock()
    mock_config.get_db_path.side_effect = lambda name: signals_db
    app.config["APP_CONFIG"] = mock_config

    return app


def test_get_screener_candidates(screener_app: Flask) -> None:
    """Verifies get_screener_candidates returns candidate setups."""
    with screener_app.app_context():
        candidates = get_screener_candidates(strategy="dip_buyer")
        assert len(candidates) >= 1
        nvda = next(c for c in candidates if c["symbol"] == "NVDA")
        assert nvda["strategy"] == "dip_buyer"


def test_get_turnover_candidates(screener_app: Flask) -> None:
    """Verifies get_turnover_candidates aggregates and returns candidates."""
    with screener_app.app_context():
        candidates = get_turnover_candidates()
        assert len(candidates) >= 1
        amd = next(c for c in candidates if c["symbol"] == "AMD")
        assert amd["dollar_volume"] == 1000000.0


def test_get_webhook_signals(screener_app: Flask) -> None:
    """Verifies get_webhook_signals returns records from croc table."""
    with screener_app.app_context():
        signals = get_webhook_signals()
        assert len(signals) >= 1
        tsla = next(s for s in signals if s["symbol"] == "TSLA")
        assert tsla["signal"] == "BUY"
        assert isinstance(tsla["data"], dict)
        assert tsla["data"]["rsi"] == 28.5


def test_get_strategy_regime(screener_app: Flask) -> None:
    """Verifies get_strategy_regime delegates to public get_regime_status."""
    with screener_app.app_context():
        # Test unknown strategy error handling
        result = get_strategy_regime("unknown_strategy")
        assert result["status"] == "error"

        # Test with mock screener engine exposing public get_regime_status contract
        mock_engine = MagicMock()
        mock_strategy = MagicMock(
            spec=[
                "get_regime_status",
                "latest_qualifying_setups",
                "analyze_single_symbol",
            ]
        )
        mock_strategy.get_regime_status.return_value = {
            "calendar": {
                "trading_day_of_month": 16,
                "bars_left": 4,
                "is_window_active": True,
                "next_active_day": 15,
                "gate_passed": True,
            },
            "macro_regime": {
                "benchmarks": {"SPY_MTD": 1.0, "TLT_MTD": 2.0},
                "condition": "TLT_MTD > SPY_MTD",
                "is_defensive": True,
                "gate_passed": True,
            },
            "portfolio": {"max_positions": 5, "available_slots": 3},
            "summary": {
                "overall_signal_ready": True,
                "blocking_reason": "Ready",
            },
        }
        mock_strategy.latest_qualifying_setups = {"NVDA"}
        mock_strategy.analyze_single_symbol.return_value = {
            "symbol": "NVDA",
            "all_technical_filters_pass": True,
        }
        mock_engine.get_strategy.return_value = mock_strategy
        screener_app.extensions["screener_engine"] = mock_engine

        regime = get_strategy_regime("wounded_bull_sprint", include_candidates=True)
        assert regime["status"] == "success"
        assert regime["calendar"]["trading_day_of_month"] == 16
        assert regime["calendar"]["is_window_active"] is True
        assert regime["macro_regime"]["is_defensive"] is True
        assert regime["summary"]["overall_signal_ready"] is True
        assert len(regime["pre_qualified_candidates"]) == 1
        mock_strategy.get_regime_status.assert_called_once()


def test_get_strategy_regime_anchor_rui(screener_app: Flask) -> None:
    """Verifies get_strategy_regime delegates to AnchorRUI.get_regime_status."""
    with screener_app.app_context():
        mock_engine = MagicMock()
        mock_strategy = MagicMock(spec=["get_regime_status"])
        mock_strategy.get_regime_status.return_value = {
            "triggered": True,
            "is_rebalance_day": False,
            "market_regime": "INVEST",
            "spy_close": 740.23,
            "spy_sma_200": 732.85,
            "leaders": [{"rank": 1, "symbol": "KO"}],
            "rebalance": {
                "active_symbols": [],
                "entries": ["KO"],
                "exits": [],
                "kept": [],
            },
        }
        mock_engine.get_strategy.return_value = mock_strategy
        screener_app.extensions["screener_engine"] = mock_engine

        regime = get_strategy_regime("anchor_rui")
        assert regime["status"] == "success"
        assert regime["strategy"] == "anchor_rui"
        assert regime["market_regime"] == "INVEST"
        assert regime["leaders"] == [{"rank": 1, "symbol": "KO"}]
        assert regime["rebalance"]["entries"] == ["KO"]
        mock_strategy.get_regime_status.assert_called_once()


def test_get_strategy_regime_ndx_momentum_with_date_override(
    screener_app: Flask,
) -> None:
    """Verifies get_strategy_regime delegates NDX Momentum dry-check with analysis_date."""
    import datetime

    with screener_app.app_context():
        mock_engine = MagicMock()
        mock_strategy = MagicMock(spec=["get_regime_status"])
        mock_strategy.get_regime_status.return_value = {
            "triggered": True,
            "is_rebalance_day": False,
            "regime": {"bull": False, "combined_regime": "BEAR"},
            "top_leaders": ["MRNA", "PANW"],
            "leaders": [{"rank": 1, "symbol": "MRNA", "momentum_score": 986.27}],
            "rebalance": {
                "active_symbols": ["MRNA", "MU"],
                "kept": ["MRNA"],
                "exits": ["MU"],
                "entries": [],
                "blocked_entries": ["PANW"],
                "open_slots": 4,
            },
        }
        mock_engine.get_strategy.return_value = mock_strategy
        screener_app.extensions["screener_engine"] = mock_engine

        regime = get_strategy_regime("ndx_momentum", analysis_date="2026-12-24")
        assert regime["status"] == "success"
        assert regime["strategy"] == "ndx_momentum"
        assert regime["as_of_market_date"] == "2026-12-24"
        assert regime["top_leaders"] == ["MRNA", "PANW"]
        assert regime["rebalance"]["exits"] == ["MU"]
        call_kwargs = mock_strategy.get_regime_status.call_args.kwargs
        assert call_kwargs["as_of_market_date"] == datetime.date(2026, 12, 24)

        invalid = get_strategy_regime("ndx_momentum", analysis_date="bad-date")
        assert invalid["status"] == "error"
