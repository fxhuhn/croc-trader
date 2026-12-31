"""Unit tests for MCP operational trigger and action tools."""

from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from app.mcp.tools.actions import (
    trigger_eod_pipeline,
    trigger_market_sync,
    trigger_order_generation,
    trigger_screener,
    trigger_single_symbol_debug,
    trigger_strategy_backfill,
    trigger_symbol_universe_refresh,
)


@pytest.fixture
def actions_app() -> Flask:
    """Configures test Flask app fixture with mock services."""
    app = Flask(__name__)
    app.config["TESTING"] = True

    mock_config = MagicMock()
    mock_config.get_path.side_effect = lambda name: f"/mock/path/{name}.db"
    mock_config.get_db_path.side_effect = lambda name: f"/mock/path/{name}.db"
    app.config["APP_CONFIG"] = mock_config

    return app


def test_trigger_screener_success(actions_app: Flask) -> None:
    """Verifies trigger_screener invokes screener_engine.run_all."""
    mock_engine = MagicMock()
    mock_engine.run_all.return_value = {"dip_buyer": 3}
    actions_app.extensions["screener_engine"] = mock_engine

    with actions_app.app_context():
        res = trigger_screener(strategy_name="dip_buyer", lookback_days=0)
        assert res["status"] == "success"
        assert res["hits_per_strategy"] == {"dip_buyer": 3}
        mock_engine.run_all.assert_called_once_with(days=0, strategy_filter="dip_buyer")


def test_trigger_single_symbol_debug(actions_app: Flask) -> None:
    """Verifies trigger_single_symbol_debug calls analyze_single_symbol on the strategy."""
    mock_strategy = MagicMock()
    mock_strategy.analyze_single_symbol.return_value = {
        "symbol": "AAPL",
        "passed": True,
    }
    mock_engine = MagicMock()
    mock_engine.get_strategy.return_value = mock_strategy
    actions_app.extensions["screener_engine"] = mock_engine

    with actions_app.app_context():
        res = trigger_single_symbol_debug(strategy_name="dip_buyer", symbol="AAPL")
        assert res["status"] == "success"
        assert res["analysis"]["passed"] is True


def test_trigger_order_generation(actions_app: Flask) -> None:
    """Verifies trigger_order_generation invokes trade_manager.generate_daily_orders."""
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.return_value = "/data/orders/orders_2026_08_28.csv"
    actions_app.extensions["trade_manager"] = mock_tm

    with actions_app.app_context():
        res = trigger_order_generation()
        assert res["status"] == "success"
        assert res["orders_generated"] is True
        assert "orders_2026_08_28.csv" in res["order_file"]


@patch("app.mcp.tools.actions.run_daily_eod_pipeline")
def test_trigger_eod_pipeline(mock_run_pipeline: MagicMock, actions_app: Flask) -> None:
    """Verifies trigger_eod_pipeline invokes the EOD orchestrator."""
    mock_run_pipeline.return_value = {"status": "completed", "orders": 2}

    with actions_app.app_context():
        res = trigger_eod_pipeline()
        assert res["status"] == "success"
        assert res["pipeline_summary"]["status"] == "completed"


@patch("app.mcp.tools.actions.run_strategy_backfill")
def test_trigger_strategy_backfill(
    mock_backfill: MagicMock, actions_app: Flask
) -> None:
    """Verifies trigger_strategy_backfill executes strategy backfill engine."""
    mock_backfill.return_value = {"total_trades": 15, "win_rate": 0.65}

    with actions_app.app_context():
        res = trigger_strategy_backfill(
            strategy_name="tgim",
            start_date="2025-01-01",
            budget=10000.0,
        )
        assert res["status"] == "success"
        assert res["result"]["win_rate"] == 0.65


@patch("app.mcp.tools.actions.run_symbol_universe_update")
def test_trigger_symbol_universe_refresh(
    mock_update: MagicMock, actions_app: Flask
) -> None:
    """Verifies trigger_symbol_universe_refresh invokes run_symbol_universe_update."""
    mock_update.return_value = {
        "status": "success",
        "changed": True,
        "diffs": {"sp_500": {"added": ["TWLO"], "removed": [], "total": 503}},
    }

    with actions_app.app_context():
        res = trigger_symbol_universe_refresh(force=True)
        assert res["status"] == "success"
        assert res["changed"] is True
        assert res["diffs"]["sp_500"]["added"] == ["TWLO"]
        mock_update.assert_called_once_with(actions_app, force=True)


@patch("app.mcp.tools.actions.run_market_data_update")
@patch("app.mcp.tools.actions.Thread")
def test_trigger_market_sync_accepted_and_validation(
    mock_thread_cls: MagicMock,
    mock_run_update: MagicMock,
    actions_app: Flask,
) -> None:
    """Verifies trigger_market_sync validates provider, uses lock, and starts sync thread."""
    from pathlib import Path

    from app.routes.api import _market_sync_lock

    def _run_immediately(target: object, daemon: bool = True) -> MagicMock:
        assert callable(target)
        assert daemon is True
        mock_thread = MagicMock()
        mock_thread.start.side_effect = target
        return mock_thread

    mock_thread_cls.side_effect = _run_immediately

    with actions_app.app_context():
        invalid = trigger_market_sync(provider_mode="invalid")
        assert invalid["status"] == "error"

        accepted = trigger_market_sync(full_reload=True, provider_mode="yahoo")
        assert accepted == {
            "status": "accepted",
            "message": "Market sync started",
            "full_reload": True,
            "provider_mode": "yahoo",
        }
        mock_run_update.assert_called_once_with(
            Path("/mock/path/stocks.db"),
            telegram_bot=None,
            full_reload=True,
            provider_mode="yahoo",
        )
        assert not _market_sync_lock.locked()

        assert _market_sync_lock.acquire(blocking=False)
        try:
            conflict = trigger_market_sync(full_reload=True, provider_mode="yahoo")
            assert conflict["status"] == "conflict"
        finally:
            _market_sync_lock.release()


def test_mcp_actions_error_and_missing_dependency_paths(actions_app: Flask) -> None:
    """Covers missing extensions, unknown strategies, multi-symbol debug, and exception fallbacks."""
    with actions_app.app_context():
        # Missing ScreenerEngine / TradeManager
        assert trigger_screener()["status"] == "error"
        assert trigger_order_generation()["status"] == "error"

        # Unknown strategy and missing engine for single-symbol debug
        assert (
            trigger_single_symbol_debug("nonexistent_strat", "AAPL")["status"]
            == "error"
        )
        assert trigger_single_symbol_debug("dip_buyer", "AAPL")["status"] == "error"

        # Strategy missing in engine & missing analyze_single_symbol
        mock_engine = MagicMock()
        mock_engine.get_strategy.return_value = None
        actions_app.extensions["screener_engine"] = mock_engine
        assert trigger_single_symbol_debug("dip_buyer", "AAPL")["status"] == "error"

        mock_engine.get_strategy.return_value = object()
        assert trigger_single_symbol_debug("dip_buyer", "AAPL")["status"] == "error"

        # Multi-symbol comma-separated debug & exception path
        mock_strat = MagicMock()
        mock_strat.analyze_single_symbol.side_effect = lambda sym: {"symbol": sym}
        mock_engine.get_strategy.return_value = mock_strat
        multi = trigger_single_symbol_debug("dip_buyer", "aapl, msft")
        assert multi == {
            "status": "success",
            "analysis": [{"symbol": "AAPL"}, {"symbol": "MSFT"}],
        }

        mock_engine.run_all.side_effect = RuntimeError("screener boom")
        assert trigger_screener()["status"] == "error"

        mock_strat.analyze_single_symbol.side_effect = RuntimeError("debug boom")
        assert trigger_single_symbol_debug("dip_buyer", "AAPL")["status"] == "error"

        # TradeManager returns None (no orders) & raises error
        mock_tm = MagicMock()
        mock_tm.generate_daily_orders.return_value = None
        actions_app.extensions["trade_manager"] = mock_tm
        no_orders = trigger_order_generation()
        assert no_orders["status"] == "success"
        assert no_orders["orders_generated"] is False

        mock_tm.generate_daily_orders.side_effect = RuntimeError("order boom")
        assert trigger_order_generation()["status"] == "error"

        # Backfill missing APP_CONFIG & exception
        actions_app.config["APP_CONFIG"] = None
        assert trigger_strategy_backfill("tgim")["status"] == "error"

    with (
        actions_app.app_context(),
        patch(
            "app.mcp.tools.actions.run_daily_eod_pipeline",
            side_effect=RuntimeError("pipeline boom"),
        ),
        patch(
            "app.mcp.tools.actions.run_symbol_universe_update",
            side_effect=RuntimeError("universe boom"),
        ),
    ):
        assert trigger_eod_pipeline()["status"] == "error"
        assert trigger_symbol_universe_refresh()["status"] == "error"
