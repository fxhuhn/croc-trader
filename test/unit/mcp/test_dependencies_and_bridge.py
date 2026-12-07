"""Unit tests for AP-08 MCP dependencies, sync bridge, WBS regime status, and TV base."""

import datetime
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from app.mcp.dependencies import (
    build_mcp_error,
    get_database_path,
    get_screener_view_service,
    get_signal_repository,
    get_trade_view_service,
)
from app.mcp.sync_bridge import invoke_mcp_coroutine
from app.mcp.tools.screener import _resolve_regime_dates
from app.services.market.futures_provider import FuturesDataProvider
from app.services.market.tv_provider import TradingViewClientBase
from app.services.screener.strategies.wounded_bull_sprint import (
    WoundedBullSprintParameters,
    WoundedBullSprintStrategy,
)


def test_build_mcp_error_default_and_custom_code() -> None:
    """Verifies uniform MCP error payload generation."""
    assert build_mcp_error("boom") == {"status": "error", "error": "boom"}
    assert build_mcp_error("denied", code="forbidden") == {
        "status": "forbidden",
        "error": "denied",
    }


def test_mcp_dependencies_delegate_in_app_context(tmp_path: Path) -> None:
    """Verifies public MCP dependency helpers resolve configured paths and services."""
    app = Flask(__name__)
    mock_config = MagicMock()
    mock_config.get_db_path.side_effect = lambda name: str(tmp_path / f"{name}.db")
    app.config["APP_CONFIG"] = mock_config

    with app.app_context():
        assert get_database_path("signals") == tmp_path / "signals.db"
        assert get_trade_view_service() is not None
        assert get_screener_view_service() is not None
        assert get_signal_repository() is not None


def test_invoke_mcp_coroutine_executes_synchronously() -> None:
    """Verifies sync bridge executes coroutine and returns its typed result."""

    async def sample_coroutine(value: int) -> int:
        return value * 2

    assert invoke_mcp_coroutine(sample_coroutine(21)) == 42


def test_resolve_regime_dates_logs_warning_on_next_trading_day_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies fallback in _resolve_regime_dates logs warning instead of swallowing."""
    strategy = MagicMock(spec=["data_provider"])
    strategy.data_provider.get_latest_date.return_value = "2026-08-28"

    with (
        patch(
            "app.mcp.tools.screener.get_next_trading_day",
            side_effect=RuntimeError("calendar unavailable"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        context = _resolve_regime_dates(strategy)

    assert context.as_of_market_date == datetime.date(2026, 8, 28)
    assert context.upcoming_eod_date == datetime.date(2026, 8, 28)
    assert any(
        "Failed to resolve next trading day" in rec.message for rec in caplog.records
    )


@pytest.mark.parametrize(
    ("calendar_result", "macro_result", "slots", "expected_ready", "expected_reason"),
    [
        ((False, 10, 0), (True, 0.01, 0.03), 3, False, "Calendar window inactive"),
        ((True, 16, 4), (False, 0.04, 0.01), 3, False, "Macro regime not defensive"),
        ((True, 16, 4), (True, 0.01, 0.03), 0, False, "No available portfolio slots"),
        ((True, 16, 4), (True, 0.01, 0.03), 2, True, "Ready"),
    ],
)
def test_wbs_get_regime_status_blocking_reasons(
    calendar_result: tuple[bool, int, int],
    macro_result: tuple[bool, float, float],
    slots: int,
    expected_ready: bool,
    expected_reason: str,
) -> None:
    """Verifies all four readiness and blocking-reason branches on WBS.get_regime_status."""
    strategy = WoundedBullSprintStrategy.__new__(WoundedBullSprintStrategy)
    strategy.configuration = WoundedBullSprintParameters(max_positions=5, daysp=14)
    strategy._is_calendar_window_active = MagicMock(return_value=calendar_result)
    strategy._is_macro_regime_defensive = MagicMock(return_value=macro_result)
    strategy._get_available_portfolio_slots = MagicMock(return_value=slots)

    status = strategy.get_regime_status(
        as_of_market_date=datetime.date(2026, 8, 24),
        upcoming_eod_date=datetime.date(2026, 8, 25),
    )

    assert status["calendar"]["is_window_active"] is calendar_result[0]
    assert status["calendar"]["next_active_day"] == 15
    assert status["macro_regime"]["is_defensive"] is macro_result[0]
    assert status["portfolio"] == {"max_positions": 5, "available_slots": slots}
    assert status["summary"] == {
        "overall_signal_ready": expected_ready,
        "blocking_reason": expected_reason,
    }


def test_tradingview_client_base_caches_and_resets_connection() -> None:
    """Verifies TradingViewClientBase caches client instance and resets cleanly."""

    class _DummyProvider(TradingViewClientBase):
        def __init__(self) -> None:
            self._tv: object | None = None
            self.created_count = 0

        def _create_tv_client(self) -> object:
            self.created_count += 1
            return object()

    provider = _DummyProvider()
    first = provider._get_instance()
    second = provider._get_instance()
    assert first is second
    assert provider.created_count == 1

    provider._reset_connection()
    third = provider._get_instance()
    assert third is not first
    assert provider.created_count == 2
    assert issubclass(FuturesDataProvider, TradingViewClientBase)
