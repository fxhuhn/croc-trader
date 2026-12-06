"""Unit tests for AP-07 SingleSymbolAnalysisResult factory and BaseTradeStrategy entry guards."""

import pytest

from app.const import TradeStatus
from app.services.screener.models import (
    SingleSymbolErrorOptions,
    SingleSymbolStatus,
    build_single_symbol_error_result,
)
from app.services.trade_manager.strategies.dip_buyer import DipBuyerStrategy


@pytest.mark.tier1
def test_build_single_symbol_error_result_defaults() -> None:
    """Default error result sets INSUFFICIENT_DATA, mirrors error into rejection_reasons, omits legacy keys."""
    result = build_single_symbol_error_result("AAPL", "dip_buyer", "No data found")
    assert result["symbol"] == "AAPL"
    assert result["strategy"] == "dip_buyer"
    assert result["status"] == SingleSymbolStatus.INSUFFICIENT_DATA
    assert result["overall_passed"] is False
    assert result["data_valid"] is False
    assert result["rejection_reasons"] == ["No data found"]
    assert result["error"] == "No data found"
    assert "technical_filters" not in result


@pytest.mark.tier1
def test_build_single_symbol_error_result_with_options_and_legacy_fields() -> None:
    """Custom options override status, ranking flag, dates, rejection_reason, and add legacy fields."""
    result = build_single_symbol_error_result(
        "MSFT",
        "turnover_timing",
        "Not enough data",
        options=SingleSymbolErrorOptions(
            status=SingleSymbolStatus.NOT_SUPPORTED,
            requires_universe_ranking=True,
            as_of_market_date="2026-07-10",
            upcoming_eod_date="2026-07-13",
            rejection_reason="Custom reason",
            include_legacy_fields=True,
        ),
    )
    assert result["status"] == SingleSymbolStatus.NOT_SUPPORTED
    assert result["requires_universe_ranking"] is True
    assert result["as_of_market_date"] == "2026-07-10"
    assert result["upcoming_eod_date"] == "2026-07-13"
    assert result["rejection_reasons"] == ["Custom reason"]
    assert result["checks"] == {}
    assert result["values"] == {}
    assert result["technical_filters"] == {}
    assert result["all_technical_filters_pass"] is False


@pytest.mark.tier1
def test_base_trade_strategy_active_symbol_and_max_positions_guards() -> None:
    """BaseTradeStrategy entry guards reject active duplicates and capacity exhaustion deterministically."""
    strategy = DipBuyerStrategy()
    trade = {"id": 1, "symbol": "AAPL", "status": TradeStatus.CREATED}

    # Not blocked when active_symbols is None or under capacity without symbol
    assert strategy._check_active_symbol_guard(trade, "2026-07-10", None) is None
    assert strategy._check_active_symbol_guard(trade, "2026-07-10", {"MSFT"}) is None
    assert strategy._check_max_positions_guard(trade, "2026-07-10", None, 2) is None
    assert strategy._check_max_positions_guard(trade, "2026-07-10", {"MSFT"}, 2) is None

    # Blocked when symbol is active (default reason + exit_date propagation)
    dup_default = strategy._check_active_symbol_guard(trade, "2026-07-10", {"AAPL"})
    assert dup_default is not None
    assert dup_default.updates["status"] == TradeStatus.INVALIDATED
    assert dup_default.updates["exit_date"] == "2026-07-10"
    assert dup_default.reason == "REJECTED: Symbol already active"

    # Blocked when symbol is active (custom reason)
    dup = strategy._check_active_symbol_guard(
        trade, "2026-07-10", {"AAPL"}, reason="Position already exists"
    )
    assert dup is not None
    assert dup.updates["status"] == TradeStatus.INVALIDATED
    assert dup.updates["exit_date"] == "2026-07-10"
    assert dup.reason == "REJECTED: Position already exists"

    # Blocked when max_positions reached (default reason + exit_date propagation)
    cap_default = strategy._check_max_positions_guard(
        trade, "2026-07-10", {"MSFT", "NVDA"}, 2
    )
    assert cap_default is not None
    assert cap_default.updates["status"] == TradeStatus.INVALIDATED
    assert cap_default.updates["exit_date"] == "2026-07-10"
    assert cap_default.reason == "REJECTED: Max positions reached"

    # Blocked when max_positions reached (custom reason)
    cap = strategy._check_max_positions_guard(
        trade, "2026-07-10", {"MSFT", "NVDA"}, 2, reason="Max positions reached (2)"
    )
    assert cap is not None
    assert cap.updates["status"] == TradeStatus.INVALIDATED
    assert cap.updates["exit_date"] == "2026-07-10"
    assert cap.reason == "REJECTED: Max positions reached (2)"
