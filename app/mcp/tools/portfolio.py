"""Portfolio and position inspection tools for Croc-Trader MCP."""

import logging
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from mcp.server import MCPServer

from ...const import TradeStatus
from ...database.repositories.base import to_boundary_decimal_or_zero
from ...database.repositories.trade import TradeRepository
from ...database.session import DatabaseSession
from ...tools.formatting import parse_signal_context
from ..dependencies import get_database_path, get_trade_view_service

logger = logging.getLogger(__name__)

_MONEY_QUANTUM = Decimal("0.01")
_ZERO_DECIMAL = Decimal("0")


def _quantize_money_for_json(amount: Decimal) -> float:
    """Quantizes a Decimal monetary total to 2 decimals (ROUND_HALF_UP) for JSON wire output."""
    return float(amount.quantize(_MONEY_QUANTUM, rounding=ROUND_HALF_UP))


def _sanitize_trade_view(trade_view: dict[str, Any]) -> dict[str, Any]:
    """Sanitizes trade view dict by removing HTML sparklines and raw Plotly strings."""
    clean = {k: v for k, v in trade_view.items() if k != "sparkline"}
    raw_context = clean.get("context") or clean.get("signal_context")
    if isinstance(raw_context, str):
        clean["context"] = parse_signal_context(raw_context)
    return clean


def get_active_positions(
    strategy: str | None = None,
) -> list[dict[str, Any]]:
    """Returns list of active trade positions.

    Args:
        strategy: Optional strategy filter (e.g. 'dip_buyer', 'tgim', 'ndx_momentum').
    """
    try:
        trade_view_service = get_trade_view_service()
        trades = trade_view_service.get_trades(
            strategies=strategy,
            status=TradeStatus.ACTIVE,
        )
        return [_sanitize_trade_view(dict(t)) for t in trades]
    except Exception as error:
        logger.error("Error fetching active positions: %s", error)
        return []


def get_portfolio_summary() -> dict[str, Any]:
    """Returns summary statistics for the trading portfolio using exact Decimal arithmetic."""
    try:
        trade_view_service = get_trade_view_service()
        active_trades = trade_view_service.get_trades(status=TradeStatus.ACTIVE)

        total_invested = _ZERO_DECIMAL
        total_unrealized_pnl = _ZERO_DECIMAL
        strategy_totals: dict[str, dict[str, Any]] = {}

        for trade in active_trades:
            strategy_name = str(trade.get("strategy", "unknown"))
            size = to_boundary_decimal_or_zero(trade.get("current_size"))
            entry_price = to_boundary_decimal_or_zero(trade.get("entry_price"))
            unrealized_pnl = to_boundary_decimal_or_zero(trade.get("unrealized_pnl"))
            invested = size * entry_price

            total_invested += invested
            total_unrealized_pnl += unrealized_pnl

            if strategy_name not in strategy_totals:
                strategy_totals[strategy_name] = {
                    "count": 0,
                    "invested": _ZERO_DECIMAL,
                    "unrealized_pnl": _ZERO_DECIMAL,
                }
            strategy_totals[strategy_name]["count"] += 1
            strategy_totals[strategy_name]["invested"] += invested
            strategy_totals[strategy_name]["unrealized_pnl"] += unrealized_pnl

        by_strategy: dict[str, dict[str, Any]] = {
            strategy_name: {
                "count": metrics["count"],
                "invested": _quantize_money_for_json(metrics["invested"]),
                "unrealized_pnl": _quantize_money_for_json(metrics["unrealized_pnl"]),
            }
            for strategy_name, metrics in strategy_totals.items()
        }

        return {
            "active_positions_count": len(active_trades),
            "total_invested": _quantize_money_for_json(total_invested),
            "total_unrealized_pnl": _quantize_money_for_json(total_unrealized_pnl),
            "strategy_breakdown": by_strategy,
        }
    except Exception as error:
        logger.error("Error calculating portfolio summary: %s", error)
        return {"error": str(error)}


def get_trade_history(
    strategy: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Returns list of closed trades.

    Args:
        strategy: Optional strategy filter.
        limit: Maximum records to return (default 50, max 200).
    """
    try:
        effective_limit = max(1, min(limit, 200))
        trade_view_service = get_trade_view_service()
        trades = trade_view_service.get_trades(
            strategies=strategy,
            status=TradeStatus.CLOSED,
        )
        sanitized = [_sanitize_trade_view(dict(t)) for t in trades]
        return sanitized[:effective_limit]
    except Exception as error:
        logger.error("Error fetching trade history: %s", error)
        return []


def get_trade_detail(trade_id: int) -> dict[str, Any]:
    """Returns full trade record with audit trail logs.

    Args:
        trade_id: Unique local identifier of the trade.
    """
    try:
        signals_db = str(get_database_path("signals"))
        session = DatabaseSession(signals_db, read_only=True)
        repo = TradeRepository(session)
        trade = repo.get_trade(trade_id)
        if not trade:
            return {"error": f"Trade with ID {trade_id} not found"}

        clean_trade = dict(trade)
        raw_context = clean_trade.get("signal_context")
        if isinstance(raw_context, str):
            try:
                clean_trade["signal_context"] = parse_signal_context(
                    raw_context, raise_on_error=True
                )
            except ValueError:
                logger.debug("Signal context for trade %d is not valid JSON.", trade_id)

        logs_rows = repo.fetch_all(
            "SELECT * FROM trade_logs WHERE trade_id = ? ORDER BY timestamp ASC",
            (trade_id,),
        )
        clean_trade["audit_logs"] = [dict(log) for log in logs_rows]
        return clean_trade
    except Exception as error:
        logger.error("Error fetching trade detail for %d: %s", trade_id, error)
        return {"error": str(error)}


def register(server: MCPServer) -> None:
    """Registers portfolio and trade inspection tools on the MCP server."""
    server.tool(
        name="get_active_positions",
        description=(
            "Fetches all currently active portfolio positions with real-time "
            "unrealized PnL, current price, stop loss, and target profit levels."
        ),
    )(get_active_positions)

    server.tool(
        name="get_portfolio_summary",
        description=(
            "Returns aggregated portfolio metrics including strategy budget allocations, "
            "invested capital, available cash, and open PnL."
        ),
    )(get_portfolio_summary)

    server.tool(
        name="get_trade_history",
        description=(
            "Fetches historical closed trades with holding period, exit reason, "
            "and realized profit/loss."
        ),
    )(get_trade_history)

    server.tool(
        name="get_trade_detail",
        description=(
            "Retrieves full details for a single trade record including its "
            "complete lifecycle audit log events."
        ),
    )(get_trade_detail)
