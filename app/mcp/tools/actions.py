"""Control and execution tools for triggering Croc-Trader workflows via MCP."""

import logging
from pathlib import Path
from threading import Thread
from typing import Any, cast

from flask import current_app
from mcp.server import MCPServer

from ...const import resolve_strategy_enum
from ...database.session import DatabaseSession
from ...routes.api import _market_sync_lock
from ...services.backfill_engine import run_strategy_backfill
from ...tasks import (
    run_daily_eod_pipeline,
    run_market_data_update,
    run_symbol_universe_update,
)

logger = logging.getLogger(__name__)

_VALID_SYNC_PROVIDERS: frozenset[str] = frozenset({"auto", "yahoo", "tradingview"})


_resolve_strategy_enum = resolve_strategy_enum


def trigger_screener(
    strategy_name: str | None = None,
    lookback_days: int = 0,
) -> dict[str, Any]:
    """Runs the screener engine.

    Args:
        strategy_name: Optional strategy to run exclusively (e.g. 'dip_buyer', 'two_percent').
        lookback_days: Lookback offset in trading days (0 for latest market data).
    """
    try:
        screener_engine = current_app.extensions.get("screener_engine")
        if not screener_engine:
            return {"status": "error", "message": "ScreenerEngine not initialized"}

        stats = screener_engine.run_all(
            days=lookback_days,
            strategy_filter=strategy_name,
        )
        return {"status": "success", "hits_per_strategy": stats}
    except Exception as error:
        logger.exception("Error executing screener via MCP: %s", error)
        return {"status": "error", "message": str(error)}


def trigger_single_symbol_debug(
    strategy_name: str,
    symbol: str,
) -> dict[str, Any]:
    """Runs single-symbol debug analysis.

    Args:
        strategy_name: Name of strategy (e.g. 'dip_buyer', 'turnover_timing').
        symbol: Stock ticker symbol (e.g. 'AAPL').
    """
    try:
        strategy_enum = _resolve_strategy_enum(strategy_name)
        if not strategy_enum:
            return {
                "status": "error",
                "message": f"Strategy '{strategy_name}' not found",
            }

        screener_engine = current_app.extensions.get("screener_engine")
        if not screener_engine:
            return {"status": "error", "message": "ScreenerEngine not initialized"}

        strategy = screener_engine.get_strategy(strategy_enum)
        if not strategy:
            return {
                "status": "error",
                "message": f"Strategy '{strategy_enum.name}' not found in engine",
            }

        if not hasattr(strategy, "analyze_single_symbol"):
            return {
                "status": "error",
                "message": f"Strategy '{strategy_name}' does not implement single-symbol analysis",
            }

        if "," in symbol:
            symbol_list = [s.strip().upper() for s in symbol.split(",") if s.strip()]
            analysis_result = [strategy.analyze_single_symbol(s) for s in symbol_list]
        else:
            analysis_result = strategy.analyze_single_symbol(symbol.upper().strip())

        return {"status": "success", "analysis": analysis_result}
    except Exception as error:
        logger.exception("Error debugging symbol %s: %s", symbol, error)
        return {"status": "error", "message": str(error)}


def trigger_order_generation() -> dict[str, Any]:
    """Triggers the TradeManager daily order generation."""
    try:
        trade_manager = current_app.extensions.get("trade_manager")
        if not trade_manager:
            return {"status": "error", "message": "TradeManager not initialized"}

        order_file_path = trade_manager.generate_daily_orders()
        if order_file_path:
            return {
                "status": "success",
                "orders_generated": True,
                "order_file": str(order_file_path),
            }
        return {
            "status": "success",
            "orders_generated": False,
            "message": "No new orders generated (no actions required).",
        }
    except Exception as error:
        logger.exception("Error generating orders: %s", error)
        return {"status": "error", "message": str(error)}


def trigger_eod_pipeline() -> dict[str, Any]:
    """Runs the entire synchronous EOD batch pipeline."""
    try:
        app_instance = cast(Any, current_app)._get_current_object()
        summary = run_daily_eod_pipeline(app_instance)
        return {"status": "success", "pipeline_summary": summary}
    except Exception as error:
        logger.exception("Error running EOD pipeline: %s", error)
        return {"status": "error", "message": str(error)}


def trigger_strategy_backfill(
    strategy_name: str,
    start_date: str = "2025-01-01",
    end_date: str | None = None,
    budget: float = 10000.0,
    clear_existing: bool = True,
) -> dict[str, Any]:
    """Executes a strategy historical backfill run.

    Args:
        strategy_name: Strategy identifier (e.g. 'tgim', 'bridge_scout', 'bounce_bandit').
        start_date: Simulation start date (YYYY-MM-DD).
        end_date: Optional simulation end date.
        budget: Strategy allocation budget amount.
        clear_existing: Whether to clear previous backtest trades for this strategy.
    """
    try:
        config = current_app.config.get("APP_CONFIG")
        if not config:
            return {"status": "error", "message": "Configuration missing"}

        canonical_strategy = strategy_name.lower().replace("-", "_")
        stocks_session = DatabaseSession(str(config.get_path("stocks")))
        signals_session = DatabaseSession(str(config.get_path("signals")))

        result = run_strategy_backfill(
            stocks_session=stocks_session,
            signals_session=signals_session,
            strategy_name=canonical_strategy,
            start_date=start_date,
            end_date=end_date,
            budget=budget,
            clear_existing=clear_existing,
        )
        return {"status": "success", "result": result}
    except Exception as error:
        logger.exception("Error running strategy backfill: %s", error)
        return {"status": "error", "message": str(error)}


def trigger_symbol_universe_refresh(
    force: bool = False,
) -> dict[str, Any]:
    """Refreshes market index constituents (S&P 500, NASDAQ-100, Dow Jones, etc.) from Wikipedia.

    Args:
        force: If True, bypasses Last-Modified check and forces full table re-parsing.
    """
    try:
        app = cast(Any, current_app)._get_current_object()
        result = run_symbol_universe_update(app, force=force)
        return cast(dict[str, Any], result)
    except Exception as error:
        logger.exception("Error refreshing symbol universe via MCP: %s", error)
        return {"status": "error", "message": str(error)}


def trigger_market_sync(
    full_reload: bool = False,
    provider_mode: str = "auto",
) -> dict[str, Any]:
    """Starts an asynchronous market-data sync (incremental or full provider resync).

    Args:
        full_reload: When True, reloads full history from 2021-01-01 across all tracked symbols.
        provider_mode: Data provider mode ('auto', 'yahoo', or 'tradingview').
    """
    normalized_provider = provider_mode.strip().lower()
    if normalized_provider not in _VALID_SYNC_PROVIDERS:
        return {
            "status": "error",
            "message": (
                f"Invalid provider_mode '{provider_mode}'; "
                "expected one of: auto, yahoo, tradingview"
            ),
        }

    if not _market_sync_lock.acquire(blocking=False):
        return {
            "status": "conflict",
            "message": "Market sync is already running.",
        }

    try:
        configuration = current_app.config.get("APP_CONFIG")
        if not configuration:
            _market_sync_lock.release()
            return {"status": "error", "message": "Configuration missing"}

        stocks_db_path = Path(str(configuration.get_db_path("stocks")))
        telegram_bot = current_app.extensions.get("telegram")
        app_instance = cast(Any, current_app)._get_current_object()

        def _execute_sync() -> None:
            try:
                with app_instance.app_context():
                    run_market_data_update(
                        stocks_db_path,
                        telegram_bot=telegram_bot,
                        full_reload=full_reload,
                        provider_mode=normalized_provider,
                    )
            finally:
                _market_sync_lock.release()

        Thread(target=_execute_sync, daemon=True).start()
        return {
            "status": "accepted",
            "message": "Market sync started",
            "full_reload": full_reload,
            "provider_mode": normalized_provider,
        }
    except Exception as error:
        if _market_sync_lock.locked():
            _market_sync_lock.release()
        logger.exception("Error triggering market sync via MCP: %s", error)
        return {"status": "error", "message": str(error)}


def register(server: MCPServer) -> None:
    """Registers execution and workflow trigger tools on the MCP server."""
    server.tool(
        name="trigger_screener",
        description=(
            "Executes screening for all active strategies or a specific named strategy. "
            "Saves any discovered setup candidates to signals.db."
        ),
    )(trigger_screener)

    server.tool(
        name="trigger_single_symbol_debug",
        description=(
            "Runs a detailed rule evaluation and debug inspection for a single symbol "
            "against a specific screener strategy (e.g. DipBuyer, TurnoverTiming)."
        ),
    )(trigger_single_symbol_debug)

    server.tool(
        name="trigger_order_generation",
        description=(
            "Generates daily bracket orders for all active positions and new screener setups, "
            "and exports the CSV order file to data/orders/."
        ),
    )(trigger_order_generation)

    server.tool(
        name="trigger_eod_pipeline",
        description=(
            "Runs the complete daily End-of-Day (EOD) pipeline sequentially: "
            "TradeManager -> Screener Engine -> Order Generation -> Cache Pre-warming."
        ),
    )(trigger_eod_pipeline)

    server.tool(
        name="trigger_strategy_backfill",
        description=(
            "Runs a historical simulation backfill for a given strategy and saves "
            "simulated trades to signals.db."
        ),
    )(trigger_strategy_backfill)

    server.tool(
        name="trigger_symbol_universe_refresh",
        description=(
            "Refreshes market index constituents (S&P 500, S&P 100, NASDAQ-100, Dow Jones 30, Russell 1000) "
            "from Wikipedia. Detects constituent additions and removals, updates local cache, and alerts via Telegram."
        ),
    )(trigger_symbol_universe_refresh)

    server.tool(
        name="trigger_market_sync",
        description=(
            "Starts a background market-data synchronization (incremental or full history reload) "
            "using the selected provider mode ('auto', 'yahoo', or 'tradingview')."
        ),
    )(trigger_market_sync)
