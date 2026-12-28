import datetime
import json
import logging
from dataclasses import dataclass
from typing import Any

from flask import current_app
from mcp.server import MCPServer

from ...const import Strategies
from ...tools.market_holidays import MarketHolidayChecker
from ...tools.trading_calendar import (
    get_current_us_trading_date,
    get_next_trading_day,
)
from ..dependencies import (
    get_screener_view_service,
    get_signal_repository,
)
from .actions import _resolve_strategy_enum

logger = logging.getLogger(__name__)


def get_screener_candidates(
    strategy: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Returns list of screener setup candidates.

    Args:
        strategy: Canonical strategy name (e.g. 'dip_buyer', 'tgim', 'ndx_momentum') or None for all.
        limit: Maximum candidates to return (default 50).
    """
    try:
        view_service = get_screener_view_service()
        effective_limit = max(1, min(limit, 200))

        if strategy:
            candidates = view_service.get_candidates(strategy, limit=effective_limit)
        else:
            strategies_to_scan = [
                Strategies.DipBuyer,
                Strategies.TurnOverTiming,
                Strategies.TwoPercent,
                Strategies.NDXMomentum,
                Strategies.TGIM,
                Strategies.BridgeScout,
                Strategies.BounceBandit,
                Strategies.HoldTarget,
                Strategies.SplitTarget,
                Strategies.WoundedBullSprint,
                Strategies.AnchorRUI,
            ]
            candidates = []
            for strat in strategies_to_scan:
                candidates.extend(view_service.get_candidates(strat, limit=20))

        return [dict(c) for c in candidates[:effective_limit]]
    except Exception as error:
        logger.error("Error fetching screener candidates: %s", error)
        return []


def get_turnover_candidates(limit: int = 50) -> list[dict[str, Any]]:
    """Returns list of turnover timing candidates.

    Args:
        limit: Maximum candidates to return (default 50).
    """
    try:
        effective_limit = max(1, min(limit, 200))
        view_service = get_screener_view_service()
        candidates = view_service.get_turnover_candidates(limit=effective_limit)
        return [dict(c) for c in candidates[:effective_limit]]
    except Exception as error:
        logger.error("Error fetching turnover candidates: %s", error)
        return []


def get_webhook_signals(
    symbol: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Returns list of incoming webhook signals.

    Args:
        symbol: Optional ticker symbol filter.
        limit: Maximum signals to return (default 20, max 100).
    """
    try:
        effective_limit = max(1, min(limit, 100))
        repo = get_signal_repository()
        if symbol:
            rows = repo.fetch_all(
                "SELECT * FROM croc WHERE symbol = ? ORDER BY created_at DESC LIMIT ?",
                (symbol.upper().strip(), effective_limit),
            )
        else:
            rows = repo.fetch_all(
                "SELECT * FROM croc ORDER BY created_at DESC LIMIT ?",
                (effective_limit,),
            )
        results = []
        for row in rows:
            sig = dict(row)
            if isinstance(sig.get("data"), str):
                try:
                    sig["data"] = json.loads(str(sig["data"]))
                except (json.JSONDecodeError, TypeError):
                    logger.debug("Signal payload is not valid JSON string.")
            results.append(sig)
        return results
    except Exception as error:
        logger.error("Error fetching webhook signals: %s", error)
        return []


@dataclass(frozen=True)
class _RegimeDateContext:
    as_of_market_date: datetime.date
    as_of_market_date_str: str
    upcoming_eod_date: datetime.date
    upcoming_eod_date_str: str


def _extract_strategy_regime_payload(
    strategy: Any,
    strategy_enum: Strategies,
    include_candidates: bool,
    limit: int,
    *,
    requested_date: datetime.date | None = None,
) -> dict[str, Any]:
    """Extracts regime, calendar, and candidate data without modifying state."""
    dates = _resolve_regime_dates(strategy, requested_date=requested_date)
    candidates_data = _resolve_precheck_candidates(strategy, include_candidates, limit)

    if hasattr(strategy, "get_regime_status"):
        regime_status = strategy.get_regime_status(
            as_of_market_date=dates.as_of_market_date,
            upcoming_eod_date=dates.upcoming_eod_date,
        )
        return {
            "status": "success",
            "strategy": strategy_enum.value,
            "as_of_market_date": dates.as_of_market_date_str,
            "upcoming_eod_date": dates.upcoming_eod_date_str,
            "date": dates.as_of_market_date_str,
            **regime_status,
            "pre_qualified_candidates": candidates_data,
        }

    if hasattr(strategy, "calculate_analysis"):
        analysis = strategy.calculate_analysis(
            analysis_date=dates.as_of_market_date_str, force_run=False
        )
        return {
            "status": "success",
            "strategy": strategy_enum.value,
            "as_of_market_date": dates.as_of_market_date_str,
            "upcoming_eod_date": dates.upcoming_eod_date_str,
            "date": analysis.get("date", dates.as_of_market_date_str),
            "regime": analysis.get("regime_indicators", {}),
            "is_rebalance_day": analysis.get("is_rebalance_day", False),
            "top_symbols": (
                analysis.get("top_symbols", [])[:limit] if include_candidates else []
            ),
            "pre_qualified_candidates": candidates_data,
        }

    return {
        "status": "success",
        "strategy": strategy_enum.value,
        "as_of_market_date": dates.as_of_market_date_str,
        "upcoming_eod_date": dates.upcoming_eod_date_str,
        "date": dates.as_of_market_date_str,
        "message": "Strategy does not define custom regime or calendar gates",
        "pre_qualified_candidates": candidates_data,
    }


def _resolve_as_of_date(
    strategy: Any,
    requested_date: datetime.date | None,
) -> tuple[datetime.date, str]:
    """Resolves the as-of market date from an explicit override or data provider."""
    if requested_date is not None:
        return requested_date, requested_date.strftime("%Y-%m-%d")

    latest_date_str = ""
    if hasattr(strategy, "data_provider") and hasattr(
        strategy.data_provider, "get_latest_date"
    ):
        latest = strategy.data_provider.get_latest_date()
        if isinstance(latest, str) and latest:
            latest_date_str = latest

    if latest_date_str:
        try:
            parsed = datetime.datetime.strptime(latest_date_str, "%Y-%m-%d").date()
            return parsed, latest_date_str
        except ValueError as parse_error:
            logger.warning(
                "Invalid latest market date '%s'; falling back to current US trading date: %s",
                latest_date_str,
                parse_error,
            )

    fallback_date = get_current_us_trading_date()
    return fallback_date, fallback_date.strftime("%Y-%m-%d")


def _resolve_regime_dates(
    strategy: Any,
    *,
    requested_date: datetime.date | None = None,
) -> _RegimeDateContext:
    """Resolves as-of market date and projected next trading session date."""
    as_of_market_date, as_of_market_date_str = _resolve_as_of_date(
        strategy, requested_date
    )

    holiday_checker = getattr(strategy, "holiday_checker", None)
    if isinstance(holiday_checker, MarketHolidayChecker):
        upcoming_eod_date = get_next_trading_day(as_of_market_date, holiday_checker)
    else:
        try:
            upcoming_eod_date = get_next_trading_day(as_of_market_date)
        except Exception as error:
            logger.warning(
                "Failed to resolve next trading day from %s, falling back to as-of date: %s",
                as_of_market_date_str,
                error,
            )
            upcoming_eod_date = as_of_market_date

    return _RegimeDateContext(
        as_of_market_date=as_of_market_date,
        as_of_market_date_str=as_of_market_date_str,
        upcoming_eod_date=upcoming_eod_date,
        upcoming_eod_date_str=upcoming_eod_date.strftime("%Y-%m-%d"),
    )


def _resolve_precheck_candidates(
    strategy: Any,
    include_candidates: bool,
    limit: int,
) -> list[dict[str, Any]]:
    """Retrieves precheck candidate setups without mutating application state."""
    if not include_candidates:
        return []

    if hasattr(strategy, "get_precheck_candidates"):
        result = strategy.get_precheck_candidates(limit=limit)
        if isinstance(result, list) and (
            result or not hasattr(strategy, "latest_qualifying_setups")
        ):
            return result

    if hasattr(strategy, "latest_qualifying_setups"):
        raw_setups = strategy.latest_qualifying_setups
        if isinstance(raw_setups, set | list | frozenset) and raw_setups:
            cached_symbols = sorted(raw_setups)[:limit]
            return [
                strategy.analyze_single_symbol(symbol)
                for symbol in cached_symbols
                if hasattr(strategy, "analyze_single_symbol")
            ]

    return []


def get_strategy_regime(
    strategy_name: str,
    include_candidates: bool = False,
    limit: int = 10,
    analysis_date: str | None = None,
) -> dict[str, Any]:
    """Returns macro regime, calendar status, and dry-run rebalance preview.

    Args:
        strategy_name: Canonical strategy name (e.g. 'wounded_bull_sprint', 'ndx_momentum', 'anchor_rui').
        include_candidates: Whether to include pre-qualified candidates from latest run.
        limit: Maximum number of pre-qualified candidates to return (default 10).
        analysis_date: Optional ISO evaluation date (YYYY-MM-DD) for dry-run checks.
    """
    try:
        parsed_date: datetime.date | None = None
        if analysis_date:
            try:
                parsed_date = datetime.date.fromisoformat(analysis_date.strip())
            except ValueError:
                return {
                    "status": "error",
                    "message": "Invalid 'analysis_date' format; expected YYYY-MM-DD",
                }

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

        return _extract_strategy_regime_payload(
            strategy,
            strategy_enum,
            include_candidates,
            limit,
            requested_date=parsed_date,
        )
    except Exception as error:
        logger.exception(
            "Error fetching strategy regime for %s: %s", strategy_name, error
        )
        return {"status": "error", "message": str(error)}


def register(server: MCPServer) -> None:
    """Registers screener and signal inspection tools on the MCP server."""
    server.tool(
        name="get_screener_candidates",
        description=(
            "Fetches setup candidates generated by screening strategies "
            "(e.g. DipBuyer, NDXMomentum, TGIM, BridgeScout, BounceBandit, HoldTarget, SplitTarget)."
        ),
    )(get_screener_candidates)

    server.tool(
        name="get_strategy_regime",
        description=(
            "Fetches macro regime, calendar status, portfolio capacity, dry-run rebalance "
            "diff (e.g. for ndx_momentum and anchor_rui), and optional pre-qualified "
            "candidates for a strategy without modifying state."
        ),
    )(get_strategy_regime)

    server.tool(
        name="get_turnover_candidates",
        description=(
            "Fetches aggregated Turnover Timing candidates ranked by 20-day Average Dollar Volume."
        ),
    )(get_turnover_candidates)

    server.tool(
        name="get_webhook_signals",
        description=(
            "Fetches recently ingested TradingView webhook signals from the signal registry."
        ),
    )(get_webhook_signals)
