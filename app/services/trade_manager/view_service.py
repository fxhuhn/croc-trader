"""Presentation and aggregation service preparing trade, portfolio, and broker data for UI views."""

import bisect
import logging
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

import pandas as pd

from ...const import (
    ExitReason,
    Strategies,
    TradeStatus,
    resolve_strategy_enum,
)
from ...database.repositories.broker import (
    ActivePositionRecord,
    BrokerRepository,
    SettlementRecord,
)
from ...database.repositories.market import MarketRepository
from ...database.repositories.trade import TradeRepository
from ...tools.formatting import parse_signal_context
from ...tools.trading_calendar import (
    get_current_us_trading_date,
    get_current_us_trading_timestamp,
)
from ...types import TradeData
from .broker_view import (
    _map_order_strategy_filter,
    _safe_decimal,
    build_broker_active_orders,
    build_broker_active_trades,
    build_broker_error_orders,
    build_broker_settlements,
    build_broker_summary,
    build_reconciliation_discrepancies,
    calculate_capital_allocation,
    map_strategy_filter_key,
    resolve_continuous_future_symbol,
    resolve_futures_spec,
)
from .chart_view import (
    _calculate_chart_date_range,
    _snap_to_trading_day,
    build_trade_chart_context,
    render_donut_chart,
    render_sparkline,
)
from .portfolio_view import (
    _calculate_directional_price_diff,
    _calculate_target_progress,
    _is_stop_loss_critical,
    _resolve_lookback_start_date,
    _resolve_target_price_from_context,
    calculate_closed_trades_portfolio_metrics,
    calculate_single_trade_5d_change,
    compute_index_stats,
    compute_weekday_stats,
    group_trades_by_symbol,
    group_trades_history,
)
from .reality_check import (
    BrokerCostBreakdown,
    EquityPoint,
    HistoryRealityCheck,
    PositionRealityCheck,
    RealityCheckSummary,
    compute_broker_cost_breakdown,
    compute_dual_equity_curve,
    compute_reality_check_summary,
    match_active_positions,
    match_closed_history,
)
from .strategies.bounce_bandit import BounceBanditTradeStrategy
from .view_models import (
    DEFAULT_STRATEGY_COLOR,
    FUTURES_INSTRUMENT_SPECS,
    STRATEGY_COLOR_MAP,
    STRATEGY_DISPLAY_LABEL_MAP,
    STRATEGY_FILTER_TOKEN_MAP,
    CapitalAllocationSummary,
    FutureInstrumentSpec,
    HistoryTradeGroup,
    ParsedAccountMetrics,
    StrategyCapitalAllocation,
    StrategyMetricAccumulator,
    StrategyMetricsAggregation,
    SymbolTradeGroup,
    TradeCandleRecord,
    TradeChartContext,
    TradeChartPayload,
    TradeViewData,
    ViewBuildParams,
)

__all__ = [
    "DEFAULT_STRATEGY_COLOR",
    "FUTURES_INSTRUMENT_SPECS",
    "STRATEGY_COLOR_MAP",
    "STRATEGY_DISPLAY_LABEL_MAP",
    "STRATEGY_FILTER_TOKEN_MAP",
    "CapitalAllocationSummary",
    "FutureInstrumentSpec",
    "HistoryTradeGroup",
    "ParsedAccountMetrics",
    "StrategyCapitalAllocation",
    "StrategyMetricAccumulator",
    "StrategyMetricsAggregation",
    "SymbolTradeGroup",
    "TradeCandleRecord",
    "TradeChartContext",
    "TradeChartPayload",
    "TradeViewData",
    "TradeViewService",
    "ViewBuildParams",
    "_calculate_chart_date_range",
    "_map_order_strategy_filter",
    "_snap_to_trading_day",
    "calculate_capital_allocation",
    "calculate_closed_trades_portfolio_metrics",
    "calculate_single_trade_5d_change",
    "map_strategy_filter_key",
    "resolve_continuous_future_symbol",
    "resolve_futures_spec",
]

logger = logging.getLogger(__name__)

MIN_HISTORY_FOR_BOUNCE_BANDIT_DAILY_UPDATE: int = 8
MIN_TIMESTAMP_SPLIT_PARTS: int = 2
DEFAULT_PORTFOLIO_EQUITY_BASE: float = 100000.0
_ZERO_DECIMAL: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class _TradeViewBatchCache:
    """Preloaded batch market data eliminating N+1 SQLite queries in get_trades()."""

    latest_prices: dict[str, float] | None = None
    trading_dates_by_symbol: dict[str, list[str]] | None = None
    bounce_bandit_histories: dict[str, pd.DataFrame] | None = None


class TradeViewService:
    """Service to prepare trade data for UI views."""

    def __init__(
        self,
        trade_repository: TradeRepository,
        market_repository: MarketRepository,
        broker_repository: BrokerRepository | None = None,
    ) -> None:
        """Initializes the view service with repositories.

        Args:
            trade_repository: The repository for trade database access.
            market_repository: The repository for market history database access.
            broker_repository: The repository for TWS broker database access.
        """
        self.trade_repository = trade_repository
        self.market_repository = market_repository
        self.broker_repository = broker_repository

    def resolve_strategy(self, trade: Mapping[str, object]) -> str:
        """Resolves a trade's strategy string to its canonical Enum value.

        Args:
            trade: The trade record dictionary.

        Returns:
            str: The resolved canonical strategy name, or lowercased raw fallback.
        """
        raw_strategy_name = str(trade.get("strategy", "")).strip()
        resolved = resolve_strategy_enum(raw_strategy_name)
        return resolved.value if resolved is not None else raw_strategy_name.lower()

    def is_strategy_match(
        self, trade: dict[str, object], target: str | Sequence[str]
    ) -> bool:
        """Checks if a trade belongs to a strategy or list of strategies.

        Args:
            trade: The trade record dictionary.
            target: Strategy name or list of strategy names.

        Returns:
            bool: True if the trade strategy matches target.
        """
        resolved_strategy = self.resolve_strategy(trade)

        if not isinstance(target, str):
            return resolved_strategy in target

        return resolved_strategy == target

    def _parse_context(self, trade: dict[str, object]) -> dict[str, object]:
        """Parses the JSON context string safely."""
        try:
            return parse_signal_context(
                trade.get("signal_context"), raise_on_error=True
            )
        except ValueError as parse_error:
            logger.warning(
                "Failed to parse signal_context for trade %s: %s",
                trade.get("id"),
                parse_error,
            )
            return {}

    def _calculate_days_held(
        self,
        symbol: str,
        entry_date: object | None,
        exit_date: object | None,
        *,
        trading_dates_by_symbol: dict[str, list[str]] | None = None,
    ) -> int:
        """Calculates holding period using trading days."""
        if not entry_date:
            return 0

        start_date_string = str(entry_date).split(" ")[0]
        if exit_date:
            end_date_string = str(exit_date).split(" ")[0]
        else:
            end_date_string = get_current_us_trading_date().strftime("%Y-%m-%d")

        if trading_dates_by_symbol is not None and symbol in trading_dates_by_symbol:
            dates = trading_dates_by_symbol[symbol]
            left_index = bisect.bisect_left(dates, start_date_string)
            right_index = bisect.bisect_right(dates, end_date_string)
            return max(0, right_index - left_index)

        return self.market_repository.get_trading_days_count(
            symbol, start_date_string, end_date_string
        )

    def _prepare_active_trade_view_fields(
        self,
        trade: dict[str, object],
        context_dict: dict[str, object],
        entry_price: float,
        current_price: float,
        initial_size: float,
    ) -> tuple[float, float, bool, float]:
        """Calculates PnL, progress, and criticality for an active trade.

        Args:
            trade: The trade dictionary record.
            context_dict: The parsed JSON context dictionary.
            entry_price: The trade entry price.
            current_price: The current price of the asset.
            initial_size: The initial share size.

        Returns:
            tuple[float, float, bool, float]: Tuple of (unrealized_pnl, pnl_percentage, is_critical, progress).
        """
        if entry_price <= 0:
            return 0.0, 0.0, False, 0.0

        direction = str(context_dict.get("direction", "long")).lower()
        price_difference = _calculate_directional_price_diff(
            entry_price, current_price, direction
        )
        unrealized_pnl = price_difference * initial_size
        pnl_percentage = (price_difference / entry_price) * 100

        stop_loss_val = trade.get("current_stop_loss")
        stop_loss = float(str(stop_loss_val)) if stop_loss_val is not None else 0.0
        target_price = _resolve_target_price_from_context(context_dict)

        progress = _calculate_target_progress(current_price, stop_loss, target_price)
        is_critical = _is_stop_loss_critical(current_price, stop_loss)

        return unrealized_pnl, pnl_percentage, is_critical, progress

    def _prepare_closed_trade_view_fields(
        self,
        trade: dict[str, object],
        context_dict: dict[str, object],
        entry_price: float,
        exit_price: float,
        initial_size: float,
    ) -> tuple[float, float]:
        """Calculates PnL and percentage for a closed trade.

        Args:
            trade: The trade dictionary record.
            context_dict: The parsed JSON context dictionary.
            entry_price: The trade entry price.
            exit_price: The trade exit price.
            initial_size: The initial share size.

        Returns:
            tuple[float, float]: Tuple of (realized_pnl, pnl_percentage).
        """
        realized_pnl_val = trade.get("realized_pnl")
        realized_pnl = (
            float(str(realized_pnl_val)) if realized_pnl_val is not None else 0.0
        )
        pnl_percentage = 0.0

        if entry_price > 0:
            direction = str(context_dict.get("direction", "long")).lower()
            price_difference = _calculate_directional_price_diff(
                entry_price, exit_price, direction
            )
            if realized_pnl == 0.0 and exit_price > 0:
                realized_pnl = price_difference * initial_size
            pnl_percentage = (price_difference / entry_price) * 100

        return realized_pnl, pnl_percentage

    def _enrich_bounce_bandit_context(
        self,
        trade: dict[str, object],
        context_dict: dict[str, object],
        *,
        bounce_bandit_histories: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        """Enriches context for BounceBandit trades with dynamic indicators if missing."""
        if not self.is_strategy_match(trade, Strategies.BounceBandit):
            return
        if (
            context_dict.get("sma_8") is not None
            and context_dict.get("target") is not None
        ):
            return

        symbol = str(trade.get("symbol", ""))
        if not symbol:
            return

        trade_entry = trade.get("entry_date") or trade.get("created_at")
        start_date = _resolve_lookback_start_date(trade_entry, lookback_days=60)

        if bounce_bandit_histories is not None and symbol in bounce_bandit_histories:
            symbol_history = bounce_bandit_histories[symbol]
            if symbol_history.empty or "date" not in symbol_history.columns:
                history_dataframe = pd.DataFrame()
            else:
                start_timestamp = pd.Timestamp(start_date)
                history_dataframe = symbol_history[
                    symbol_history["date"] >= start_timestamp
                ]
        else:
            history_dataframe = self.market_repository.get_symbol_history_raw(
                symbol, start_date=start_date
            )
        if (
            not history_dataframe.empty
            and len(history_dataframe) >= MIN_HISTORY_FOR_BOUNCE_BANDIT_DAILY_UPDATE
        ):
            updates = BounceBanditTradeStrategy().get_daily_updates(
                cast(TradeData, trade), history_dataframe
            )
            if updates:
                context_dict.update(updates)

    def _extract_trade_prices(
        self,
        trade: dict[str, object],
        *,
        latest_prices: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Extracts and resolves entry, current, size, and exit prices for a trade."""
        entry_price = float(str(trade.get("entry_price") or 0.0))
        raw_current = float(str(trade.get("current_price") or 0.0))
        current_price = self._resolve_current_price(
            str(trade.get("symbol", "")),
            trade.get("status"),
            raw_current,
            latest_prices=latest_prices,
        )
        initial_size = float(str(trade.get("initial_size") or 0.0))
        current_size = float(str(trade.get("current_size") or 0.0))
        exit_price = float(str(trade.get("exit_price") or 0.0))
        return {
            "entry": entry_price,
            "current": current_price,
            "initial_size": initial_size,
            "current_size": current_size,
            "exit": exit_price,
        }

    def _compute_view_pnl_data(
        self,
        trade: dict[str, object],
        context_dict: dict[str, object],
        prices: dict[str, float],
    ) -> dict[str, object]:
        """Calculates realized or unrealized PnL fields based on trade status."""
        status = trade.get("status")
        realized_pnl_val = trade.get("realized_pnl")
        realized_pnl = (
            float(str(realized_pnl_val)) if realized_pnl_val is not None else 0.0
        )

        if status == TradeStatus.ACTIVE:
            active_size = (
                prices["current_size"]
                if prices.get("current_size", 0.0) > 0.0
                else prices["initial_size"]
            )
            (
                unrealized_pnl,
                pnl_pct,
                is_critical,
                progress,
            ) = self._prepare_active_trade_view_fields(
                trade,
                context_dict,
                prices["entry"],
                prices["current"],
                active_size,
            )
            return {
                "unrealized_pnl": unrealized_pnl,
                "realized_pnl": realized_pnl,
                "pnl_percentage": pnl_pct,
                "is_critical": is_critical,
                "progress": progress,
            }

        if status == TradeStatus.CLOSED:
            realized_pnl, pnl_pct = self._prepare_closed_trade_view_fields(
                trade,
                context_dict,
                prices["entry"],
                prices["exit"],
                prices["initial_size"],
            )
            return {
                "unrealized_pnl": 0.0,
                "realized_pnl": realized_pnl,
                "pnl_percentage": pnl_pct,
                "is_critical": False,
                "progress": 0.0,
            }

        return {
            "unrealized_pnl": 0.0,
            "realized_pnl": realized_pnl,
            "pnl_percentage": 0.0,
            "is_critical": False,
            "progress": 0.0,
        }

    def prepare_trade_view(
        self,
        trade: dict[str, object],
        *,
        batch_cache: _TradeViewBatchCache | None = None,
    ) -> TradeViewData:
        """Transforms a raw trade dict into a strictly typed TradeViewData.

        Args:
            trade: Raw trade record from database.
            batch_cache: Optional preloaded batch market data to avoid N+1 queries.

        Returns:
            TradeViewData: Populated data object for UI representation.
        """
        context_dict = self._parse_context(trade)
        if "indices" not in context_dict and "bucket" in context_dict:
            context_dict["indices"] = context_dict["bucket"]

        self._enrich_bounce_bandit_context(
            trade,
            context_dict,
            bounce_bandit_histories=(
                batch_cache.bounce_bandit_histories if batch_cache else None
            ),
        )
        display_entry, display_exit, days_held = self._extract_dates_and_holding(
            trade,
            trading_dates_by_symbol=(
                batch_cache.trading_dates_by_symbol if batch_cache else None
            ),
        )
        prices = self._extract_trade_prices(
            trade,
            latest_prices=batch_cache.latest_prices if batch_cache else None,
        )
        pnl_data = self._compute_view_pnl_data(trade, context_dict, prices)

        return self._build_view_data(
            ViewBuildParams(
                trade=trade,
                context_dict=context_dict,
                display_entry=display_entry,
                display_exit=display_exit,
                days_held=days_held,
                prices=prices,
                pnl_data=pnl_data,
            )
        )

    def _extract_dates_and_holding(
        self,
        trade: dict[str, object],
        *,
        trading_dates_by_symbol: dict[str, list[str]] | None = None,
    ) -> tuple[str, str, int]:
        """Extracts display entry/exit dates and trading days holding period."""
        entry_date = trade.get("entry_date")
        exit_date = trade.get("exit_date")
        display_entry = str(entry_date).split(" ")[0] if entry_date else "-"
        display_exit = str(exit_date).split(" ")[0] if exit_date else "-"
        days_held = self._calculate_days_held(
            str(trade.get("symbol", "")),
            entry_date,
            exit_date,
            trading_dates_by_symbol=trading_dates_by_symbol,
        )
        return display_entry, display_exit, days_held

    def _resolve_current_price(
        self,
        symbol: str,
        status: object,
        current_price: float,
        *,
        latest_prices: dict[str, float] | None = None,
    ) -> float:
        """Resolves the current price of an active trade if set to 0.0."""
        if status == TradeStatus.ACTIVE and current_price == 0.0:
            if latest_prices is not None:
                return latest_prices.get(symbol, current_price)
            latest_price = self.market_repository.get_latest_price(symbol)
            if latest_price:
                return latest_price
        return current_price

    def _extract_strategy_version(self, strategy_string: str) -> str | None:
        """Extracts the version tag from the strategy name string."""
        if "0.5" in strategy_string:
            return "0.5"
        if "1.0" in strategy_string:
            return "1.0"
        return None

    def _build_view_data(
        self,
        params: ViewBuildParams,
    ) -> TradeViewData:
        """Assembles and returns a TradeViewData dictionary."""
        entry_date = params.trade.get("entry_date")
        exit_date = params.trade.get("exit_date")
        signal_context_val = params.trade.get("signal_context")
        exit_reason_val = params.trade.get("exit_reason")

        stop_loss_val = params.trade.get("current_stop_loss")
        stop_loss = float(str(stop_loss_val)) if stop_loss_val is not None else 0.0

        target_val = params.trade.get("current_target")
        target = float(str(target_val)) if target_val is not None else 0.0

        budget_val = params.trade.get("budget")
        budget = float(str(budget_val)) if budget_val is not None else 0.0

        return {
            "id": str(params.trade.get("id", "")),
            "symbol": str(params.trade.get("symbol", "")),
            "strategy": str(params.trade.get("strategy", "")),
            "version": self._extract_strategy_version(
                str(params.trade.get("strategy", ""))
            ),
            "status": str(params.trade.get("status", "")),
            "entry_date": str(entry_date) if entry_date else None,
            "exit_date": str(exit_date) if exit_date else None,
            "entry_price": params.prices["entry"],
            "exit_price": params.prices["exit"],
            "current_price": params.prices["current"],
            "initial_size": int(params.prices["initial_size"]),
            "current_size": int(params.prices["current_size"]),
            "current_stop_loss": stop_loss,
            "current_target": target,
            "budget": budget,
            "signal_context": (
                str(signal_context_val) if signal_context_val is not None else None
            ),
            "exit_reason": (
                str(exit_reason_val) if exit_reason_val is not None else None
            ),
            "stop_loss": stop_loss,
            "take_profit": 0.0,
            "display_entry": params.display_entry,
            "display_exit": params.display_exit,
            "days_held": params.days_held,
            "unrealized_pnl": float(str(params.pnl_data["unrealized_pnl"])),
            "realized_pnl": float(str(params.pnl_data["realized_pnl"])),
            "pnl_percentage": float(str(params.pnl_data["pnl_percentage"])),
            "is_critical": bool(params.pnl_data["is_critical"]),
            "progress": float(str(params.pnl_data["progress"])),
            "display_size": params.prices["initial_size"],
            "sparkline": "",
            "max_days": None,
            "context": params.context_dict,
            "tws_status": None,
            "tws_orders": [],
        }

    def generate_sparkline(
        self, dates: list[str], prices: list[float], is_positive: bool
    ) -> str:
        """Generates a minimalistic sparkline chart."""
        return render_sparkline(dates, prices, is_positive)

    def generate_donut_chart(
        self, labels: list[str], values: list[float], colors: list[str]
    ) -> str:
        """Generates a donut chart."""
        return render_donut_chart(labels, values, colors)

    def attach_sparklines(
        self,
        trades: list[TradeViewData],
        reference_date: pd.Timestamp | None = None,
    ) -> None:
        """Batch-fetches price history and attaches sparklines to each trade.

        Args:
            trades: List of prepared trade view objects.
            reference_date: Override for the current date (injectable for tests).
                            Defaults to the current US trading date when None.
        """
        if not trades:
            return

        today = (
            reference_date
            if reference_date is not None
            else get_current_us_trading_timestamp()
        )
        start_date = (today - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        symbols = list({trade["symbol"] for trade in trades})

        history_dataframe = self.market_repository.get_batch_history_raw(
            symbols, start_date, today.strftime("%Y-%m-%d")
        )

        history_by_symbol = (
            {
                str(symbol_key): group_frame
                for symbol_key, group_frame in history_dataframe.sort_values(
                    "date"
                ).groupby("symbol")
            }
            if not history_dataframe.empty
            else {}
        )

        for trade in trades:
            symbol = trade["symbol"]
            rows = history_by_symbol.get(symbol)

            if rows is not None and not rows.empty:
                dates = rows["date"].tolist()
                prices = rows["close"].tolist()

                # Determine color based on PnL first, else directional price action
                direction = str(
                    (trade.get("context") or {}).get("direction", "long")
                ).lower()
                is_positive = (
                    prices[-1] <= prices[0]
                    if direction == "short"
                    else prices[-1] >= prices[0]
                )
                if trade["unrealized_pnl"] != 0:
                    is_positive = trade["unrealized_pnl"] > 0

                trade["sparkline"] = self.generate_sparkline(dates, prices, is_positive)

    def _preload_batch_cache(
        self, trades: Sequence[dict[str, object]]
    ) -> _TradeViewBatchCache:
        """Preloads market data in batch queries to eliminate N+1 SQLite lookups."""
        if not trades:
            return _TradeViewBatchCache()

        trading_dates_by_symbol = self._preload_trading_dates(trades)
        latest_prices = self._preload_latest_prices(trades)
        bounce_bandit_histories = self._preload_bounce_bandit_histories(trades)
        return _TradeViewBatchCache(
            latest_prices=latest_prices,
            trading_dates_by_symbol=trading_dates_by_symbol,
            bounce_bandit_histories=bounce_bandit_histories,
        )

    def _preload_trading_dates(
        self, trades: Sequence[dict[str, object]]
    ) -> dict[str, list[str]] | None:
        """Batch-loads sorted 1D trading dates for all trades having an entry_date."""
        symbols: list[str] = []
        min_start: str | None = None
        max_end: str | None = None
        today_str = get_current_us_trading_date().strftime("%Y-%m-%d")

        for trade in trades:
            entry_date = trade.get("entry_date")
            symbol = str(trade.get("symbol", ""))
            if not entry_date or not symbol:
                continue
            symbols.append(symbol)
            start_str = str(entry_date).split(" ")[0]
            exit_date = trade.get("exit_date")
            end_str = str(exit_date).split(" ")[0] if exit_date else today_str
            if min_start is None or start_str < min_start:
                min_start = start_str
            if max_end is None or end_str > max_end:
                max_end = end_str

        if not symbols or min_start is None or max_end is None:
            return None

        raw_batch = self.market_repository.get_trading_dates_batch(
            symbols, start_date=min_start, end_date=max_end
        )
        return raw_batch if isinstance(raw_batch, dict) else None

    def _preload_latest_prices(
        self, trades: Sequence[dict[str, object]]
    ) -> dict[str, float] | None:
        """Batch-loads latest close prices for ACTIVE trades missing current_price."""
        zero_price_symbols = [
            str(trade.get("symbol", ""))
            for trade in trades
            if trade.get("status") == TradeStatus.ACTIVE
            and float(str(trade.get("current_price") or 0.0)) == 0.0
            and trade.get("symbol")
        ]
        if not zero_price_symbols:
            return None
        raw_prices = self.market_repository.get_latest_prices_batch(zero_price_symbols)
        return raw_prices if isinstance(raw_prices, dict) else None

    def _preload_bounce_bandit_histories(
        self, trades: Sequence[dict[str, object]]
    ) -> dict[str, pd.DataFrame] | None:
        """Batch-loads 1D histories for BounceBandit trades missing dynamic indicators."""
        symbols: list[str] = []
        min_lookback_start: str | None = None

        for trade in trades:
            if not self.is_strategy_match(trade, Strategies.BounceBandit):
                continue
            context_dict = self._parse_context(trade)
            if (
                context_dict.get("sma_8") is not None
                and context_dict.get("target") is not None
            ):
                continue
            symbol = str(trade.get("symbol", ""))
            if not symbol:
                continue
            symbols.append(symbol)
            start_date = _resolve_lookback_start_date(
                trade.get("entry_date") or trade.get("created_at"), lookback_days=60
            )
            if min_lookback_start is None or start_date < min_lookback_start:
                min_lookback_start = start_date

        if not symbols or min_lookback_start is None:
            return None

        unique_symbols = list(dict.fromkeys(symbols))
        batch_df = self.market_repository.get_batch_history_raw(
            unique_symbols, start_date=min_lookback_start
        )
        if not isinstance(batch_df, pd.DataFrame):
            return None
        if batch_df.empty or "symbol" not in batch_df.columns:
            return {sym: pd.DataFrame() for sym in unique_symbols}

        histories: dict[str, pd.DataFrame] = {
            sym: pd.DataFrame() for sym in unique_symbols
        }
        for sym, group_df in batch_df.groupby("symbol", sort=False):
            histories[str(sym)] = group_df.drop(columns=["symbol"]).reset_index(
                drop=True
            )
        return histories

    def get_trades(
        self,
        strategies: Sequence[str] | str | None = None,
        status: str = TradeStatus.ACTIVE,
        exclude_exit_reasons: Sequence[str] | None = None,
    ) -> list[TradeViewData]:
        """
        Fetches and prepares trades, optionally filtering by strategy and exclusion criteria.

        Args:
            strategies: Strategy name or list of names to include.
            status: Trade status to fetch (default: ACTIVE).
            exclude_exit_reasons: List of ExitReasons to exclude (e.g. ['EXPIRED']).
        """
        raw_trades = self.trade_repository.get_by_status([status])
        filtered_trades: list[dict[str, object]] = []

        for trade in raw_trades:
            if strategies and not self.is_strategy_match(trade, strategies):
                continue
            if exclude_exit_reasons:
                trade_exit_reason = trade.get("exit_reason")
                if trade_exit_reason and trade_exit_reason in exclude_exit_reasons:
                    continue
            filtered_trades.append(trade)

        batch_cache = self._preload_batch_cache(filtered_trades)
        return [
            self.prepare_trade_view(trade, batch_cache=batch_cache)
            for trade in filtered_trades
        ]

    def _calculate_open_pnl_5d_change(
        self,
        active_trades: list[TradeViewData],
        reference_date: pd.Timestamp | None = None,
    ) -> float:
        """Calculates 5-day Open PnL change for active trades.

        Args:
            active_trades: List of active trade view objects.
            reference_date: Optional timestamp override for reference date.

        Returns:
            float: Aggregated 5-day Open PnL change in base currency.
        """
        if not active_trades:
            return 0.0

        today = (
            reference_date
            if reference_date is not None
            else get_current_us_trading_timestamp()
        )
        start_date = (today - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        symbols = list({trade["symbol"] for trade in active_trades})

        history_dataframe = self.market_repository.get_batch_history_raw(
            symbols, start_date, today.strftime("%Y-%m-%d")
        )
        if history_dataframe.empty:
            return 0.0

        history_by_symbol = {
            str(symbol_key): group_frame
            for symbol_key, group_frame in history_dataframe.sort_values(
                "date"
            ).groupby("symbol")
        }
        empty_frame = pd.DataFrame()
        total_5d_change = 0.0
        for trade in active_trades:
            rows = history_by_symbol.get(trade["symbol"], empty_frame)
            total_5d_change += calculate_single_trade_5d_change(trade, rows)

        return total_5d_change

    @staticmethod
    def _format_signal_timestamp(raw_timestamp: str) -> str:
        """Formats an ISO or space-separated timestamp to 'YYYY-MM-DD HH:MM'."""
        parts = raw_timestamp.replace("T", " ").split(" ")
        if len(parts) < MIN_TIMESTAMP_SPLIT_PARTS:
            return parts[0]
        return f"{parts[0]} {parts[1].split('.')[0][:5]}"

    def get_latest_signal_date(self) -> str | None:
        """Fetches the latest updated_at timestamp from the trades table in signals.db."""
        if self.trade_repository:
            try:
                latest_timestamp = self.trade_repository.get_latest_updated_at()
            except (sqlite3.Error, RuntimeError, ValueError, TypeError) as query_error:
                logger.warning("Failed to query trades updated_at: %s", query_error)
            else:
                if latest_timestamp:
                    return self._format_signal_timestamp(latest_timestamp)

        if not self.market_repository:
            return None

        try:
            return self.market_repository.get_latest_updated_at()
        except (sqlite3.Error, RuntimeError, ValueError, TypeError) as query_error:
            logger.warning("Failed to query market_prices updated_at: %s", query_error)
            return None

    def get_portfolio_summary(
        self,
        active_trades: list[TradeViewData],
        reference_date: pd.Timestamp | None = None,
        closed_trades: list[TradeViewData] | None = None,
    ) -> dict[str, float | int | str | None]:
        """Calculates summary metrics for active trades."""
        total_invested_decimal = sum(
            (
                _safe_decimal(trade.get("entry_price"))
                * (
                    _safe_decimal(trade.get("current_size"))
                    if _safe_decimal(trade.get("current_size")) > _ZERO_DECIMAL
                    else _safe_decimal(trade.get("initial_size"))
                )
                for trade in active_trades
            ),
            _ZERO_DECIMAL,
        )
        total_open_pnl_decimal = sum(
            (_safe_decimal(trade.get("unrealized_pnl")) for trade in active_trades),
            _ZERO_DECIMAL,
        )
        total_invested = float(total_invested_decimal)
        total_open_pnl = float(total_open_pnl_decimal)
        open_pnl_5d_change = self._calculate_open_pnl_5d_change(
            active_trades, reference_date=reference_date
        )

        if closed_trades is None:
            closed_trades = self.get_trades(
                status=TradeStatus.CLOSED,
                exclude_exit_reasons=[ExitReason.EXPIRED, ExitReason.INVALIDATED],
            )

        win_rate, profit_factor, sqn = calculate_closed_trades_portfolio_metrics(
            closed_trades
        )

        return {
            "invested": total_invested,
            "open_pnl": total_open_pnl,
            "open_pnl_5d_change": open_pnl_5d_change,
            "equity": DEFAULT_PORTFOLIO_EQUITY_BASE + total_open_pnl,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "sqn": sqn,
            "count": len(active_trades),
            "last_updated": self.get_latest_signal_date(),
        }

    def get_closed_summary(
        self, closed_trades: list[TradeViewData]
    ) -> dict[str, float | int]:
        """Calculates summary metrics for closed trades."""
        total_pnl_decimal = sum(
            (_safe_decimal(trade.get("realized_pnl")) for trade in closed_trades),
            _ZERO_DECIMAL,
        )
        count = len(closed_trades)
        average_pnl = float(total_pnl_decimal / count) if count > 0 else 0.0

        return {
            "total_pnl": float(total_pnl_decimal),
            "count": count,
            "average_pnl": average_pnl,
        }

    def group_trades_by_symbol(
        self, trades: list[TradeViewData]
    ) -> list[dict[str, object]]:
        """Groups active trades by symbol."""
        return group_trades_by_symbol(trades)

    def group_trades_history(
        self, trades: list[TradeViewData]
    ) -> list[dict[str, object]]:
        """Groups closed trades by Symbol + Entry Date."""
        return group_trades_history(trades)

    def get_index_stats(
        self, trades: list[TradeViewData]
    ) -> dict[str, dict[str, object]]:
        """Aggregates PnL statistics by Index (SPX, NDX, etc.)."""
        return compute_index_stats(trades)

    def get_weekday_stats(
        self, trades: list[TradeViewData]
    ) -> dict[int, dict[str, object]]:
        """Aggregates PnL statistics by entry weekday."""
        return compute_weekday_stats(trades)

    def get_broker_summary(self) -> dict[str, dict[str, object]]:
        """Calculates performance metrics from trades_settlement grouped by strategy."""
        return build_broker_summary(self.broker_repository)

    def get_broker_settlements(self) -> list[SettlementRecord]:
        """Retrieves closed trade settlements with execution details attached."""
        return build_broker_settlements(self.broker_repository)

    def get_reconciliation_discrepancies(self) -> list[dict[str, object]]:
        """Compares local signals.db trades with TWS executions in trading.db.

        Ignores manual strategies 'SplitTarget' and 'HoldTarget'.
        """
        return build_reconciliation_discrepancies(
            self.trade_repository,
            self.broker_repository,
            self.resolve_strategy,
        )

    def get_broker_active_trades(self) -> list[ActivePositionRecord]:
        """Loads active trades/positions directly from TWS trading.db executions."""
        return build_broker_active_trades(
            self.broker_repository, self.market_repository
        )

    def get_broker_capital_allocation(
        self, positions: Sequence[ActivePositionRecord | Mapping[str, object]]
    ) -> CapitalAllocationSummary:
        """Computes strategy capital allocation from active positions and IBKR metrics."""
        account_metrics = (
            self.broker_repository.get_account_metrics()
            if self.broker_repository is not None
            else None
        )
        return calculate_capital_allocation(positions, account_metrics=account_metrics)

    def get_broker_active_orders(self) -> list[dict[str, object]]:
        """Fetches active submitted and presubmitted orders from TWS broker database."""
        return build_broker_active_orders(self.broker_repository)

    def get_broker_error_orders(self) -> list[dict[str, object]]:
        """Fetches orders with error status from TWS broker database."""
        return build_broker_error_orders(self.broker_repository)

    def get_reality_check_positions(
        self, strategy_filter: str | None = None
    ) -> list[PositionRealityCheck]:
        """Retrieves matched active positions between backtest signals and broker."""
        if self.broker_repository is None:
            return []
        signals_active = self.trade_repository.get_active_trades()
        broker_active = [dict(p) for p in self.get_broker_active_trades()]
        return match_active_positions(signals_active, broker_active, strategy_filter)

    def get_reality_check_history(
        self, strategy_filter: str | None = None
    ) -> list[HistoryRealityCheck]:
        """Retrieves matched closed trades between backtest signals and broker settlements."""
        if self.broker_repository is None:
            return []
        signals_closed = self.trade_repository.get_by_status(TradeStatus.CLOSED)
        broker_settlements = [dict(s) for s in self.get_broker_settlements()]
        return match_closed_history(signals_closed, broker_settlements, strategy_filter)

    def get_reality_check_summary(
        self,
        positions: Sequence[PositionRealityCheck],
        history: Sequence[HistoryRealityCheck],
        total_secondary_pnl: Decimal = _ZERO_DECIMAL,
    ) -> RealityCheckSummary:
        """Computes aggregate KPIs for the Reality Check view."""
        return compute_reality_check_summary(
            positions, history, total_secondary_pnl=total_secondary_pnl
        )

    def get_reality_check_cost_breakdown(
        self,
        commissions_amount: Decimal = _ZERO_DECIMAL,
        commissions_count: int = 0,
        commissions_currency: str = "$",
    ) -> BrokerCostBreakdown:
        """Retrieves and computes structured secondary cost breakdowns from trading.db."""
        raw_rows = (
            self.broker_repository.get_cash_ledger_aggregates()
            if self.broker_repository is not None
            else []
        )
        return compute_broker_cost_breakdown(
            raw_rows,
            commissions_amount=commissions_amount,
            commissions_count=commissions_count,
            commissions_currency=commissions_currency,
        )

    def get_reality_check_equity_curve(
        self,
        history: Sequence[HistoryRealityCheck],
    ) -> list[EquityPoint]:
        """Computes points for the cumulative dual-equity curve."""
        return compute_dual_equity_curve(history)

    def get_trade_chart_context(self, trade_id: int | str) -> TradeChartContext | None:
        """Prepares market candles and trade execution context for chart visualization."""
        raw_trade = self.trade_repository.get_trade(trade_id)
        if not raw_trade:
            return None

        trade_view = self.prepare_trade_view(raw_trade)
        symbol = str(raw_trade.get("symbol") or "")
        if not symbol:
            return None

        entry_raw = raw_trade.get("entry_date")
        entry_str = str(entry_raw)[:10] if entry_raw else None
        exit_raw = raw_trade.get("exit_date")
        exit_str = str(exit_raw)[:10] if exit_raw else None

        start_date, end_date = _calculate_chart_date_range(entry_str, exit_str)
        dataframe = self.market_repository.get_symbol_history_raw(
            symbol=symbol, start_date=start_date
        )

        return build_trade_chart_context(
            raw_trade=raw_trade,
            trade_view=trade_view,
            market_dataframe=dataframe,
            start_date=start_date,
            end_date=end_date,
        )
