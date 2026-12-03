import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict, cast

import pandas as pd
import plotly.graph_objects as go

from ...const import (
    FUTURES_CONTINUOUS_MAPPING,
    STRATEGY_ALIASES,
    ExitReason,
    IndexAliases,
    Strategies,
    TargetColumn,
    TradeStatus,
)
from ...database.repositories.broker import (
    ActivePositionRecord,
    BrokerRepository,
    ExecutionRecord,
    SettlementRecord,
)
from ...database.repositories.market import MarketRepository
from ...database.repositories.trade import TradeRepository
from ...tools import metrics
from ...types import TradeData
from .reality_check import (
    FUTURES_STRATEGY_MAP,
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

logger = logging.getLogger(__name__)

CRITICAL_STOP_LOSS_THRESHOLD: float = 0.01
MIN_HISTORY_FOR_BOUNCE_BANDIT_DAILY_UPDATE: int = 8
MIN_SERIES_LENGTH_FOR_SQN: int = 2
MIN_ROWS_FOR_PREVIOUS_CANDLE: int = 2
MIN_TIMESTAMP_SPLIT_PARTS: int = 2


@dataclass(frozen=True)
class ViewBuildParams:
    """Encapsulates parameters for constructing a TradeViewData object."""

    trade: dict[str, object]
    context_dict: dict[str, object]
    display_entry: str
    display_exit: str
    days_held: int
    prices: dict[str, float]
    pnl_data: dict[str, object]


@dataclass
class StrategyMetricAccumulator:
    """Accumulator for computing broker strategy statistics."""

    pnl: float = 0.0
    fees: float = 0.0
    total_count: int = 0
    win_count: int = 0
    slippage_sum: float = 0.0


def _resolve_settlement_strategy_keys(
    trade_group_id: str, available_keys: set[str]
) -> list[str]:
    """Resolves mapped accumulator keys for a trade group identifier."""
    parts = trade_group_id.split("_")
    raw_strat = parts[1] if len(parts) > 1 else ""
    mapped = _map_order_strategy_filter(raw_strat)
    keys = ["all"]
    if mapped in available_keys and mapped != "all":
        keys.append(mapped)
    return keys


def _accumulate_settlement(
    accumulators: dict[str, StrategyMetricAccumulator],
    settlement: SettlementRecord,
) -> None:
    """Accumulates PnL, fees, and slippage for a settlement into strategy accumulators."""
    trade_group_identifier = str(settlement.get("trade_group_id") or "")
    mapped_keys = _resolve_settlement_strategy_keys(
        trade_group_identifier, set(accumulators)
    )

    net_pnl = float(str(settlement.get("net_pnl") or 0.0))
    slippage = float(str(settlement.get("price_diff_slippage") or 0.0))
    commission = float(str(settlement.get("total_commissions") or 0.0))

    for key in mapped_keys:
        acc = accumulators[key]
        acc.pnl += net_pnl
        acc.fees += commission
        acc.total_count += 1
        acc.slippage_sum += slippage
        if net_pnl > 0:
            acc.win_count += 1


def _format_accumulator_metrics(acc: StrategyMetricAccumulator) -> dict[str, Any]:
    """Formats accumulated broker metrics into presentation dictionary."""
    pnl_text = f"+{acc.pnl:,.0f}" if acc.pnl > 0 else f"{acc.pnl:,.0f}"
    winrate = (
        f"{(acc.win_count / acc.total_count) * 100:.1f}%"
        if acc.total_count > 0
        else "0.0%"
    )
    avg_slippage = acc.slippage_sum / acc.total_count if acc.total_count > 0 else 0.0
    slippage_text = (
        f"+{avg_slippage:.2f}" if avg_slippage > 0 else f"{avg_slippage:.2f}"
    )
    return {
        "pnl": acc.pnl,
        "pnlText": pnl_text,
        "winrate": winrate,
        "slippage": slippage_text,
        "fees": acc.fees,
        "win_count": acc.win_count,
        "total_count": acc.total_count,
        "slippage_sum": acc.slippage_sum,
    }


def _parse_trade_group_identifier(trade_group_id: str) -> tuple[str, str, str]:
    """Extracts local_trade_id, symbol, and strategy_name from trade_group_id."""
    parts = trade_group_id.split("_")
    local_trade_id = parts[0] if parts else ""
    symbol = parts[-1] if len(parts) > 1 else ""
    if len(parts) > MIN_ROWS_FOR_PREVIOUS_CANDLE:
        strategy_name = "_".join(parts[1:-1])
    else:
        strategy_name = parts[1] if len(parts) > 1 else ""
    return local_trade_id, symbol, strategy_name


def _extract_execution_timeline(
    executions: list[ExecutionRecord],
) -> tuple[str, int, int]:
    """Extracts first entry date, holding period in days, and total buy quantity."""
    if not executions:
        return "", 0, 0

    timestamps = []
    buy_quantity = 0
    for e in executions:
        if e.get("executed_at"):
            ts = pd.Timestamp(str(e["executed_at"]))
            if ts.tzinfo is not None:
                ts = ts.tz_convert(None).tz_localize(None)
            timestamps.append(ts)
        if e.get("action") == "BUY":
            buy_quantity += int(e.get("qty") or 0)

    if not timestamps:
        return "", 0, buy_quantity

    executed_dates = sorted(timestamps)
    first_date = executed_dates[0].date()
    last_date = executed_dates[-1].date()
    entry_date_str = str(first_date)
    days_held = max(0, (last_date - first_date).days)
    return entry_date_str, days_held, buy_quantity


def _enrich_single_settlement(
    settlement: SettlementRecord, executions: list[ExecutionRecord]
) -> None:
    """Attaches execution lists and computes summary metrics on a single settlement."""
    trade_group_identifier = str(settlement.get("trade_group_id") or "")
    local_id, symbol, strat_name = _parse_trade_group_identifier(trade_group_identifier)
    entry_date_str, days_held, buy_qty = _extract_execution_timeline(executions)

    settlement["executions"] = executions
    settlement["local_trade_id"] = local_id
    settlement["symbol"] = symbol
    settlement["strategy_name"] = strat_name
    settlement["entry_date"] = entry_date_str
    settlement["days_held"] = days_held
    settlement["quantity"] = buy_qty

    entry_price = float(str(settlement.get("avg_entry_price") or 0.0))
    exit_price = float(str(settlement.get("avg_exit_price") or 0.0))
    settlement["pnl_percentage"] = (
        ((exit_price - entry_price) / entry_price * 100) if entry_price > 0 else 0.0
    )
    settlement["strategy_filter"] = _map_order_strategy_filter(strat_name)


def _resolve_local_symbol_state(
    symbol_trades: list[dict[str, object]],
) -> tuple[str, float]:
    """Resolves local trade status (ACTIVE or CLOSED) and position size for a symbol."""
    active_trades = [t for t in symbol_trades if t.get("status") == "ACTIVE"]
    if active_trades:
        size_val = (
            active_trades[0].get("current_size")
            or active_trades[0].get("initial_size")
            or 0.0
        )
        return "ACTIVE", float(str(size_val))
    return "CLOSED", 0.0


class SymbolTradeGroup(TypedDict):
    """Grouped active trades for a single symbol."""

    symbol: str
    total_pnl: float
    total_invested: float
    total_pnl_percentage: float
    variants: list["TradeViewData"]
    variant_05: "TradeViewData | None"
    variant_10: "TradeViewData | None"
    total_quantity: int
    max_days: int
    green_candle_count: int


class HistoryTradeGroup(TypedDict):
    """Grouped closed trade history records."""

    symbol: str
    entry_date: str
    max_exit: str
    display_index: str
    trades: list["TradeViewData"]


STRATEGY_FILTER_TOKEN_MAP: tuple[tuple[str, str], ...] = (
    ("dip", "DipBuyer"),
    ("turnover", "TurnoverTiming"),
    ("twopercent", "TwoPercent"),
    ("percent", "TwoPercent"),
    ("ndx", "NDXMomentum"),
    ("momentum", "NDXMomentum"),
    ("tgim", "TGIM"),
    ("bridge", "BridgeScout"),
    ("scout", "BridgeScout"),
    ("bounce", "BounceBandit"),
    ("bandit", "BounceBandit"),
    ("wounded", "WoundedBullSprint"),
    ("bull", "WoundedBullSprint"),
    ("wbs", "WoundedBullSprint"),
)


def map_strategy_filter_key(
    strategy_name: str, fallback_to_unknown: bool = False
) -> str:
    """Maps a raw strategy name to a standardized UI filter key."""
    strategy_lower = strategy_name.lower()
    for token, label in STRATEGY_FILTER_TOKEN_MAP:
        if token in strategy_lower:
            return label
    if fallback_to_unknown:
        return strategy_name or "Unknown"
    return strategy_name


@dataclass(frozen=True)
class FutureInstrumentSpec:
    """Instrument specification for derivative futures."""

    multiplier: Decimal
    initial_margin: Decimal
    initial_margin_short: Decimal = Decimal("0.00")
    maintenance_margin: Decimal = Decimal("0.00")
    maintenance_margin_short: Decimal = Decimal("0.00")


FUTURES_INSTRUMENT_SPECS: dict[str, FutureInstrumentSpec] = {
    "MES": FutureInstrumentSpec(
        multiplier=Decimal("5.0"),
        initial_margin=Decimal("3471.98"),
        initial_margin_short=Decimal("2560.80"),
        maintenance_margin=Decimal("2608.00"),
        maintenance_margin_short=Decimal("2328.00"),
    ),
    "MNQ": FutureInstrumentSpec(
        multiplier=Decimal("2.0"),
        initial_margin=Decimal("3800.00"),
        initial_margin_short=Decimal("3100.00"),
        maintenance_margin=Decimal("3040.00"),
        maintenance_margin_short=Decimal("2480.00"),
    ),
    "ES": FutureInstrumentSpec(
        multiplier=Decimal("50.0"),
        initial_margin=Decimal("34719.80"),
        initial_margin_short=Decimal("25608.00"),
        maintenance_margin=Decimal("26080.00"),
        maintenance_margin_short=Decimal("23280.00"),
    ),
    "NQ": FutureInstrumentSpec(
        multiplier=Decimal("20.0"),
        initial_margin=Decimal("38000.00"),
        initial_margin_short=Decimal("31000.00"),
        maintenance_margin=Decimal("30400.00"),
        maintenance_margin_short=Decimal("24800.00"),
    ),
}


def resolve_futures_spec(
    symbol: str, strategy: str = ""
) -> tuple[str, FutureInstrumentSpec] | None:
    """Resolves futures instrument specification from symbol or strategy name.

    Args:
        symbol: Ticker symbol (e.g. 'MES', 'MESM6', 'MNQ', 'AAPL').
        strategy: Strategy identifier (e.g. 'TGIM', 'BounceBandit', 'DipBuyer').

    Returns:
        tuple[str, FutureInstrumentSpec] | None: Matched futures key and spec, or None.
    """
    clean_sym = symbol.upper().strip()
    clean_strat = strategy.lower().replace(" ", "").replace("_", "")

    sorted_keys = sorted(FUTURES_INSTRUMENT_SPECS.keys(), key=len, reverse=True)
    for fut_key in sorted_keys:
        if clean_sym.startswith(fut_key):
            return fut_key, FUTURES_INSTRUMENT_SPECS[fut_key]

    for fut_strat, fut_key in FUTURES_STRATEGY_MAP.items():
        if fut_strat.lower() in clean_strat:
            if fut_key in FUTURES_INSTRUMENT_SPECS:
                return fut_key, FUTURES_INSTRUMENT_SPECS[fut_key]

    return None


def resolve_continuous_future_symbol(symbol: str, strategy: str = "") -> str | None:
    """Resolves a futures contract ticker or strategy proxy to its continuous Yahoo symbol.

    Args:
        symbol: Ticker symbol (e.g. 'MNQZ6', 'MNQ', 'MESZ6', 'QQQ').
        strategy: Optional strategy identifier (e.g. 'BounceBandit', 'TGIM').

    Returns:
        str | None: Continuous future symbol (e.g. 'MNQ=F', 'MES=F'), or None if not a future.
    """
    fut_match = resolve_futures_spec(symbol, strategy)
    if fut_match is not None:
        fut_key = fut_match[0]
        return FUTURES_CONTINUOUS_MAPPING.get(fut_key, f"{fut_key}=F")
    return None


@dataclass(frozen=True)
class StrategyCapitalAllocation:
    """Represents capital deployed for a single strategy."""

    strategy_key: str
    strategy_label: str
    invested_capital: Decimal
    market_value: Decimal
    unrealized_pnl: Decimal
    pnl_percentage: float
    allocation_percentage: float
    position_count: int
    color_class: str
    notional_exposure: Decimal = Decimal("0.00")
    is_derivative: bool = False
    is_cash: bool = False


@dataclass(frozen=True)
class CapitalAllocationSummary:
    """Aggregated portfolio capital exposure across strategies."""

    total_invested: Decimal
    total_positions: int
    strategies: tuple[StrategyCapitalAllocation, ...]
    free_cash: Decimal = Decimal("0.00")
    total_capital: Decimal = Decimal("0.00")
    net_liquidation: Decimal = Decimal("0.00")
    available_funds: Decimal = Decimal("0.00")
    buying_power: Decimal = Decimal("0.00")
    cushion_pct: float = 0.0
    metrics_updated_at: str | None = None

    @property
    def invested_percentage(self) -> float:
        """Percentage of total capital invested in active positions."""
        if self.total_capital > Decimal("0.00"):
            return float((self.total_invested / self.total_capital) * 100)
        return 100.0 if self.total_invested > Decimal("0.00") else 0.0

    @property
    def cash_percentage(self) -> float:
        """Percentage of total capital held in free cash."""
        if self.total_capital > Decimal("0.00"):
            return float((self.free_cash / self.total_capital) * 100)
        return 0.0

    @property
    def total_market_value(self) -> Decimal:
        """Total current market value of all non-cash positions."""
        return sum(
            (s.market_value for s in self.strategies if not s.is_cash),
            Decimal("0.00"),
        )

    @property
    def total_unrealized_pnl(self) -> Decimal:
        """Total open unrealized PnL of all non-cash positions."""
        return sum(
            (s.unrealized_pnl for s in self.strategies if not s.is_cash),
            Decimal("0.00"),
        )


STRATEGY_COLOR_MAP: dict[str, str] = {
    "DipBuyer": "bg-indigo-500",
    "Dip Buyer": "bg-indigo-500",
    "TurnoverTiming": "bg-amber-500",
    "Turnover": "bg-amber-500",
    "TwoPercent": "bg-purple-500",
    "Two Percent": "bg-purple-500",
    "NDXMomentum": "bg-rose-500",
    "NDX Momentum": "bg-rose-500",
    "TGIM": "bg-sky-500",
    "BridgeScout": "bg-teal-500",
    "Bridge Scout": "bg-teal-500",
    "BounceBandit": "bg-violet-500",
    "Bounce Bandit": "bg-violet-500",
    "WoundedBullSprint": "bg-emerald-600",
    "Wounded Bull Sprint": "bg-emerald-600",
    "FreeCash": "bg-emerald-500",
    "Free Cash": "bg-emerald-500",
}
DEFAULT_STRATEGY_COLOR: str = "bg-slate-400"

STRATEGY_DISPLAY_LABEL_MAP: dict[str, str] = {
    "DipBuyer": "Dip Buyer",
    "TurnoverTiming": "Turnover",
    "TwoPercent": "Two Percent",
    "NDXMomentum": "NDX Momentum",
    "TGIM": "TGIM",
    "BridgeScout": "Bridge Scout",
    "BounceBandit": "Bounce Bandit",
    "WoundedBullSprint": "Wounded Bull Sprint",
    "FreeCash": "Free Cash",
}


def _safe_decimal(value: object, default: Decimal = Decimal("0.00")) -> Decimal:
    """Safely converts an object to Decimal without raising InvalidOperation."""
    if value is None:
        return default
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return default


def _safe_float(value: object, default: float = 0.0) -> float:
    """Safely converts an object to float without raising exceptions."""
    if value is None:
        return default
    try:
        return float(value)  # type: ignore[arg-type]  # guarded numeric/string conversion in try/except
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ParsedAccountMetrics:
    """Parsed and validated IBKR account metrics."""

    free_cash: Decimal
    net_liquidation: Decimal
    available_funds: Decimal
    buying_power: Decimal
    cushion_pct: float
    updated_at: str | None


def _parse_account_metrics(
    account_metrics: Mapping[str, Any] | None,
) -> ParsedAccountMetrics:
    """Extracts and validates numeric fields from raw IBKR account metrics."""
    is_valid_metrics = isinstance(account_metrics, Mapping) and not hasattr(
        account_metrics, "_mock_return_value"
    )
    if not is_valid_metrics or account_metrics is None:
        return ParsedAccountMetrics(
            free_cash=Decimal("0.00"),
            net_liquidation=Decimal("0.00"),
            available_funds=Decimal("0.00"),
            buying_power=Decimal("0.00"),
            cushion_pct=0.0,
            updated_at=None,
        )

    raw_free_cash = account_metrics.get("total_cash_value")
    raw_updated_at = account_metrics.get("updated_at")
    metrics_updated_at = (
        str(raw_updated_at)
        if raw_updated_at and not hasattr(raw_updated_at, "_mock_return_value")
        else None
    )
    return ParsedAccountMetrics(
        free_cash=_safe_decimal(raw_free_cash),
        net_liquidation=_safe_decimal(account_metrics.get("net_liquidation")),
        available_funds=_safe_decimal(account_metrics.get("available_funds")),
        buying_power=_safe_decimal(account_metrics.get("buying_power")),
        cushion_pct=_safe_float(account_metrics.get("cushion_pct")),
        updated_at=metrics_updated_at,
    )


@dataclass
class StrategyMetricsAggregation:
    """Intermediate aggregates for position capital calculation."""

    totals: dict[str, Decimal]
    market_values: dict[str, Decimal]
    notionals: dict[str, Decimal]
    pnls: dict[str, Decimal]
    is_deriv: dict[str, bool]
    counts: dict[str, int]


def _aggregate_strategy_metrics(
    positions: Sequence[ActivePositionRecord | Mapping[str, Any]],
) -> StrategyMetricsAggregation:
    """Aggregates invested capital, market value, and PnL per strategy."""
    agg = StrategyMetricsAggregation(
        totals={},
        market_values={},
        notionals={},
        pnls={},
        is_deriv={},
        counts={},
    )
    for pos in positions:
        raw_strat = str(pos.get("strategy_filter") or pos.get("strategy") or "Sonstige")
        strat_key = map_strategy_filter_key(raw_strat, fallback_to_unknown=True)
        symbol = str(pos.get("symbol") or "")

        size = Decimal(str(pos.get("current_size") or 0))
        entry_price = Decimal(str(pos.get("entry_price") or 0))
        current_price = Decimal(
            str(pos.get("current_price") or pos.get("entry_price") or 0)
        )

        fut_match = resolve_futures_spec(symbol, raw_strat)
        if fut_match is not None:
            _, spec = fut_match
            margin_per_contract = (
                spec.initial_margin_short
                if size < Decimal("0.00")
                and spec.initial_margin_short > Decimal("0.00")
                else spec.initial_margin
            )
            invested = abs(size) * margin_per_contract
            notional = abs(size) * current_price * spec.multiplier
            market_val = notional
            unrealized_pnl = (
                (current_price - entry_price) * size * spec.multiplier
                if entry_price > Decimal("0.00")
                else Decimal("0.00")
            )
            is_deriv = True
        else:
            invested = size * entry_price
            market_val = size * current_price
            notional = market_val
            unrealized_pnl = market_val - invested
            is_deriv = False

        agg.totals[strat_key] = agg.totals.get(strat_key, Decimal("0.00")) + invested
        agg.market_values[strat_key] = (
            agg.market_values.get(strat_key, Decimal("0.00")) + market_val
        )
        agg.notionals[strat_key] = (
            agg.notionals.get(strat_key, Decimal("0.00")) + notional
        )
        agg.pnls[strat_key] = agg.pnls.get(strat_key, Decimal("0.00")) + unrealized_pnl
        agg.is_deriv[strat_key] = agg.is_deriv.get(strat_key, False) or is_deriv
        agg.counts[strat_key] = agg.counts.get(strat_key, 0) + 1

    return agg


def calculate_capital_allocation(
    positions: Sequence[ActivePositionRecord | Mapping[str, Any]],
    account_metrics: Mapping[str, Any] | None = None,
) -> CapitalAllocationSummary:
    """Calculates deployed capital and percentage per strategy and free cash.

    For equities, deployed capital equals the invested purchase amount (size * entry_price).
    For futures (derivatives), deployed capital equals the required initial margin
    to maintain realistic portfolio allocation weighting, and PnL incorporates
    the contract point multiplier.
    When account_metrics are provided, Free Cash (total_cash_value) is integrated into
    the portfolio allocation bar and normalized against total capital (invested + cash).

    Args:
        positions: Sequence of active broker position records.
        account_metrics: Optional IBKR account metrics record from trading.db.

    Returns:
        CapitalAllocationSummary: Summary with total invested capital, free cash, and breakdown.
    """
    metrics_data = _parse_account_metrics(account_metrics)

    if not positions and metrics_data.free_cash <= Decimal("0.00"):
        return CapitalAllocationSummary(
            total_invested=Decimal("0.00"),
            total_positions=0,
            strategies=(),
            free_cash=metrics_data.free_cash,
            total_capital=Decimal("0.00"),
            net_liquidation=metrics_data.net_liquidation,
            available_funds=metrics_data.available_funds,
            buying_power=metrics_data.buying_power,
            cushion_pct=metrics_data.cushion_pct,
            metrics_updated_at=metrics_data.updated_at,
        )

    agg = _aggregate_strategy_metrics(positions)
    total_invested = sum(agg.totals.values(), Decimal("0.00"))
    total_positions = len(positions)
    total_capital = (
        total_invested + metrics_data.free_cash
        if metrics_data.free_cash > Decimal("0.00")
        else total_invested
    )

    effective_base = (
        total_capital if total_capital > Decimal("0.00") else total_invested
    )

    allocations: list[StrategyCapitalAllocation] = []
    sorted_strategies = sorted(
        agg.totals.items(), key=lambda item: item[1], reverse=True
    )

    for strat_key, invested in sorted_strategies:
        allocation_pct = (
            float((invested / effective_base) * 100)
            if effective_base > Decimal("0.00")
            else 0.0
        )
        market_val = agg.market_values.get(strat_key, Decimal("0.00"))
        notional_val = agg.notionals.get(strat_key, Decimal("0.00"))
        unrealized_pnl = agg.pnls.get(strat_key, Decimal("0.00"))
        pnl_pct = (
            float((unrealized_pnl / invested) * 100)
            if invested > Decimal("0.00")
            else 0.0
        )
        color = STRATEGY_COLOR_MAP.get(strat_key, DEFAULT_STRATEGY_COLOR)
        label = STRATEGY_DISPLAY_LABEL_MAP.get(strat_key, strat_key)
        allocations.append(
            StrategyCapitalAllocation(
                strategy_key=strat_key,
                strategy_label=label,
                invested_capital=invested,
                market_value=market_val,
                unrealized_pnl=unrealized_pnl,
                pnl_percentage=pnl_pct,
                allocation_percentage=allocation_pct,
                position_count=agg.counts[strat_key],
                color_class=color,
                notional_exposure=notional_val,
                is_derivative=agg.is_deriv.get(strat_key, False),
                is_cash=False,
            )
        )

    if metrics_data.free_cash > Decimal("0.00"):
        cash_allocation_pct = (
            float((metrics_data.free_cash / effective_base) * 100)
            if effective_base > Decimal("0.00")
            else 0.0
        )
        allocations.append(
            StrategyCapitalAllocation(
                strategy_key="FreeCash",
                strategy_label="Free Cash",
                invested_capital=metrics_data.free_cash,
                market_value=metrics_data.free_cash,
                unrealized_pnl=Decimal("0.00"),
                pnl_percentage=0.0,
                allocation_percentage=cash_allocation_pct,
                position_count=0,
                color_class="bg-emerald-500",
                notional_exposure=Decimal("0.00"),
                is_derivative=False,
                is_cash=True,
            )
        )

    return CapitalAllocationSummary(
        total_invested=total_invested,
        total_positions=total_positions,
        strategies=tuple(allocations),
        free_cash=metrics_data.free_cash,
        total_capital=total_capital,
        net_liquidation=metrics_data.net_liquidation,
        available_funds=metrics_data.available_funds,
        buying_power=metrics_data.buying_power,
        cushion_pct=metrics_data.cushion_pct,
        metrics_updated_at=metrics_data.updated_at,
    )


class TradeViewData(TradeData, total=False):
    """
    Extended dictionary for trade view data, inheriting from TradeData.
    Adds display-specific fields.
    """

    # Inherited fields from TradeData: id, symbol, strategy, status, etc.

    # Calculated / Display Fields
    display_entry: str
    display_exit: str
    days_held: int
    unrealized_pnl: float
    pnl_percentage: float
    is_critical: bool
    progress: float
    display_size: float
    sparkline: str
    max_days: int | None
    version: str | None
    current_price: float | None
    stop_loss: float | None
    take_profit: float | None
    tws_status: str | None
    tws_orders: list[object]
    green_candle_count: int | None

    # Context (overrides str | None from TradeData for parsed dict)
    context: dict[str, object]


class TradeCandleRecord(TypedDict):
    """Normalized daily candlestick record for Lightweight Charts."""

    time: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class TradeChartPayload(TypedDict):
    """Payload serialized to JSON for client-side Lightweight Charts."""

    candles: list[TradeCandleRecord]
    entry_date: str | None
    exit_date: str | None
    entry_price: float | None
    exit_price: float | None
    target_price: float | None
    exit_reason: str
    is_profitable: bool


class TradeChartContext(TypedDict):
    """Structured context dictionary passed to the trade_chart_window template."""

    trade: TradeViewData
    chart_payload: TradeChartPayload
    candles_json: str
    entry_date: str | None
    exit_date: str | None
    target_price: float | None
    is_empty: bool


def _calculate_trade_risk(trade: TradeViewData) -> float:
    """Calculates trade risk denominator for R-multiple calculations."""
    entry = float(trade.get("entry_price") or 0.0)
    size = float(trade.get("initial_size") or 0.0)
    stop_val = trade.get("current_stop_loss") or trade.get("stop_loss") or 0.0
    stop = float(str(stop_val))
    if entry > 0 and stop > 0 and entry != stop:
        return abs(entry - stop) * size
    if entry > 0 and size > 0:
        return entry * size * 0.05
    return 1.0


def calculate_closed_trades_portfolio_metrics(
    closed_trades: list[TradeViewData],
) -> tuple[float, float, float]:
    """Computes win_rate, profit_factor, and SQN from closed trades.

    Returns:
        tuple[float, float, float]: (win_rate, profit_factor, sqn)
    """
    try:
        pnl_series = pd.Series(
            [float(t.get("realized_pnl") or 0.0) for t in closed_trades]
        )
        win_rate = (
            metrics.calculate_win_rate(pnl_series) if not pnl_series.empty else 0.0
        )
        profit_factor = (
            metrics.calculate_profit_factor(pnl_series) if not pnl_series.empty else 0.0
        )

        r_list: list[float] = []
        for trade in closed_trades:
            pnl = float(trade.get("realized_pnl") or 0.0)
            risk = _calculate_trade_risk(trade)
            r_list.append(pnl / risk if risk > 0 else 0.0)

        sqn = (
            metrics.calculate_sqn(pd.Series(r_list))
            if len(r_list) >= MIN_SERIES_LENGTH_FOR_SQN
            else 0.0
        )
        return win_rate, profit_factor, sqn
    except Exception as err:
        logger.debug(
            "Failed to calculate closed trade metrics for portfolio summary: %s",
            err,
        )
        return 0.0, 0.0, 0.0


def _extract_past_price_and_date(rows: pd.DataFrame) -> tuple[float, str]:
    """Extracts reference past price and ISO date string from historical rows."""
    past_row = (
        rows.iloc[-2] if len(rows) >= MIN_ROWS_FOR_PREVIOUS_CANDLE else rows.iloc[0]
    )
    past_date_str = str(past_row["date"]).split("T")[0].split(" ")[0]
    return float(past_row["close"]), past_date_str


def _calculate_directional_price_diff(
    past_price: float, current_price: float, direction: str
) -> float:
    """Calculates price difference based on long or short trade direction."""
    if direction == "short":
        return past_price - current_price
    return current_price - past_price


def calculate_single_trade_5d_change(trade: TradeViewData, rows: pd.DataFrame) -> float:
    """Calculates the 5-day Open PnL delta for a single trade given historical price rows."""
    if rows.empty:
        return float(trade.get("unrealized_pnl") or 0.0)

    past_price, past_date_str = _extract_past_price_and_date(rows)

    entry_date_str = str(trade.get("entry_date") or "").split("T")[0].split(" ")[0]
    if entry_date_str and entry_date_str > past_date_str:
        return float(trade.get("unrealized_pnl") or 0.0)

    initial_size = float(trade.get("initial_size") or 0.0)
    current_price_val = trade.get("current_price")
    current_price = (
        float(str(current_price_val)) if current_price_val is not None else past_price
    )
    direction = str(trade.get("context", {}).get("direction", "long")).lower()
    return (
        _calculate_directional_price_diff(past_price, current_price, direction)
        * initial_size
    )


def _resolve_target_price_from_context(context_dict: dict[str, object]) -> float:
    """Extracts target price using hierarchy of target columns."""
    for key in (
        TargetColumn.TARGET_PRICE,
        TargetColumn.TP3,
        TargetColumn.TAKE_PROFIT_3,
        TargetColumn.TP1,
        TargetColumn.TAKE_PROFIT_1,
    ):
        if value := context_dict.get(key):
            try:
                return float(str(value))
            except (ValueError, TypeError):
                continue
    return 0.0


def _calculate_target_progress(
    current_price: float, stop_loss: float, target_price: float
) -> float:
    """Calculates trade progress from stop loss to target price (0-100%)."""
    if stop_loss > 0.0 and target_price > 0.0 and stop_loss != target_price:
        total_range = target_price - stop_loss
        current_distance = current_price - stop_loss
        percentage_value = (current_distance / total_range) * 100
        return max(0.0, min(100.0, percentage_value))
    return 0.0


def _is_stop_loss_critical(current_price: float, stop_loss: float) -> bool:
    """Determines whether current price is critically close to stop loss (< 1%)."""
    if stop_loss > 0.0 and current_price > 0.0:
        distance = abs(current_price - stop_loss)
        return (distance / current_price) < CRITICAL_STOP_LOSS_THRESHOLD
    return False


def _resolve_lookback_start_date(anchor: object | None, lookback_days: int = 60) -> str:
    """Computes lookback start date ISO string from anchor date or current time."""
    now_dt = pd.Timestamp.now()
    if not anchor:
        return str((now_dt - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d"))
    try:
        return str(
            (pd.Timestamp(anchor) - pd.Timedelta(days=lookback_days)).strftime(
                "%Y-%m-%d"
            )
        )
    except (ValueError, TypeError):
        return str((now_dt - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d"))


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

    def resolve_strategy(self, trade: dict[str, object]) -> str:
        """Resolves a trade's strategy string to its Enum value.

        Args:
            trade: The trade record dictionary.

        Returns:
            str: The resolved strategy name.
        """
        raw_strategy_name = str(trade.get("strategy", "")).lower()
        # Check exact match first
        try:
            # Check if it's already a valid Enum value
            Strategies(raw_strategy_name)
        except ValueError as value_error:
            # Not a valid enum member, proceed to alias lookup
            logger.debug(
                "Strategy '%s' is not direct member of Strategies enum: %s",
                raw_strategy_name,
                value_error,
            )

        resolved = STRATEGY_ALIASES.get(raw_strategy_name)
        return resolved if resolved else raw_strategy_name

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
            raw_context = trade.get("signal_context")
            if isinstance(raw_context, str) and raw_context:
                parsed = json.loads(raw_context)
                if isinstance(parsed, dict):
                    return {str(k): v for k, v in parsed.items()}
                return {}
            if isinstance(raw_context, dict):
                return {str(k): v for k, v in raw_context.items()}
            return {}
        except (json.JSONDecodeError, TypeError) as parse_error:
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
    ) -> int:
        """Calculates holding period using trading days.

        Args:
            symbol: The ticker symbol.
            entry_date: Date of trade entry.
            exit_date: Date of trade exit.

        Returns:
            int: Number of trading days held.
        """
        if not entry_date:
            return 0

        start_date_string = str(entry_date).split(" ")[0]
        if exit_date:
            end_date_string = str(exit_date).split(" ")[0]
        else:
            end_date_string = date.today().strftime("%Y-%m-%d")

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
        price_diff = (
            (entry_price - current_price)
            if direction == "short"
            else (current_price - entry_price)
        )
        unrealized_pnl = price_diff * initial_size
        pnl_percentage = (price_diff / entry_price) * 100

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

            if realized_pnl == 0.0 and exit_price > 0:
                if direction == "short":
                    realized_pnl = (entry_price - exit_price) * initial_size
                else:
                    realized_pnl = (exit_price - entry_price) * initial_size

            if direction == "short":
                price_difference = entry_price - exit_price
            else:
                price_difference = exit_price - entry_price

            pnl_percentage = (price_difference / entry_price) * 100

        return realized_pnl, pnl_percentage

    def _enrich_bounce_bandit_context(
        self, trade: dict[str, object], context_dict: dict[str, object]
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

        df_hist = self.market_repository.get_symbol_history_raw(
            symbol, start_date=start_date
        )
        if (
            not df_hist.empty
            and len(df_hist) >= MIN_HISTORY_FOR_BOUNCE_BANDIT_DAILY_UPDATE
        ):
            updates = BounceBanditTradeStrategy().get_daily_updates(
                cast(TradeData, trade), df_hist
            )
            if updates:
                context_dict.update(updates)

    def _extract_trade_prices(self, trade: dict[str, object]) -> dict[str, float]:
        """Extracts and resolves entry, current, size, and exit prices for a trade."""
        entry_price = float(str(trade.get("entry_price") or 0.0))
        raw_current = float(str(trade.get("current_price") or 0.0))
        current_price = self._resolve_current_price(
            str(trade.get("symbol", "")),
            trade.get("status"),
            raw_current,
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
                prices["initial_size"],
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

    def prepare_trade_view(self, trade: dict[str, object]) -> TradeViewData:
        """Transforms a raw trade dict into a strictly typed TradeViewData.

        Args:
            trade: Raw trade record from database.

        Returns:
            TradeViewData: Populated data object for UI representation.
        """
        context_dict = self._parse_context(trade)
        if "indices" not in context_dict and "bucket" in context_dict:
            context_dict["indices"] = context_dict["bucket"]

        self._enrich_bounce_bandit_context(trade, context_dict)
        display_entry, display_exit, days_held = self._extract_dates_and_holding(trade)
        prices = self._extract_trade_prices(trade)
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
        self, trade: dict[str, object]
    ) -> tuple[str, str, int]:
        """Extracts display entry/exit dates and trading days holding period."""
        entry_date = trade.get("entry_date")
        exit_date = trade.get("exit_date")
        display_entry = str(entry_date).split(" ")[0] if entry_date else "-"
        display_exit = str(exit_date).split(" ")[0] if exit_date else "-"
        days_held = self._calculate_days_held(
            str(trade.get("symbol", "")), entry_date, exit_date
        )
        return display_entry, display_exit, days_held

    def _resolve_current_price(
        self, symbol: str, status: object, current_price: float
    ) -> float:
        """Resolves the current price of an active trade if set to 0.0."""
        if status == TradeStatus.ACTIVE and current_price == 0.0:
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
        color = "#10b981" if is_positive else "#ef4444"
        fill_color = (
            "rgba(16, 185, 129, 0.1)" if is_positive else "rgba(239, 68, 68, 0.1)"
        )

        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                line={"color": color, "width": 2, "shape": "spline", "smoothing": 1.3},
                fill="tozeroy",
                fillcolor=fill_color,
                hoverinfo="skip",
            )
        )

        figure.update_layout(
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis={"visible": False},
            yaxis={"visible": False},
            showlegend=False,
            height=50,
            width=120,
        )
        return str(
            figure.to_html(
                full_html=False,
                include_plotlyjs="cdn",
                config={"displayModeBar": False},
            )
        )

    def generate_donut_chart(
        self, labels: list[str], values: list[float], colors: list[str]
    ) -> str:
        """Generates a donut chart."""
        figure = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.8,
                    textinfo="none",
                    hoverinfo="label+percent+value",
                    marker={"colors": colors},
                    sort=False,
                )
            ]
        )

        figure.update_layout(
            margin={"l": 0, "r": 0, "t": 10, "b": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=200,
        )
        return str(
            figure.to_html(
                full_html=False,
                include_plotlyjs="cdn",
                config={"displayModeBar": False},
            )
        )

    def attach_sparklines(
        self,
        trades: list[TradeViewData],
        reference_date: pd.Timestamp | None = None,
    ) -> None:
        """Batch-fetches price history and attaches sparklines to each trade.

        Args:
            trades: List of prepared trade view objects.
            reference_date: Override for the current date (injectable for tests).
                            Defaults to pd.Timestamp.now() when None.
        """
        if not trades:
            return

        today = reference_date if reference_date is not None else pd.Timestamp.now()
        start_date = (today - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        symbols = list({trade["symbol"] for trade in trades})

        history_dataframe = self.market_repository.get_batch_history_raw(
            symbols, start_date, today.strftime("%Y-%m-%d")
        )

        for trade in trades:
            symbol = trade["symbol"]
            rows = history_dataframe[history_dataframe["symbol"] == symbol].sort_values(
                "date"
            )

            if not rows.empty:
                dates = rows["date"].tolist()
                prices = rows["close"].tolist()

                # Determine color based on PnL first, else price action
                is_positive = prices[-1] >= prices[0]
                if trade["unrealized_pnl"] != 0:
                    is_positive = trade["unrealized_pnl"] > 0

                trade["sparkline"] = self.generate_sparkline(dates, prices, is_positive)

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
        view_models = []

        for trade in raw_trades:
            # Strategy Filter
            if strategies:
                if not self.is_strategy_match(trade, strategies):
                    continue

            # Exit Reason Exclusion Filter
            if exclude_exit_reasons:
                trade_exit_reason = trade.get("exit_reason")
                if trade_exit_reason and trade_exit_reason in exclude_exit_reasons:
                    continue

            view_models.append(self.prepare_trade_view(trade))

        return view_models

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

        today = reference_date if reference_date is not None else pd.Timestamp.now()
        start_date = (today - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        symbols = list({trade["symbol"] for trade in active_trades})

        history_dataframe = self.market_repository.get_batch_history_raw(
            symbols, start_date, today.strftime("%Y-%m-%d")
        )
        if history_dataframe.empty:
            return 0.0

        total_5d_change = 0.0
        for trade in active_trades:
            symbol = trade["symbol"]
            rows = history_dataframe[history_dataframe["symbol"] == symbol].sort_values(
                "date"
            )
            total_5d_change += calculate_single_trade_5d_change(trade, rows)

        return total_5d_change

    def get_latest_signal_date(self) -> str | None:
        """Fetches the latest updated_at timestamp from the trades table in signals.db."""
        if self.trade_repository:
            try:
                latest_ts = self.trade_repository.get_latest_updated_at()
                if latest_ts:
                    parts = latest_ts.replace("T", " ").split(" ")
                    if len(parts) >= MIN_TIMESTAMP_SPLIT_PARTS:
                        date_part = parts[0]
                        time_part = parts[1].split(".")[0][:5]
                        return f"{date_part} {time_part}"
                    return parts[0]
            except Exception as err:
                logger.debug("Failed to query trades updated_at: %s", err)

        if self.market_repository:
            try:
                latest_market_ts = self.market_repository.get_latest_updated_at()
                if latest_market_ts:
                    return latest_market_ts
            except Exception as err:
                logger.debug("Failed to query market_prices updated_at: %s", err)

        return None

    def get_portfolio_summary(
        self,
        active_trades: list[TradeViewData],
        reference_date: pd.Timestamp | None = None,
        closed_trades: list[TradeViewData] | None = None,
    ) -> dict[str, float | int | str | None]:
        """Calculates summary metrics for active trades."""
        total_invested = sum(
            float(trade.get("entry_price") or 0.0)
            * float(trade.get("initial_size") or 0.0)
            for trade in active_trades
        )
        total_open_pnl = sum(
            float(trade.get("unrealized_pnl") or 0.0) for trade in active_trades
        )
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
            "equity": 100000.0 + total_open_pnl,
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
        total_pnl = sum(
            float(trade.get("realized_pnl") or 0.0) for trade in closed_trades
        )
        count = len(closed_trades)
        avg_pnl = total_pnl / count if count > 0 else 0.0

        return {"total_pnl": total_pnl, "count": count, "average_pnl": avg_pnl}

    def group_trades_by_symbol(
        self, trades: list[TradeViewData]
    ) -> list[dict[str, object]]:
        """Groups active trades by symbol."""
        grouped: dict[str, SymbolTradeGroup] = {}
        for trade in trades:
            symbol = str(trade.get("symbol", ""))
            if symbol not in grouped:
                grouped[symbol] = {
                    "symbol": symbol,
                    "total_pnl": 0.0,
                    "total_invested": 0.0,
                    "total_pnl_percentage": 0.0,
                    "variants": [],
                    "variant_05": None,
                    "variant_10": None,
                    "total_quantity": 0,
                    "max_days": 0,
                    "green_candle_count": 0,
                }
            grouped[symbol]["variants"].append(trade)

            strategy_name = str(trade.get("strategy") or "")
            if "0.5" in strategy_name:
                grouped[symbol]["variant_05"] = trade
            elif "1.0" in strategy_name:
                grouped[symbol]["variant_10"] = trade

            current_size = int(float(str(trade.get("current_size") or 0)))
            grouped[symbol]["total_quantity"] += current_size

            days_held = int(float(str(trade.get("days_held") or 0)))
            grouped[symbol]["max_days"] = max(grouped[symbol]["max_days"], days_held)

            candle_count = int(float(str(trade.get("green_candle_count") or 0)))
            grouped[symbol]["green_candle_count"] = max(
                grouped[symbol]["green_candle_count"], candle_count
            )

            unrealized_pnl = float(trade.get("unrealized_pnl") or 0.0)
            entry_price = float(trade.get("entry_price") or 0.0)
            initial_size = float(trade.get("initial_size") or 0.0)
            grouped[symbol]["total_pnl"] += unrealized_pnl
            grouped[symbol]["total_invested"] += entry_price * initial_size

        for group in grouped.values():
            if group["total_invested"] > 0:
                group["total_pnl_percentage"] = (
                    group["total_pnl"] / group["total_invested"]
                ) * 100

        sorted_groups = sorted(grouped.values(), key=lambda x: str(x["symbol"]))
        return [cast(dict[str, object], g) for g in sorted_groups]

    def group_trades_history(
        self, trades: list[TradeViewData]
    ) -> list[dict[str, object]]:
        """Groups closed trades by Symbol + Entry Date."""
        grouped: dict[tuple[str, str], HistoryTradeGroup] = {}

        for trade in trades:
            entry_date_key = str(trade.get("display_entry", "-"))
            if entry_date_key == "-" and trade.get("context", {}).get("setup_date"):
                entry_date_key = str(trade["context"]["setup_date"]).split(" ")[0]

            symbol = str(trade.get("symbol", ""))
            key = (symbol, entry_date_key)
            display_index = str(trade.get("context", {}).get("indices", ""))
            exit_date_str = str(trade.get("exit_date") or "")

            if key not in grouped:
                grouped[key] = {
                    "symbol": symbol,
                    "entry_date": entry_date_key,
                    "max_exit": exit_date_str,
                    "display_index": display_index,
                    "trades": [],
                }

            grouped[key]["trades"].append(trade)
            grouped[key]["max_exit"] = max(grouped[key]["max_exit"], exit_date_str)

        sorted_history = sorted(
            grouped.values(), key=lambda x: str(x["max_exit"]), reverse=True
        )
        return [cast(dict[str, object], h) for h in sorted_history]

    def get_index_stats(
        self, trades: list[TradeViewData]
    ) -> dict[str, dict[str, object]]:
        """Aggregates PnL statistics by Index (SPX, NDX, etc.)."""
        statistics: dict[str, dict[str, object]] = {
            IndexAliases.SPX.value: {
                "name": IndexAliases.SPX.value,
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
            },
            IndexAliases.NDX.value: {
                "name": IndexAliases.NDX.value,
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
            },
            IndexAliases.DOW.value: {
                "name": IndexAliases.DOW.value,
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
            },
            IndexAliases.RUS.value: {
                "name": IndexAliases.RUS.value,
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
            },
            IndexAliases.NO_INDEX.value: {
                "name": IndexAliases.NO_INDEX.value,
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
            },
        }

        for trade in trades:
            pnl = float(trade.get("realized_pnl") or 0.0)
            raw_indices = str(trade.get("context", {}).get("indices", ""))
            matched = False

            if IndexAliases.SPX in raw_indices:
                self._update_statistics(statistics[IndexAliases.SPX.value], pnl)
                matched = True
            if IndexAliases.NDX in raw_indices:
                self._update_statistics(statistics[IndexAliases.NDX.value], pnl)
                matched = True
            if IndexAliases.DOW in raw_indices:
                self._update_statistics(statistics[IndexAliases.DOW.value], pnl)
                matched = True
            if IndexAliases.RUS in raw_indices:
                self._update_statistics(statistics[IndexAliases.RUS.value], pnl)
                matched = True

            if not matched:
                self._update_statistics(statistics[IndexAliases.NO_INDEX.value], pnl)

        for item in statistics.values():
            cnt = int(cast(int | float, item["count"]))
            total_pnl = float(cast(int | float, item["pnl"]))
            item["average_pnl"] = total_pnl / cnt if cnt > 0 else 0.0

        return statistics

    def get_weekday_stats(
        self, trades: list[TradeViewData]
    ) -> dict[int, dict[str, object]]:
        """Aggregates PnL statistics by entry weekday.

        Args:
            trades: List of TradeViewData dictionaries representing closed trades.

        Returns:
            dict[int, dict[str, object]]: Dictionary mapping weekday index (0-6)
                to aggregated statistics (name, count, win, loss, pnl, average_pnl).
        """
        weekdays = {
            0: "Monday",
            1: "Tuesday",
            2: "Wednesday",
            3: "Thursday",
            4: "Friday",
            5: "Saturday",
            6: "Sunday",
        }

        statistics: dict[int, dict[str, object]] = {
            i: {
                "name": weekdays[i],
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            }
            for i in range(7)
        }

        for trade in trades:
            raw_pnl = trade.get("realized_pnl")
            try:
                pnl = float(raw_pnl) if raw_pnl is not None else 0.0
            except (ValueError, TypeError):
                pnl = 0.0

            entry_date_str = trade.get("entry_date")
            if not entry_date_str:
                continue

            try:
                weekday_idx = pd.Timestamp(entry_date_str).weekday()
                if weekday_idx in statistics:
                    self._update_statistics(statistics[weekday_idx], pnl)
            except Exception as e:
                logger.warning(
                    "Could not parse entry date '%s' for weekday analysis: %s",
                    entry_date_str,
                    e,
                )

        for item in statistics.values():
            cnt = int(cast(int | float, item["count"]))
            total_pnl = float(cast(int | float, item["pnl"]))
            item["average_pnl"] = total_pnl / cnt if cnt > 0 else 0.0

        return statistics

    def _update_statistics(
        self, statistics_dict: dict[str, object], pnl: float
    ) -> None:
        """Helper to update a stats dictionary entry.

        Args:
            statistics_dict: The dictionary holding index stats.
            pnl: The realized profit and loss value.
        """
        count_val = int(cast(int | float, statistics_dict.get("count", 0))) + 1
        pnl_val = float(cast(int | float, statistics_dict.get("pnl", 0.0))) + pnl
        statistics_dict["count"] = count_val
        statistics_dict["pnl"] = pnl_val
        if pnl > 0:
            win_val = int(cast(int | float, statistics_dict.get("win", 0))) + 1
            statistics_dict["win"] = win_val
        else:
            loss_val = int(cast(int | float, statistics_dict.get("loss", 0))) + 1
            statistics_dict["loss"] = loss_val

    def get_broker_summary(self) -> dict[str, dict[str, Any]]:
        """Calculates performance metrics from trades_settlement grouped by strategy.

        Returns:
            dict[str, dict[str, Any]]: Metrics map for 'all' and individual strategies.
        """
        if self.broker_repository is None:
            return {}
        settlements = self.broker_repository.get_settlements()

        strategies = ["all", "DipBuyer", "TurnoverTiming", "TwoPercent", "NDXMomentum"]
        accumulators: dict[str, StrategyMetricAccumulator] = {
            strat: StrategyMetricAccumulator() for strat in strategies
        }

        for settlement in settlements:
            _accumulate_settlement(accumulators, settlement)

        return {
            strat: _format_accumulator_metrics(accumulators[strat])
            for strat in strategies
        }

    def get_broker_settlements(self) -> list[SettlementRecord]:
        """Retrieves closed trade settlements with execution details attached.

        Returns:
            list[SettlementRecord]: List of settlements with attached execution lists.
        """
        if self.broker_repository is None:
            return []
        settlements = self.broker_repository.get_settlements()
        for settlement in settlements:
            trade_group_identifier = str(settlement.get("trade_group_id") or "")
            executions = self.broker_repository.get_executions_for_trade_group(
                trade_group_identifier
            )
            _enrich_single_settlement(settlement, executions)

        return settlements

    def _check_local_trade_discrepancy(
        self,
        symbol: str,
        local_trades: list[dict[str, object]],
        broker_positions: dict[str, float],
    ) -> dict[str, Any] | None:
        """Checks for discrepancy between local trade record and broker position."""
        symbol_trades = [t for t in local_trades if t.get("symbol") == symbol]
        local_status, local_position = _resolve_local_symbol_state(symbol_trades)
        tws_position = float(broker_positions.get(symbol, 0.0))

        trade_obj = symbol_trades[0] if symbol_trades else local_trades[0]
        strategy = _map_order_strategy_filter(self.resolve_strategy(trade_obj))

        if local_status == "ACTIVE" and tws_position == 0.0:
            return {
                "symbol": symbol,
                "local_status": local_status,
                "broker_status": "Keine Position",
                "discrepancy_type": "MISSING_EXECUTION",
                "quantity_difference": local_position,
                "recommended_action": "Trade in Croc-Trader stornieren / bereinigen",
                "strategy": strategy,
            }
        if local_status == "CLOSED" and tws_position > 0.0:
            return {
                "symbol": symbol,
                "local_status": local_status,
                "broker_status": f"Offene Position ({int(tws_position)})",
                "discrepancy_type": "GHOST_POSITION",
                "quantity_difference": tws_position,
                "recommended_action": "Position direkt in TWS schließen",
                "strategy": strategy,
            }
        return None

    def _check_broker_orphan_discrepancy(
        self, symbol: str, tws_position: float
    ) -> dict[str, Any]:
        """Creates a discrepancy record for an orphan broker position not present locally."""
        raw_strat = "Unknown"
        if self.broker_repository:
            query = """
                SELECT o.strategy_name
                FROM executions e
                JOIN orders o ON e.order_id = o.order_id
                WHERE o.symbol = ? AND o.strategy_name NOT IN ('SplitTarget', 'HoldTarget')
                ORDER BY e.executed_at DESC LIMIT 1
            """
            rows = self.broker_repository.fetch_all(query, (symbol,))
            if rows:
                raw_strat = str(rows[0]["strategy_name"])

        strategy = _map_order_strategy_filter(raw_strat)
        return {
            "symbol": symbol,
            "local_status": "CLOSED",
            "broker_status": f"Offene Position ({int(tws_position)})",
            "discrepancy_type": "GHOST_POSITION",
            "quantity_difference": tws_position,
            "recommended_action": "Position direkt in TWS schließen",
            "strategy": strategy,
        }

    def _filter_reconcilable_trades(
        self, combined_trades: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        """Filters out manual strategies from reconciliation list."""
        ignored = {Strategies.HoldTarget, Strategies.SplitTarget}
        return [
            trade
            for trade in combined_trades
            if self.resolve_strategy(trade) not in ignored
        ]

    def get_reconciliation_discrepancies(self) -> list[dict[str, Any]]:
        """Compares local signals.db trades with TWS executions in trading.db.

        Ignores manual strategies 'SplitTarget' and 'HoldTarget'.

        Returns:
            list[dict[str, Any]]: List of discrepancy records.
        """
        if self.broker_repository is None:
            return []

        local_active = self.trade_repository.get_by_status("ACTIVE")
        local_closed = self.trade_repository.get_by_status("CLOSED")
        local_trades = self._filter_reconcilable_trades(local_active + local_closed)

        broker_positions = self.broker_repository.get_net_positions_by_symbol()
        discrepancies: list[dict[str, Any]] = []
        checked_symbols: set[str] = set()

        for trade in local_trades:
            symbol = str(trade.get("symbol") or "")
            if not symbol or symbol in checked_symbols:
                continue
            checked_symbols.add(symbol)
            disc = self._check_local_trade_discrepancy(
                symbol, local_trades, broker_positions
            )
            if disc is not None:
                discrepancies.append(disc)

        for symbol, tws_position in broker_positions.items():
            if symbol not in checked_symbols and tws_position > 0.0:
                discrepancies.append(
                    self._check_broker_orphan_discrepancy(symbol, tws_position)
                )

        return discrepancies

    def get_broker_active_trades(self) -> list[ActivePositionRecord]:
        """Loads active trades/positions directly from TWS trading.db executions.

        Returns:
            list[ActivePositionRecord]: Active positions list.
        """
        if self.broker_repository is None:
            return []

        positions = self.broker_repository.get_active_positions()

        for pos in positions:
            symbol = pos["symbol"]
            strategy = str(pos.get("strategy") or "")
            current_price = pos["current_price"]

            query_symbol = resolve_continuous_future_symbol(symbol, strategy) or symbol

            if self.market_repository is not None:
                latest_price = self.market_repository.get_latest_price(query_symbol)
                if latest_price:
                    current_price = latest_price
                    pos["current_price"] = current_price

            entry_price = pos["entry_price"]
            size = pos["current_size"]
            fut_match = resolve_futures_spec(symbol, strategy)
            multiplier = float(fut_match[1].multiplier) if fut_match else 1.0
            unrealized_pnl = (current_price - entry_price) * size * multiplier

            if fut_match is not None:
                spec = fut_match[1]
                margin_req = (
                    float(spec.initial_margin_short)
                    if size < 0 and spec.initial_margin_short > Decimal("0.00")
                    else float(spec.initial_margin)
                )
                invested_capital = abs(size) * margin_req
                pnl_percentage = (
                    (unrealized_pnl / invested_capital * 100)
                    if invested_capital > 0
                    else 0.0
                )
            else:
                pnl_percentage = (
                    ((current_price - entry_price) / entry_price * 100)
                    if entry_price > 0
                    else 0.0
                )

            pos["unrealized_pnl"] = unrealized_pnl
            pos["pnl_percentage"] = pnl_percentage

            entry_date_str = pos["entry_date"]
            if entry_date_str and entry_date_str != "-":
                try:
                    delta = date.today() - pd.Timestamp(entry_date_str).date()
                    pos["days_held"] = max(0, delta.days)
                except Exception:
                    pos["days_held"] = 0

            pos["strategy_filter"] = _map_order_strategy_filter(pos["strategy"])

        return positions

    def get_broker_capital_allocation(
        self, positions: Sequence[ActivePositionRecord | Mapping[str, Any]]
    ) -> CapitalAllocationSummary:
        """Computes strategy capital allocation from active positions and IBKR metrics."""
        account_metrics = (
            self.broker_repository.get_account_metrics()
            if self.broker_repository is not None
            else None
        )
        return calculate_capital_allocation(positions, account_metrics=account_metrics)

    def get_broker_active_orders(self) -> list[dict[str, Any]]:
        """Fetches active submitted and presubmitted orders from TWS broker database.

        Returns:
            list[dict[str, Any]]: List of active order dictionaries with strategy_filter.
        """
        if self.broker_repository is None:
            return []

        submitted = [
            dict(r) for r in self.broker_repository.get_orders_by_status("Submitted")
        ]
        presubmitted = [
            dict(r) for r in self.broker_repository.get_orders_by_status("PreSubmitted")
        ]
        raw_orders = submitted + presubmitted

        for order in raw_orders:
            order["strategy_filter"] = _map_order_strategy_filter(
                str(order.get("strategy_name") or "")
            )

        return raw_orders

    def get_broker_error_orders(self) -> list[dict[str, Any]]:
        """Fetches orders with error status from TWS broker database.

        Returns:
            list[dict[str, Any]]: List of error order dictionaries with strategy_filter.
        """
        if self.broker_repository is None:
            return []

        error_orders = [
            dict(r) for r in self.broker_repository.get_orders_by_status("Error")
        ]
        for order in error_orders:
            order["strategy_filter"] = _map_order_strategy_filter(
                str(order.get("strategy_name") or "")
            )

        return error_orders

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
        signals_closed = self.trade_repository.get_by_status("CLOSED")
        broker_settlements = [dict(s) for s in self.get_broker_settlements()]
        return match_closed_history(signals_closed, broker_settlements, strategy_filter)

    def get_reality_check_summary(
        self,
        positions: Sequence[PositionRealityCheck],
        history: Sequence[HistoryRealityCheck],
        total_secondary_pnl: Decimal = Decimal("0.00"),
    ) -> RealityCheckSummary:
        """Computes aggregate KPIs for the Reality Check view."""
        return compute_reality_check_summary(
            positions, history, total_secondary_pnl=total_secondary_pnl
        )

    def get_reality_check_cost_breakdown(
        self,
        commissions_amount: Decimal = Decimal("0.00"),
        commissions_count: int = 0,
        commissions_currency: str = "$",
    ) -> BrokerCostBreakdown:
        """Retrieves and computes structured secondary cost breakdowns from trading.db."""
        if self.broker_repository is None:
            return compute_broker_cost_breakdown(
                [],
                commissions_amount=commissions_amount,
                commissions_count=commissions_count,
                commissions_currency=commissions_currency,
            )
        raw_rows = self.broker_repository.get_cash_ledger_aggregates()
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
        """Prepares market candles and trade execution context for chart visualization.

        Args:
            trade_id: Unique trade identifier in signals.db.

        Returns:
            TradeChartContext populated with candles and markers, or None if trade not found.
        """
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

        raw_target = raw_trade.get("current_target")
        target_price = (
            float(raw_target) if raw_target and float(raw_target) > 0 else None
        )

        empty_payload = TradeChartPayload(
            candles=[],
            entry_date=None,
            exit_date=None,
            entry_price=None,
            exit_price=None,
            target_price=target_price,
            exit_reason="",
            is_profitable=True,
        )

        if dataframe.empty:
            return TradeChartContext(
                trade=trade_view,
                chart_payload=empty_payload,
                candles_json="[]",
                entry_date=None,
                exit_date=None,
                target_price=target_price,
                is_empty=True,
            )

        dataframe = dataframe[
            (dataframe["date"] >= start_date) & (dataframe["date"] <= end_date)
        ]
        if dataframe.empty:
            return TradeChartContext(
                trade=trade_view,
                chart_payload=empty_payload,
                candles_json="[]",
                entry_date=None,
                exit_date=None,
                target_price=target_price,
                is_empty=True,
            )

        available_dates: list[str] = [
            row_date.strftime("%Y-%m-%d")
            if hasattr(row_date, "strftime")
            else str(row_date)[:10]
            for row_date in dataframe["date"]
        ]

        snapped_entry = (
            _snap_to_trading_day(entry_str, available_dates) if entry_str else None
        )
        snapped_exit = (
            _snap_to_trading_day(exit_str, available_dates) if exit_str else None
        )
        candles = _build_chart_candles(dataframe)

        raw_entry = trade_view.get("entry_price")
        entry_price_val = float(raw_entry) if raw_entry is not None else None
        raw_exit = trade_view.get("exit_price")
        exit_price_val = float(raw_exit) if raw_exit is not None else None
        realized_pnl_val = float(trade_view.get("realized_pnl") or 0.0)
        chart_payload = TradeChartPayload(
            candles=candles,
            entry_date=snapped_entry,
            exit_date=snapped_exit,
            entry_price=entry_price_val,
            exit_price=exit_price_val,
            target_price=target_price,
            exit_reason=str(trade_view.get("exit_reason") or ""),
            is_profitable=realized_pnl_val >= 0.0,
        )

        return TradeChartContext(
            trade=trade_view,
            chart_payload=chart_payload,
            candles_json=json.dumps(candles),
            entry_date=snapped_entry,
            exit_date=snapped_exit,
            target_price=target_price,
            is_empty=False,
        )


def _snap_to_trading_day(
    target_date: str, available_dates: Sequence[str]
) -> str | None:
    """Snaps an ISO date string to the nearest trading day in the candle series."""
    if not available_dates:
        return None
    clean_target = target_date[:10]
    if clean_target in available_dates:
        return clean_target
    future_dates = [
        date_str for date_str in available_dates if date_str >= clean_target
    ]
    if future_dates:
        return future_dates[0]
    return available_dates[-1]


def _calculate_chart_date_range(
    entry_str: str | None, exit_str: str | None
) -> tuple[str, str]:
    """Calculates lookback start and lookahead end dates for historical chart retrieval."""
    if entry_str:
        try:
            entry_datetime = datetime.strptime(entry_str, "%Y-%m-%d")
            start_date = (entry_datetime - timedelta(days=35)).strftime("%Y-%m-%d")
        except ValueError:
            start_date = "2020-01-01"
    else:
        start_date = "2020-01-01"

    if exit_str:
        try:
            exit_datetime = datetime.strptime(exit_str, "%Y-%m-%d")
            end_date = (exit_datetime + timedelta(days=15)).strftime("%Y-%m-%d")
        except ValueError:
            end_date = "2099-12-31"
    else:
        end_date = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d")

    return start_date, end_date


def _build_chart_candles(dataframe: pd.DataFrame) -> list[TradeCandleRecord]:
    """Builds clean typed candle dictionaries from price dataframe."""
    candles: list[TradeCandleRecord] = []
    for row in dataframe.itertuples():
        time_val = (
            row.date.strftime("%Y-%m-%d")
            if hasattr(row.date, "strftime")
            else str(row.date)[:10]
        )
        candles.append(
            TradeCandleRecord(
                time=time_val,
                open=round(float(row.open), 2),
                high=round(float(row.high), 2),
                low=round(float(row.low), 2),
                close=round(float(row.close), 2),
                volume=int(getattr(row, "volume", 0) or 0),
            )
        )
    return candles


def _map_order_strategy_filter(strategy_name: str) -> str:
    """Maps a raw broker strategy name to a standardized UI filter key."""
    return map_strategy_filter_key(strategy_name, fallback_to_unknown=True)
