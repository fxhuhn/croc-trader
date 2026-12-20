"""Pure broker settlement, futures specification, and capital allocation helpers."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import pandas as pd

from ...const import FUTURES_CONTINUOUS_MAPPING, Strategies, TradeStatus
from ...database.repositories.broker import (
    ActivePositionRecord,
    BrokerRepository,
    ExecutionRecord,
    SettlementRecord,
)
from ...database.repositories.market import MarketRepository
from ...database.repositories.trade import TradeRepository
from ...tools.formatting import parse_signal_context
from ...tools.trading_calendar import get_current_us_trading_date
from .reality_check import FUTURES_STRATEGY_MAP
from .view_models import (
    DEFAULT_STRATEGY_COLOR,
    FUTURES_INSTRUMENT_SPECS,
    STRATEGY_COLOR_MAP,
    STRATEGY_DISPLAY_LABEL_MAP,
    STRATEGY_FILTER_TOKEN_MAP,
    CapitalAllocationSummary,
    FutureInstrumentSpec,
    ParsedAccountMetrics,
    StrategyCapitalAllocation,
    StrategyMetricAccumulator,
    StrategyMetricsAggregation,
)

_MIN_TRADE_GROUP_PARTS: int = 2


@dataclass(frozen=True)
class _PositionValuation:
    """Immutable Decimal valuation metrics for a single active broker position."""

    invested: Decimal
    market_value: Decimal
    notional: Decimal
    unrealized_pnl: Decimal
    pnl_percentage: float
    is_derivative: bool


def _compute_position_valuation(
    symbol: str,
    raw_strategy: str,
    size: Decimal,
    entry_price: Decimal,
    current_price: Decimal,
) -> _PositionValuation:
    """Computes Decimal invested capital, market value, notional, and PnL for equities or futures."""
    future_match = resolve_futures_spec(symbol, raw_strategy)
    if future_match is not None:
        _, specification = future_match
        margin_per_contract = (
            specification.initial_margin_short
            if size < Decimal("0.00")
            and specification.initial_margin_short > Decimal("0.00")
            else specification.initial_margin
        )
        invested = abs(size) * margin_per_contract
        notional = abs(size) * current_price * specification.multiplier
        unrealized_pnl = (
            (current_price - entry_price) * size * specification.multiplier
            if entry_price > Decimal("0.00")
            else Decimal("0.00")
        )
        pnl_percentage = (
            float((unrealized_pnl / invested) * Decimal("100"))
            if invested > Decimal("0.00")
            else 0.0
        )
        return _PositionValuation(
            invested=invested,
            market_value=notional,
            notional=notional,
            unrealized_pnl=unrealized_pnl,
            pnl_percentage=pnl_percentage,
            is_derivative=True,
        )

    invested = abs(size) * entry_price
    market_value = abs(size) * current_price
    unrealized_pnl = (current_price - entry_price) * size
    pnl_percentage = (
        float((unrealized_pnl / invested) * Decimal("100"))
        if invested > Decimal("0.00")
        else 0.0
    )
    return _PositionValuation(
        invested=invested,
        market_value=market_value,
        notional=market_value,
        unrealized_pnl=unrealized_pnl,
        pnl_percentage=pnl_percentage,
        is_derivative=False,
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


def _map_order_strategy_filter(strategy_name: str) -> str:
    """Maps a raw broker strategy name to a standardized UI filter key."""
    return map_strategy_filter_key(strategy_name, fallback_to_unknown=True)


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

    net_pnl = _safe_decimal(settlement.get("net_pnl"))
    slippage = _safe_decimal(settlement.get("price_diff_slippage"))
    commission = _safe_decimal(settlement.get("total_commissions"))

    for key in mapped_keys:
        accumulator = accumulators[key]
        accumulator.pnl += net_pnl
        accumulator.fees += commission
        accumulator.total_count += 1
        accumulator.slippage_sum += slippage
        if net_pnl > Decimal("0.00"):
            accumulator.win_count += 1


def _format_accumulator_metrics(
    accumulator: StrategyMetricAccumulator,
) -> dict[str, object]:
    """Formats accumulated broker metrics into presentation dictionary."""
    pnl_float = float(accumulator.pnl)
    fees_float = float(accumulator.fees)
    slippage_sum_float = float(accumulator.slippage_sum)
    pnl_text = f"+{pnl_float:,.0f}" if pnl_float > 0 else f"{pnl_float:,.0f}"
    winrate = (
        f"{(accumulator.win_count / accumulator.total_count) * 100:.1f}%"
        if accumulator.total_count > 0
        else "0.0%"
    )
    average_slippage = (
        float(accumulator.slippage_sum / accumulator.total_count)
        if accumulator.total_count > 0
        else 0.0
    )
    slippage_text = (
        f"+{average_slippage:.2f}"
        if average_slippage > 0
        else f"{average_slippage:.2f}"
    )
    return {
        "pnl": pnl_float,
        "pnlText": pnl_text,
        "winrate": winrate,
        "slippage": slippage_text,
        "fees": fees_float,
        "win_count": accumulator.win_count,
        "total_count": accumulator.total_count,
        "slippage_sum": slippage_sum_float,
    }


def _parse_trade_group_identifier(trade_group_id: str) -> tuple[str, str, str]:
    """Extracts local_trade_id, symbol, and strategy_name from trade_group_id."""
    parts = trade_group_id.split("_")
    local_trade_id = parts[0] if parts else ""
    symbol = parts[-1] if len(parts) > 1 else ""
    if len(parts) > _MIN_TRADE_GROUP_PARTS:
        strategy_name = "_".join(parts[1:-1])
    else:
        strategy_name = parts[1] if len(parts) > 1 else ""
    return local_trade_id, symbol, strategy_name


def _resolve_settlement_direction(executions: list[ExecutionRecord]) -> str:
    """Infers settlement direction ('short' or 'long') from entry executions."""
    for execution in executions:
        if str(execution.get("bracket_role") or "").upper() == "ENTRY":
            return "short" if execution.get("action") == "SELL" else "long"
    if executions:
        return "short" if executions[0].get("action") == "SELL" else "long"
    return "long"


def _extract_execution_timeline(
    executions: list[ExecutionRecord],
) -> tuple[str, int, int, str]:
    """Extracts first entry date, holding period in days, entry quantity, and direction."""
    if not executions:
        return "", 0, 0, "long"

    direction = _resolve_settlement_direction(executions)
    entry_action = "SELL" if direction == "short" else "BUY"
    has_explicit_entry_role = any(
        str(execution.get("bracket_role") or "").upper() == "ENTRY"
        for execution in executions
    )

    timestamps = []
    entry_quantity = 0
    for execution in executions:
        is_entry_leg = (
            str(execution.get("bracket_role") or "").upper() == "ENTRY"
            if has_explicit_entry_role
            else execution.get("action") == entry_action
        )
        if is_entry_leg:
            entry_quantity += int(execution.get("qty") or 0)
        if not execution.get("executed_at"):
            continue
        timestamp = pd.Timestamp(str(execution["executed_at"]))
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(None).tz_localize(None)
        timestamps.append(timestamp)

    if not timestamps:
        return "", 0, entry_quantity, direction

    executed_dates = sorted(timestamps)
    first_date = executed_dates[0].date()
    last_date = executed_dates[-1].date()
    entry_date_str = str(first_date)
    days_held = max(0, (last_date - first_date).days)
    return entry_date_str, days_held, entry_quantity, direction


def _enrich_single_settlement(
    settlement: SettlementRecord, executions: list[ExecutionRecord]
) -> None:
    """Attaches execution lists and computes summary metrics on a single settlement."""
    trade_group_identifier = str(settlement.get("trade_group_id") or "")
    local_id, symbol, strat_name = _parse_trade_group_identifier(trade_group_identifier)
    entry_date_str, days_held, entry_quantity, direction = _extract_execution_timeline(
        executions
    )

    settlement["executions"] = executions
    settlement["local_trade_id"] = local_id
    settlement["symbol"] = symbol
    settlement["strategy_name"] = strat_name
    settlement["entry_date"] = entry_date_str
    settlement["days_held"] = days_held
    settlement["quantity"] = entry_quantity

    entry_price = float(str(settlement.get("avg_entry_price") or 0.0))
    exit_price = float(str(settlement.get("avg_exit_price") or 0.0))
    price_delta = (
        (entry_price - exit_price)
        if direction == "short"
        else (exit_price - entry_price)
    )
    settlement["pnl_percentage"] = (
        (price_delta / entry_price * 100) if entry_price > 0 else 0.0
    )
    settlement["strategy_filter"] = _map_order_strategy_filter(strat_name)


def _resolve_local_symbol_state(
    symbol_trades: list[dict[str, object]],
) -> tuple[str, float]:
    """Resolves local trade status (ACTIVE or CLOSED) and signed position size."""
    active_trades = [t for t in symbol_trades if t.get("status") == TradeStatus.ACTIVE]
    if active_trades:
        active_trade = active_trades[0]
        size_val = (
            active_trade.get("current_size") or active_trade.get("initial_size") or 0.0
        )
        context = parse_signal_context(active_trade.get("signal_context"))
        is_short = str(context.get("direction") or "long").lower() == "short"
        signed_size = (
            -abs(float(str(size_val))) if is_short else abs(float(str(size_val)))
        )
        return TradeStatus.ACTIVE.value, signed_size
    return TradeStatus.CLOSED.value, 0.0


def resolve_futures_spec(
    symbol: str, strategy: str = ""
) -> tuple[str, FutureInstrumentSpec] | None:
    """Resolves futures instrument specification from symbol or strategy name."""
    clean_symbol = symbol.upper().strip()
    clean_strategy = strategy.lower().replace(" ", "").replace("_", "")

    sorted_keys = sorted(FUTURES_INSTRUMENT_SPECS.keys(), key=len, reverse=True)
    for future_key in sorted_keys:
        if clean_symbol.startswith(future_key):
            return future_key, FUTURES_INSTRUMENT_SPECS[future_key]

    for future_strategy, future_key in FUTURES_STRATEGY_MAP.items():
        if (
            future_strategy.lower() in clean_strategy
            and future_key in FUTURES_INSTRUMENT_SPECS
        ):
            return future_key, FUTURES_INSTRUMENT_SPECS[future_key]

    return None


def resolve_continuous_future_symbol(symbol: str, strategy: str = "") -> str | None:
    """Resolves a futures contract ticker or strategy proxy to its continuous Yahoo symbol."""
    future_match = resolve_futures_spec(symbol, strategy)
    if future_match is not None:
        future_key = future_match[0]
        return FUTURES_CONTINUOUS_MAPPING.get(future_key, f"{future_key}=F")
    return None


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


def _parse_account_metrics(
    account_metrics: Mapping[str, object] | None,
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


def _aggregate_strategy_metrics(
    positions: Sequence[ActivePositionRecord | Mapping[str, object]],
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
    for position in positions:
        raw_strategy = str(
            position.get("strategy_filter") or position.get("strategy") or "Sonstige"
        )
        strategy_key = map_strategy_filter_key(raw_strategy, fallback_to_unknown=True)
        symbol = str(position.get("symbol") or "")

        size = _safe_decimal(position.get("current_size"))
        entry_price = _safe_decimal(position.get("entry_price"))
        current_price = _safe_decimal(
            position.get("current_price") or position.get("entry_price")
        )

        valuation = _compute_position_valuation(
            symbol=symbol,
            raw_strategy=raw_strategy,
            size=size,
            entry_price=entry_price,
            current_price=current_price,
        )

        agg.totals[strategy_key] = (
            agg.totals.get(strategy_key, Decimal("0.00")) + valuation.invested
        )
        agg.market_values[strategy_key] = (
            agg.market_values.get(strategy_key, Decimal("0.00"))
            + valuation.market_value
        )
        agg.notionals[strategy_key] = (
            agg.notionals.get(strategy_key, Decimal("0.00")) + valuation.notional
        )
        agg.pnls[strategy_key] = (
            agg.pnls.get(strategy_key, Decimal("0.00")) + valuation.unrealized_pnl
        )
        agg.is_deriv[strategy_key] = (
            agg.is_deriv.get(strategy_key, False) or valuation.is_derivative
        )
        agg.counts[strategy_key] = agg.counts.get(strategy_key, 0) + 1

    return agg


def _build_strategy_allocations(
    aggregation: StrategyMetricsAggregation,
    effective_base: Decimal,
) -> list[StrategyCapitalAllocation]:
    """Builds sorted StrategyCapitalAllocation records from aggregated strategy metrics."""
    allocations: list[StrategyCapitalAllocation] = []
    sorted_strategies = sorted(
        aggregation.totals.items(), key=lambda item: item[1], reverse=True
    )
    for strategy_key, invested in sorted_strategies:
        allocation_percentage = (
            float((invested / effective_base) * 100)
            if effective_base > Decimal("0.00")
            else 0.0
        )
        unrealized_pnl = aggregation.pnls.get(strategy_key, Decimal("0.00"))
        pnl_percentage = (
            float((unrealized_pnl / invested) * 100)
            if invested > Decimal("0.00")
            else 0.0
        )
        allocations.append(
            StrategyCapitalAllocation(
                strategy_key=strategy_key,
                strategy_label=STRATEGY_DISPLAY_LABEL_MAP.get(
                    strategy_key, strategy_key
                ),
                invested_capital=invested,
                market_value=aggregation.market_values.get(
                    strategy_key, Decimal("0.00")
                ),
                unrealized_pnl=unrealized_pnl,
                pnl_percentage=pnl_percentage,
                allocation_percentage=allocation_percentage,
                position_count=aggregation.counts[strategy_key],
                color_class=STRATEGY_COLOR_MAP.get(
                    strategy_key, DEFAULT_STRATEGY_COLOR
                ),
                notional_exposure=aggregation.notionals.get(
                    strategy_key, Decimal("0.00")
                ),
                is_derivative=aggregation.is_deriv.get(strategy_key, False),
                is_cash=False,
            )
        )
    return allocations


def _build_free_cash_allocation(
    free_cash: Decimal, effective_base: Decimal
) -> StrategyCapitalAllocation:
    """Builds the FreeCash StrategyCapitalAllocation entry."""
    cash_allocation_percentage = (
        float((free_cash / effective_base) * 100)
        if effective_base > Decimal("0.00")
        else 0.0
    )
    return StrategyCapitalAllocation(
        strategy_key="FreeCash",
        strategy_label="Free Cash",
        invested_capital=free_cash,
        market_value=free_cash,
        unrealized_pnl=Decimal("0.00"),
        pnl_percentage=0.0,
        allocation_percentage=cash_allocation_percentage,
        position_count=0,
        color_class="bg-emerald-500",
        notional_exposure=Decimal("0.00"),
        is_derivative=False,
        is_cash=True,
    )


def calculate_capital_allocation(
    positions: Sequence[ActivePositionRecord | Mapping[str, object]],
    account_metrics: Mapping[str, object] | None = None,
) -> CapitalAllocationSummary:
    """Calculates deployed capital and percentage per strategy and free cash."""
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

    aggregation = _aggregate_strategy_metrics(positions)
    total_invested = sum(aggregation.totals.values(), Decimal("0.00"))
    total_capital = (
        total_invested + metrics_data.free_cash
        if metrics_data.free_cash > Decimal("0.00")
        else total_invested
    )
    effective_base = (
        total_capital if total_capital > Decimal("0.00") else total_invested
    )

    allocations = _build_strategy_allocations(aggregation, effective_base)
    if metrics_data.free_cash > Decimal("0.00"):
        allocations.append(
            _build_free_cash_allocation(metrics_data.free_cash, effective_base)
        )

    return CapitalAllocationSummary(
        total_invested=total_invested,
        total_positions=len(positions),
        strategies=tuple(allocations),
        free_cash=metrics_data.free_cash,
        total_capital=total_capital,
        net_liquidation=metrics_data.net_liquidation,
        available_funds=metrics_data.available_funds,
        buying_power=metrics_data.buying_power,
        cushion_pct=metrics_data.cushion_pct,
        metrics_updated_at=metrics_data.updated_at,
    )


def build_broker_summary(
    broker_repository: BrokerRepository | None,
) -> dict[str, dict[str, object]]:
    """Calculates performance metrics from trades_settlement grouped by strategy."""
    if broker_repository is None:
        return {}
    settlements = broker_repository.get_settlements()

    strategies = [
        "all",
        *(key for key in STRATEGY_DISPLAY_LABEL_MAP if key != "FreeCash"),
    ]
    accumulators: dict[str, StrategyMetricAccumulator] = {
        strat: StrategyMetricAccumulator() for strat in strategies
    }

    for settlement in settlements:
        _accumulate_settlement(accumulators, settlement)

    return {
        strat: _format_accumulator_metrics(accumulators[strat]) for strat in strategies
    }


def build_broker_settlements(
    broker_repository: BrokerRepository | None,
) -> list[SettlementRecord]:
    """Retrieves closed trade settlements with execution details attached."""
    if broker_repository is None:
        return []
    settlements = broker_repository.get_settlements()
    group_ids = [
        str(settlement.get("trade_group_id") or "") for settlement in settlements
    ]
    batch_executions = broker_repository.get_executions_for_trade_groups(group_ids)
    use_batch = isinstance(batch_executions, dict)

    for settlement in settlements:
        trade_group_identifier = str(settlement.get("trade_group_id") or "")
        executions = (
            batch_executions.get(trade_group_identifier, [])
            if use_batch
            else broker_repository.get_executions_for_trade_group(
                trade_group_identifier
            )
        )
        _enrich_single_settlement(settlement, executions)

    return settlements


def _build_ghost_position_discrepancy(
    symbol: str, tws_position: float, strategy: str
) -> dict[str, object]:
    """Builds a standardized GHOST_POSITION discrepancy record."""
    return {
        "symbol": symbol,
        "local_status": TradeStatus.CLOSED.value,
        "broker_status": f"Offene Position ({int(tws_position)})",
        "discrepancy_type": "GHOST_POSITION",
        "quantity_difference": tws_position,
        "recommended_action": "Position direkt in TWS schließen",
        "strategy": strategy,
    }


def _check_local_trade_discrepancy(
    symbol: str,
    symbol_trades: list[dict[str, object]],
    broker_positions: dict[str, float],
    resolve_strategy: Callable[[dict[str, object]], str],
) -> dict[str, object] | None:
    """Checks for discrepancy between local trade record and broker position."""
    local_status, local_position = _resolve_local_symbol_state(symbol_trades)
    tws_position = float(broker_positions.get(symbol, 0.0))

    strategy = _map_order_strategy_filter(resolve_strategy(symbol_trades[0]))

    if local_status == TradeStatus.ACTIVE and tws_position == 0.0:
        return {
            "symbol": symbol,
            "local_status": local_status,
            "broker_status": "Keine Position",
            "discrepancy_type": "MISSING_EXECUTION",
            "quantity_difference": local_position,
            "recommended_action": "Trade in Croc-Trader stornieren / bereinigen",
            "strategy": strategy,
        }
    if local_status == TradeStatus.ACTIVE and (local_position * tws_position) < 0.0:
        return {
            "symbol": symbol,
            "local_status": local_status,
            "broker_status": f"Falsche Richtung ({int(tws_position)})",
            "discrepancy_type": "DIRECTION_MISMATCH",
            "quantity_difference": tws_position - local_position,
            "recommended_action": "Richtung in TWS und Croc-Trader sofort prüfen",
            "strategy": strategy,
        }
    if local_status == TradeStatus.CLOSED and tws_position != 0.0:
        return _build_ghost_position_discrepancy(symbol, tws_position, strategy)
    return None


def _check_broker_orphan_discrepancy(
    broker_repository: BrokerRepository | None,
    symbol: str,
    tws_position: float,
    *,
    resolved_strategy_map: dict[str, str] | None = None,
) -> dict[str, object]:
    """Creates a discrepancy record for an orphan broker position not present locally."""
    raw_strategy = "Unknown"
    if resolved_strategy_map is not None:
        raw_strategy = resolved_strategy_map.get(symbol, "Unknown")
    elif broker_repository is not None:
        strategy_lookup = broker_repository.get_latest_strategy_for_symbols([symbol])
        if isinstance(strategy_lookup, dict):
            raw_strategy = strategy_lookup.get(symbol, "Unknown")

    strategy = _map_order_strategy_filter(raw_strategy)
    return _build_ghost_position_discrepancy(symbol, tws_position, strategy)


def _filter_reconcilable_trades(
    combined_trades: list[dict[str, object]],
    resolve_strategy: Callable[[dict[str, object]], str],
) -> list[dict[str, object]]:
    """Filters out manual strategies from reconciliation list."""
    ignored = {Strategies.HoldTarget, Strategies.SplitTarget}
    return [
        trade for trade in combined_trades if resolve_strategy(trade) not in ignored
    ]


def build_reconciliation_discrepancies(
    trade_repository: TradeRepository,
    broker_repository: BrokerRepository | None,
    resolve_strategy: Callable[[dict[str, object]], str],
) -> list[dict[str, object]]:
    """Compares local signals.db trades with TWS executions in trading.db.

    Ignores manual strategies 'SplitTarget' and 'HoldTarget'.
    """
    if broker_repository is None:
        return []

    local_active = trade_repository.get_by_status(TradeStatus.ACTIVE)
    local_closed = trade_repository.get_by_status(TradeStatus.CLOSED)
    local_trades = _filter_reconcilable_trades(
        local_active + local_closed, resolve_strategy
    )

    broker_positions = broker_repository.get_net_positions_by_symbol()
    discrepancies: list[dict[str, object]] = []
    checked_symbols: set[str] = set()

    trades_by_symbol: dict[str, list[dict[str, object]]] = {}
    for trade in local_trades:
        symbol = str(trade.get("symbol") or "")
        if symbol:
            trades_by_symbol.setdefault(symbol, []).append(trade)

    for symbol, symbol_trades in trades_by_symbol.items():
        checked_symbols.add(symbol)
        discrepancy = _check_local_trade_discrepancy(
            symbol, symbol_trades, broker_positions, resolve_strategy
        )
        if discrepancy is not None:
            discrepancies.append(discrepancy)

    orphan_symbols = [
        symbol
        for symbol, tws_position in broker_positions.items()
        if symbol not in checked_symbols and tws_position != 0.0
    ]
    orphan_strategy_lookup: dict[str, str] | None = None
    if orphan_symbols:
        batch_strategies = broker_repository.get_latest_strategy_for_symbols(
            orphan_symbols
        )
        if isinstance(batch_strategies, dict):
            orphan_strategy_lookup = batch_strategies

    for symbol in orphan_symbols:
        discrepancies.append(
            _check_broker_orphan_discrepancy(
                broker_repository,
                symbol,
                broker_positions[symbol],
                resolved_strategy_map=orphan_strategy_lookup,
            )
        )

    return discrepancies


def build_broker_active_trades(
    broker_repository: BrokerRepository | None,
    market_repository: MarketRepository | None,
) -> list[ActivePositionRecord]:
    """Loads active trades/positions directly from TWS trading.db executions."""
    if broker_repository is None:
        return []

    positions = broker_repository.get_active_positions()

    query_symbols = [
        resolve_continuous_future_symbol(pos["symbol"], str(pos.get("strategy") or ""))
        or pos["symbol"]
        for pos in positions
    ]
    batch_prices: dict[str, float] | None = None
    if market_repository is not None and query_symbols:
        raw_batch_prices = market_repository.get_latest_prices_batch(query_symbols)
        if isinstance(raw_batch_prices, dict):
            batch_prices = raw_batch_prices

    for pos, query_symbol in zip(positions, query_symbols, strict=True):
        symbol = pos["symbol"]
        strategy = str(pos.get("strategy") or "")
        current_price = pos["current_price"]

        if market_repository is not None:
            latest_price = (
                batch_prices.get(query_symbol)
                if batch_prices is not None
                else market_repository.get_latest_price(query_symbol)
            )
            if latest_price:
                current_price = _safe_decimal(latest_price)
                pos["current_price"] = current_price

        valuation = _compute_position_valuation(
            symbol=symbol,
            raw_strategy=strategy,
            size=_safe_decimal(pos["current_size"]),
            entry_price=_safe_decimal(pos["entry_price"]),
            current_price=_safe_decimal(current_price),
        )
        pos["unrealized_pnl"] = valuation.unrealized_pnl
        pos["pnl_percentage"] = valuation.pnl_percentage

        entry_date_string = pos["entry_date"]
        if entry_date_string and entry_date_string != "-":
            try:
                delta = (
                    get_current_us_trading_date()
                    - pd.Timestamp(entry_date_string).date()
                )
                pos["days_held"] = max(0, delta.days)
            except (ValueError, TypeError):
                pos["days_held"] = 0

        pos["strategy_filter"] = _map_order_strategy_filter(pos["strategy"])

    return positions


def _fetch_orders_with_strategy_filter(
    broker_repository: BrokerRepository | None,
    statuses: tuple[str, ...],
) -> list[dict[str, object]]:
    """Fetches broker orders for the given statuses and attaches normalized strategy_filter."""
    if broker_repository is None:
        return []

    raw_orders: list[dict[str, object]] = []
    for status in statuses:
        raw_orders.extend(
            dict(record) for record in broker_repository.get_orders_by_status(status)
        )

    for order in raw_orders:
        order["strategy_filter"] = _map_order_strategy_filter(
            str(order.get("strategy_name") or "")
        )

    return raw_orders


def build_broker_active_orders(
    broker_repository: BrokerRepository | None,
) -> list[dict[str, object]]:
    """Fetches active submitted and presubmitted orders from TWS broker database."""
    return _fetch_orders_with_strategy_filter(
        broker_repository, ("Submitted", "PreSubmitted")
    )


def build_broker_error_orders(
    broker_repository: BrokerRepository | None,
) -> list[dict[str, object]]:
    """Fetches orders with error status from TWS broker database."""
    return _fetch_orders_with_strategy_filter(broker_repository, ("Error",))
