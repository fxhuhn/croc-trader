"""Pure broker settlement, futures specification, and capital allocation helpers."""

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

from ...const import FUTURES_CONTINUOUS_MAPPING, Strategies
from ...database.repositories.broker import (
    ActivePositionRecord,
    BrokerRepository,
    ExecutionRecord,
    SettlementRecord,
)
from ...database.repositories.market import MarketRepository
from ...database.repositories.trade import TradeRepository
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
    if len(parts) > _MIN_TRADE_GROUP_PARTS:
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
    for execution in executions:
        if execution.get("executed_at"):
            timestamp = pd.Timestamp(str(execution["executed_at"]))
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert(None).tz_localize(None)
            timestamps.append(timestamp)
        if execution.get("action") == "BUY":
            buy_quantity += int(execution.get("qty") or 0)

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
    entry_date_str, days_held, buy_quantity = _extract_execution_timeline(executions)

    settlement["executions"] = executions
    settlement["local_trade_id"] = local_id
    settlement["symbol"] = symbol
    settlement["strategy_name"] = strat_name
    settlement["entry_date"] = entry_date_str
    settlement["days_held"] = days_held
    settlement["quantity"] = buy_quantity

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
        if future_strategy.lower() in clean_strategy:
            if future_key in FUTURES_INSTRUMENT_SPECS:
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
    for position in positions:
        raw_strategy = str(
            position.get("strategy_filter") or position.get("strategy") or "Sonstige"
        )
        strategy_key = map_strategy_filter_key(raw_strategy, fallback_to_unknown=True)
        symbol = str(position.get("symbol") or "")

        size = Decimal(str(position.get("current_size") or 0))
        entry_price = Decimal(str(position.get("entry_price") or 0))
        current_price = Decimal(
            str(position.get("current_price") or position.get("entry_price") or 0)
        )

        future_match = resolve_futures_spec(symbol, raw_strategy)
        if future_match is not None:
            _, spec = future_match
            margin_per_contract = (
                spec.initial_margin_short
                if size < Decimal("0.00")
                and spec.initial_margin_short > Decimal("0.00")
                else spec.initial_margin
            )
            invested = abs(size) * margin_per_contract
            notional = abs(size) * current_price * spec.multiplier
            market_value = notional
            unrealized_pnl = (
                (current_price - entry_price) * size * spec.multiplier
                if entry_price > Decimal("0.00")
                else Decimal("0.00")
            )
            is_derivative = True
        else:
            invested = size * entry_price
            market_value = size * current_price
            notional = market_value
            unrealized_pnl = market_value - invested
            is_derivative = False

        agg.totals[strategy_key] = (
            agg.totals.get(strategy_key, Decimal("0.00")) + invested
        )
        agg.market_values[strategy_key] = (
            agg.market_values.get(strategy_key, Decimal("0.00")) + market_value
        )
        agg.notionals[strategy_key] = (
            agg.notionals.get(strategy_key, Decimal("0.00")) + notional
        )
        agg.pnls[strategy_key] = (
            agg.pnls.get(strategy_key, Decimal("0.00")) + unrealized_pnl
        )
        agg.is_deriv[strategy_key] = (
            agg.is_deriv.get(strategy_key, False) or is_derivative
        )
        agg.counts[strategy_key] = agg.counts.get(strategy_key, 0) + 1

    return agg


def calculate_capital_allocation(
    positions: Sequence[ActivePositionRecord | Mapping[str, Any]],
    account_metrics: Mapping[str, Any] | None = None,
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

    for strategy_key, invested in sorted_strategies:
        allocation_pct = (
            float((invested / effective_base) * 100)
            if effective_base > Decimal("0.00")
            else 0.0
        )
        market_value = agg.market_values.get(strategy_key, Decimal("0.00"))
        notional_value = agg.notionals.get(strategy_key, Decimal("0.00"))
        unrealized_pnl = agg.pnls.get(strategy_key, Decimal("0.00"))
        pnl_pct = (
            float((unrealized_pnl / invested) * 100)
            if invested > Decimal("0.00")
            else 0.0
        )
        color = STRATEGY_COLOR_MAP.get(strategy_key, DEFAULT_STRATEGY_COLOR)
        label = STRATEGY_DISPLAY_LABEL_MAP.get(strategy_key, strategy_key)
        allocations.append(
            StrategyCapitalAllocation(
                strategy_key=strategy_key,
                strategy_label=label,
                invested_capital=invested,
                market_value=market_value,
                unrealized_pnl=unrealized_pnl,
                pnl_percentage=pnl_pct,
                allocation_percentage=allocation_pct,
                position_count=agg.counts[strategy_key],
                color_class=color,
                notional_exposure=notional_value,
                is_derivative=agg.is_deriv.get(strategy_key, False),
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


def build_broker_summary(
    broker_repository: BrokerRepository | None,
) -> dict[str, dict[str, Any]]:
    """Calculates performance metrics from trades_settlement grouped by strategy."""
    if broker_repository is None:
        return {}
    settlements = broker_repository.get_settlements()

    strategies = ["all", "DipBuyer", "TurnoverTiming", "TwoPercent", "NDXMomentum"]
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
    for settlement in settlements:
        trade_group_identifier = str(settlement.get("trade_group_id") or "")
        executions = broker_repository.get_executions_for_trade_group(
            trade_group_identifier
        )
        _enrich_single_settlement(settlement, executions)

    return settlements


def _check_local_trade_discrepancy(
    symbol: str,
    local_trades: list[dict[str, object]],
    broker_positions: dict[str, float],
    resolve_strategy: Callable[[dict[str, object]], str],
) -> dict[str, Any] | None:
    """Checks for discrepancy between local trade record and broker position."""
    symbol_trades = [t for t in local_trades if t.get("symbol") == symbol]
    local_status, local_position = _resolve_local_symbol_state(symbol_trades)
    tws_position = float(broker_positions.get(symbol, 0.0))

    trade_obj = symbol_trades[0] if symbol_trades else local_trades[0]
    strategy = _map_order_strategy_filter(resolve_strategy(trade_obj))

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
    broker_repository: BrokerRepository | None,
    symbol: str,
    tws_position: float,
) -> dict[str, Any]:
    """Creates a discrepancy record for an orphan broker position not present locally."""
    raw_strat = "Unknown"
    if broker_repository:
        query = """
            SELECT o.strategy_name
            FROM executions e
            JOIN orders o ON e.order_id = o.order_id
            WHERE o.symbol = ? AND o.strategy_name NOT IN ('SplitTarget', 'HoldTarget')
            ORDER BY e.executed_at DESC LIMIT 1
        """
        rows = broker_repository.fetch_all(query, (symbol,))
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
) -> list[dict[str, Any]]:
    """Compares local signals.db trades with TWS executions in trading.db.

    Ignores manual strategies 'SplitTarget' and 'HoldTarget'.
    """
    if broker_repository is None:
        return []

    local_active = trade_repository.get_by_status("ACTIVE")
    local_closed = trade_repository.get_by_status("CLOSED")
    local_trades = _filter_reconcilable_trades(
        local_active + local_closed, resolve_strategy
    )

    broker_positions = broker_repository.get_net_positions_by_symbol()
    discrepancies: list[dict[str, Any]] = []
    checked_symbols: set[str] = set()

    for trade in local_trades:
        symbol = str(trade.get("symbol") or "")
        if not symbol or symbol in checked_symbols:
            continue
        checked_symbols.add(symbol)
        disc = _check_local_trade_discrepancy(
            symbol, local_trades, broker_positions, resolve_strategy
        )
        if disc is not None:
            discrepancies.append(disc)

    for symbol, tws_position in broker_positions.items():
        if symbol not in checked_symbols and tws_position > 0.0:
            discrepancies.append(
                _check_broker_orphan_discrepancy(
                    broker_repository, symbol, tws_position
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

    for pos in positions:
        symbol = pos["symbol"]
        strategy = str(pos.get("strategy") or "")
        current_price = pos["current_price"]

        query_symbol = resolve_continuous_future_symbol(symbol, strategy) or symbol

        if market_repository is not None:
            latest_price = market_repository.get_latest_price(query_symbol)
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


def build_broker_active_orders(
    broker_repository: BrokerRepository | None,
) -> list[dict[str, Any]]:
    """Fetches active submitted and presubmitted orders from TWS broker database."""
    if broker_repository is None:
        return []

    submitted = [dict(r) for r in broker_repository.get_orders_by_status("Submitted")]
    presubmitted = [
        dict(r) for r in broker_repository.get_orders_by_status("PreSubmitted")
    ]
    raw_orders = submitted + presubmitted

    for order in raw_orders:
        order["strategy_filter"] = _map_order_strategy_filter(
            str(order.get("strategy_name") or "")
        )

    return raw_orders


def build_broker_error_orders(
    broker_repository: BrokerRepository | None,
) -> list[dict[str, Any]]:
    """Fetches orders with error status from TWS broker database."""
    if broker_repository is None:
        return []

    error_orders = [dict(r) for r in broker_repository.get_orders_by_status("Error")]
    for order in error_orders:
        order["strategy_filter"] = _map_order_strategy_filter(
            str(order.get("strategy_name") or "")
        )

    return error_orders
