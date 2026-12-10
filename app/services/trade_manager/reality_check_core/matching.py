"""Pure Functional Core matching logic comparing backtest trades against broker executions."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

from .models import (
    HistoryRealityCheck,
    PositionRealityCheck,
    RecordMapping,
    cast_executions,
    check_timing_drift,
    extract_strategy_from_trade_group_id,
    is_future_strategy,
    matches_strategy_filter,
    parse_trade_id_from_trade_group_id,
    resolve_strategy_meta,
    to_decimal,
)


def _coerce_float(value: object, default: float = 0.0) -> float:
    """Safely converts an arbitrary scalar object to float."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(str(value))
    except (ValueError, TypeError):
        return default


def _coerce_int(value: object, default: int = 0) -> int:
    """Safely converts an arbitrary scalar object to int."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(float(str(value)))
    except (ValueError, TypeError):
        return default


def _calculate_pnl_percentage(
    primary_source: RecordMapping,
    fallback_source: RecordMapping,
    pnl: Decimal,
    entry_price: Decimal,
    quantity: float,
) -> float | None:
    """Calculates or extracts the PnL percentage from sources or cost basis."""
    for source in (primary_source, fallback_source):
        raw_percentage = source.get("pnl_percentage")
        if raw_percentage is None or isinstance(raw_percentage, bool):
            continue
        try:
            return float(str(raw_percentage))
        except (ValueError, TypeError):
            continue

    if entry_price > Decimal("0.00") and quantity > 0:
        cost_basis = entry_price * to_decimal(quantity)
        if cost_basis > Decimal("0.00"):
            return float((pnl / cost_basis) * Decimal("100"))

    return None


def _resolve_comparison_strategy(
    primary: RecordMapping,
    fallback: RecordMapping,
    trade_group_id: str,
) -> str:
    """Resolves strategy identifier across broker record, backtest trade, and trade_group_id."""
    strategy = str(
        primary.get("strategy_name")
        or primary.get("strategy")
        or fallback.get("strategy")
        or fallback.get("strategy_name")
        or ""
    )
    if not strategy and trade_group_id:
        return extract_strategy_from_trade_group_id(trade_group_id)
    return strategy


def _resolve_broker_entry_date(position: RecordMapping) -> object:
    """Resolves broker entry date from position record or its first TWS order."""
    broker_date_raw = position.get("entry_date")
    if broker_date_raw and broker_date_raw != "-":
        return broker_date_raw
    raw_orders = position.get("tws_orders")
    if (
        isinstance(raw_orders, list)
        and raw_orders
        and isinstance(raw_orders[0], Mapping)
    ):
        return raw_orders[0].get("display_date") or raw_orders[0].get("transmitted_at")
    return broker_date_raw


def _compute_backtest_open_pnl(
    backtest_trade: RecordMapping,
    entry_backtest: Decimal,
    quantity_backtest: float,
) -> Decimal:
    """Computes open PnL for a backtest trade, falling back to current_price when unset."""
    open_pnl = to_decimal(backtest_trade.get("unrealized_pnl"))
    if open_pnl != Decimal("0.00") or quantity_backtest <= 0:
        return open_pnl
    current_price = to_decimal(backtest_trade.get("current_price"))
    if current_price > Decimal("0.00"):
        return (current_price - entry_backtest) * to_decimal(quantity_backtest)
    return open_pnl


def _build_position_comparison(
    backtest_trade: RecordMapping,
    position: RecordMapping,
    trade_id: int,
    trade_group_id: str,
) -> PositionRealityCheck:
    """Constructs an immutable PositionRealityCheck comparison record."""
    strategy = _resolve_comparison_strategy(position, backtest_trade, trade_group_id)
    strategy_filter_value = str(position.get("strategy_filter") or strategy)
    strategy_display, strategy_badge = resolve_strategy_meta(strategy)
    is_future = is_future_strategy(strategy)

    quantity_backtest = _coerce_float(
        backtest_trade.get("current_size") or backtest_trade.get("initial_size")
    )
    quantity_broker = _coerce_float(position.get("current_size"))
    entry_backtest = to_decimal(backtest_trade.get("entry_price"))
    entry_broker = to_decimal(position.get("entry_price"))
    entry_slippage = entry_broker - entry_backtest

    bt_date_raw = backtest_trade.get("entry_date")
    broker_date_raw = _resolve_broker_entry_date(position)
    has_drift, drift_days = check_timing_drift(
        str(bt_date_raw) if bt_date_raw else None,
        str(broker_date_raw) if broker_date_raw else None,
    )

    total_cost_diff = entry_slippage * to_decimal(quantity_broker)
    slippage_cost = Decimal("0.00") if has_drift else total_cost_diff
    drift_cost = total_cost_diff if has_drift else Decimal("0.00")

    open_pnl_backtest = _compute_backtest_open_pnl(
        backtest_trade, entry_backtest, quantity_backtest
    )
    open_pnl_broker = to_decimal(position.get("unrealized_pnl"))
    raw_orders = position.get("tws_orders")
    tws_orders: tuple[dict[str, object], ...] = (
        tuple(
            {str(k): v for k, v in order.items()}
            for order in raw_orders
            if isinstance(order, Mapping)
        )
        if isinstance(raw_orders, list)
        else ()
    )

    return PositionRealityCheck(
        trade_id=trade_id,
        symbol=str(position.get("symbol") or backtest_trade.get("symbol") or ""),
        strategy=strategy,
        entry_date=str(
            position.get("entry_date") or backtest_trade.get("entry_date") or "-"
        ),
        days_held=_coerce_int(
            position.get("days_held") or backtest_trade.get("days_held")
        ),
        quantity_bt=quantity_backtest,
        quantity_broker=quantity_broker,
        entry_price_bt=entry_backtest,
        entry_price_broker=entry_broker,
        entry_slippage=entry_slippage,
        slippage_cost=slippage_cost,
        open_pnl_bt=open_pnl_backtest,
        open_pnl_broker=open_pnl_broker,
        order_status=str(position.get("tws_status") or "Filled"),
        trade_group_id=trade_group_id,
        strategy_filter=strategy_filter_value,
        strategy_display=strategy_display,
        strategy_badge_class=strategy_badge,
        has_quantity_diff=not is_future
        and (int(quantity_backtest) != int(quantity_broker)),
        has_entry_price_diff=entry_backtest != entry_broker,
        has_pnl_diff=open_pnl_backtest != open_pnl_broker,
        pnl_percentage=_calculate_pnl_percentage(
            position, backtest_trade, open_pnl_broker, entry_broker, quantity_broker
        ),
        tws_orders=tws_orders,
        has_timing_drift=has_drift,
        timing_drift_days=drift_days,
        timing_drift_cost=drift_cost,
    )


def match_active_positions(
    signals_trades: Sequence[RecordMapping],
    broker_positions: Sequence[RecordMapping],
    strategy_filter: str | None = None,
) -> list[PositionRealityCheck]:
    """Matches active broker positions with active backtest trades."""
    signals_map: dict[int, RecordMapping] = {}
    for trade in signals_trades:
        raw_id = trade.get("id")
        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            signals_map[raw_id] = trade

    matched: list[PositionRealityCheck] = []

    for pos in broker_positions:
        trade_group_id = str(pos.get("trade_group_id") or "")
        trade_id = parse_trade_id_from_trade_group_id(trade_group_id)
        if trade_id is None:
            fallback_id = pos.get("id")
            trade_id = (
                fallback_id
                if isinstance(fallback_id, int)
                and not isinstance(fallback_id, bool)
                and fallback_id > 0
                else None
            )

        if trade_id is None or trade_id not in signals_map:
            continue

        bt_trade = signals_map[trade_id]
        strat = str(pos.get("strategy") or bt_trade.get("strategy") or "")
        strat_filter_val = str(pos.get("strategy_filter") or strat)

        if not matches_strategy_filter(strat, strat_filter_val, strategy_filter):
            continue

        matched.append(
            _build_position_comparison(bt_trade, pos, trade_id, trade_group_id)
        )

    matched.sort(key=lambda position: position.entry_date, reverse=True)
    return matched


def _compute_history_slippage(
    settlement: RecordMapping,
    prices: tuple[Decimal, Decimal, Decimal, Decimal],
    quantity_broker: float,
    *,
    is_future: bool,
) -> tuple[Decimal, Decimal, Decimal]:
    """Computes (entry_slippage, exit_slippage, total_adverse_slippage) for a closed trade."""
    if is_future:
        entry_slippage = to_decimal(settlement.get("price_diff_slippage"))
        return entry_slippage, Decimal("0.00"), entry_slippage

    entry_backtest, entry_broker, exit_backtest, exit_broker = prices
    entry_slippage = entry_broker - entry_backtest
    exit_slippage = exit_broker - exit_backtest
    total_slippage = (
        (entry_slippage - exit_slippage) * Decimal(str(quantity_broker))
    ).quantize(Decimal("0.01"))
    return entry_slippage, exit_slippage, total_slippage


def _build_history_comparison(
    backtest_trade: RecordMapping,
    settlement: RecordMapping,
    trade_id: int,
    trade_group_id: str,
) -> HistoryRealityCheck:
    """Constructs an immutable HistoryRealityCheck comparison record."""
    strategy = _resolve_comparison_strategy(settlement, backtest_trade, trade_group_id)
    strategy_filter_value = str(settlement.get("strategy_filter") or strategy)
    strategy_display, strategy_badge = resolve_strategy_meta(strategy)
    is_future = is_future_strategy(strategy)

    quantity_backtest = _coerce_float(
        backtest_trade.get("initial_size") or backtest_trade.get("current_size")
    )
    quantity_broker = _coerce_float(settlement.get("quantity"))
    if quantity_broker == 0.0:
        quantity_broker = 1.0 if is_future else quantity_backtest

    entry_backtest = to_decimal(backtest_trade.get("entry_price"))
    entry_broker = to_decimal(settlement.get("avg_entry_price"))
    exit_backtest = to_decimal(backtest_trade.get("exit_price"))
    exit_broker = to_decimal(settlement.get("avg_exit_price"))
    entry_slippage, exit_slippage, total_slippage = _compute_history_slippage(
        settlement,
        (entry_backtest, entry_broker, exit_backtest, exit_broker),
        quantity_broker,
        is_future=is_future,
    )

    net_pnl_backtest = to_decimal(backtest_trade.get("realized_pnl"))
    net_pnl_broker = to_decimal(settlement.get("net_pnl"))

    return HistoryRealityCheck(
        trade_id=trade_id,
        symbol=str(settlement.get("symbol") or backtest_trade.get("symbol") or ""),
        strategy=strategy,
        date=str(
            settlement.get("settled_at") or backtest_trade.get("exit_date") or "-"
        )[:10],
        quantity_bt=quantity_backtest,
        quantity_broker=quantity_broker,
        unit_label_bt="Stk",
        unit_label_broker="Ktr." if is_future else "Stk",
        entry_price_bt=entry_backtest,
        entry_price_broker=entry_broker,
        exit_price_bt=exit_backtest,
        exit_price_broker=exit_broker,
        entry_slippage=entry_slippage,
        exit_slippage=exit_slippage,
        total_slippage=total_slippage,
        net_pnl_bt=net_pnl_backtest,
        net_pnl_broker=net_pnl_broker,
        commissions=to_decimal(settlement.get("total_commissions")),
        endpreis_delta=net_pnl_broker - net_pnl_backtest,
        trade_group_id=trade_group_id,
        strategy_filter=strategy_filter_value,
        strategy_display=strategy_display,
        strategy_badge_class=strategy_badge,
        has_quantity_diff=not is_future
        and (int(quantity_backtest) != int(quantity_broker)),
        has_entry_price_diff=entry_backtest != entry_broker,
        has_exit_price_diff=exit_backtest != exit_broker,
        has_pnl_diff=net_pnl_backtest != net_pnl_broker,
        executions=cast_executions(settlement.get("executions")),
        pnl_percentage=_calculate_pnl_percentage(
            settlement, backtest_trade, net_pnl_broker, entry_broker, quantity_broker
        ),
    )


def match_closed_history(
    signals_closed_trades: Sequence[RecordMapping],
    broker_settlements: Sequence[RecordMapping],
    strategy_filter: str | None = None,
) -> list[HistoryRealityCheck]:
    """Matches broker settlements with closed backtest trades."""
    signals_map: dict[int, RecordMapping] = {}
    for trade in signals_closed_trades:
        raw_id = trade.get("id")
        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            signals_map[raw_id] = trade

    matched: list[HistoryRealityCheck] = []

    for settlement in broker_settlements:
        trade_group_id = str(settlement.get("trade_group_id") or "")
        trade_id = parse_trade_id_from_trade_group_id(trade_group_id)
        if trade_id is None or trade_id not in signals_map:
            continue

        bt_trade = signals_map[trade_id]
        strat = str(settlement.get("strategy_name") or bt_trade.get("strategy") or "")
        strat_filter_val = str(settlement.get("strategy_filter") or strat)

        if not matches_strategy_filter(strat, strat_filter_val, strategy_filter):
            continue

        matched.append(
            _build_history_comparison(bt_trade, settlement, trade_id, trade_group_id)
        )

    matched.sort(key=lambda record: record.date, reverse=True)
    return matched
