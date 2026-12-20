"""Pure Functional Core matching logic comparing backtest trades against broker executions."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

from ....tools.formatting import parse_signal_context
from .models import (
    HistoryRealityCheck,
    PositionRealityCheck,
    RecordMapping,
    cast_executions,
    check_timing_drift,
    coerce_float,
    coerce_int,
    extract_strategy_from_trade_group_id,
    is_future_strategy,
    matches_strategy_filter,
    parse_trade_id_from_trade_group_id,
    quantize_money,
    resolve_strategy_meta,
    to_decimal,
)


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

    abs_quantity = abs(quantity)
    if entry_price > Decimal("0.00") and abs_quantity > 0:
        cost_basis = entry_price * to_decimal(abs_quantity)
        if cost_basis > Decimal("0.00"):
            return float((pnl / cost_basis) * Decimal("100"))

    return None


def _is_short_trade_record(
    backtest_trade: RecordMapping,
    broker_record: RecordMapping | None = None,
) -> bool:
    """Determines whether a matched trade is a short position."""
    context = backtest_trade.get("context")
    if (
        isinstance(context, Mapping)
        and str(context.get("direction") or "").lower() == "short"
    ):
        return True
    parsed_context = parse_signal_context(backtest_trade.get("signal_context"))
    if str(parsed_context.get("direction") or "").lower() == "short":
        return True
    if broker_record is not None:
        if str(broker_record.get("side") or "").upper() == "SHORT":
            return True
        if coerce_float(broker_record.get("current_size")) < 0.0:
            return True
    return False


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
        price_delta = (
            (entry_backtest - current_price)
            if _is_short_trade_record(backtest_trade)
            else (current_price - entry_backtest)
        )
        return price_delta * to_decimal(abs(quantity_backtest))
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

    quantity_backtest = coerce_float(
        backtest_trade.get("current_size") or backtest_trade.get("initial_size")
    )
    quantity_broker = coerce_float(position.get("current_size"))
    is_short = _is_short_trade_record(backtest_trade, position)
    entry_backtest = to_decimal(backtest_trade.get("entry_price"))
    entry_broker = to_decimal(position.get("entry_price"))
    entry_slippage = (
        (entry_backtest - entry_broker) if is_short else (entry_broker - entry_backtest)
    )

    bt_date_raw = backtest_trade.get("entry_date")
    broker_date_raw = _resolve_broker_entry_date(position)
    has_drift, drift_days = check_timing_drift(
        str(bt_date_raw) if bt_date_raw else None,
        str(broker_date_raw) if broker_date_raw else None,
    )

    total_cost_diff = entry_slippage * to_decimal(abs(quantity_broker))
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
        days_held=coerce_int(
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
        and (
            int(abs(quantity_backtest)) != int(abs(quantity_broker))
            or (is_short and quantity_broker > 0.0)
            or (not is_short and quantity_broker < 0.0)
        ),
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
    is_short: bool = False,
) -> tuple[Decimal, Decimal, Decimal]:
    """Computes (entry_slippage, exit_slippage, total_adverse_slippage) for a closed trade.

    Sign convention (consistent across long and short trades):
        - ``entry_slippage > 0`` = adverse entry fill, ``< 0`` = favorable.
        - ``exit_slippage < 0`` = adverse exit fill, ``> 0`` = favorable.
        - ``total_slippage > 0`` = net adverse slippage cost.
    """
    if is_future:
        entry_slippage = to_decimal(settlement.get("price_diff_slippage"))
        return entry_slippage, Decimal("0.00"), entry_slippage

    entry_backtest, entry_broker, exit_backtest, exit_broker = prices
    if is_short:
        entry_slippage = entry_backtest - entry_broker
        exit_slippage = exit_backtest - exit_broker
    else:
        entry_slippage = entry_broker - entry_backtest
        exit_slippage = exit_broker - exit_backtest
    total_slippage = quantize_money(
        (entry_slippage - exit_slippage) * Decimal(str(abs(quantity_broker)))
    )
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

    quantity_backtest = coerce_float(
        backtest_trade.get("initial_size") or backtest_trade.get("current_size")
    )
    quantity_broker = coerce_float(settlement.get("quantity"))
    if quantity_broker == 0.0:
        quantity_broker = 1.0 if is_future else quantity_backtest

    entry_backtest = to_decimal(backtest_trade.get("entry_price"))
    entry_broker = to_decimal(settlement.get("avg_entry_price"))
    exit_backtest = to_decimal(backtest_trade.get("exit_price"))
    exit_broker = to_decimal(settlement.get("avg_exit_price"))
    is_short = _is_short_trade_record(backtest_trade, settlement)
    entry_slippage, exit_slippage, total_slippage = _compute_history_slippage(
        settlement,
        (entry_backtest, entry_broker, exit_backtest, exit_broker),
        quantity_broker,
        is_future=is_future,
        is_short=is_short,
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
        and (int(abs(quantity_backtest)) != int(abs(quantity_broker))),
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
