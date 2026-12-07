"""Pure domain logic and data structures for the Backtest vs. Broker Reality Check.

Compares simulated backtest results (from signals.db) with actual broker
executions and settlements (from trading.db), calculating slippage in currency,
commission impact, and cumulative dual-equity performance.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from ...const import STRATEGY_REGISTRY, Strategies

# Canonical future symbol mappings
FUTURES_STRATEGY_MAP: dict[str, str] = {
    "TGIM": "MES",
    Strategies.TGIM.value: "MES",
    "BounceBandit": "MNQ",
    Strategies.BounceBandit.value: "MNQ",
    "BridgeScout": "MNQ",
    Strategies.BridgeScout.value: "MNQ",
}

MIN_PARTS_FOR_STRATEGY_EXTRACTION: int = 2
MAX_MATCH_DRIFT_DAYS: int = 10


@dataclass(frozen=True)
class PositionRealityCheck:
    """Represents a matched active/open position comparison between Backtest and Broker."""

    trade_id: int
    symbol: str
    strategy: str
    entry_date: str
    days_held: int
    quantity_bt: float
    quantity_broker: float
    entry_price_bt: Decimal
    entry_price_broker: Decimal
    entry_slippage: Decimal
    slippage_cost: Decimal
    open_pnl_bt: Decimal
    open_pnl_broker: Decimal
    order_status: str = "Filled"
    trade_group_id: str = ""
    strategy_filter: str = ""
    strategy_display: str = ""
    strategy_badge_class: str = "bg-slate-100 text-slate-700 border-slate-200"
    has_quantity_diff: bool = False
    has_entry_price_diff: bool = False
    has_pnl_diff: bool = False
    pnl_percentage: float | None = None
    tws_orders: tuple[dict[str, Any], ...] = ()
    has_timing_drift: bool = False
    timing_drift_days: int = 0
    timing_drift_cost: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class HistoryRealityCheck:
    """Represents a matched closed trade comparison between Backtest and Broker."""

    trade_id: int
    symbol: str
    strategy: str
    date: str
    quantity_bt: float
    quantity_broker: float
    unit_label_bt: str
    unit_label_broker: str
    entry_price_bt: Decimal
    entry_price_broker: Decimal
    exit_price_bt: Decimal
    exit_price_broker: Decimal
    entry_slippage: Decimal
    exit_slippage: Decimal
    total_slippage: Decimal
    net_pnl_bt: Decimal
    net_pnl_broker: Decimal
    commissions: Decimal
    endpreis_delta: Decimal
    trade_group_id: str = ""
    strategy_filter: str = ""
    strategy_display: str = ""
    strategy_badge_class: str = "bg-slate-100 text-slate-700 border-slate-200"
    has_quantity_diff: bool = False
    has_entry_price_diff: bool = False
    has_exit_price_diff: bool = False
    has_pnl_diff: bool = False
    executions: list[dict[str, Any]] = field(default_factory=list)
    pnl_percentage: float | None = None


@dataclass(frozen=True)
class RealityCheckSummary:
    """Aggregated financial KPIs for the Reality Check dashboard."""

    matched_count: int
    open_matched_count: int
    closed_matched_count: int
    net_pnl_bt: Decimal
    net_pnl_broker: Decimal
    total_commissions: Decimal
    avg_entry_slippage: Decimal
    avg_exit_slippage: Decimal
    pnl_delta: Decimal
    total_secondary_pnl: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class CashLedgerCategorySummary:
    """Summary for a single category of secondary costs/yields."""

    category: str
    label: str
    count: int
    amount: Decimal
    currency: str = "€"


@dataclass(frozen=True)
class BrokerCostBreakdown:
    """Structured breakdown of trade-attributed and account-level costs."""

    trade_items: list[CashLedgerCategorySummary]
    account_items: list[CashLedgerCategorySummary]
    total_trade_amount: Decimal
    total_trade_count: int
    total_account_amount: Decimal
    total_account_count: int
    total_secondary_pnl: Decimal
    total_all_in_costs: Decimal


@dataclass(frozen=True)
class EquityPoint:
    """Single data point along the cumulative equity timeline."""

    date: str
    trade_id: int
    symbol: str
    cumulative_pnl_bt: float
    cumulative_pnl_broker: float
    pnl_delta: float


DEFAULT_MONEY_QUANTUM: Decimal = Decimal("0.01")


def to_decimal(
    value: object,
    fallback: str = "0.00",
    *,
    quantum: Decimal | None = DEFAULT_MONEY_QUANTUM,
    rounding: str = ROUND_HALF_UP,
) -> Decimal:
    """Safely converts an arbitrary numeric object to Decimal with explicit rounding policy.

    Avoids binary float ``round()`` and implicit context rounding by converting via
    ``Decimal(str(value))`` and applying an explicit quantization step and rounding mode.

    Args:
        value: Input numeric value, string, Decimal, or float.
        fallback: String representation to return on conversion failure or non-finite input.
        quantum: Target decimal precision step (default ``Decimal("0.01")``). Pass ``None``
            to preserve full parsed precision without quantization.
        rounding: Explicit ``decimal`` rounding mode (default ``ROUND_HALF_UP``).

    Returns:
        Decimal: Safe finite financial decimal value.
    """
    if value is None or isinstance(value, bool):
        return Decimal(fallback)
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value).strip())
        if not parsed.is_finite():
            return Decimal(fallback)
        if quantum is None:
            return parsed
        return parsed.quantize(quantum, rounding=rounding)
    except (InvalidOperation, TypeError, ValueError):
        return Decimal(fallback)


def parse_trade_id_from_trade_group_id(trade_group_id: str | None) -> int | None:
    """Extracts the integer signals trade_id from a broker trade_group_id.

    The trade_group_id follows the canonical format '{trade_id}_{strategy}_{symbol}'.

    Args:
        trade_group_id: Raw string identifier (e.g. '1110_DipBuyer_SNDK').

    Returns:
        int | None: Parsed trade ID, or None if prefix is not an integer.
    """
    if not trade_group_id:
        return None
    match = re.match(r"^(\d+)(?:_|$)", str(trade_group_id).strip())
    if match:
        return int(match.group(1))
    return None


def extract_strategy_from_trade_group_id(trade_group_id: str) -> str:
    """Extracts the strategy name from a trade_group_id.

    Handles multi-segment strategy names like 'TurnoverTiming_0.5'.

    Args:
        trade_group_id: Raw string identifier (e.g. '1563_TurnoverTiming_0.5_MU').

    Returns:
        str: Extracted strategy name or empty string.
    """
    parts = trade_group_id.split("_")
    if len(parts) > MIN_PARTS_FOR_STRATEGY_EXTRACTION:
        return "_".join(parts[1:-1])
    if len(parts) == MIN_PARTS_FOR_STRATEGY_EXTRACTION:
        return parts[1]
    return ""


def check_timing_drift(
    date_a_str: str | None,
    date_b_str: str | None,
    max_drift_days: int = MAX_MATCH_DRIFT_DAYS,
) -> tuple[bool, int]:
    """Calculates whether two date strings diverge by more than max_drift_days.

    Args:
        date_a_str: First date string (e.g. ISO format 'YYYY-MM-DD').
        date_b_str: Second date string (e.g. ISO format 'YYYY-MM-DD').
        max_drift_days: Threshold in days beyond which difference is considered timing drift.

    Returns:
        tuple[bool, int]: (has_timing_drift, drift_days)
    """
    if not date_a_str or not date_b_str or date_a_str == "-" or date_b_str == "-":
        return False, 0

    clean_a = str(date_a_str).strip()[:10]
    clean_b = str(date_b_str).strip()[:10]

    try:
        date_a = date.fromisoformat(clean_a)
        date_b = date.fromisoformat(clean_b)
        drift_days = abs((date_b - date_a).days)
        return drift_days > max_drift_days, drift_days
    except (ValueError, TypeError):
        return False, 0


def is_future_strategy(strategy_name: str) -> bool:
    """Determines whether a strategy uses futures execution rather than equity shares.

    Args:
        strategy_name: Canonical or display name of the strategy.

    Returns:
        bool: True if strategy routes to futures (MES or MNQ).
    """
    clean_name = strategy_name.lower().replace(" ", "").replace("_", "")
    for fut_key in FUTURES_STRATEGY_MAP:
        if fut_key.lower() in clean_name:
            return True
    return False


STRATEGY_DISPLAY_MAP: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("dip",), "Dip Buyer", STRATEGY_REGISTRY[Strategies.DipBuyer].badge_class),
    (
        ("turnover", "0.5"),
        "Turnover 0.5",
        STRATEGY_REGISTRY[Strategies.TurnOverTiming_05].badge_class,
    ),
    (
        ("turnover", "05"),
        "Turnover 0.5",
        STRATEGY_REGISTRY[Strategies.TurnOverTiming_05].badge_class,
    ),
    (
        ("turnover", "1.0"),
        "Turnover 1.0",
        STRATEGY_REGISTRY[Strategies.TurnOverTiming_10].badge_class,
    ),
    (
        ("turnover", "10"),
        "Turnover 1.0",
        STRATEGY_REGISTRY[Strategies.TurnOverTiming_10].badge_class,
    ),
    (
        ("turnover",),
        "Turnover",
        STRATEGY_REGISTRY[Strategies.TurnOverTiming].badge_class,
    ),
    (
        ("two", "2"),
        "Two Percent",
        STRATEGY_REGISTRY[Strategies.TwoPercent].badge_class,
    ),
    (
        ("ndx", "momentum"),
        "NDX Momentum",
        STRATEGY_REGISTRY[Strategies.NDXMomentum].badge_class,
    ),
    (("tgim", "monday"), "TGIM", STRATEGY_REGISTRY[Strategies.TGIM].badge_class),
    (
        ("bridge", "scout", "qqq_eom"),
        "Bridge Scout",
        STRATEGY_REGISTRY[Strategies.BridgeScout].badge_class,
    ),
    (
        ("bounce", "bandit", "qqq_meanrev"),
        "Bounce Bandit",
        STRATEGY_REGISTRY[Strategies.BounceBandit].badge_class,
    ),
    (
        ("wounded", "bull", "wbs"),
        "Wounded Bull Sprint",
        STRATEGY_REGISTRY[Strategies.WoundedBullSprint].badge_class,
    ),
)


def resolve_strategy_meta(strategy_name: str) -> tuple[str, str]:
    """Resolves a canonical human display name and Tailwind color badge class.

    Args:
        strategy_name: Raw strategy string from database or trade record.

    Returns:
        tuple[str, str]: (display_name, badge_css_class)
    """
    clean = strategy_name.lower().strip()
    if not clean:
        return "—", "bg-slate-100 text-slate-700 border-slate-200"

    for triggers, display, badge in STRATEGY_DISPLAY_MAP:
        # All triggers must match for compound checks (like turnover + 0.5),
        # or any trigger if single-element
        if len(triggers) > 1 and "turnover" in triggers:
            if all(t in clean for t in triggers):
                return display, badge
        elif any(t in clean for t in triggers):
            return display, badge

    display = strategy_name.replace("_", " ").title()
    return display, "bg-slate-100 text-slate-700 border-slate-200"


def matches_strategy_filter(
    strategy: str,
    strategy_filter_val: str,
    target_filter: str | None,
) -> bool:
    """Evaluates whether a strategy matches the user's active filter."""
    if not target_filter or target_filter == "all":
        return True
    return target_filter in (strategy, strategy_filter_val)


def _calculate_pnl_percentage(
    primary_source: dict[str, Any],
    fallback_source: dict[str, Any],
    pnl: Decimal,
    entry_price: Decimal,
    quantity: float,
) -> float | None:
    """Calculates or extracts the PnL percentage from sources or cost basis."""
    for source in (primary_source, fallback_source):
        raw_percentage = source.get("pnl_percentage")
        if raw_percentage is None:
            continue
        try:
            return float(raw_percentage)
        except (ValueError, TypeError):
            continue

    if entry_price > Decimal("0.00") and quantity > 0:
        cost_basis = entry_price * to_decimal(quantity)
        if cost_basis > Decimal("0.00"):
            return float((pnl / cost_basis) * Decimal("100"))

    return None


def _resolve_comparison_strategy(
    primary: Mapping[str, Any],
    fallback: Mapping[str, Any],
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


def _resolve_broker_entry_date(position: Mapping[str, Any]) -> object:
    """Resolves broker entry date from position record or its first TWS order."""
    broker_date_raw = position.get("entry_date")
    if broker_date_raw and broker_date_raw != "-":
        return broker_date_raw
    raw_orders = position.get("tws_orders")
    if isinstance(raw_orders, list) and raw_orders and isinstance(raw_orders[0], dict):
        return raw_orders[0].get("display_date") or raw_orders[0].get("transmitted_at")
    return broker_date_raw


def _compute_backtest_open_pnl(
    backtest_trade: Mapping[str, Any],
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
    backtest_trade: dict[str, Any],
    position: dict[str, Any],
    trade_id: int,
    trade_group_id: str,
) -> PositionRealityCheck:
    """Constructs an immutable PositionRealityCheck comparison record."""
    strategy = _resolve_comparison_strategy(position, backtest_trade, trade_group_id)
    strategy_filter_value = str(position.get("strategy_filter") or strategy)
    strategy_display, strategy_badge = resolve_strategy_meta(strategy)
    is_future = is_future_strategy(strategy)

    quantity_backtest = float(
        backtest_trade.get("current_size") or backtest_trade.get("initial_size") or 0.0
    )
    quantity_broker = float(position.get("current_size") or 0.0)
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
    tws_orders: tuple[dict[str, Any], ...] = (
        tuple(dict(order) for order in raw_orders if isinstance(order, dict))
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
        days_held=int(
            position.get("days_held") or backtest_trade.get("days_held") or 0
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
    signals_trades: Sequence[dict[str, Any]],
    broker_positions: Sequence[dict[str, Any]],
    strategy_filter: str | None = None,
) -> list[PositionRealityCheck]:
    """Matches active broker positions with active backtest trades.

    Only trades present in both systems are included. Unmatched records are ignored.

    Args:
        signals_trades: Active trades from signals.db.
        broker_positions: Active positions from trading.db.
        strategy_filter: Optional filter by strategy name.

    Returns:
        list[PositionRealityCheck]: Sorted list of matched active comparisons.
    """
    signals_map: dict[int, dict[str, Any]] = {
        trade["id"]: trade
        for trade in signals_trades
        if isinstance(trade.get("id"), int)
    }

    matched: list[PositionRealityCheck] = []

    for pos in broker_positions:
        trade_group_id = str(pos.get("trade_group_id") or "")
        trade_id = parse_trade_id_from_trade_group_id(trade_group_id)
        if trade_id is None:
            fallback_id = pos.get("id")
            trade_id = (
                fallback_id
                if isinstance(fallback_id, int) and fallback_id > 0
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

    matched.sort(key=lambda p: p.entry_date, reverse=True)
    return matched


def _compute_history_slippage(
    settlement: Mapping[str, Any],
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
    # Adverse slippage convention: positive = unfavorable cost (paid more on entry or received less on exit)
    total_slippage = (
        (entry_slippage - exit_slippage) * Decimal(str(quantity_broker))
    ).quantize(Decimal("0.01"))
    return entry_slippage, exit_slippage, total_slippage


def _build_history_comparison(
    backtest_trade: dict[str, Any],
    settlement: dict[str, Any],
    trade_id: int,
    trade_group_id: str,
) -> HistoryRealityCheck:
    """Constructs an immutable HistoryRealityCheck comparison record."""
    strategy = _resolve_comparison_strategy(settlement, backtest_trade, trade_group_id)
    strategy_filter_value = str(settlement.get("strategy_filter") or strategy)
    strategy_display, strategy_badge = resolve_strategy_meta(strategy)
    is_future = is_future_strategy(strategy)

    quantity_backtest = float(
        backtest_trade.get("initial_size") or backtest_trade.get("current_size") or 0.0
    )
    quantity_broker = float(settlement.get("quantity") or 0.0)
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
    signals_closed_trades: Sequence[dict[str, Any]],
    broker_settlements: Sequence[dict[str, Any]],
    strategy_filter: str | None = None,
) -> list[HistoryRealityCheck]:
    """Matches broker settlements with closed backtest trades.

    Only trades present in both systems are included. Unmatched records are ignored.

    Args:
        signals_closed_trades: Closed trades from signals.db.
        broker_settlements: Settlements from trading.db.
        strategy_filter: Optional filter by strategy name.

    Returns:
        list[HistoryRealityCheck]: Chronologically reverse sorted matched comparisons.
    """
    signals_map: dict[int, dict[str, Any]] = {
        trade["id"]: trade
        for trade in signals_closed_trades
        if isinstance(trade.get("id"), int)
    }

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

    matched.sort(key=lambda h: h.date, reverse=True)
    return matched


def cast_executions(raw_executions: object) -> list[dict[str, Any]]:
    """Safely normalizes raw execution structures to a list of dictionaries."""
    if isinstance(raw_executions, list):
        return [dict(e) for e in raw_executions if isinstance(e, dict)]
    return []


def compute_reality_check_summary(
    positions: Sequence[PositionRealityCheck],
    history: Sequence[HistoryRealityCheck],
    total_secondary_pnl: Decimal = Decimal("0.00"),
) -> RealityCheckSummary:
    """Computes aggregate reality check KPIs over matched positions and history.

    Args:
        positions: Matched active position comparisons.
        history: Matched closed history comparisons.
        total_secondary_pnl: Aggregate net secondary carry and financing costs.

    Returns:
        RealityCheckSummary: Aggregated KPI record.
    """
    open_count = len(positions)
    closed_count = len(history)
    matched_count = open_count + closed_count

    net_pnl_backtest = Decimal("0.00")
    net_pnl_broker = Decimal("0.00")
    total_commissions = Decimal("0.00")
    entry_slippage_sum = Decimal("0.00")
    exit_slippage_sum = Decimal("0.00")

    for record in history:
        net_pnl_backtest += record.net_pnl_bt
        net_pnl_broker += record.net_pnl_broker
        total_commissions += record.commissions
        entry_slippage_sum += record.entry_slippage
        exit_slippage_sum += record.exit_slippage

    if closed_count > 0:
        closed_count_decimal = Decimal(str(closed_count))
        average_entry = entry_slippage_sum / closed_count_decimal
        average_exit = exit_slippage_sum / closed_count_decimal
    else:
        average_entry = Decimal("0.00")
        average_exit = Decimal("0.00")

    pnl_delta = net_pnl_broker - net_pnl_backtest

    return RealityCheckSummary(
        matched_count=matched_count,
        open_matched_count=open_count,
        closed_matched_count=closed_count,
        net_pnl_bt=net_pnl_backtest.quantize(Decimal("0.01")),
        net_pnl_broker=net_pnl_broker.quantize(Decimal("0.01")),
        total_commissions=total_commissions.quantize(Decimal("0.01")),
        avg_entry_slippage=average_entry.quantize(Decimal("0.01")),
        avg_exit_slippage=average_exit.quantize(Decimal("0.01")),
        pnl_delta=pnl_delta.quantize(Decimal("0.01")),
        total_secondary_pnl=total_secondary_pnl.quantize(Decimal("0.01")),
    )


TRADE_COMMISSION_CATEGORIES: frozenset[str] = frozenset(
    {"COMMISSION", "EXCHANGE_FEE", "CLEARING_FEE", "REGULATORY_FEE"}
)
TRADE_DIVIDEND_CATEGORIES: frozenset[str] = frozenset(
    {"DIVIDEND", "WITHHOLDING_TAX", "PAYMENT_IN_LIEU"}
)
TRADE_BORROW_CATEGORIES: frozenset[str] = frozenset({"BORROW_FEE"})

ACCOUNT_MARGIN_CATEGORIES: frozenset[str] = frozenset({"INTEREST_DEBIT"})
ACCOUNT_MARKET_DATA_CATEGORIES: frozenset[str] = frozenset({"MARKET_DATA"})
ACCOUNT_CREDIT_INTEREST_CATEGORIES: frozenset[str] = frozenset(
    {"INTEREST_CREDIT", "SYEP_INCOME", "WITHHOLDING_TAX"}
)


@dataclass
class _LedgerCategoryTotals:
    """Internal accumulator for cash ledger category aggregates."""

    trade_comm_count: int = 0
    trade_comm_amount: Decimal = Decimal("0.00")
    trade_div_count: int = 0
    trade_div_amount: Decimal = Decimal("0.00")
    trade_borrow_count: int = 0
    trade_borrow_amount: Decimal = Decimal("0.00")
    account_margin_count: int = 0
    account_margin_amount: Decimal = Decimal("0.00")
    account_market_data_count: int = 0
    account_market_data_amount: Decimal = Decimal("0.00")
    account_credit_count: int = 0
    account_credit_amount: Decimal = Decimal("0.00")


def _aggregate_ledger_rows(
    rows: Sequence[Mapping[str, Any]],
) -> _LedgerCategoryTotals:
    """Aggregates raw cash ledger mapping rows into categorized totals."""
    totals = _LedgerCategoryTotals()
    for row in rows:
        category = str(row.get("category", "")).upper()
        is_trade_level = bool(row.get("is_trade_level", 0))
        count = int(row.get("item_count", 0))
        amount = to_decimal(row.get("total_amount", 0.0))

        if is_trade_level:
            if category in TRADE_COMMISSION_CATEGORIES:
                totals.trade_comm_count += count
                totals.trade_comm_amount += amount
            elif category in TRADE_DIVIDEND_CATEGORIES:
                totals.trade_div_count += count
                totals.trade_div_amount += amount
            elif category in TRADE_BORROW_CATEGORIES:
                totals.trade_borrow_count += count
                totals.trade_borrow_amount += amount
        elif category in ACCOUNT_MARGIN_CATEGORIES:
            totals.account_margin_count += count
            totals.account_margin_amount += amount
        elif category in ACCOUNT_MARKET_DATA_CATEGORIES:
            totals.account_market_data_count += count
            totals.account_market_data_amount += amount
        elif category in ACCOUNT_CREDIT_INTEREST_CATEGORIES:
            totals.account_credit_count += count
            totals.account_credit_amount += amount
    return totals


def _build_trade_cost_items(
    totals: _LedgerCategoryTotals,
    commissions_count: int,
    commissions_amount: Decimal,
    commissions_currency: str,
) -> list[CashLedgerCategorySummary]:
    """Builds categorized trade-level cost summary rows."""
    items: list[CashLedgerCategorySummary] = []
    if commissions_count > 0 or commissions_amount != Decimal("0.00"):
        items.append(
            CashLedgerCategorySummary(
                category="COMMISSIONS",
                label="Kommissionen & Fees",
                count=commissions_count,
                amount=commissions_amount.quantize(Decimal("0.01")),
                currency=commissions_currency,
            )
        )
    items.extend(
        [
            CashLedgerCategorySummary(
                category="DIVIDENDS",
                label="Netto-Dividenden",
                count=totals.trade_div_count,
                amount=totals.trade_div_amount.quantize(Decimal("0.01")),
                currency="€",
            ),
            CashLedgerCategorySummary(
                category="BORROW_FEES",
                label="Leihgebühren (Short)",
                count=totals.trade_borrow_count,
                amount=totals.trade_borrow_amount.quantize(Decimal("0.01")),
                currency="€",
            ),
        ]
    )
    return items


def _build_account_cost_items(
    totals: _LedgerCategoryTotals,
) -> list[CashLedgerCategorySummary]:
    """Builds categorized account-level cost/yield summary rows."""
    return [
        CashLedgerCategorySummary(
            category="MARGIN_INTEREST",
            label="Margin-Sollzinsen",
            count=totals.account_margin_count,
            amount=totals.account_margin_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="MARKET_DATA",
            label="Marktdaten & Abos",
            count=totals.account_market_data_count,
            amount=totals.account_market_data_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="CREDIT_INTEREST",
            label="Guthabenzins & SYEP",
            count=totals.account_credit_count,
            amount=totals.account_credit_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
    ]


def compute_broker_cost_breakdown(
    rows: Sequence[Mapping[str, Any]],
    commissions_amount: Decimal = Decimal("0.00"),
    commissions_count: int = 0,
    commissions_currency: str = "$",
) -> BrokerCostBreakdown:
    """Computes structured cost/yield breakdowns from aggregated cash ledger records.

    Separates trade-attributed transactions from account-level overheads,
    and isolates secondary carry/overhead impact without double-counting
    order commissions.
    """
    totals = _aggregate_ledger_rows(rows)
    resolved_comm_count = totals.trade_comm_count
    resolved_comm_amount = totals.trade_comm_amount
    resolved_comm_currency = "€"

    if resolved_comm_count == 0 and (
        commissions_count > 0 or commissions_amount != Decimal("0.00")
    ):
        resolved_comm_count = commissions_count
        resolved_comm_amount = -abs(commissions_amount)
        resolved_comm_currency = commissions_currency

    trade_items = _build_trade_cost_items(
        totals, resolved_comm_count, resolved_comm_amount, resolved_comm_currency
    )
    account_items = _build_account_cost_items(totals)

    trade_secondary = totals.trade_div_amount + totals.trade_borrow_amount
    total_trade_amount = (
        (resolved_comm_amount + trade_secondary).quantize(Decimal("0.01"))
        if resolved_comm_currency == "€"
        else trade_secondary.quantize(Decimal("0.01"))
    )
    total_account_amount = (
        totals.account_margin_amount
        + totals.account_market_data_amount
        + totals.account_credit_amount
    ).quantize(Decimal("0.01"))
    total_secondary = (trade_secondary + total_account_amount).quantize(Decimal("0.01"))
    total_all_in = (
        (total_secondary + resolved_comm_amount).quantize(Decimal("0.01"))
        if resolved_comm_currency == "€"
        else total_secondary
    )

    return BrokerCostBreakdown(
        trade_items=trade_items,
        account_items=account_items,
        total_trade_amount=total_trade_amount,
        total_trade_count=resolved_comm_count
        + totals.trade_div_count
        + totals.trade_borrow_count,
        total_account_amount=total_account_amount,
        total_account_count=totals.account_margin_count
        + totals.account_market_data_count
        + totals.account_credit_count,
        total_secondary_pnl=total_secondary,
        total_all_in_costs=total_all_in,
    )


def compute_dual_equity_curve(
    history: Sequence[HistoryRealityCheck],
) -> list[EquityPoint]:
    """Generates chronological data points for the cumulative dual-equity curve.

    Args:
        history: Matched closed history records.

    Returns:
        list[EquityPoint]: Chronologically ordered equity timeline points.
    """
    if not history:
        return []

    chronological = sorted(history, key=lambda record: record.date)

    cumulative_backtest = Decimal("0.00")
    cumulative_broker = Decimal("0.00")
    points: list[EquityPoint] = []

    for record in chronological:
        cumulative_backtest += record.net_pnl_bt
        cumulative_broker += record.net_pnl_broker
        delta = (cumulative_broker - cumulative_backtest).quantize(Decimal("0.01"))

        points.append(
            EquityPoint(
                date=record.date,
                trade_id=record.trade_id,
                symbol=record.symbol,
                cumulative_pnl_bt=float(cumulative_backtest.quantize(Decimal("0.01"))),
                cumulative_pnl_broker=float(
                    cumulative_broker.quantize(Decimal("0.01"))
                ),
                pnl_delta=float(delta),
            )
        )

    return points
