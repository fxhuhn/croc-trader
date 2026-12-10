"""Data structures, constants, and parsing helpers for the Reality Check domain.

Pure Functional Core: immutable dataclasses and deterministic helpers with zero I/O.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from ....const import STRATEGY_REGISTRY, Strategies

type RecordMapping = Mapping[str, object]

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
DEFAULT_MONEY_QUANTUM: Decimal = Decimal("0.01")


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
    tws_orders: tuple[dict[str, object], ...] = ()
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
    executions: list[dict[str, object]] = field(default_factory=list)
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


def quantize_money(amount: Decimal) -> Decimal:
    """Quantizes a Decimal monetary value to 2 decimal places using explicit ROUND_HALF_UP."""
    return amount.quantize(DEFAULT_MONEY_QUANTUM, rounding=ROUND_HALF_UP)


def coerce_float(value: object, default: float = 0.0) -> float:
    """Safely converts an arbitrary scalar object to float."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(str(value))
    except (ValueError, TypeError):
        return default


def coerce_int(value: object, default: int = 0) -> int:
    """Safely converts an arbitrary scalar object to int."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(float(str(value)))
    except (ValueError, TypeError):
        return default


def to_decimal(
    value: object,
    fallback: str = "0.00",
    *,
    quantum: Decimal | None = DEFAULT_MONEY_QUANTUM,
    rounding: str = ROUND_HALF_UP,
) -> Decimal:
    """Safely converts an arbitrary numeric object to Decimal with explicit rounding policy."""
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
    """Extracts the integer signals trade_id from a broker trade_group_id."""
    if not trade_group_id:
        return None
    match = re.match(r"^(\d+)(?:_|$)", str(trade_group_id).strip())
    if match:
        return int(match.group(1))
    return None


def extract_strategy_from_trade_group_id(trade_group_id: str) -> str:
    """Extracts the strategy name from a trade_group_id."""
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
    """Calculates whether two date strings diverge by more than max_drift_days."""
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
    """Determines whether a strategy uses futures execution rather than equity shares."""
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
    """Resolves a canonical human display name and Tailwind color badge class."""
    clean = strategy_name.lower().strip()
    if not clean:
        return "—", "bg-slate-100 text-slate-700 border-slate-200"

    for triggers, display, badge in STRATEGY_DISPLAY_MAP:
        if len(triggers) > 1 and "turnover" in triggers:
            if all(trigger in clean for trigger in triggers):
                return display, badge
        elif any(trigger in clean for trigger in triggers):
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


def cast_executions(raw_executions: object) -> list[dict[str, object]]:
    """Safely normalizes raw execution structures to a list of dictionaries."""
    if isinstance(raw_executions, list):
        return [
            {str(k): v for k, v in item.items()}
            for item in raw_executions
            if isinstance(item, Mapping)
        ]
    return []
