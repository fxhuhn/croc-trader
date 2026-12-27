"""Shared types, constants, and statistical primitives for portfolio analytics.

Follows the Functional Core pattern: deterministic calculations without side effects or I/O.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd

from ...const import resolve_strategy_enum

type StrategyGroups = Mapping[str, Sequence[object]]
type TradeMapping = Mapping[str, object]


@dataclass(frozen=True)
class AllocationRecommendationContext:
    """Input context for calculating portfolio allocation recommendations."""

    model_key: str
    model_name: str
    ytd_return_pct: float
    weights: dict[str, float]
    reference_capital: float = 100_000.0


CORE_STRATEGY_NAME: str = "NDX Momentum"
CORE_PORTFOLIO_SHARE: float = 0.40


class StrategyAllocationRow(TypedDict):
    """Single strategy allocation entry for the portfolio recommendation."""

    name: str
    share_pct: float
    budget_per_trade_dollar: float
    slots: int
    slots_p90: int
    is_core: bool


class AllocationRecommendationPayload(TypedDict):
    """Complete payload for the 100k portfolio allocation recommendation."""

    model_name: str
    model_key: str
    ytd_return_pct: float
    total_slots: int
    total_slots_p90: int
    reference_capital: float
    rows: list[StrategyAllocationRow]
    core_strategy_name: str
    core_slots: int
    core_slots_p90: int
    core_capital: float
    core_budget_per_trade: float
    core_share_pct: float
    satellite_capital: float
    satellite_share_pct: float
    satellite_silo_slots: int
    satellite_silo_slots_p90: int
    satellite_global_slots: int
    satellite_global_slots_p90: int
    satellite_global_max_concurrent: int
    satellite_budget_per_trade: float
    satellite_efficiency_gain_pct: float
    total_global_slots: int
    total_global_slots_p90: int
    total_global_max_concurrent: int
    total_efficiency_gain_pct: float
    global_slots: int
    global_max_concurrent: int
    global_budget_per_trade: float
    efficiency_gain_pct: float


class MeanVarianceStrategyRow(TypedDict):
    """Per-strategy risk/return and weight metrics for the MV dashboard."""

    name: str
    trades_per_month: float
    mu: float
    sigma: float
    sigma_d: float
    sharpe: float
    sortino: float
    weight_max_sharpe: float
    weight_risk_parity: float
    mcr_max_sharpe: float
    trc_max_sharpe: float
    prc_max_sharpe: float
    mcr_risk_parity: float
    trc_risk_parity: float
    prc_risk_parity: float
    trades_count: int


class MeanVarianceDashboardData(TypedDict):
    """Complete payload for the Section 6 Mean-Variance / Risk Parity dashboard."""

    strategies: list[MeanVarianceStrategyRow]
    has_low_data: bool


class MonthlyMatrixRow(TypedDict):
    """Single strategy or equal-weight portfolio row in the monthly matrix."""

    name: str
    months: list[float]
    gesamt: float


class PortfolioModelMatrixRow(TypedDict):
    """Portfolio allocation model comparison row in the monthly matrix."""

    key: str
    name: str
    months: list[float]
    gesamt: float
    weights: dict[str, float]


class MonthlyTrendData(TypedDict):
    """Cumulative monthly realized PnL trend series for Plotly charts."""

    dates: list[str]
    month_labels: list[str]
    aggregate: list[float]
    strategies: dict[str, list[float]]


class MonthlyDrawdownData(TypedDict):
    """Monthly maximum intramonth portfolio drawdown series."""

    dates: list[str]
    month_labels: list[str]
    aggregate: list[float]


MIN_SERIES_LEN: int = 2
LOW_DATA_THRESHOLD: int = 5
CALC_EPSILON: float = 1e-6
SATURDAY_DAY_OF_WEEK: int = 5
GERMAN_MONTH_NAMES: dict[int, str] = {
    1: "Januar",
    2: "Februar",
    3: "März",
    4: "April",
    5: "Mai",
    6: "Juni",
    7: "Juli",
    8: "August",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Dezember",
}


def calculate_unweighted_monthly_pct(month_df: pd.DataFrame) -> float:
    """Calculates the unweighted average percentage return of trades in a month."""
    if month_df.empty:
        return 0.0

    pnl = pd.to_numeric(month_df["realized_pnl"], errors="coerce").fillna(0.0)
    entry_prices = pd.to_numeric(month_df["entry_price"], errors="coerce").fillna(0.0)
    initial_sizes = pd.to_numeric(month_df["initial_size"], errors="coerce").fillna(0.0)

    invested = entry_prices * initial_sizes
    valid_mask = invested > 0.0

    if not valid_mask.any():
        return 0.0

    trade_pcts = (pnl[valid_mask] / invested[valid_mask]) * 100.0
    return float(trade_pcts.mean())


def calculate_active_months(strat_df: pd.DataFrame) -> float:
    """Computes the active month span of a strategy based on entry and exit dates."""
    if strat_df.empty or "entry_date" not in strat_df.columns:
        return 1.0

    entry_dates = pd.to_datetime(strat_df["entry_date"], errors="coerce").dropna()
    exit_dates = (
        strat_df["exit_date_dt"].dropna()
        if "exit_date_dt" in strat_df.columns
        else pd.Series(dtype="datetime64[ns]")
    )

    if entry_dates.empty or exit_dates.empty:
        return 1.0

    first_date = entry_dates.min()
    last_date = exit_dates.max()
    days_span = max(1.0, float((last_date - first_date).days))
    return max(1.0, days_span / 30.44)


def extract_roi_series(strat_df: pd.DataFrame) -> pd.Series:
    """Extracts the realized ROI series from a trade DataFrame."""
    if strat_df.empty:
        return pd.Series(dtype=float)

    entry_prices = pd.to_numeric(strat_df["entry_price"], errors="coerce").fillna(0.0)
    initial_sizes = pd.to_numeric(strat_df["initial_size"], errors="coerce").fillna(0.0)
    invested_capital = entry_prices * initial_sizes
    valid_roi_mask = invested_capital > 0.0

    if not valid_roi_mask.any():
        return pd.Series(dtype=float)

    return (
        strat_df.loc[valid_roi_mask, "realized_pnl"] / invested_capital[valid_roi_mask]
    )


def calculate_concurrent_exposure(
    strat_df: pd.DataFrame,
    strat_active: Sequence[TradeMapping],
) -> tuple[int, int, int]:
    """Calculates max concurrent open positions and 95th / 90th percentile utilization."""
    events = _collect_trade_events(strat_df, strat_active)
    if not events:
        return 0, 0, 0

    events.sort(key=lambda item: (item[0], item[1]))
    max_concurrent, current_open = 0, 0
    for _, change in events:
        current_open += change
        max_concurrent = max(max_concurrent, current_open)

    percentile_95, percentile_90 = _calculate_concurrency_percentiles(events)
    return max_concurrent, percentile_95, percentile_90


def _collect_trade_events(
    strat_df: pd.DataFrame,
    strat_active: Sequence[TradeMapping],
) -> list[tuple[pd.Timestamp, int]]:
    """Gathers datetime entry (+1) and exit (-1) events."""
    events: list[tuple[pd.Timestamp, int]] = []
    if (
        not strat_df.empty
        and "entry_date" in strat_df.columns
        and "exit_date" in strat_df.columns
    ):
        valid_trades = strat_df[strat_df["entry_date"].notna()]
        entries = pd.to_datetime(valid_trades["entry_date"], errors="coerce").dropna()
        exits = pd.to_datetime(valid_trades["exit_date"], errors="coerce").dropna()
        for date_val in entries:
            events.append((date_val, 1))
        for date_val in exits:
            events.append((date_val, -1))

    for trade in strat_active:
        entry_date_val = trade.get("entry_date")
        if entry_date_val:
            try:
                parsed_date = pd.to_datetime(str(entry_date_val))
                events.append((parsed_date, 1))
            except (ValueError, TypeError):
                continue
    return events


def _build_daily_concurrency(
    events: list[tuple[pd.Timestamp, int]],
) -> list[int]:
    """Computes peak open positions for each business day in range."""

    def normalize_ts(timestamp: pd.Timestamp) -> pd.Timestamp:
        return (
            timestamp.tz_convert(None).normalize()
            if timestamp.tzinfo is not None
            else timestamp.normalize()
        )

    events_by_day: dict[pd.Timestamp, list[tuple[pd.Timestamp, int]]] = {}
    for date_val, change in events:
        day = normalize_ts(date_val)
        events_by_day.setdefault(day, []).append((date_val, change))

    sorted_days = sorted(events_by_day.keys())
    if not sorted_days:
        return []

    daily_range = pd.date_range(start=sorted_days[0], end=sorted_days[-1], freq="D")
    daily_values: list[int] = []
    current_open = 0
    for day in daily_range:
        day_events = events_by_day.get(day)
        if day_events:
            day_events.sort(key=lambda item: (item[0], item[1]))
            max_on_day = current_open
            for _, change in day_events:
                current_open += change
                max_on_day = max(max_on_day, current_open)
            if day.dayofweek < SATURDAY_DAY_OF_WEEK:
                daily_values.append(max_on_day)
        elif day.dayofweek < SATURDAY_DAY_OF_WEEK:
            daily_values.append(current_open)

    return daily_values


def _calculate_concurrency_percentiles(
    events: list[tuple[pd.Timestamp, int]],
) -> tuple[int, int]:
    """Calculates 95th and 90th percentile daily maximum concurrent trades."""
    daily_values = _build_daily_concurrency(events)
    if not daily_values:
        return 0, 0

    max_concurrent = max(daily_values)
    if max_concurrent <= 0:
        return 0, 0

    percentile_95 = int(math.ceil(float(np.percentile(daily_values, 95))))
    percentile_90 = int(math.ceil(float(np.percentile(daily_values, 90))))
    return max(1, percentile_95), max(1, percentile_90)


def resolve_strategy_name(raw_value: object) -> str:
    """Normalizes a raw strategy string or alias to its canonical enum value."""
    resolved = resolve_strategy_enum(str(raw_value))
    return resolved.value if resolved is not None else str(raw_value).strip().lower()


def resolve_strategy_series(series: pd.Series) -> pd.Series:
    """Normalizes a pandas Series of raw strategy strings/aliases to canonical values."""
    return series.apply(resolve_strategy_name)
