"""Pure domain and mathematical calculations for portfolio analytics and allocation models.

Follows the Functional Core pattern: deterministic calculations without side effects or I/O.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from ..const import STRATEGY_ALIASES
from ..tools import metrics
from ..tools.portfolio_optimization import (
    build_covariance_matrix,
    calculate_risk_contributions,
    compute_downside_deviation,
    optimize_max_sharpe_weights,
    optimize_risk_parity_weights,
)
from ..tools.trading_calendar import get_current_us_trading_timestamp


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
    """Calculates the unweighted average percentage return of trades in a month.

    Args:
        month_df: DataFrame of closed trades for the month.

    Returns:
        float: Unweighted average percentage return across trades.
    """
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
    """Computes the active month span of a strategy based on entry and exit dates.

    Args:
        strat_df: DataFrame containing trade records with entry_date and exit_date_dt.

    Returns:
        float: Active month count (minimum 1.0).
    """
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
    """Extracts the realized ROI series from a trade DataFrame.

    Args:
        strat_df: DataFrame containing trade records with realized_pnl, entry_price, initial_size.

    Returns:
        pd.Series: ROI values per trade.
    """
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


def calculate_evm_allocations(
    slice_df: pd.DataFrame,
    strategy_groups: dict[str, list[Any]],
) -> dict[str, float]:
    """Calculates EV/M strategy weights from a cumulative closed trades slice.

    Args:
        slice_df: DataFrame of closed trades up to cutoff date.
        strategy_groups: Strategy group name to filter list mapping.

    Returns:
        dict[str, float]: Mapping from strategy group name to percentage weight (0.0 to 1.0).
    """
    num_strats = len(strategy_groups)
    default_weight = 1.0 / num_strats if num_strats > 0 else 0.0

    if slice_df.empty or "strategy" not in slice_df.columns:
        return dict.fromkeys(strategy_groups, default_weight)

    resolved_strategies = slice_df["strategy"].apply(
        lambda s: STRATEGY_ALIASES.get(str(s).lower(), s)
    )

    strategy_evs: dict[str, float] = {}
    for name, filters in strategy_groups.items():
        strat_slice_df = slice_df[resolved_strategies.isin(filters)]
        roi_series = extract_roi_series(strat_slice_df)
        average_roi = float(roi_series.mean()) if not roi_series.empty else 0.0
        active_months = calculate_active_months(strat_slice_df)
        trades_per_month = len(strat_slice_df) / active_months
        strategy_evs[name] = trades_per_month * average_roi

    total_ev = sum(max(0.0, val) for val in strategy_evs.values())
    if total_ev > 0.0:
        return {
            name: (max(0.0, strategy_evs[name]) / total_ev) for name in strategy_groups
        }

    return dict.fromkeys(strategy_groups, default_weight)


def extract_calendar_daily_returns(
    slice_df: pd.DataFrame,
    strategy_groups: dict[str, list[Any]],
) -> pd.DataFrame:
    """Extracts calendar-synchronized daily return series across strategy groups.

    For each calendar day with closed trades, computes the capital-weighted net return
    per strategy. Strategies with no closed trades on that calendar day receive a return
    of 0.0, eliminating asynchronous trade-index alignment and artificial variance dilution.

    Args:
        slice_df: DataFrame of closed trades containing exit_date or exit_date_dt.
        strategy_groups: Strategy group name to filter list mapping.

    Returns:
        pd.DataFrame: Calendar-indexed DataFrame where each column is a strategy daily return.
    """
    strat_names = list(strategy_groups.keys())
    if slice_df.empty or "strategy" not in slice_df.columns:
        return pd.DataFrame(columns=strat_names)

    if "exit_date_dt" in slice_df.columns:
        exit_dates = pd.to_datetime(slice_df["exit_date_dt"], errors="coerce")
    elif "exit_date" in slice_df.columns:
        exit_dates = pd.to_datetime(slice_df["exit_date"], errors="coerce")
    else:
        return pd.DataFrame(columns=strat_names)

    normalized_dates = exit_dates.dt.normalize().dropna()
    calendar_dates = sorted(normalized_dates.unique())
    if not calendar_dates:
        return pd.DataFrame(columns=strat_names)

    resolved_strategies = slice_df["strategy"].apply(
        lambda s: STRATEGY_ALIASES.get(str(s).lower(), s)
    )

    slice_copy = slice_df.copy()
    slice_copy["_exit_date_norm"] = normalized_dates

    entry_prices = pd.to_numeric(slice_copy["entry_price"], errors="coerce").fillna(0.0)
    initial_sizes = pd.to_numeric(slice_copy["initial_size"], errors="coerce").fillna(
        0.0
    )
    realized_pnls = pd.to_numeric(slice_copy["realized_pnl"], errors="coerce").fillna(
        0.0
    )
    slice_copy["_invested"] = entry_prices * initial_sizes
    slice_copy["_realized_pnl"] = realized_pnls

    daily_dict: dict[str, pd.Series] = {}
    for name in strat_names:
        filters = strategy_groups[name]
        strat_df = slice_copy[resolved_strategies.isin(filters)]
        if strat_df.empty:
            daily_dict[name] = pd.Series(0.0, index=calendar_dates)
            continue

        grouped = strat_df.groupby("_exit_date_norm").agg(
            {"_realized_pnl": "sum", "_invested": "sum"}
        )
        valid_invested = grouped["_invested"] > 0.0
        daily_ret = (grouped["_realized_pnl"] / grouped["_invested"]).where(
            valid_invested, 0.0
        )
        daily_dict[name] = daily_ret.reindex(calendar_dates, fill_value=0.0)

    return pd.DataFrame(daily_dict, index=calendar_dates)


def calculate_mean_variance_allocations(
    slice_df: pd.DataFrame,
    strategy_groups: dict[str, list[Any]],
    model_type: str = "max_sharpe",
) -> dict[str, float]:
    """Calculates Mean-Variance or Risk Parity strategy weights from a cumulative closed trades slice."""
    num_strats = len(strategy_groups)
    default_weight = 1.0 / num_strats if num_strats > 0 else 0.0

    if slice_df.empty or "strategy" not in slice_df.columns:
        return dict.fromkeys(strategy_groups, default_weight)

    strat_names = list(strategy_groups.keys())
    daily_returns_df = extract_calendar_daily_returns(slice_df, strategy_groups)

    if daily_returns_df.empty or len(daily_returns_df) < MIN_SERIES_LEN:
        return dict.fromkeys(strategy_groups, default_weight)

    cov_matrix = build_covariance_matrix(daily_returns_df)

    if model_type == "risk_parity":
        opt_weights = optimize_risk_parity_weights(cov_matrix)
    else:
        mus = [float(daily_returns_df[col].mean()) for col in strat_names]
        mu_vector = np.array(mus, dtype=float)
        opt_weights = optimize_max_sharpe_weights(mu_vector, cov_matrix)

    return {name: float(w) for name, w in zip(strat_names, opt_weights, strict=True)}


def calculate_mean_variance_dashboard_data(
    slice_df: pd.DataFrame,
    strategy_groups: dict[str, list[Any]],
) -> dict[str, Any]:
    """Computes comprehensive Section 6 metrics (Max Sharpe, Risk Parity, MCR, TRC, PRC)."""
    strat_names = list(strategy_groups.keys())
    if slice_df.empty or "strategy" not in slice_df.columns:
        return _build_empty_mv_dashboard_data(strat_names)

    resolved_strategies = slice_df["strategy"].apply(
        lambda s: STRATEGY_ALIASES.get(str(s).lower(), s)
    )

    stat_data = _compute_mv_strategy_statistics(
        slice_df, resolved_strategies, strat_names, strategy_groups
    )
    daily_returns_df = extract_calendar_daily_returns(slice_df, strategy_groups)
    cov_matrix = build_covariance_matrix(daily_returns_df)
    daily_mu_vector = np.array(
        [float(daily_returns_df[col].mean()) for col in strat_names], dtype=float
    )

    weights_ms = optimize_max_sharpe_weights(daily_mu_vector, cov_matrix)
    weights_rp = optimize_risk_parity_weights(cov_matrix)
    mcr_ms, trc_ms, prc_ms = calculate_risk_contributions(weights_ms, cov_matrix)
    mcr_rp, trc_rp, prc_rp = calculate_risk_contributions(weights_rp, cov_matrix)

    strategies_res = []
    for idx, name in enumerate(strat_names):
        strategies_res.append(
            {
                "name": name,
                "trades_per_month": stat_data["t_per_m"][idx],
                "mu": stat_data["mus"][idx] * 100.0,
                "sigma": stat_data["sigmas"][idx] * 100.0,
                "sigma_d": stat_data["sigma_ds"][idx] * 100.0,
                "sharpe": stat_data["sharpes"][idx],
                "sortino": stat_data["sortinos"][idx],
                "weight_max_sharpe": weights_ms[idx] * 100.0,
                "weight_risk_parity": weights_rp[idx] * 100.0,
                "mcr_max_sharpe": mcr_ms[idx] * 100.0,
                "trc_max_sharpe": trc_ms[idx] * 100.0,
                "prc_max_sharpe": prc_ms[idx],
                "mcr_risk_parity": mcr_rp[idx] * 100.0,
                "trc_risk_parity": trc_rp[idx] * 100.0,
                "prc_risk_parity": prc_rp[idx],
                "trades_count": stat_data["counts"][idx],
            }
        )

    return {"strategies": strategies_res, "has_low_data": stat_data["has_low_data"]}


def _build_empty_mv_dashboard_data(strat_names: list[str]) -> dict[str, Any]:
    """Generates default zero-metric structure for empty state."""
    default_weight = (1.0 / len(strat_names)) * 100.0 if strat_names else 0.0
    return {
        "strategies": [
            {
                "name": name,
                "trades_per_month": 0.0,
                "mu": 0.0,
                "sigma": 0.0,
                "sigma_d": 0.0,
                "sharpe": 0.0,
                "sortino": 0.0,
                "weight_max_sharpe": default_weight,
                "weight_risk_parity": default_weight,
                "mcr_max_sharpe": 0.0,
                "trc_max_sharpe": 0.0,
                "prc_max_sharpe": default_weight,
                "mcr_risk_parity": 0.0,
                "trc_risk_parity": 0.0,
                "prc_risk_parity": default_weight,
                "trades_count": 0,
            }
            for name in strat_names
        ],
        "has_low_data": True,
    }


def _compute_mv_strategy_statistics(
    slice_df: pd.DataFrame,
    resolved_strategies: pd.Series,
    strat_names: list[str],
    strategy_groups: dict[str, list[Any]],
) -> dict[str, Any]:
    """Computes return and risk statistics for mean-variance dashboard rows."""
    strat_returns, trades_counts, t_per_months = [], [], []
    mus, sigmas, sigma_ds, sharpes, sortinos = [], [], [], [], []
    has_low_data = False

    for name in strat_names:
        filters = strategy_groups[name]
        strat_slice_df = slice_df[resolved_strategies.isin(filters)]
        t_count = len(strat_slice_df)
        trades_counts.append(t_count)
        if t_count < LOW_DATA_THRESHOLD:
            has_low_data = True

        roi_series = extract_roi_series(strat_slice_df)
        avg_roi = float(roi_series.mean()) if not roi_series.empty else 0.0
        active_months = calculate_active_months(strat_slice_df)

        t_per_m = t_count / active_months
        t_per_months.append(t_per_m)
        mu_val = t_per_m * avg_roi
        mus.append(mu_val)
        strat_returns.append(roi_series)

        monthly_scale = math.sqrt(t_per_m) if t_per_m > 0.0 else 0.0
        per_trade_sig = float(roi_series.std(ddof=1)) if len(roi_series) > 1 else 0.0
        sig = per_trade_sig * monthly_scale
        sigmas.append(sig)
        per_trade_sig_d = (
            compute_downside_deviation(roi_series) if not roi_series.empty else 0.0
        )
        sig_d = per_trade_sig_d * monthly_scale
        sigma_ds.append(sig_d)
        sharpes.append((mu_val / sig) if sig > CALC_EPSILON else 0.0)
        sortinos.append((mu_val / sig_d) if sig_d > CALC_EPSILON else 0.0)

    return {
        "returns": strat_returns,
        "counts": trades_counts,
        "t_per_m": t_per_months,
        "mus": mus,
        "sigmas": sigmas,
        "sigma_ds": sigma_ds,
        "sharpes": sharpes,
        "sortinos": sortinos,
        "has_low_data": has_low_data,
    }


def calculate_concurrent_exposure(
    strat_df: pd.DataFrame,
    strat_active: Sequence[dict[str, Any]],
) -> tuple[int, int, int]:
    """Calculates max concurrent open positions and 95th / 90th percentile utilization."""
    events = _collect_trade_events(strat_df, strat_active)
    if not events:
        return 0, 0, 0

    events.sort(key=lambda x: (x[0], x[1]))
    max_concurrent, current_open = 0, 0
    for _, change in events:
        current_open += change
        max_concurrent = max(max_concurrent, current_open)

    percentile_95, percentile_90 = _calculate_concurrency_percentiles(events)
    return max_concurrent, percentile_95, percentile_90


def _collect_trade_events(
    strat_df: pd.DataFrame, strat_active: Sequence[dict[str, Any]]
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
        for date in entries:
            events.append((date, 1))
        for date in exits:
            events.append((date, -1))

    for trade in strat_active:
        entry_date_val = trade.get("entry_date")
        if entry_date_val:
            try:
                parsed_date = pd.to_datetime(entry_date_val)
                events.append((parsed_date, 1))
            except (ValueError, TypeError):
                continue
    return events


def _build_daily_concurrency(
    events: list[tuple[pd.Timestamp, int]],
) -> list[int]:
    """Computes peak open positions for each business day in range."""

    def normalize_ts(ts: pd.Timestamp) -> pd.Timestamp:
        return (
            ts.tz_convert(None).normalize() if ts.tzinfo is not None else ts.normalize()
        )

    events_by_day: dict[pd.Timestamp, list[tuple[pd.Timestamp, int]]] = {}
    for date, change in events:
        day = normalize_ts(date)
        events_by_day.setdefault(day, []).append((date, change))

    sorted_days = sorted(events_by_day.keys())
    if not sorted_days:
        return []

    daily_range = pd.date_range(start=sorted_days[0], end=sorted_days[-1], freq="D")
    daily_values: list[int] = []
    current_open = 0
    for day in daily_range:
        day_events = events_by_day.get(day)
        if day_events:
            day_events.sort(key=lambda x: (x[0], x[1]))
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


def calculate_monthly_matrix_data(
    dataframe: pd.DataFrame,
    selected_year: int,
    strategy_groups: dict[str, list[Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Calculates all matrix rows, portfolio rows, and model comparison rows for a year."""
    year_df = (
        dataframe[dataframe["exit_date_dt"].dt.year == selected_year].copy()
        if not dataframe.empty
        else pd.DataFrame()
    )
    resolved_strategies = (
        year_df["strategy"].apply(lambda s: STRATEGY_ALIASES.get(str(s).lower(), s))
        if not year_df.empty
        else pd.Series(dtype=object)
    )

    matrix_rows = _build_strategy_matrix_rows(
        year_df, resolved_strategies, strategy_groups
    )
    portfolio_row = _build_portfolio_matrix_row(matrix_rows)
    portfolio_models_rows = _build_portfolio_models_matrix_rows(
        dataframe, selected_year, strategy_groups, matrix_rows, portfolio_row["months"]
    )
    return matrix_rows, portfolio_row, portfolio_models_rows


def _build_strategy_matrix_rows(
    year_df: pd.DataFrame,
    resolved_strategies: pd.Series,
    strategy_groups: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Builds monthly matrix rows for individual strategies."""
    matrix_rows: list[dict[str, Any]] = []
    for name, filters in strategy_groups.items():
        strat_df = (
            year_df[resolved_strategies.isin(filters)].copy()
            if not year_df.empty
            else pd.DataFrame()
        )
        monthly_pcts: list[float] = []
        for month in range(1, 13):
            month_df = (
                strat_df[strat_df["exit_date_dt"].dt.month == month]
                if not strat_df.empty
                else pd.DataFrame()
            )
            monthly_pcts.append(round(calculate_unweighted_monthly_pct(month_df), 1))

        factor = 1.0
        for val in monthly_pcts:
            factor *= 1.0 + val / 100.0
        gesamt_pct = (factor - 1.0) * 100.0
        matrix_rows.append(
            {"name": name, "months": monthly_pcts, "gesamt": round(gesamt_pct, 1)}
        )
    return matrix_rows


def _build_portfolio_matrix_row(matrix_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds equal-weighted aggregate portfolio row."""
    num_strats = len(matrix_rows)
    portfolio_monthly_pcts: list[float] = []
    for month_idx in range(12):
        month_sum = (
            sum(row["months"][month_idx] for row in matrix_rows)
            if num_strats > 0
            else 0.0
        )
        portfolio_monthly_pcts.append(
            round(month_sum / num_strats if num_strats > 0 else 0.0, 1)
        )

    factor = 1.0
    for val in portfolio_monthly_pcts:
        factor *= 1.0 + val / 100.0
    return {
        "name": "Portfolio",
        "months": portfolio_monthly_pcts,
        "gesamt": round((factor - 1.0) * 100.0, 1),
    }


def _build_portfolio_models_matrix_rows(
    dataframe: pd.DataFrame,
    selected_year: int,
    strategy_groups: dict[str, list[Any]],
    matrix_rows: list[dict[str, Any]],
    standard_monthly: list[float],
) -> list[dict[str, Any]]:
    """Builds model comparison rows (Standard, EV/M, Max-Sharpe, Risk Parity)."""
    evm_pcts, ms_pcts, rp_pcts = [], [], []

    for month_idx in range(12):
        if month_idx == 0:
            evm_pcts.append(standard_monthly[0])
            ms_pcts.append(standard_monthly[0])
            rp_pcts.append(standard_monthly[0])
            continue

        prior_month_end = pd.Timestamp(
            year=selected_year, month=month_idx, day=1
        ) + pd.offsets.MonthEnd(0)
        slice_df = (
            dataframe[dataframe["exit_date_dt"] <= prior_month_end]
            if not dataframe.empty
            else pd.DataFrame()
        )

        ev_w = calculate_evm_allocations(slice_df, strategy_groups)
        ms_w = calculate_mean_variance_allocations(
            slice_df, strategy_groups, model_type="max_sharpe"
        )
        rp_w = calculate_mean_variance_allocations(
            slice_df, strategy_groups, model_type="risk_parity"
        )

        evm_pcts.append(
            sum(ev_w[row["name"]] * row["months"][month_idx] for row in matrix_rows)
        )
        ms_pcts.append(
            sum(ms_w[row["name"]] * row["months"][month_idx] for row in matrix_rows)
        )
        rp_pcts.append(
            sum(rp_w[row["name"]] * row["months"][month_idx] for row in matrix_rows)
        )

    def compound(pcts: list[float]) -> float:
        factor = 1.0
        for p in pcts:
            factor *= 1.0 + p / 100.0
        return (factor - 1.0) * 100.0

    evm_rounded = [round(p, 1) for p in evm_pcts]
    ms_rounded = [round(p, 1) for p in ms_pcts]
    rp_rounded = [round(p, 1) for p in rp_pcts]

    equal_weights = (
        {name: 1.0 / len(strategy_groups) for name in strategy_groups}
        if strategy_groups
        else {}
    )
    current_evm_weights = calculate_evm_allocations(dataframe, strategy_groups)
    current_ms_weights = calculate_mean_variance_allocations(
        dataframe, strategy_groups, model_type="max_sharpe"
    )
    current_rp_weights = calculate_mean_variance_allocations(
        dataframe, strategy_groups, model_type="risk_parity"
    )

    return [
        {
            "key": "standard",
            "name": "Standard (Equal Weight)",
            "months": standard_monthly,
            "gesamt": round(compound(standard_monthly), 1),
            "weights": equal_weights,
        },
        {
            "key": "evm",
            "name": "Frequenz-Modell (EV/M)",
            "months": evm_rounded,
            "gesamt": round(compound(evm_rounded), 1),
            "weights": current_evm_weights,
        },
        {
            "key": "max_sharpe",
            "name": "Risikoadjustiert (Max-Sharpe)",
            "months": ms_rounded,
            "gesamt": round(compound(ms_rounded), 1),
            "weights": current_ms_weights,
        },
        {
            "key": "risk_parity",
            "name": "Risikoadjustiert (Risk Parity)",
            "months": rp_rounded,
            "gesamt": round(compound(rp_rounded), 1),
            "weights": current_rp_weights,
        },
    ]


def _calculate_satellite_concurrency(
    dataframe: pd.DataFrame,
    active_trades: Sequence[dict[str, Any]],
    resolved_strategies: pd.Series,
    satellite_filters: list[Any],
) -> tuple[float, float, float]:
    """Calculates peak, 95th and 90th percentile concurrent exposure for satellite strategies."""
    if dataframe.empty and not active_trades:
        return 0.0, 0.0, 0.0

    satellite_df = (
        dataframe[resolved_strategies.isin(satellite_filters)].copy()
        if not dataframe.empty and not resolved_strategies.empty
        else pd.DataFrame()
    )
    satellite_active = [
        trade
        for trade in active_trades
        if STRATEGY_ALIASES.get(
            str(trade.get("strategy", "")).lower(), trade.get("strategy")
        )
        in satellite_filters
        or trade.get("strategy") in satellite_filters
    ]
    max_concurrent, percentile_95, percentile_90 = calculate_concurrent_exposure(
        satellite_df, satellite_active
    )
    return float(max_concurrent), float(percentile_95), float(percentile_90)


def calculate_allocation_recommendation(
    context: AllocationRecommendationContext,
    dataframe: pd.DataFrame,
    active_trades: Sequence[dict[str, Any]],
    strategy_groups: dict[str, list[Any]],
    core_share: float = CORE_PORTFOLIO_SHARE,
) -> AllocationRecommendationPayload:
    """Calculates allocation recommendation separating Core and Satellite Pool.

    Args:
        context: Encapsulated model context (model_key, model_name, ytd_return_pct, weights, reference_capital).
        dataframe: Historical closed trades DataFrame.
        active_trades: Currently open active trades sequence.
        strategy_groups: Mapping of strategy display names to identifier filters.
        core_share: Fixed portfolio allocation share for the core strategy (defaults to CORE_PORTFOLIO_SHARE = 0.40).

    Returns:
        AllocationRecommendationPayload: Structured recommendation data.
    """
    rows, total_slots = _build_strategy_allocation_rows(
        context, dataframe, active_trades, strategy_groups, core_share
    )

    core_row = next((r for r in rows if r["is_core"]), None)
    if core_row is not None:
        core_strategy_name = CORE_STRATEGY_NAME
        core_slots = core_row["slots"]
        core_slots_p90 = core_row["slots_p90"]
        core_share_pct = core_row["share_pct"]
        core_capital = round(context.reference_capital * (core_share_pct / 100.0), 0)
        core_budget_per_trade = core_row["budget_per_trade_dollar"]
    else:
        core_strategy_name = ""
        core_slots = 0
        core_slots_p90 = 0
        core_share_pct = 0.0
        core_capital = 0.0
        core_budget_per_trade = 0.0

    satellite_rows = [r for r in rows if not r["is_core"]]
    satellite_silo_slots = sum(r["slots"] for r in satellite_rows)
    satellite_silo_slots_p90 = sum(r["slots_p90"] for r in satellite_rows)
    total_slots_p90 = sum(r["slots_p90"] for r in rows)
    satellite_share_pct = round(sum(r["share_pct"] for r in satellite_rows), 1)
    satellite_capital = round(
        context.reference_capital * (satellite_share_pct / 100.0), 0
    )

    resolved_strategies = (
        dataframe["strategy"].apply(lambda s: STRATEGY_ALIASES.get(str(s).lower(), s))
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )
    satellite_filters: list[Any] = []
    for strat_name, filters in strategy_groups.items():
        if strat_name != CORE_STRATEGY_NAME:
            satellite_filters.extend(filters)

    sat_max, sat_p95, sat_p90 = _calculate_satellite_concurrency(
        dataframe, active_trades, resolved_strategies, satellite_filters
    )
    satellite_global_slots = max(int(sat_p95), 1) if satellite_silo_slots > 0 else 0
    satellite_global_slots_p90 = (
        max(int(sat_p90), 1) if satellite_silo_slots_p90 > 0 else 0
    )
    satellite_budget_per_trade = (
        round(satellite_capital / satellite_global_slots, 0)
        if satellite_global_slots > 0
        else 0.0
    )
    satellite_efficiency_gain_pct = (
        round((1.0 - (satellite_global_slots / satellite_silo_slots)) * 100.0, 1)
        if satellite_silo_slots > 0 and satellite_global_slots > 0
        else 0.0
    )

    tot_max, tot_p95, tot_p90 = calculate_concurrent_exposure(dataframe, active_trades)
    total_global_slots = max(int(tot_p95), 1) if total_slots > 0 else 0
    total_global_slots_p90 = max(int(tot_p90), 1) if total_slots_p90 > 0 else 0
    total_global_max_concurrent = int(tot_max)
    total_efficiency_gain_pct = (
        round((1.0 - (total_global_slots / total_slots)) * 100.0, 1)
        if total_slots > 0 and total_global_slots > 0
        else 0.0
    )

    return {
        "model_name": context.model_name,
        "model_key": context.model_key,
        "ytd_return_pct": context.ytd_return_pct,
        "total_slots": total_slots,
        "total_slots_p90": total_slots_p90,
        "reference_capital": context.reference_capital,
        "rows": rows,
        "core_strategy_name": core_strategy_name,
        "core_slots": core_slots,
        "core_slots_p90": core_slots_p90,
        "core_capital": core_capital,
        "core_budget_per_trade": core_budget_per_trade,
        "core_share_pct": core_share_pct,
        "satellite_capital": satellite_capital,
        "satellite_share_pct": satellite_share_pct,
        "satellite_silo_slots": satellite_silo_slots,
        "satellite_silo_slots_p90": satellite_silo_slots_p90,
        "satellite_global_slots": satellite_global_slots,
        "satellite_global_slots_p90": satellite_global_slots_p90,
        "satellite_global_max_concurrent": int(sat_max),
        "satellite_budget_per_trade": satellite_budget_per_trade,
        "satellite_efficiency_gain_pct": satellite_efficiency_gain_pct,
        "total_global_slots": total_global_slots,
        "total_global_slots_p90": total_global_slots_p90,
        "total_global_max_concurrent": total_global_max_concurrent,
        "total_efficiency_gain_pct": total_efficiency_gain_pct,
        "global_slots": satellite_global_slots,
        "global_max_concurrent": int(sat_max),
        "global_budget_per_trade": satellite_budget_per_trade,
        "efficiency_gain_pct": satellite_efficiency_gain_pct,
    }


def _build_strategy_allocation_rows(
    context: AllocationRecommendationContext,
    dataframe: pd.DataFrame,
    active_trades: Sequence[dict[str, Any]],
    strategy_groups: dict[str, list[Any]],
    core_share: float,
) -> tuple[list[StrategyAllocationRow], int]:
    """Builds individual strategy allocation rows applying the Core-Satellite split."""
    resolved_strategies = (
        dataframe["strategy"].apply(lambda s: STRATEGY_ALIASES.get(str(s).lower(), s))
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )

    core_present = CORE_STRATEGY_NAME in strategy_groups
    sat_names = [n for n in strategy_groups if n != CORE_STRATEGY_NAME]
    raw_sat_weights_sum = sum(float(context.weights.get(n, 0.0)) for n in sat_names)
    effective_core_share = core_share if core_present else 0.0
    effective_satellite_share = 1.0 - effective_core_share

    rows: list[StrategyAllocationRow] = []
    total_slots = 0

    for name, filters in strategy_groups.items():
        strat_df = (
            dataframe[resolved_strategies.isin(filters)].copy()
            if not dataframe.empty and not resolved_strategies.empty
            else pd.DataFrame()
        )
        strat_active = [
            trade
            for trade in active_trades
            if STRATEGY_ALIASES.get(
                str(trade.get("strategy", "")).lower(), trade.get("strategy")
            )
            in filters
            or trade.get("strategy") in filters
        ]

        _, percentile_95, percentile_90 = calculate_concurrent_exposure(
            strat_df, strat_active
        )
        slots = max(int(percentile_95), 1)
        slots_p90 = max(int(percentile_90), 1)
        total_slots += slots

        is_core = name == CORE_STRATEGY_NAME
        if is_core:
            weight = effective_core_share
        elif core_present:
            raw_w = float(context.weights.get(name, 0.0))
            weight = (
                (raw_w / raw_sat_weights_sum * effective_satellite_share)
                if raw_sat_weights_sum > 0
                else (effective_satellite_share / len(sat_names))
            )
        else:
            weight = float(context.weights.get(name, 0.0))

        share_pct = round(weight * 100.0, 1)
        strategy_budget = context.reference_capital * weight
        budget_per_trade = round(strategy_budget / slots, 0) if slots > 0 else 0.0

        rows.append(
            {
                "name": name,
                "share_pct": share_pct,
                "budget_per_trade_dollar": budget_per_trade,
                "slots": slots,
                "slots_p90": slots_p90,
                "is_core": is_core,
            }
        )

    sorted_rows = sorted(rows, key=lambda r: (not r["is_core"], r["name"]))
    return sorted_rows, total_slots


def calculate_strategy_risk_and_expectancy(
    strategy_dataframe: pd.DataFrame, initial_capital: float
) -> tuple[str, str]:
    """Computes average percentage risk and expectancy in R-multiples for a strategy.

    Args:
        strategy_dataframe: DataFrame containing trade records with entry_price, stop_loss, initial_size.
        initial_capital: Base starting portfolio capital.

    Returns:
        tuple[str, str]: Formatted average risk percentage and expectancy in R-multiples (or ('N/A', 'N/A')).
    """
    if strategy_dataframe.empty or initial_capital <= 0.0:
        return "N/A", "N/A"

    entry_prices = pd.to_numeric(
        strategy_dataframe["entry_price"], errors="coerce"
    ).fillna(0.0)
    stop_losses = pd.to_numeric(
        strategy_dataframe["stop_loss"], errors="coerce"
    ).fillna(0.0)
    initial_sizes = pd.to_numeric(
        strategy_dataframe["initial_size"], errors="coerce"
    ).fillna(0.0)

    valid_mask = (entry_prices > 0.0) & (stop_losses > 0.0) & (initial_sizes > 0.0)
    risks = (entry_prices - stop_losses).abs() * initial_sizes
    valid_risks = risks[valid_mask & (risks > 0.0)]

    if valid_risks.empty:
        return "N/A", "N/A"

    average_risk_dollar = float(valid_risks.mean())
    average_risk_percentage = (average_risk_dollar / initial_capital) * 100.0
    expectancy = metrics.calculate_expectancy(strategy_dataframe["realized_pnl"])
    expectancy_r = (
        expectancy / average_risk_dollar if average_risk_dollar > 0.0 else 0.0
    )
    return f"{average_risk_percentage:.2f}%", f"{expectancy_r:.2f} R"


def calculate_kelly_metrics(
    roi_series: pd.Series, strategy_active_trades: Sequence[dict[str, Any]]
) -> tuple[float, float, float]:
    """Calculates Win Rate, Risk Reward Ratio, and Kelly Criterion from closed & active ROIs.

    Args:
        roi_series: Series of ROI values for closed trades.
        strategy_active_trades: List of active trade dictionaries.

    Returns:
        tuple[float, float, float]: Win rate, risk reward ratio, and Kelly criterion.
    """
    active_rois: list[float] = []
    for trade in strategy_active_trades:
        unrealized_pnl = float(trade.get("unrealized_pnl") or 0.0)
        entry_price = float(trade.get("entry_price") or 0.0)
        quantity = float(trade.get("quantity") or trade.get("initial_size") or 0.0)
        invested_capital = entry_price * quantity
        active_rois.append(
            unrealized_pnl / invested_capital if invested_capital > 0.0 else 0.0
        )

    combined_roi = pd.Series(roi_series.tolist() + active_rois, dtype=float)
    if combined_roi.empty:
        return 0.0, 0.0, 0.0

    win_rate = metrics.calculate_win_rate(combined_roi)
    risk_reward_ratio = metrics.calculate_risk_reward_ratio(combined_roi)
    kelly_criterion = metrics.calculate_kelly_criterion(win_rate, risk_reward_ratio)
    return win_rate, risk_reward_ratio, kelly_criterion


def calculate_win_loss_rois(
    strategy_dataframe: pd.DataFrame,
) -> tuple[float, float]:
    """Computes arithmetic average win ROI and loss ROI percentages.

    Args:
        strategy_dataframe: DataFrame of closed trades for a strategy.

    Returns:
        tuple[float, float]: Average win ROI percentage and average loss ROI percentage.
    """
    if strategy_dataframe.empty:
        return 0.0, 0.0

    win_trades = strategy_dataframe[strategy_dataframe["realized_pnl"] > 0]
    loss_trades = strategy_dataframe[strategy_dataframe["realized_pnl"] < 0]

    win_roi_series = extract_roi_series(win_trades)
    loss_roi_series = extract_roi_series(loss_trades)

    average_win_roi = (
        float(win_roi_series.mean() * 100.0) if not win_roi_series.empty else 0.0
    )
    average_loss_roi = (
        float(loss_roi_series.mean() * 100.0) if not loss_roi_series.empty else 0.0
    )
    return average_win_roi, average_loss_roi


def apply_depot_and_ev_allocations(
    strategies_data: Sequence[dict[str, Any]],
    initial_capital: float = 100_000.0,
) -> list[dict[str, Any]]:
    """Scales Kelly values to depot limit and computes EV/M allocation percentages.

    Pure Core: returns new strategy dictionaries without mutating inputs.

    Args:
        strategies_data: Sequence of strategy metric dictionaries.
        initial_capital: Base portfolio capital (default: 100,000.0).

    Returns:
        New list of strategy dictionaries with allocation fields populated.
    """
    total_proposed = sum(
        max(0.0, float(strategy["metrics"]["kelly_criterion"]))
        for strategy in strategies_data
    )
    depot_multiplier = 1.0 / total_proposed if total_proposed > 1.0 else 1.0

    total_ev = sum(
        max(0.0, float(strategy["metrics"]["ev_per_month"]))
        for strategy in strategies_data
    )

    updated_strategies: list[dict[str, Any]] = []
    for strategy in strategies_data:
        raw_kelly = float(strategy["metrics"]["kelly_criterion"])
        raw_ev = float(strategy["metrics"]["ev_per_month"])
        ev_weight = (raw_ev / total_ev) if (raw_ev > 0.0 and total_ev > 0.0) else 0.0
        updated_metrics = {
            **strategy["metrics"],
            "suggested_allocation": (
                raw_kelly * depot_multiplier if raw_kelly > 0.0 else 0.0
            ),
            "ev_allocation": ev_weight,
            "ev_allocation_100k": ev_weight * initial_capital,
        }
        updated_strategies.append({**strategy, "metrics": updated_metrics})

    return updated_strategies


def calculate_benchmark_monthly_returns(
    benchmark_dataframe: pd.DataFrame,
    label: str,
    selected_year: int,
) -> dict[str, Any]:
    """Calculates monthly percentage returns and total annual return for a benchmark index.

    Args:
        benchmark_dataframe: Historical price DataFrame for the benchmark symbol.
        label: Benchmark display label (e.g. 'SPY (S&P 500)').
        selected_year: Target calendar year.

    Returns:
        dict[str, Any]: Dictionary containing label, 12-month returns, and total return.
    """
    if benchmark_dataframe.empty or "date" not in benchmark_dataframe.columns:
        return {"name": label, "months": [0.0] * 12, "gesamt": 0.0}

    working_dataframe = benchmark_dataframe.copy()
    working_dataframe["date_datetime"] = pd.to_datetime(
        working_dataframe["date"], errors="coerce"
    )
    working_dataframe = working_dataframe[
        working_dataframe["date_datetime"].dt.year == selected_year
    ].sort_values("date_datetime")

    if working_dataframe.empty:
        return {"name": label, "months": [0.0] * 12, "gesamt": 0.0}

    monthly_returns: list[float] = []
    for month in range(1, 13):
        month_dataframe = working_dataframe[
            working_dataframe["date_datetime"].dt.month == month
        ]
        if not month_dataframe.empty:
            open_price = float(
                month_dataframe.iloc[0]["open"] or month_dataframe.iloc[0]["close"]
            )
            close_price = float(month_dataframe.iloc[-1]["close"])
            percentage_return = (
                ((close_price - open_price) / open_price * 100.0)
                if open_price > 0.0
                else 0.0
            )
        else:
            percentage_return = 0.0
        monthly_returns.append(round(percentage_return, 1))

    year_open = float(
        working_dataframe.iloc[0]["open"] or working_dataframe.iloc[0]["close"]
    )
    year_close = float(working_dataframe.iloc[-1]["close"])
    total_annual_return = (
        ((year_close - year_open) / year_open * 100.0) if year_open > 0.0 else 0.0
    )
    return {
        "name": label,
        "months": monthly_returns,
        "gesamt": round(total_annual_return, 1),
    }


def _build_ytd_monthly_timeline(
    today: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, list[str], list[str]]:
    """Generates monthly range, ISO date strings, and German month labels for YTD."""
    start_of_year = pd.Timestamp(year=today.year, month=1, day=1)
    date_range = pd.date_range(start=start_of_year, end=today, freq="MS")
    dates_formatted = [date_val.strftime("%Y-%m-%d") for date_val in date_range]
    month_labels = [
        f"{GERMAN_MONTH_NAMES[date_val.month]} {date_val.year}"
        for date_val in date_range
    ]
    return date_range, dates_formatted, month_labels


def _resolve_month_slice_end(
    month_start: pd.Timestamp, today: pd.Timestamp
) -> pd.Timestamp:
    """Returns today if month_start is in current active month, otherwise month end."""
    if month_start.year == today.year and month_start.month == today.month:
        return today
    return month_start + pd.offsets.MonthEnd(0)


def _sum_strategy_group_pnls(
    month_slice: pd.DataFrame,
    resolved_strategies: pd.Series,
    strategy_groups: dict[str, list[Any]],
) -> dict[str, float]:
    """Calculates realized PnL sum for each strategy group in month_slice."""
    results: dict[str, float] = {}
    for name, filters in strategy_groups.items():
        if month_slice.empty:
            results[name] = 0.0
            continue
        matching_rows = resolved_strategies.loc[month_slice.index].isin(filters)
        strat_slice = month_slice[matching_rows]
        strat_pnl = (
            float(pd.to_numeric(strat_slice["realized_pnl"], errors="coerce").sum())
            if not strat_slice.empty
            else 0.0
        )
        results[name] = strat_pnl
    return results


def _track_intramonth_trade_drawdowns(
    month_trades: pd.DataFrame,
    current_equity: float,
    peak_equity: float,
    initial_worst_dd: float,
) -> tuple[float, float, float]:
    """Tracks trade-by-trade equity and peak, returning (worst_dd, final_equity, final_peak)."""
    worst_dd = initial_worst_dd
    equity = current_equity
    peak = peak_equity

    for row in month_trades.itertuples(index=False):
        raw_pnl = getattr(row, "realized_pnl", 0.0)
        try:
            pnl = (
                float(raw_pnl) if raw_pnl is not None and not pd.isna(raw_pnl) else 0.0
            )
        except (ValueError, TypeError):
            pnl = 0.0

        equity += pnl
        peak = max(peak, equity)
        trade_dd = (equity - peak) / peak if peak > 0.0 else 0.0
        worst_dd = min(worst_dd, trade_dd)

    return worst_dd, equity, peak


def calculate_monthly_trend_data(
    dataframe: pd.DataFrame,
    strategy_groups: dict[str, list[Any]],
    today: pd.Timestamp,
) -> dict[str, Any]:
    """Builds cumulative monthly performance series for Plotly charts.

    Calculates the YTD month-by-month cumulative realized PnL across all closed
    trades for the total portfolio and per individual strategy group.

    Args:
        dataframe: DataFrame of closed trades containing 'exit_date_dt', 'realized_pnl', 'strategy'.
        strategy_groups: Mapping from strategy group name to list of matching strategy identifiers.
        today: Current evaluation timestamp.

    Returns:
        dict[str, Any]: Formatted dictionary with 'dates', 'month_labels', 'aggregate', and 'strategies'.
    """
    date_range, dates_formatted, month_labels = _build_ytd_monthly_timeline(today)
    start_of_year = pd.Timestamp(year=today.year, month=1, day=1)

    chart_dataframe = (
        dataframe[dataframe["exit_date_dt"] >= start_of_year].copy()
        if not dataframe.empty and "exit_date_dt" in dataframe.columns
        else pd.DataFrame()
    )

    if chart_dataframe.empty:
        return {
            "dates": dates_formatted,
            "month_labels": month_labels,
            "aggregate": [0.0] * len(date_range),
            "strategies": {name: [0.0] * len(date_range) for name in strategy_groups},
        }

    resolved_strategies = chart_dataframe["strategy"].apply(
        lambda s: STRATEGY_ALIASES.get(str(s).lower(), s)
    )

    aggregate_series: list[float] = []
    strategies_series: dict[str, list[float]] = {name: [] for name in strategy_groups}

    for month_start in date_range:
        slice_end = _resolve_month_slice_end(month_start, today)
        month_slice = chart_dataframe[chart_dataframe["exit_date_dt"] <= slice_end]
        total_month_pnl = (
            float(pd.to_numeric(month_slice["realized_pnl"], errors="coerce").sum())
            if not month_slice.empty
            else 0.0
        )
        aggregate_series.append(total_month_pnl)

        group_pnls = _sum_strategy_group_pnls(
            month_slice, resolved_strategies, strategy_groups
        )
        for name, pnl_val in group_pnls.items():
            strategies_series[name].append(pnl_val)

    return {
        "dates": dates_formatted,
        "month_labels": month_labels,
        "aggregate": aggregate_series,
        "strategies": strategies_series,
    }


def calculate_monthly_drawdown_max_intramonth(
    dataframe: pd.DataFrame,
    initial_capital: float,
    today: pd.Timestamp,
) -> dict[str, Any]:
    """Calculates monthly maximum intramonth portfolio drawdown series.

    For each month in YTD, determines the maximum peak-to-trough decline (lowest
    intramonth percentage drawdown) achieved by the cumulative portfolio equity.

    Args:
        dataframe: DataFrame of closed trades containing 'exit_date_dt' and 'realized_pnl'.
        initial_capital: Base starting portfolio capital.
        today: Current evaluation timestamp.

    Returns:
        dict[str, Any]: Formatted dictionary with 'dates', 'month_labels', and 'aggregate' drawdown ratios.
    """
    date_range, dates_formatted, month_labels = _build_ytd_monthly_timeline(today)

    if (
        dataframe.empty
        or "exit_date_dt" not in dataframe.columns
        or initial_capital <= 0.0
    ):
        return {
            "dates": dates_formatted,
            "month_labels": month_labels,
            "aggregate": [0.0] * len(date_range),
        }

    start_of_year = pd.Timestamp(year=today.year, month=1, day=1)
    ytd_trades = (
        dataframe[dataframe["exit_date_dt"] >= start_of_year]
        .sort_values("exit_date_dt")
        .copy()
    )

    monthly_max_drawdowns: list[float] = []
    current_equity = initial_capital
    peak_equity = initial_capital

    for month_start in date_range:
        slice_end = _resolve_month_slice_end(month_start, today)
        month_trades = ytd_trades[
            (ytd_trades["exit_date_dt"] >= month_start)
            & (ytd_trades["exit_date_dt"] <= slice_end)
        ]

        start_month_dd = (
            (current_equity - peak_equity) / peak_equity if peak_equity > 0.0 else 0.0
        )
        worst_month_dd = min(0.0, start_month_dd)

        if not month_trades.empty:
            (
                worst_month_dd,
                current_equity,
                peak_equity,
            ) = _track_intramonth_trade_drawdowns(
                month_trades, current_equity, peak_equity, worst_month_dd
            )

        monthly_max_drawdowns.append(round(worst_month_dd, 4))

    return {
        "dates": dates_formatted,
        "month_labels": month_labels,
        "aggregate": monthly_max_drawdowns,
    }


def _calculate_rolling_compounded_return(
    dataframe: pd.DataFrame,
    current_date: pd.Timestamp,
    strategy_groups: dict[str, list[Any]] | None = None,
) -> float:
    """Calculates compounded monthly portfolio return for the rolling 3-month window.

    Matches the unweighted strategy compounding methodology used in the
    monthly performance matrix and overview KPIs.
    """
    target_months = [
        (current_date - pd.DateOffset(months=offset)) for offset in (2, 1, 0)
    ]
    monthly_pcts: list[float] = []

    for month_dt in target_months:
        year = month_dt.year
        month = month_dt.month
        month_df = (
            dataframe[
                (dataframe["exit_date_dt"].dt.year == year)
                & (dataframe["exit_date_dt"].dt.month == month)
                & (dataframe["exit_date_dt"] <= current_date)
            ]
            if not dataframe.empty and "exit_date_dt" in dataframe.columns
            else pd.DataFrame()
        )

        if month_df.empty:
            monthly_pcts.append(0.0)
            continue

        if strategy_groups and "strategy" in month_df.columns:
            resolved = month_df["strategy"].apply(
                lambda s: STRATEGY_ALIASES.get(str(s).lower(), s)
            )
            strat_pcts: list[float] = []
            for _name, filters in strategy_groups.items():
                strat_df = month_df[resolved.isin(filters)]
                strat_pcts.append(round(calculate_unweighted_monthly_pct(strat_df), 1))
            month_pct = (
                round(sum(strat_pcts) / len(strat_pcts), 1) if strat_pcts else 0.0
            )
        else:
            month_pct = round(calculate_unweighted_monthly_pct(month_df), 1)

        monthly_pcts.append(month_pct)

    factor = 1.0
    for val in monthly_pcts:
        factor *= 1.0 + val / 100.0
    return round((factor - 1.0) * 100.0, 2)


def calculate_rolling_3m_metrics(
    dataframe: pd.DataFrame,
    initial_capital: float = 100_000.0,
    as_of_date: pd.Timestamp | None = None,
    strategy_groups: dict[str, list[Any]] | None = None,
) -> dict[str, object]:
    """Calculates summary performance KPIs for the rolling 3-month period.

    Args:
        dataframe: DataFrame of closed trades with exit_date_dt, realized_pnl, etc.
        initial_capital: Base starting portfolio capital (kept for compatibility).
        as_of_date: Reference calculation date (defaults to current date).
        strategy_groups: Strategy group mapping for portfolio monthly matrix weighting.

    Returns:
        dict[str, object]: Dictionary containing rolling 3-month performance KPIs.
    """
    current_date = (
        as_of_date if as_of_date is not None else get_current_us_trading_timestamp()
    )
    start_date = (current_date - pd.DateOffset(months=3)).normalize()

    if dataframe.empty or "exit_date_dt" not in dataframe.columns:
        period_df = pd.DataFrame(columns=dataframe.columns)
    else:
        period_df = dataframe[
            (dataframe["exit_date_dt"] >= start_date)
            & (dataframe["exit_date_dt"] <= current_date)
        ]

    date_range_label = (
        f"{start_date.strftime('%d.%m.%Y')} – {current_date.strftime('%d.%m.%Y')}"
    )

    if period_df.empty:
        return {
            "return_pct": 0.0,
            "net_pnl": 0.0,
            "sharpe_ratio": 0.0,
            "profit_factor": 0.0,
            "sortino_ratio": 0.0,
            "avg_roi": 0.0,
            "trades_count": 0,
            "win_count": 0,
            "loss_count": 0,
            "start_date": start_date.strftime("%d.%m.%Y"),
            "end_date": current_date.strftime("%d.%m.%Y"),
            "date_range_label": date_range_label,
        }

    pnl_series = pd.to_numeric(period_df["realized_pnl"], errors="coerce").fillna(0.0)
    net_pnl = float(pnl_series.sum())
    return_pct = _calculate_rolling_compounded_return(
        dataframe, current_date, strategy_groups
    )

    roi_series = extract_roi_series(period_df)
    avg_roi = float(roi_series.mean() * 100.0) if not roi_series.empty else 0.0

    active_months = calculate_active_months(period_df)
    trades_per_year = (
        (len(roi_series) / active_months) * 12.0 if active_months > 0.0 else 252.0
    )

    sharpe_ratio = metrics.calculate_sharpe_ratio_from_roi(
        roi_series, trades_per_year=trades_per_year
    )
    sortino_ratio = metrics.calculate_sortino_ratio_from_roi(
        roi_series, trades_per_year=trades_per_year
    )
    profit_factor = metrics.calculate_profit_factor(pnl_series)

    win_count = int((pnl_series > 0.0).sum())
    loss_count = int((pnl_series < 0.0).sum())

    return {
        "return_pct": return_pct,
        "net_pnl": net_pnl,
        "sharpe_ratio": sharpe_ratio,
        "profit_factor": profit_factor,
        "sortino_ratio": sortino_ratio,
        "avg_roi": avg_roi,
        "trades_count": len(period_df),
        "win_count": win_count,
        "loss_count": loss_count,
        "start_date": start_date.strftime("%d.%m.%Y"),
        "end_date": current_date.strftime("%d.%m.%Y"),
        "date_range_label": date_range_label,
    }
