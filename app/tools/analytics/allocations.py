"""Pure Functional Core calculations for EV/M, Mean-Variance, and Win/Loss ROI analytics."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..portfolio_optimization import (
    build_covariance_matrix,
    optimize_max_sharpe_weights,
    optimize_risk_parity_weights,
)
from .models import (
    MIN_SERIES_LEN,
    StrategyGroups,
    calculate_active_months,
    extract_roi_series,
    resolve_strategy_series,
)


def calculate_evm_allocations(
    slice_df: pd.DataFrame,
    strategy_groups: StrategyGroups,
) -> dict[str, float]:
    """Calculates EV/M strategy weights from a cumulative closed trades slice."""
    num_strats = len(strategy_groups)
    default_weight = 1.0 / num_strats if num_strats > 0 else 0.0

    if slice_df.empty or "strategy" not in slice_df.columns:
        return dict.fromkeys(strategy_groups, default_weight)

    resolved_strategies = resolve_strategy_series(slice_df["strategy"])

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
    strategy_groups: StrategyGroups,
) -> pd.DataFrame:
    """Extracts calendar-synchronized daily return series across strategy groups."""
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

    resolved_strategies = resolve_strategy_series(slice_df["strategy"])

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
    strategy_groups: StrategyGroups,
    model_type: str = "max_sharpe",
) -> dict[str, float]:
    """Calculates Mean-Variance or Risk Parity strategy weights from a closed trades slice."""
    num_strats = len(strategy_groups)
    default_weight = 1.0 / num_strats if num_strats > 0 else 0.0

    if slice_df.empty or "strategy" not in slice_df.columns:
        return dict.fromkeys(strategy_groups, default_weight)

    strat_names = list(strategy_groups.keys())
    resolved_strategies = resolve_strategy_series(slice_df["strategy"])
    populated_groups: dict[str, Sequence[object]] = {
        name: filters
        for name, filters in strategy_groups.items()
        if resolved_strategies.isin(filters).any()
    }
    if not populated_groups:
        return dict.fromkeys(strategy_groups, default_weight)

    populated_names = list(populated_groups.keys())
    if len(populated_names) == 1:
        return {
            name: (1.0 if name == populated_names[0] else 0.0) for name in strat_names
        }

    daily_returns_df = extract_calendar_daily_returns(slice_df, populated_groups)

    if daily_returns_df.empty or len(daily_returns_df) < MIN_SERIES_LEN:
        fallback_weight = 1.0 / len(populated_names)
        return {
            name: (fallback_weight if name in populated_groups else 0.0)
            for name in strat_names
        }

    cov_matrix = build_covariance_matrix(daily_returns_df)

    if model_type == "risk_parity":
        opt_weights = optimize_risk_parity_weights(cov_matrix)
    else:
        mus = [float(daily_returns_df[col].mean()) for col in populated_names]
        mu_vector = np.array(mus, dtype=float)
        opt_weights = optimize_max_sharpe_weights(mu_vector, cov_matrix)

    weight_map = {
        name: float(weight)
        for name, weight in zip(populated_names, opt_weights, strict=True)
    }
    return {name: weight_map.get(name, 0.0) for name in strat_names}


def calculate_win_loss_rois(
    strategy_dataframe: pd.DataFrame,
) -> tuple[float, float]:
    """Computes arithmetic average win ROI and loss ROI percentages."""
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
