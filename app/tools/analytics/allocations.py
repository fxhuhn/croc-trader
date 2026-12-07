"""Pure Functional Core calculations for EV/M, Mean-Variance, Kelly, and Allocation Recommendations."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...const import STRATEGY_ALIASES
from .. import metrics
from ..portfolio_optimization import (
    build_covariance_matrix,
    calculate_risk_contributions,
    compute_downside_deviation,
    optimize_max_sharpe_weights,
    optimize_risk_parity_weights,
)
from .models import (
    CALC_EPSILON,
    CORE_PORTFOLIO_SHARE,
    CORE_STRATEGY_NAME,
    LOW_DATA_THRESHOLD,
    MIN_SERIES_LEN,
    AllocationRecommendationContext,
    AllocationRecommendationPayload,
    MeanVarianceDashboardData,
    MeanVarianceStrategyRow,
    StrategyAllocationRow,
    StrategyGroups,
    TradeMapping,
    calculate_active_months,
    calculate_concurrent_exposure,
    extract_roi_series,
)


@dataclass(frozen=True)
class _MeanVarianceStatistics:
    """Internal typed container for strategy-level MV dashboard statistics."""

    counts: list[int]
    trades_per_month: list[float]
    mus: list[float]
    sigmas: list[float]
    sigma_ds: list[float]
    sharpes: list[float]
    sortinos: list[float]
    has_low_data: bool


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


def calculate_evm_allocations(
    slice_df: pd.DataFrame,
    strategy_groups: StrategyGroups,
) -> dict[str, float]:
    """Calculates EV/M strategy weights from a cumulative closed trades slice."""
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
    strategy_groups: StrategyGroups,
    model_type: str = "max_sharpe",
) -> dict[str, float]:
    """Calculates Mean-Variance or Risk Parity strategy weights from a closed trades slice."""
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

    return {
        name: float(weight)
        for name, weight in zip(strat_names, opt_weights, strict=True)
    }


def calculate_mean_variance_dashboard_data(
    slice_df: pd.DataFrame,
    strategy_groups: StrategyGroups,
) -> MeanVarianceDashboardData:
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

    strategies_res: list[MeanVarianceStrategyRow] = []
    for index, name in enumerate(strat_names):
        strategies_res.append(
            {
                "name": name,
                "trades_per_month": stat_data.trades_per_month[index],
                "mu": stat_data.mus[index] * 100.0,
                "sigma": stat_data.sigmas[index] * 100.0,
                "sigma_d": stat_data.sigma_ds[index] * 100.0,
                "sharpe": stat_data.sharpes[index],
                "sortino": stat_data.sortinos[index],
                "weight_max_sharpe": float(weights_ms[index]) * 100.0,
                "weight_risk_parity": float(weights_rp[index]) * 100.0,
                "mcr_max_sharpe": float(mcr_ms[index]) * 100.0,
                "trc_max_sharpe": float(trc_ms[index]) * 100.0,
                "prc_max_sharpe": float(prc_ms[index]),
                "mcr_risk_parity": float(mcr_rp[index]) * 100.0,
                "trc_risk_parity": float(trc_rp[index]) * 100.0,
                "prc_risk_parity": float(prc_rp[index]),
                "trades_count": stat_data.counts[index],
            }
        )

    return {"strategies": strategies_res, "has_low_data": stat_data.has_low_data}


def _build_empty_mv_dashboard_data(
    strat_names: list[str],
) -> MeanVarianceDashboardData:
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
    strategy_groups: StrategyGroups,
) -> _MeanVarianceStatistics:
    """Computes return and risk statistics for mean-variance dashboard rows."""
    trades_counts: list[int] = []
    trades_per_months: list[float] = []
    mus: list[float] = []
    sigmas: list[float] = []
    sigma_ds: list[float] = []
    sharpes: list[float] = []
    sortinos: list[float] = []
    has_low_data = False

    for name in strat_names:
        filters = strategy_groups[name]
        strat_slice_df = slice_df[resolved_strategies.isin(filters)]
        trade_count = len(strat_slice_df)
        trades_counts.append(trade_count)
        if trade_count < LOW_DATA_THRESHOLD:
            has_low_data = True

        roi_series = extract_roi_series(strat_slice_df)
        avg_roi = float(roi_series.mean()) if not roi_series.empty else 0.0
        active_months = calculate_active_months(strat_slice_df)

        trades_per_month = trade_count / active_months
        trades_per_months.append(trades_per_month)
        mu_val = trades_per_month * avg_roi
        mus.append(mu_val)

        monthly_scale = math.sqrt(trades_per_month) if trades_per_month > 0.0 else 0.0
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

    return _MeanVarianceStatistics(
        counts=trades_counts,
        trades_per_month=trades_per_months,
        mus=mus,
        sigmas=sigmas,
        sigma_ds=sigma_ds,
        sharpes=sharpes,
        sortinos=sortinos,
        has_low_data=has_low_data,
    )


def _calculate_satellite_concurrency(
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeMapping],
    resolved_strategies: pd.Series,
    satellite_filters: Sequence[object],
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
    active_trades: Sequence[TradeMapping],
    strategy_groups: StrategyGroups,
    core_share: float = CORE_PORTFOLIO_SHARE,
) -> AllocationRecommendationPayload:
    """Calculates allocation recommendation separating Core and Satellite Pool."""
    rows, total_slots = _build_strategy_allocation_rows(
        context, dataframe, active_trades, strategy_groups, core_share
    )

    core_row = next((row for row in rows if row["is_core"]), None)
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

    satellite_rows = [row for row in rows if not row["is_core"]]
    satellite_silo_slots = sum(row["slots"] for row in satellite_rows)
    satellite_silo_slots_p90 = sum(row["slots_p90"] for row in satellite_rows)
    total_slots_p90 = sum(row["slots_p90"] for row in rows)
    satellite_share_pct = round(sum(row["share_pct"] for row in satellite_rows), 1)
    satellite_capital = round(
        context.reference_capital * (satellite_share_pct / 100.0), 0
    )

    resolved_strategies = (
        dataframe["strategy"].apply(lambda s: STRATEGY_ALIASES.get(str(s).lower(), s))
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )
    satellite_filters: list[object] = []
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
    active_trades: Sequence[TradeMapping],
    strategy_groups: StrategyGroups,
    core_share: float,
) -> tuple[list[StrategyAllocationRow], int]:
    """Builds individual strategy allocation rows applying the Core-Satellite split."""
    resolved_strategies = (
        dataframe["strategy"].apply(lambda s: STRATEGY_ALIASES.get(str(s).lower(), s))
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )

    core_present = CORE_STRATEGY_NAME in strategy_groups
    sat_names = [name for name in strategy_groups if name != CORE_STRATEGY_NAME]
    raw_sat_weights_sum = sum(
        float(context.weights.get(name, 0.0)) for name in sat_names
    )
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

    sorted_rows = sorted(rows, key=lambda row: (not row["is_core"], row["name"]))
    return sorted_rows, total_slots


def calculate_strategy_risk_and_expectancy(
    strategy_dataframe: pd.DataFrame, initial_capital: float
) -> tuple[str, str]:
    """Computes average percentage risk and expectancy in R-multiples for a strategy."""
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
    roi_series: pd.Series, strategy_active_trades: Sequence[TradeMapping]
) -> tuple[float, float, float]:
    """Calculates Win Rate, Risk Reward Ratio, and Kelly Criterion from closed & active ROIs."""
    active_rois: list[float] = []
    for trade in strategy_active_trades:
        unrealized_pnl = _coerce_float(trade.get("unrealized_pnl"))
        entry_price = _coerce_float(trade.get("entry_price"))
        quantity = _coerce_float(trade.get("quantity") or trade.get("initial_size"))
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


def apply_depot_and_ev_allocations(
    strategies_data: Sequence[Mapping[str, object]],
    initial_capital: float = 100_000.0,
) -> list[dict[str, object]]:
    """Scales Kelly values to depot limit and computes EV/M allocation percentages.

    Pure Core: returns new strategy dictionaries without mutating inputs.
    """

    def _extract_metrics_map(strategy: Mapping[str, object]) -> Mapping[str, object]:
        raw_metrics = strategy.get("metrics")
        return raw_metrics if isinstance(raw_metrics, Mapping) else {}

    total_proposed = sum(
        max(0.0, _coerce_float(_extract_metrics_map(strategy).get("kelly_criterion")))
        for strategy in strategies_data
    )
    depot_multiplier = 1.0 / total_proposed if total_proposed > 1.0 else 1.0

    total_ev = sum(
        max(0.0, _coerce_float(_extract_metrics_map(strategy).get("ev_per_month")))
        for strategy in strategies_data
    )

    updated_strategies: list[dict[str, object]] = []
    for strategy in strategies_data:
        metrics_map = _extract_metrics_map(strategy)
        raw_kelly = _coerce_float(metrics_map.get("kelly_criterion"))
        raw_ev = _coerce_float(metrics_map.get("ev_per_month"))
        ev_weight = (raw_ev / total_ev) if (raw_ev > 0.0 and total_ev > 0.0) else 0.0
        updated_metrics: dict[str, object] = {
            **metrics_map,
            "suggested_allocation": (
                raw_kelly * depot_multiplier if raw_kelly > 0.0 else 0.0
            ),
            "ev_allocation": ev_weight,
            "ev_allocation_100k": ev_weight * initial_capital,
        }
        updated_strategies.append({**strategy, "metrics": updated_metrics})

    return updated_strategies
