"""Pure Functional Core calculations for monthly matrices, benchmarks, trends, drawdowns, and rolling 3M metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from ...const import Strategies
from .. import metrics
from ..trading_calendar import get_current_us_trading_timestamp
from .active_vol_sizing import calculate_active_vol_group_allocations
from .allocations import (
    calculate_evm_allocations,
    calculate_mean_variance_allocations,
)
from .models import (
    GERMAN_MONTH_NAMES,
    MonthlyDrawdownData,
    MonthlyMatrixRow,
    MonthlyTrendData,
    PortfolioModelMatrixRow,
    StrategyGroups,
    extract_roi_series,
    resolve_strategy_series,
)
from .mtm_returns import (
    build_group_daily_mtm_returns,
    compound_daily_returns_pct,
    pivot_raw_price_history,
)


@dataclass(frozen=True)
class MtmAnalyticsOptions:
    """Bundled optional MTM price pivot and configured slot caps for analytics functions."""

    price_history: pd.DataFrame | None = None
    precomputed_price_pivot: pd.DataFrame | None = None
    slot_caps: Mapping[str, float] | None = None
    configured_max_slots: Mapping[Strategies, int] | None = None


@dataclass(frozen=True)
class _MonthlyModelsContext:
    """Bundled inputs for walk-forward monthly portfolio model comparisons."""

    dataframe: pd.DataFrame
    selected_year: int
    strategy_groups: StrategyGroups
    raw_strategy_months: dict[str, list[float]]
    raw_standard_monthly: list[float]
    price_pivot: pd.DataFrame | None = None
    configured_max_slots: Mapping[Strategies, int] | None = None


def _compound_monthly_pcts(monthly_pcts: list[float]) -> float:
    """Compounds a sequence of monthly percentage returns."""
    factor = 1.0
    for pct in monthly_pcts:
        factor *= 1.0 + pct / 100.0
    return (factor - 1.0) * 100.0


def _filter_active_strategy_groups(
    dataframe: pd.DataFrame,
    resolved_strategies: pd.Series,
    strategy_groups: StrategyGroups,
) -> StrategyGroups:
    """Returns only strategy groups with at least one trade, falling back if none."""
    if dataframe.empty or resolved_strategies.empty:
        return strategy_groups
    active_groups = {
        name: filters
        for name, filters in strategy_groups.items()
        if resolved_strategies.isin(filters).any()
    }
    return active_groups if active_groups else strategy_groups


def calculate_monthly_matrix_data(
    dataframe: pd.DataFrame,
    selected_year: int,
    strategy_groups: StrategyGroups,
    *,
    include_models: bool = True,
    price_history: pd.DataFrame | None = None,
) -> tuple[list[MonthlyMatrixRow], MonthlyMatrixRow, list[PortfolioModelMatrixRow]]:
    """Calculates all matrix rows, portfolio rows, and optional model comparison rows for a year."""
    return calculate_monthly_matrix_data_with_options(
        dataframe,
        selected_year,
        strategy_groups,
        options=MtmAnalyticsOptions(price_history=price_history),
        include_models=include_models,
    )


def calculate_monthly_matrix_data_with_options(
    dataframe: pd.DataFrame,
    selected_year: int,
    strategy_groups: StrategyGroups,
    *,
    options: MtmAnalyticsOptions | None = None,
    include_models: bool = True,
) -> tuple[list[MonthlyMatrixRow], MonthlyMatrixRow, list[PortfolioModelMatrixRow]]:
    """Calculates monthly matrix rows with optional pre-pivoted MTM prices and slot caps."""
    resolved_options = options if options is not None else MtmAnalyticsOptions()
    year_df = (
        dataframe[dataframe["exit_date_dt"].dt.year == selected_year].copy()
        if not dataframe.empty
        else pd.DataFrame()
    )
    resolved_strategies = (
        resolve_strategy_series(year_df["strategy"])
        if not year_df.empty
        else pd.Series(dtype=object)
    )
    effective_groups = _filter_active_strategy_groups(
        year_df, resolved_strategies, strategy_groups
    )

    if resolved_options.precomputed_price_pivot is not None:
        precomputed_pivot: pd.DataFrame | None = (
            resolved_options.precomputed_price_pivot
        )
    elif resolved_options.price_history is not None:
        precomputed_pivot = pivot_raw_price_history(resolved_options.price_history)
    else:
        precomputed_pivot = None

    group_daily_returns = build_group_daily_mtm_returns(
        dataframe,
        effective_groups,
        precomputed_price_pivot=precomputed_pivot,
        include_costs=False,
        slot_caps=resolved_options.slot_caps,
    )
    year_daily_returns = (
        group_daily_returns[group_daily_returns.index.year == selected_year]
        if not group_daily_returns.empty
        else pd.DataFrame(columns=list(effective_groups.keys()))
    )

    matrix_rows, raw_strategy_months = _build_strategy_matrix_rows(
        year_daily_returns, effective_groups
    )
    portfolio_row, raw_portfolio_months = _build_portfolio_matrix_row(
        raw_strategy_months
    )
    if not include_models:
        return matrix_rows, portfolio_row, []

    models_context = _MonthlyModelsContext(
        dataframe=dataframe,
        selected_year=selected_year,
        strategy_groups=effective_groups,
        raw_strategy_months=raw_strategy_months,
        raw_standard_monthly=raw_portfolio_months,
        price_pivot=precomputed_pivot,
        configured_max_slots=resolved_options.configured_max_slots,
    )
    portfolio_models_rows = _build_portfolio_models_matrix_rows(models_context)
    return matrix_rows, portfolio_row, portfolio_models_rows


def _build_strategy_matrix_rows(
    year_daily_returns: pd.DataFrame,
    strategy_groups: StrategyGroups,
) -> tuple[list[MonthlyMatrixRow], dict[str, list[float]]]:
    """Builds monthly matrix rows and unrounded slot-normalized MTM monthly series."""
    matrix_rows: list[MonthlyMatrixRow] = []
    raw_strategy_months: dict[str, list[float]] = {}
    for name in strategy_groups:
        strategy_series = (
            year_daily_returns[name]
            if not year_daily_returns.empty and name in year_daily_returns.columns
            else pd.Series(dtype=float)
        )
        raw_monthly_pcts: list[float] = []
        for month in range(1, 13):
            month_series = (
                strategy_series[strategy_series.index.month == month]
                if not strategy_series.empty
                else pd.Series(dtype=float)
            )
            raw_monthly_pcts.append(compound_daily_returns_pct(month_series))

        raw_strategy_months[name] = raw_monthly_pcts
        gesamt_pct = _compound_monthly_pcts(raw_monthly_pcts)
        matrix_rows.append(
            {
                "name": name,
                "months": [round(val, 1) for val in raw_monthly_pcts],
                "gesamt": round(gesamt_pct, 1),
            }
        )
    return matrix_rows, raw_strategy_months


def _build_portfolio_matrix_row(
    raw_strategy_months: dict[str, list[float]],
) -> tuple[MonthlyMatrixRow, list[float]]:
    """Builds equal-weighted aggregate portfolio row from unrounded strategy series."""
    num_strats = len(raw_strategy_months)
    raw_portfolio_months: list[float] = []
    for month_idx in range(12):
        month_sum = (
            sum(series[month_idx] for series in raw_strategy_months.values())
            if num_strats > 0
            else 0.0
        )
        raw_portfolio_months.append(month_sum / num_strats if num_strats > 0 else 0.0)

    return (
        {
            "name": "Portfolio",
            "months": [round(val, 1) for val in raw_portfolio_months],
            "gesamt": round(_compound_monthly_pcts(raw_portfolio_months), 1),
        },
        raw_portfolio_months,
    )


def _build_portfolio_models_matrix_rows(
    context: _MonthlyModelsContext,
) -> list[PortfolioModelMatrixRow]:
    """Builds model comparison rows (Standard, EV/M, Max-Sharpe, Risk Parity, 1/Active-Vol)."""
    dataframe = context.dataframe
    selected_year = context.selected_year
    strategy_groups = context.strategy_groups
    raw_strategy_months = context.raw_strategy_months
    raw_standard_monthly = context.raw_standard_monthly
    price_pivot = context.price_pivot

    evm_pcts: list[float] = []
    ms_pcts: list[float] = []
    rp_pcts: list[float] = []
    av_10_pcts: list[float] = []
    av_20_pcts: list[float] = []

    for month_idx in range(12):
        month_start = pd.Timestamp(year=selected_year, month=month_idx + 1, day=1)
        slice_df = (
            dataframe[dataframe["exit_date_dt"] < month_start]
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
        av_w = calculate_active_vol_group_allocations(
            slice_df,
            strategy_groups,
            precomputed_price_pivot=price_pivot,
            configured_max_slots=context.configured_max_slots,
        )

        evm_pcts.append(
            sum(
                ev_w[name] * series[month_idx]
                for name, series in raw_strategy_months.items()
            )
        )
        ms_pcts.append(
            sum(
                ms_w[name] * series[month_idx]
                for name, series in raw_strategy_months.items()
            )
        )
        rp_pcts.append(
            sum(
                rp_w[name] * series[month_idx]
                for name, series in raw_strategy_months.items()
            )
        )
        av_ret = sum(
            av_w[name] * series[month_idx]
            for name, series in raw_strategy_months.items()
        )
        av_10_pcts.append(av_ret)
        av_20_pcts.append(max(-100.0, 2.0 * av_ret))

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
    current_av_weights = calculate_active_vol_group_allocations(
        dataframe,
        strategy_groups,
        precomputed_price_pivot=price_pivot,
        configured_max_slots=context.configured_max_slots,
    )

    return [
        {
            "key": "standard",
            "name": "Standard (Equal Weight)",
            "months": [round(pct, 1) for pct in raw_standard_monthly],
            "gesamt": round(_compound_monthly_pcts(raw_standard_monthly), 1),
            "weights": equal_weights,
        },
        {
            "key": "evm",
            "name": "Frequenz-Modell (EV/M)",
            "months": [round(pct, 1) for pct in evm_pcts],
            "gesamt": round(_compound_monthly_pcts(evm_pcts), 1),
            "weights": current_evm_weights,
        },
        {
            "key": "max_sharpe",
            "name": "Risikoadjustiert (Max-Sharpe)",
            "months": [round(pct, 1) for pct in ms_pcts],
            "gesamt": round(_compound_monthly_pcts(ms_pcts), 1),
            "weights": current_ms_weights,
        },
        {
            "key": "risk_parity",
            "name": "Risikoadjustiert (Risk Parity)",
            "months": [round(pct, 1) for pct in rp_pcts],
            "gesamt": round(_compound_monthly_pcts(rp_pcts), 1),
            "weights": current_rp_weights,
        },
        {
            "key": "active_vol_10",
            "name": "1/Active-Vol (Basis 1,0×)",
            "months": [round(pct, 1) for pct in av_10_pcts],
            "gesamt": round(_compound_monthly_pcts(av_10_pcts), 1),
            "weights": current_av_weights,
        },
        {
            "key": "active_vol_20",
            "name": "1/Active-Vol (Ziel 2,0×)",
            "months": [round(pct, 1) for pct in av_20_pcts],
            "gesamt": round(_compound_monthly_pcts(av_20_pcts), 1),
            "weights": current_av_weights,
        },
    ]


def calculate_benchmark_monthly_returns(
    benchmark_dataframe: pd.DataFrame,
    label: str,
    selected_year: int,
) -> MonthlyMatrixRow:
    """Calculates close-to-close monthly percentage returns and annual return for a benchmark."""
    if benchmark_dataframe.empty or "date" not in benchmark_dataframe.columns:
        return {"name": label, "months": [0.0] * 12, "gesamt": 0.0}

    all_dataframe = benchmark_dataframe.copy()
    all_dataframe["date_datetime"] = pd.to_datetime(
        all_dataframe["date"], errors="coerce"
    )
    all_dataframe = all_dataframe.dropna(subset=["date_datetime"]).sort_values(
        "date_datetime"
    )

    working_dataframe = all_dataframe[
        all_dataframe["date_datetime"].dt.year == selected_year
    ]
    if working_dataframe.empty:
        return {"name": label, "months": [0.0] * 12, "gesamt": 0.0}

    prior_year_dataframe = all_dataframe[
        all_dataframe["date_datetime"].dt.year < selected_year
    ]
    first_year_price = float(
        working_dataframe.iloc[0]["open"] or working_dataframe.iloc[0]["close"]
    )
    prev_close = (
        float(prior_year_dataframe.iloc[-1]["close"])
        if not prior_year_dataframe.empty
        else first_year_price
    )
    year_base_price = prev_close

    monthly_returns: list[float] = []
    for month in range(1, 13):
        month_dataframe = working_dataframe[
            working_dataframe["date_datetime"].dt.month == month
        ]
        if not month_dataframe.empty:
            month_close = float(month_dataframe.iloc[-1]["close"])
            base_price = (
                prev_close
                if prev_close > 0.0
                else float(
                    month_dataframe.iloc[0]["open"] or month_dataframe.iloc[0]["close"]
                )
            )
            percentage_return = (
                ((month_close - base_price) / base_price * 100.0)
                if base_price > 0.0
                else 0.0
            )
            prev_close = month_close
        else:
            percentage_return = 0.0
        monthly_returns.append(round(percentage_return, 1))

    year_close = float(working_dataframe.iloc[-1]["close"])
    total_annual_return = (
        ((year_close - year_base_price) / year_base_price * 100.0)
        if year_base_price > 0.0
        else 0.0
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
    strategy_groups: StrategyGroups,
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
    """Tracks daily aggregated equity and peak, returning (worst_dd, final_equity, final_peak)."""
    worst_dd = initial_worst_dd
    equity = current_equity
    peak = peak_equity

    numeric_pnl = pd.to_numeric(month_trades["realized_pnl"], errors="coerce").fillna(
        0.0
    )
    daily_pnl = numeric_pnl.groupby(
        month_trades["exit_date_dt"].dt.normalize(), sort=True
    ).sum()

    for pnl in daily_pnl:
        equity += float(pnl)
        peak = max(peak, equity)
        day_dd = (equity - peak) / peak if peak > 0.0 else 0.0
        worst_dd = min(worst_dd, day_dd)

    return worst_dd, equity, peak


def calculate_monthly_trend_data(
    dataframe: pd.DataFrame,
    strategy_groups: StrategyGroups,
    today: pd.Timestamp,
) -> MonthlyTrendData:
    """Builds cumulative monthly performance series for Plotly charts."""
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

    resolved_strategies = resolve_strategy_series(chart_dataframe["strategy"])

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
) -> MonthlyDrawdownData:
    """Calculates monthly maximum intramonth portfolio drawdown series."""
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


def _build_window_portfolio_daily_returns(
    dataframe: pd.DataFrame,
    period_dataframe: pd.DataFrame,
    window: tuple[pd.Timestamp, pd.Timestamp],
    *,
    strategy_groups: StrategyGroups | None = None,
    mtm_options: MtmAnalyticsOptions | None = None,
) -> pd.Series:
    """Builds equal-weighted daily Gross MTM portfolio returns over [start_date, current_date]."""
    start_date, current_date = window
    if period_dataframe.empty:
        return pd.Series(dtype=float)

    if strategy_groups and "strategy" in period_dataframe.columns:
        resolved_period = resolve_strategy_series(period_dataframe["strategy"])
        effective_groups = _filter_active_strategy_groups(
            period_dataframe, resolved_period, strategy_groups
        )
    elif "strategy" in period_dataframe.columns:
        unique_strategies = [
            str(val) for val in period_dataframe["strategy"].dropna().unique()
        ]
        effective_groups = (
            {name: [name] for name in unique_strategies}
            if unique_strategies
            else {"Portfolio": ["__portfolio__"]}
        )
    else:
        effective_groups = {"Portfolio": ["__portfolio__"]}

    resolved_options = mtm_options if mtm_options is not None else MtmAnalyticsOptions()
    group_daily = build_group_daily_mtm_returns(
        dataframe,
        effective_groups,
        precomputed_price_pivot=resolved_options.precomputed_price_pivot,
        include_costs=False,
        slot_caps=resolved_options.slot_caps,
    )
    if group_daily.empty:
        return pd.Series(dtype=float)

    in_window_dates = group_daily.index[
        (group_daily.index >= start_date) & (group_daily.index <= current_date)
    ]
    window_calendar = (
        pd.bdate_range(start_date, current_date).union(in_window_dates).sort_values()
    )
    window_daily = group_daily.reindex(window_calendar, fill_value=0.0)
    return window_daily.mean(axis=1)


def calculate_rolling_3m_metrics(
    dataframe: pd.DataFrame,
    initial_capital: float = 100_000.0,
    as_of_date: pd.Timestamp | None = None,
    strategy_groups: StrategyGroups | None = None,
    *,
    mtm_options: MtmAnalyticsOptions | None = None,
) -> dict[str, object]:
    """Calculates summary performance KPIs for the rolling 3-month period."""
    del initial_capital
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
    portfolio_daily = _build_window_portfolio_daily_returns(
        dataframe,
        period_df,
        (start_date, current_date),
        strategy_groups=strategy_groups,
        mtm_options=mtm_options,
    )
    return_pct = round(compound_daily_returns_pct(portfolio_daily), 2)

    roi_series = extract_roi_series(period_df)
    avg_roi = float(roi_series.mean() * 100.0) if not roi_series.empty else 0.0

    sharpe_ratio = metrics.calculate_daily_sharpe_ratio(portfolio_daily)
    sortino_ratio = metrics.calculate_daily_sortino_ratio(portfolio_daily)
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
