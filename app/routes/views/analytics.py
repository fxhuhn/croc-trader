import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from flask import render_template

from ...const import (
    ExitReason,
    Strategies,
    get_strategy_groups,
    get_strategy_hex_colors,
    get_strategy_variant_display_name,
)
from ...database.repositories.market import MarketRepository
from ...services.trade_manager.view_service import TradeViewService
from ...tools import metrics
from ...tools.portfolio_analytics import (
    GERMAN_MONTH_NAMES,
    ActiveVolSizingDashboardData,
    AllocationRecommendationContext,
    MonthlyMatrixRow,
    apply_depot_and_ev_allocations,
    calculate_active_months,
    calculate_active_vol_sizing_dashboard,
    calculate_allocation_recommendation,
    calculate_benchmark_monthly_returns,
    calculate_concurrent_exposure,
    calculate_evm_allocations,
    calculate_kelly_metrics,
    calculate_mean_variance_allocations,
    calculate_mean_variance_dashboard_data,
    calculate_monthly_drawdown_max_intramonth,
    calculate_monthly_matrix_data,
    calculate_monthly_trend_data,
    calculate_rolling_3m_metrics,
    calculate_win_loss_rois,
    extract_roi_series,
    resolve_strategy_series,
)
from ...tools.trading_calendar import (
    get_current_us_trading_date,
    get_current_us_trading_timestamp,
)
from ...types import TradeData, TradeStatus
from .blueprint import views_bp
from .dependencies import (
    _get_trade_view_service,
    cache,
    filter_non_croc_trades,
    make_whitelisted_cache_key,
    parse_clamped_int_param,
)

logger = logging.getLogger(__name__)

DEFAULT_INITIAL_CAPITAL: float = 100_000.0

STRATEGY_GROUPS: dict[str, list[Strategies | str]] = get_strategy_groups()


def _is_turnover_group(filters: Sequence[Strategies | str]) -> bool:
    """Returns True when a strategy group contains Turnover timing variants."""
    return (
        Strategies.TurnOverTiming in filters
        or Strategies.TurnOverTiming_05 in filters
        or Strategies.TurnOverTiming_10 in filters
    )


def _find_turnover_group_name(
    base_groups: dict[str, list[Strategies | str]],
) -> str | None:
    """Finds the canonical display name of the combined Turnover group."""
    for name, filters in base_groups.items():
        if _is_turnover_group(filters):
            return name
    return None


def _build_turnover_breakdown_groups(
    base_groups: dict[str, list[Strategies | str]],
) -> dict[str, list[Strategies | str]]:
    """Builds variant-specific Turnover groups for the Strategies breakdown section."""
    turnover_group_name = _find_turnover_group_name(base_groups) or "Turnover"
    return {
        get_strategy_variant_display_name(Strategies.TurnOverTiming_05): [
            Strategies.TurnOverTiming_05
        ],
        get_strategy_variant_display_name(Strategies.TurnOverTiming_10): [
            Strategies.TurnOverTiming_10
        ],
        turnover_group_name: [Strategies.TurnOverTiming],
    }


TURNOVER_GROUP_NAME: str | None = _find_turnover_group_name(STRATEGY_GROUPS)
TURNOVER_BREAKDOWN_GROUPS: dict[str, list[Strategies | str]] = (
    _build_turnover_breakdown_groups(STRATEGY_GROUPS)
)

STRATEGY_COLORS: dict[str, str] = {
    **get_strategy_hex_colors(),
    get_strategy_variant_display_name(Strategies.TurnOverTiming_05): "#f59e0b",
    get_strategy_variant_display_name(Strategies.TurnOverTiming_10): "#d97706",
}

_filter_non_croc_trades = filter_non_croc_trades


@views_bp.route("/analytics", methods=["GET"])
@cache.cached(timeout=86400, query_string=False)
def view_analytics_dashboard() -> str:
    """Displays the Strategy Overview Dashboard with performance analytics."""
    service = _get_trade_view_service()
    closed_trades = service.get_trades(
        status=TradeStatus.CLOSED,
        exclude_exit_reasons=[ExitReason.EXPIRED, ExitReason.INVALIDATED],
    )
    active_trades = service.get_trades(status=TradeStatus.ACTIVE)
    closed_trades = _filter_non_croc_trades(closed_trades, service)
    active_trades = _filter_non_croc_trades(active_trades, service)

    today = get_current_us_trading_timestamp()
    current_month_name = f"{GERMAN_MONTH_NAMES[today.month]} {today.year}"

    if not closed_trades and not active_trades:
        return _render_empty_dashboard(current_month_name)

    dataframe = _prepare_closed_trades_dataframe(closed_trades)
    initial_capital = DEFAULT_INITIAL_CAPITAL
    summary = _calculate_summary_metrics(dataframe, initial_capital, today)
    rolling_3m = calculate_rolling_3m_metrics(
        dataframe, initial_capital, today, strategy_groups=STRATEGY_GROUPS
    )

    strategies_data = _build_strategies_dashboard(
        dataframe, active_trades, service, initial_capital
    )
    strategy_breakdown = _build_strategy_breakdown(
        strategies_data, dataframe, active_trades, service, initial_capital
    )
    monthly_trend = calculate_monthly_trend_data(dataframe, STRATEGY_GROUPS, today)
    monthly_drawdown = calculate_monthly_drawdown_max_intramonth(
        dataframe, initial_capital, today
    )
    monthly_evm = _calculate_monthly_evm(dataframe, today)
    monthly_mv = _calculate_monthly_mv(dataframe, today)
    mean_variance_data = calculate_mean_variance_dashboard_data(
        dataframe, STRATEGY_GROUPS
    )
    active_vol_sizing = _build_active_vol_sizing_data(
        dataframe, service.market_repository, initial_capital
    )
    weekly_pnl = _build_weekly_pnl_data(dataframe, today, lookback_months=3)

    return render_template(
        "analytics.html",
        summary=summary,
        rolling_3m=rolling_3m,
        strategies=strategies_data,
        strategy_breakdown=strategy_breakdown,
        monthly_trend=monthly_trend,
        monthly_drawdown=monthly_drawdown,
        weekly_pnl=weekly_pnl,
        monthly_evm=monthly_evm,
        monthly_mv=monthly_mv,
        mean_variance_data=mean_variance_data,
        active_vol_sizing=active_vol_sizing,
        current_month_name=current_month_name,
        active_page="analytics",
    )


def _render_empty_dashboard(current_month_name: str) -> str:
    """Renders the analytics dashboard with empty fallback state."""
    empty_summary = {
        "return_ytd_pct": 0.0,
        "max_drawdown": 0.0,
        "sharpe_ratio": 0.0,
        "sortino_ratio": 0.0,
        "profit_factor": 0.0,
        "sample_size": 0,
        "net_pnl": 0.0,
        "win_rate": 0.0,
        "total_trades": 0,
    }
    empty_rolling_3m = {
        "return_pct": 0.0,
        "net_pnl": 0.0,
        "sharpe_ratio": 0.0,
        "profit_factor": 0.0,
        "sortino_ratio": 0.0,
        "avg_roi": 0.0,
        "trades_count": 0,
        "win_count": 0,
        "loss_count": 0,
    }
    today = get_current_us_trading_timestamp()
    start_of_year = pd.Timestamp(year=today.year, month=1, day=1)
    date_range = pd.date_range(start=start_of_year, end=today, freq="MS")
    dates_formatted = [date_val.strftime("%Y-%m-%d") for date_val in date_range]
    month_labels = [
        f"{GERMAN_MONTH_NAMES[date_val.month]} {date_val.year}"
        for date_val in date_range
    ]
    empty_monthly_trend = {
        "dates": dates_formatted,
        "month_labels": month_labels,
        "aggregate": [0.0] * len(date_range),
        "strategies": {name: [0.0] * len(date_range) for name in STRATEGY_GROUPS},
    }
    empty_monthly_drawdown = {
        "dates": dates_formatted,
        "month_labels": month_labels,
        "aggregate": [0.0] * len(date_range),
    }
    return render_template(
        "analytics.html",
        summary=empty_summary,
        rolling_3m=empty_rolling_3m,
        strategies=[],
        strategy_breakdown=[],
        monthly_trend=empty_monthly_trend,
        monthly_drawdown=empty_monthly_drawdown,
        weekly_pnl={},
        monthly_evm={"months": [], "allocations": {}},
        monthly_mv={"months": [], "max_sharpe": {}, "risk_parity": {}},
        mean_variance_data={"strategies": [], "has_low_data": True},
        active_vol_sizing=calculate_active_vol_sizing_dashboard(
            pd.DataFrame(), initial_capital=DEFAULT_INITIAL_CAPITAL
        ),
        current_month_name=current_month_name,
        active_page="analytics",
    )


def _prepare_closed_trades_dataframe(
    closed_trades: Sequence[TradeData | dict[str, object]],
) -> pd.DataFrame:
    """Normalizes and prepares closed trades DataFrame."""
    if not closed_trades:
        dataframe = pd.DataFrame(columns=["exit_date", "realized_pnl", "strategy"])
    else:
        dataframe = pd.DataFrame(closed_trades)

    for column_name in (
        "exit_date",
        "realized_pnl",
        "strategy",
        "entry_price",
        "initial_size",
        "entry_date",
        "stop_loss",
    ):
        if column_name not in dataframe.columns:
            dataframe[column_name] = np.nan

    exit_dates = pd.to_datetime(dataframe["exit_date"], errors="coerce")
    if hasattr(exit_dates.dt, "tz") and exit_dates.dt.tz is not None:
        dataframe["exit_date_dt"] = exit_dates.dt.tz_localize(None)
    else:
        dataframe["exit_date_dt"] = exit_dates
    return dataframe.sort_values("exit_date_dt")


def _calculate_summary_metrics(
    dataframe: pd.DataFrame,
    initial_capital: float,
    as_of_date: pd.Timestamp | None = None,
) -> dict[str, object]:
    """Calculates top-level summary metrics scoped to YTD on invested capital."""
    current_date = (
        as_of_date if as_of_date is not None else get_current_us_trading_timestamp()
    )
    start_of_year = pd.Timestamp(year=current_date.year, month=1, day=1)

    if dataframe.empty or "exit_date_dt" not in dataframe.columns:
        ytd_dataframe = pd.DataFrame(columns=dataframe.columns)
    else:
        ytd_dataframe = dataframe[dataframe["exit_date_dt"] >= start_of_year]

    if ytd_dataframe.empty:
        return {
            "return_ytd_pct": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "profit_factor": 0.0,
            "sample_size": 0,
            "net_pnl": 0.0,
            "win_rate": 0.0,
            "total_trades": 0,
        }

    pnl_series = pd.to_numeric(ytd_dataframe["realized_pnl"], errors="coerce").fillna(
        0.0
    )

    _, portfolio_row, _ = calculate_monthly_matrix_data(
        dataframe, current_date.year, STRATEGY_GROUPS, include_models=False
    )
    return_ytd_pct = float(portfolio_row.get("gesamt", 0.0))

    cumulative_pnl = pnl_series.cumsum()

    equity_curve = initial_capital + cumulative_pnl
    max_drawdown = metrics.calculate_max_drawdown(equity_curve, initial_capital)

    roi_series = extract_roi_series(ytd_dataframe)
    active_months = calculate_active_months(ytd_dataframe)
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

    return {
        "return_ytd_pct": return_ytd_pct,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "profit_factor": profit_factor,
        "sample_size": len(ytd_dataframe),
        "net_pnl": float(pnl_series.sum()),
        "win_rate": metrics.calculate_win_rate(pnl_series),
        "total_trades": len(ytd_dataframe),
    }


def _compute_strategy_items(
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeData | dict[str, object]],
    service: TradeViewService,
    initial_capital: float,
    strategy_groups: dict[str, list[Strategies | str]],
) -> list[dict[str, object]]:
    """Computes raw per-strategy metric items for the given strategy groups."""
    strategies_data: list[dict[str, object]] = []
    resolved_strategies = (
        resolve_strategy_series(dataframe["strategy"])
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )

    for name, filters in strategy_groups.items():
        strategy_dataframe = (
            dataframe[resolved_strategies.isin(filters)]
            if not dataframe.empty
            else pd.DataFrame()
        )
        strategy_active_trades = [
            cast(dict[str, object], trade)
            for trade in active_trades
            if service.resolve_strategy(cast(dict[str, object], trade)) in filters
            or trade.get("strategy") in filters
        ]
        if strategy_dataframe.empty and not strategy_active_trades:
            continue

        item = _compute_strategy_item(
            name, strategy_dataframe, strategy_active_trades, initial_capital
        )
        strategies_data.append(item)

    return strategies_data


def _build_strategies_dashboard(
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeData | dict[str, object]],
    service: TradeViewService,
    initial_capital: float,
) -> list[dict[str, object]]:
    """Builds per-strategy performance metrics and applies portfolio allocation weighting."""
    strategies_data = _compute_strategy_items(
        dataframe, active_trades, service, initial_capital, STRATEGY_GROUPS
    )
    strategies_data = apply_depot_and_ev_allocations(strategies_data, initial_capital)
    strategies_data.sort(key=lambda x: float(str(x.get("pnl", 0.0))), reverse=True)
    return strategies_data


def _build_strategy_breakdown(
    strategies_data: Sequence[dict[str, object]],
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeData | dict[str, object]],
    service: TradeViewService,
    initial_capital: float,
) -> list[dict[str, object]]:
    """Builds the Strategies breakdown by replacing combined Turnover with 0.5/1.0 variants."""
    non_turnover_items = [
        item for item in strategies_data if item.get("name") != TURNOVER_GROUP_NAME
    ]
    turnover_variant_items = _compute_strategy_items(
        dataframe,
        active_trades,
        service,
        initial_capital,
        TURNOVER_BREAKDOWN_GROUPS,
    )
    breakdown = [*non_turnover_items, *turnover_variant_items]
    breakdown.sort(key=lambda x: float(str(x.get("pnl", 0.0))), reverse=True)
    return breakdown


def _compute_strategy_item(
    name: str,
    strategy_dataframe: pd.DataFrame,
    strategy_active_trades: Sequence[dict[str, object]],
    initial_capital: float,
) -> dict[str, object]:
    """Calculates all metrics for a single strategy."""
    open_pnl = sum(
        float(str(trade.get("unrealized_pnl") or 0.0))
        for trade in strategy_active_trades
    )
    roi_series = extract_roi_series(strategy_dataframe)
    average_roi = float(roi_series.mean()) if not roi_series.empty else 0.0
    active_months = calculate_active_months(strategy_dataframe)

    trades_per_month = len(strategy_dataframe) / active_months
    trades_per_year = (
        (len(roi_series) / active_months) * 12.0 if active_months > 0.0 else 0.0
    )
    expected_value_per_month = trades_per_month * average_roi
    max_concurrent, percentile_95, percentile_90 = calculate_concurrent_exposure(
        strategy_dataframe, strategy_active_trades
    )

    closed_win_rate = (
        metrics.calculate_win_rate(strategy_dataframe["realized_pnl"])
        if not strategy_dataframe.empty
        else 0.0
    )
    expectancy_dollar = (
        metrics.calculate_expectancy(strategy_dataframe["realized_pnl"])
        if not strategy_dataframe.empty
        else 0.0
    )
    sharpe_ratio = metrics.calculate_sharpe_ratio_from_roi(
        roi_series, trades_per_year=trades_per_year
    )
    win_rate, risk_reward_ratio, kelly_criterion = calculate_kelly_metrics(
        roi_series, strategy_active_trades
    )
    average_win_roi, average_loss_roi = calculate_win_loss_rois(strategy_dataframe)

    pnl = (
        float(strategy_dataframe["realized_pnl"].sum())
        if not strategy_dataframe.empty
        else 0.0
    )
    rate_of_return = (
        (pnl / initial_capital) * 100.0 if not strategy_dataframe.empty else 0.0
    )

    return {
        "id": name.lower().replace(" ", "-"),
        "name": name,
        "color": STRATEGY_COLORS.get(name, "#64748b"),
        "pnl": pnl,
        "open_pnl": open_pnl,
        "trades_count": len(strategy_dataframe),
        "metrics": {
            "trades": len(strategy_dataframe),
            "active_positions": len(strategy_active_trades),
            "closed_win_rate": closed_win_rate,
            "win_count": len(strategy_dataframe[strategy_dataframe["realized_pnl"] > 0])
            if not strategy_dataframe.empty
            else 0,
            "loss_count": len(
                strategy_dataframe[strategy_dataframe["realized_pnl"] < 0]
            )
            if not strategy_dataframe.empty
            else 0,
            "avg_win": average_win_roi,
            "avg_loss": average_loss_roi,
            "profit_factor": metrics.calculate_profit_factor(
                strategy_dataframe["realized_pnl"]
            )
            if not strategy_dataframe.empty
            else 0.0,
            "expectancy_dollar": expectancy_dollar,
            "ror": f"{rate_of_return:.2f}%",
            "max_concurrent": max_concurrent,
            "percentile_95": percentile_95,
            "percentile_90": percentile_90,
            "avg_roi": f"{average_roi * 100.0:.2f}%",
            "sharpe": sharpe_ratio,
            "win_rate": win_rate,
            "risk_reward_ratio": risk_reward_ratio,
            "kelly_criterion": kelly_criterion,
            "trades_per_month": trades_per_month,
            "ev_per_trade_roi": average_roi,
            "ev_per_month": expected_value_per_month,
        },
    }


def _calculate_monthly_evm(
    dataframe: pd.DataFrame, today: pd.Timestamp
) -> dict[str, object]:
    """Generates monthly cumulative EV/M allocation time series."""
    start_date = pd.Timestamp(year=today.year, month=1, day=1)
    date_range = pd.date_range(start=start_date, end=today, freq="MS")
    labels = [f"{GERMAN_MONTH_NAMES[m.month]} {m.year}" for m in date_range]
    allocations: dict[str, list[float]] = {name: [] for name in STRATEGY_GROUPS}

    for month_start in date_range:
        month_end = month_start + pd.offsets.MonthEnd(0)
        slice_end = (
            today
            if month_start.year == today.year and month_start.month == today.month
            else month_end
        )
        slice_dataframe = (
            dataframe[dataframe["exit_date_dt"] <= slice_end]
            if not dataframe.empty
            else pd.DataFrame()
        )
        month_allocations = calculate_evm_allocations(slice_dataframe, STRATEGY_GROUPS)
        for name in STRATEGY_GROUPS:
            allocations[name].append(month_allocations[name])

    return {"months": labels, "allocations": allocations}


def _calculate_monthly_mv(
    dataframe: pd.DataFrame, today: pd.Timestamp
) -> dict[str, object]:
    """Generates monthly cumulative Max-Sharpe and Risk-Parity allocation time series."""
    start_date = pd.Timestamp(year=today.year, month=1, day=1)
    date_range = pd.date_range(start=start_date, end=today, freq="MS")
    labels = [f"{GERMAN_MONTH_NAMES[m.month]} {m.year}" for m in date_range]
    max_sharpe_allocations: dict[str, list[float]] = {
        name: [] for name in STRATEGY_GROUPS
    }
    risk_parity_allocations: dict[str, list[float]] = {
        name: [] for name in STRATEGY_GROUPS
    }

    for month_start in date_range:
        month_end = month_start + pd.offsets.MonthEnd(0)
        slice_end = (
            today
            if month_start.year == today.year and month_start.month == today.month
            else month_end
        )
        slice_dataframe = (
            dataframe[dataframe["exit_date_dt"] <= slice_end]
            if not dataframe.empty
            else pd.DataFrame()
        )
        max_sharpe = calculate_mean_variance_allocations(
            slice_dataframe, STRATEGY_GROUPS, model_type="max_sharpe"
        )
        risk_parity = calculate_mean_variance_allocations(
            slice_dataframe, STRATEGY_GROUPS, model_type="risk_parity"
        )
        for name in STRATEGY_GROUPS:
            max_sharpe_allocations[name].append(max_sharpe[name])
            risk_parity_allocations[name].append(risk_parity[name])

    return {
        "months": labels,
        "max_sharpe": max_sharpe_allocations,
        "risk_parity": risk_parity_allocations,
    }


def _build_weekly_pnl_data(
    dataframe: pd.DataFrame,
    today: pd.Timestamp,
    lookback_months: int | None = None,
) -> dict[str, object]:
    """Builds non-cumulative weekly realized PnL series for Plotly charts."""
    if lookback_months is not None and lookback_months > 0:
        start_date = (today - pd.DateOffset(months=lookback_months)).normalize()
    else:
        start_date = pd.Timestamp(year=today.year, month=1, day=1)

    days_until_saturday = (5 - today.weekday()) % 7
    week_saturday = today.normalize() + pd.Timedelta(days=days_until_saturday)
    date_range = pd.date_range(start=start_date, end=week_saturday, freq="W-SAT")
    dates_formatted = [date_val.strftime("%Y-%m-%d") for date_val in date_range]
    week_labels = [
        f"{date_val.strftime('%d.%m.%Y')} · KW {date_val.isocalendar().week}"
        for date_val in date_range
    ]

    date_range_label = (
        f"{start_date.strftime('%d.%m.%Y')} – {today.strftime('%d.%m.%Y')}"
    )

    chart_dataframe = (
        dataframe[dataframe["exit_date_dt"] >= start_date].copy()
        if not dataframe.empty
        else pd.DataFrame()
    )
    if chart_dataframe.empty:
        return {
            "dates": dates_formatted,
            "week_labels": week_labels,
            "date_range_label": date_range_label,
            "aggregate": [0.0] * len(date_range),
            "strategies": {name: [0.0] * len(date_range) for name in STRATEGY_GROUPS},
        }

    aggregate_pnl = (
        chart_dataframe.set_index("exit_date_dt")["realized_pnl"]
        .resample("W-SAT")
        .sum()
        .reindex(date_range, fill_value=0.0)
        .fillna(0.0)
    )

    resolved_strategies = resolve_strategy_series(chart_dataframe["strategy"])
    pnl_strategies: dict[str, list[float]] = {}

    for name, filters in STRATEGY_GROUPS.items():
        strategy_trades = chart_dataframe[resolved_strategies.isin(filters)]
        if strategy_trades.empty:
            pnl_strategies[name] = [0.0] * len(date_range)
            continue

        strategy_resampled = (
            strategy_trades.set_index("exit_date_dt")["realized_pnl"]
            .resample("W-SAT")
            .sum()
        )
        pnl_strategies[name] = (
            strategy_resampled.reindex(date_range, fill_value=0.0).fillna(0.0).tolist()
        )

    return {
        "dates": dates_formatted,
        "week_labels": week_labels,
        "date_range_label": date_range_label,
        "aggregate": aggregate_pnl.tolist(),
        "strategies": pnl_strategies,
    }


@views_bp.route("/analytics/monthly-matrix", methods=["GET"])
@views_bp.route("/analytics/monthlymatrix", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("year"))
def view_analytics_monthly_matrix() -> str:
    """Displays the Desktop-optimized Monthly Performance Matrix view."""
    service = _get_trade_view_service()
    current_year = get_current_us_trading_date().year
    selected_year = parse_clamped_int_param("year", current_year)

    available_years = [2024, 2025, 2026]
    if selected_year not in available_years:
        available_years.append(selected_year)
        available_years.sort()

    month_names = [
        "Jan",
        "Feb",
        "Mär",
        "Apr",
        "Mai",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Okt",
        "Nov",
        "Dez",
    ]

    closed_trades = service.get_trades(
        status=TradeStatus.CLOSED,
        exclude_exit_reasons=[ExitReason.EXPIRED, ExitReason.INVALIDATED],
    )
    active_trades = service.get_trades(status=TradeStatus.ACTIVE)
    closed_trades = _filter_non_croc_trades(closed_trades, service)
    active_trades = _filter_non_croc_trades(active_trades, service)
    dataframe = _prepare_closed_trades_dataframe(closed_trades)

    matrix_rows, portfolio_row, portfolio_models_rows = calculate_monthly_matrix_data(
        dataframe, selected_year, STRATEGY_GROUPS
    )
    benchmark_rows = _fetch_benchmark_rows(service.market_repository, selected_year)

    unlevered_models = [
        model
        for model in portfolio_models_rows
        if str(model.get("key", "")) != "active_vol_20"
    ]
    best_model = (
        max(unlevered_models, key=lambda m: float(str(m.get("gesamt", 0.0))))
        if unlevered_models
        else {
            "key": "standard",
            "name": "Standard (Equal Weight)",
            "gesamt": 0.0,
            "weights": {name: 1.0 / len(STRATEGY_GROUPS) for name in STRATEGY_GROUPS},
        }
    )

    active_matrix_names = {row["name"] for row in matrix_rows}
    allocation_groups = {
        name: filters
        for name, filters in STRATEGY_GROUPS.items()
        if name in active_matrix_names
    } or STRATEGY_GROUPS

    recommendation_context = AllocationRecommendationContext(
        model_key=str(best_model.get("key", "standard")),
        model_name=str(best_model.get("name", "Standard (Equal Weight)")),
        ytd_return_pct=float(str(best_model.get("gesamt", 0.0))),
        weights=cast(dict[str, float], best_model.get("weights", {})),
    )
    allocation_recommendation = calculate_allocation_recommendation(
        context=recommendation_context,
        dataframe=dataframe,
        active_trades=cast(list[dict[str, Any]], active_trades),
        strategy_groups=allocation_groups,
    )

    return render_template(
        "analytics_monthly_matrix.html",
        selected_year=selected_year,
        available_years=available_years,
        months=month_names,
        matrix_rows=matrix_rows,
        portfolio_row=portfolio_row,
        portfolio_models_rows=portfolio_models_rows,
        benchmark_rows=benchmark_rows,
        allocation_recommendation=allocation_recommendation,
        active_page="analytics",
        active_subpage="monthly_matrix",
    )


def _fetch_benchmark_rows(
    market_repository: MarketRepository, selected_year: int
) -> list[MonthlyMatrixRow]:
    """Fetches benchmark performance series for SPY and QQQ."""
    benchmark_symbols = [("SPY (S&P 500)", "SPY"), ("QQQ (Nasdaq 100)", "QQQ")]
    return [
        _fetch_single_benchmark(market_repository, symbol, label, selected_year)
        for label, symbol in benchmark_symbols
    ]


def _fetch_single_benchmark(
    market_repository: MarketRepository, symbol: str, label: str, selected_year: int
) -> MonthlyMatrixRow:
    """Fetches and calculates monthly returns for a single benchmark index."""
    try:
        benchmark_dataframe = market_repository.get_symbol_history_raw(
            symbol, start_date=f"{selected_year - 1}-12-20"
        )
    except Exception as fetch_error:
        logger.warning(
            "Failed to fetch historical benchmark data for %s (%d): %s",
            symbol,
            selected_year,
            fetch_error,
        )
        benchmark_dataframe = pd.DataFrame()

    return calculate_benchmark_monthly_returns(
        benchmark_dataframe, label, selected_year
    )


def _build_active_vol_sizing_data(
    dataframe: pd.DataFrame,
    market_repository: MarketRepository,
    initial_capital: float,
) -> ActiveVolSizingDashboardData:
    """Loads daily market prices for MTM reconstruction and delegates sizing logic."""
    if dataframe.empty or "symbol" not in dataframe.columns:
        return calculate_active_vol_sizing_dashboard(
            dataframe, price_history=None, initial_capital=initial_capital
        )

    symbols = sorted(
        {str(symbol) for symbol in dataframe["symbol"].dropna().unique() if symbol}
    )
    price_history = pd.DataFrame()
    if symbols:
        entry_dates = pd.to_datetime(dataframe["entry_date"], errors="coerce").dropna()
        start_str = (
            (entry_dates.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            if not entry_dates.empty
            else "2020-01-01"
        )
        try:
            price_history = market_repository.get_batch_history_raw(
                symbols=symbols, start_date=start_str
            )
        except Exception as fetch_error:
            logger.warning(
                "Failed to load market history for Active-Vol sizing MTM: %s",
                fetch_error,
            )

    return calculate_active_vol_sizing_dashboard(
        dataframe, price_history=price_history, initial_capital=initial_capital
    )
