import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

import numpy as np
import pandas as pd
from flask import render_template

from ...config import settings
from ...const import (
    ExitReason,
    Strategies,
    get_strategy_bg_color_map,
    get_strategy_groups,
    get_strategy_hex_colors,
    get_strategy_variant_display_name,
)
from ...database.repositories.market import MarketRepository
from ...services.trade_manager.view_service import TradeViewService
from ...tools import metrics
from ...tools.analytics.active_vol_sizing import resolve_sizing_reference_capital
from ...tools.analytics.monthly import (
    MtmAnalyticsOptions,
    calculate_monthly_matrix_data_with_options,
)
from ...tools.analytics.mtm_returns import STRATEGY_MAX_SLOTS
from ...tools.portfolio_analytics import (
    GERMAN_MONTH_NAMES,
    ActiveVolSizingDashboardData,
    MonthlyMatrixRow,
    build_group_daily_mtm_returns,
    calculate_active_vol_sizing_dashboard,
    calculate_benchmark_monthly_returns,
    calculate_concurrent_exposure,
    calculate_monthly_drawdown_max_intramonth,
    calculate_monthly_trend_data,
    calculate_rolling_3m_metrics,
    calculate_win_loss_rois,
    extract_roi_series,
    pivot_raw_price_history,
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

STRATEGY_BG_COLORS: dict[str, str] = {
    **get_strategy_bg_color_map(),
    get_strategy_variant_display_name(Strategies.TurnOverTiming_05): "bg-amber-400",
    get_strategy_variant_display_name(Strategies.TurnOverTiming_10): "bg-amber-600",
}


@dataclass(frozen=True)
class _StrategyDashboardContext:
    """Bundled inputs for building per-strategy analytics items."""

    dataframe: pd.DataFrame
    active_trades: Sequence[TradeData | dict[str, object]]
    service: TradeViewService
    initial_capital: float
    as_of_date: pd.Timestamp | None = None
    precomputed_price_pivot: pd.DataFrame | None = None
    slot_caps: Mapping[str, float] | None = None


def _resolve_configured_slot_caps() -> tuple[dict[Strategies, int], dict[str, float]]:
    """Reads per-strategy max_slots from settings.yaml with fallback to defaults."""
    portfolio_config = settings.app.portfolio
    configured_max_slots: dict[Strategies, int] = {
        strategy_enum: portfolio_config.get_max_slots(
            strategy_enum.value, default=default_slots
        )
        for strategy_enum, default_slots in STRATEGY_MAX_SLOTS.items()
    }
    slot_caps: dict[str, float] = {
        strategy_enum.value: float(slots)
        for strategy_enum, slots in configured_max_slots.items()
    }
    slot_caps[Strategies.TurnOverTiming.value] = float(
        portfolio_config.get_max_slots(Strategies.TurnOverTiming.value, default=5)
    )
    return configured_max_slots, slot_caps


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
    price_history = _load_mtm_price_history(dataframe, service.market_repository)
    precomputed_price_pivot = pivot_raw_price_history(price_history)
    configured_max_slots, slot_caps = _resolve_configured_slot_caps()
    mtm_options = MtmAnalyticsOptions(
        precomputed_price_pivot=precomputed_price_pivot,
        slot_caps=slot_caps,
        configured_max_slots=configured_max_slots,
    )

    initial_capital = DEFAULT_INITIAL_CAPITAL
    summary = _calculate_summary_metrics(
        dataframe,
        initial_capital,
        today,
        mtm_options=mtm_options,
    )
    rolling_3m = calculate_rolling_3m_metrics(
        dataframe,
        initial_capital,
        today,
        strategy_groups=STRATEGY_GROUPS,
        mtm_options=mtm_options,
    )

    dashboard_context = _StrategyDashboardContext(
        dataframe=dataframe,
        active_trades=active_trades,
        service=service,
        initial_capital=initial_capital,
        as_of_date=today,
        precomputed_price_pivot=precomputed_price_pivot,
        slot_caps=slot_caps,
    )
    strategies_data = _build_strategies_dashboard_for_context(dashboard_context)
    strategy_breakdown = _build_strategy_breakdown_for_context(
        strategies_data, dashboard_context
    )
    monthly_trend = calculate_monthly_trend_data(dataframe, STRATEGY_GROUPS, today)
    monthly_drawdown = calculate_monthly_drawdown_max_intramonth(
        dataframe, initial_capital, today
    )
    sizing_reference_capital = _resolve_sizing_reference_capital(service)
    active_vol_sizing = _build_active_vol_sizing_data(
        dataframe,
        service.market_repository,
        sizing_reference_capital,
        mtm_options=mtm_options,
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
        active_vol_sizing=active_vol_sizing,
        strategy_colors=STRATEGY_BG_COLORS,
        strategy_hex_colors=STRATEGY_COLORS,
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
        active_vol_sizing=calculate_active_vol_sizing_dashboard(
            pd.DataFrame(), initial_capital=DEFAULT_INITIAL_CAPITAL
        ),
        strategy_colors=STRATEGY_BG_COLORS,
        strategy_hex_colors=STRATEGY_COLORS,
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
        dataframe["exit_date_dt"] = exit_dates.dt.tz_localize(None).dt.normalize()
    else:
        dataframe["exit_date_dt"] = exit_dates.dt.normalize()
    return dataframe.sort_values("exit_date_dt")


def _calculate_summary_metrics(
    dataframe: pd.DataFrame,
    initial_capital: float,
    as_of_date: pd.Timestamp | None = None,
    *,
    mtm_options: MtmAnalyticsOptions | None = None,
) -> dict[str, object]:
    """Calculates top-level summary metrics scoped to YTD on daily Gross MTM returns."""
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
    resolved_options = mtm_options if mtm_options is not None else MtmAnalyticsOptions()

    _, portfolio_row, _ = calculate_monthly_matrix_data_with_options(
        dataframe,
        current_date.year,
        STRATEGY_GROUPS,
        options=resolved_options,
        include_models=False,
    )
    return_ytd_pct = float(portfolio_row.get("gesamt", 0.0))

    daily_pnl = pnl_series.groupby(
        ytd_dataframe["exit_date_dt"].dt.normalize(), sort=True
    ).sum()
    cumulative_pnl = daily_pnl.cumsum()

    equity_curve = initial_capital + cumulative_pnl
    max_drawdown = metrics.calculate_max_drawdown(equity_curve, initial_capital)

    resolved_ytd = resolve_strategy_series(ytd_dataframe["strategy"])
    active_ytd_groups = {
        name: filters
        for name, filters in STRATEGY_GROUPS.items()
        if resolved_ytd.isin(filters).any()
    }
    group_daily = build_group_daily_mtm_returns(
        dataframe,
        active_ytd_groups or STRATEGY_GROUPS,
        precomputed_price_pivot=resolved_options.precomputed_price_pivot,
        include_costs=False,
        slot_caps=resolved_options.slot_caps,
    )
    if group_daily.empty:
        portfolio_ytd_daily = pd.Series(dtype=float)
    else:
        in_ytd_dates = group_daily.index[
            (group_daily.index >= start_of_year) & (group_daily.index <= current_date)
        ]
        ytd_calendar = (
            pd.bdate_range(start_of_year, current_date)
            .union(in_ytd_dates)
            .sort_values()
        )
        portfolio_ytd_daily = group_daily.reindex(ytd_calendar, fill_value=0.0).mean(
            axis=1
        )

    sharpe_ratio = metrics.calculate_daily_sharpe_ratio(portfolio_ytd_daily)
    sortino_ratio = metrics.calculate_daily_sortino_ratio(portfolio_ytd_daily)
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
    context: _StrategyDashboardContext,
    strategy_groups: dict[str, list[Strategies | str]],
) -> list[dict[str, object]]:
    """Computes raw per-strategy metric items for the given strategy groups."""
    dataframe = context.dataframe
    strategies_data: list[dict[str, object]] = []
    resolved_strategies = (
        resolve_strategy_series(dataframe["strategy"])
        if not dataframe.empty and "strategy" in dataframe.columns
        else pd.Series(dtype=object)
    )
    group_daily_returns = (
        build_group_daily_mtm_returns(
            dataframe,
            strategy_groups,
            precomputed_price_pivot=context.precomputed_price_pivot,
            include_costs=False,
            slot_caps=context.slot_caps,
        )
        if not dataframe.empty
        else pd.DataFrame()
    )

    for name, filters in strategy_groups.items():
        strategy_dataframe = (
            dataframe[resolved_strategies.isin(filters)]
            if not dataframe.empty
            else pd.DataFrame()
        )
        strategy_active_trades = [
            cast(dict[str, object], trade)
            for trade in context.active_trades
            if context.service.resolve_strategy(cast(dict[str, object], trade))
            in filters
            or trade.get("strategy") in filters
        ]
        if strategy_dataframe.empty and not strategy_active_trades:
            continue

        strategy_daily = (
            group_daily_returns[name]
            if not group_daily_returns.empty and name in group_daily_returns.columns
            else pd.Series(dtype=float)
        )
        item = _compute_strategy_item_for_context(
            name,
            strategy_dataframe,
            strategy_active_trades,
            context,
            strategy_daily,
        )
        strategies_data.append(item)

    return strategies_data


def _build_strategies_dashboard_for_context(
    context: _StrategyDashboardContext,
) -> list[dict[str, object]]:
    """Builds per-strategy performance metrics sorted by realized PnL."""
    strategies_data = _compute_strategy_items(context, STRATEGY_GROUPS)
    strategies_data.sort(key=lambda x: float(str(x.get("pnl", 0.0))), reverse=True)
    return strategies_data


def _build_strategies_dashboard(
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeData | dict[str, object]],
    service: TradeViewService,
    initial_capital: float,
    *,
    as_of_date: pd.Timestamp | None = None,
) -> list[dict[str, object]]:
    """Builds per-strategy performance metrics sorted by realized PnL."""
    context = _StrategyDashboardContext(
        dataframe=dataframe,
        active_trades=active_trades,
        service=service,
        initial_capital=initial_capital,
        as_of_date=as_of_date,
    )
    return _build_strategies_dashboard_for_context(context)


def _build_strategy_breakdown_for_context(
    strategies_data: Sequence[dict[str, object]],
    context: _StrategyDashboardContext,
) -> list[dict[str, object]]:
    """Builds the Strategies breakdown by replacing combined Turnover with 0.5/1.0 variants."""
    non_turnover_items = [
        item for item in strategies_data if item.get("name") != TURNOVER_GROUP_NAME
    ]
    turnover_variant_items = _compute_strategy_items(
        context,
        TURNOVER_BREAKDOWN_GROUPS,
    )
    breakdown = [*non_turnover_items, *turnover_variant_items]
    breakdown.sort(key=lambda x: float(str(x.get("pnl", 0.0))), reverse=True)
    return breakdown


def _build_strategy_breakdown(
    strategies_data: Sequence[dict[str, object]],
    dataframe: pd.DataFrame,
    active_trades: Sequence[TradeData | dict[str, object]],
    service: TradeViewService,
    initial_capital: float,
) -> list[dict[str, object]]:
    """Builds the Strategies breakdown by replacing combined Turnover with 0.5/1.0 variants."""
    context = _StrategyDashboardContext(
        dataframe=dataframe,
        active_trades=active_trades,
        service=service,
        initial_capital=initial_capital,
        as_of_date=None,
    )
    return _build_strategy_breakdown_for_context(strategies_data, context)


@dataclass(frozen=True)
class _StrategyItemOptions:
    """Optional precomputed inputs for _compute_strategy_item."""

    strategy_daily_returns: pd.Series | None = None
    as_of_date: pd.Timestamp | None = None


def _compute_strategy_item_for_context(
    name: str,
    strategy_dataframe: pd.DataFrame,
    strategy_active_trades: Sequence[dict[str, object]],
    context: _StrategyDashboardContext,
    strategy_daily_returns: pd.Series,
) -> dict[str, object]:
    """Calculates all displayed metrics for a single strategy using precomputed MTM returns."""
    return _compute_strategy_item(
        name,
        strategy_dataframe,
        strategy_active_trades,
        context.initial_capital,
        options=_StrategyItemOptions(
            strategy_daily_returns=strategy_daily_returns,
            as_of_date=context.as_of_date,
        ),
    )


def _compute_strategy_item(
    name: str,
    strategy_dataframe: pd.DataFrame,
    strategy_active_trades: Sequence[dict[str, object]],
    initial_capital: float,
    *,
    options: _StrategyItemOptions | None = None,
) -> dict[str, object]:
    """Calculates all displayed metrics for a single strategy."""
    resolved_options = options if options is not None else _StrategyItemOptions()
    strategy_daily_returns = resolved_options.strategy_daily_returns
    as_of_date = resolved_options.as_of_date
    open_pnl = sum(
        float(str(trade.get("unrealized_pnl") or 0.0))
        for trade in strategy_active_trades
    )
    roi_series = extract_roi_series(strategy_dataframe)
    average_roi = float(roi_series.mean()) if not roi_series.empty else 0.0
    max_concurrent, percentile_95, percentile_90 = calculate_concurrent_exposure(
        strategy_dataframe, strategy_active_trades, as_of_date=as_of_date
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
    if strategy_daily_returns is None and not strategy_dataframe.empty:
        unique_strategies = [
            str(val) for val in strategy_dataframe["strategy"].dropna().unique()
        ]
        daily_frame = build_group_daily_mtm_returns(
            strategy_dataframe,
            {name: unique_strategies} if unique_strategies else {name: [name]},
            include_costs=False,
        )
        effective_daily = (
            daily_frame[name]
            if not daily_frame.empty and name in daily_frame.columns
            else pd.Series(dtype=float)
        )
    else:
        effective_daily = (
            strategy_daily_returns
            if strategy_daily_returns is not None
            else pd.Series(dtype=float)
        )
    sharpe_ratio = metrics.calculate_daily_sharpe_ratio(effective_daily)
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
        },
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

    available_years = sorted({*range(2024, max(2026, current_year) + 1), selected_year})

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
    closed_trades = _filter_non_croc_trades(closed_trades, service)
    dataframe = _prepare_closed_trades_dataframe(closed_trades)

    price_history = _load_mtm_price_history(dataframe, service.market_repository)
    configured_max_slots, slot_caps = _resolve_configured_slot_caps()
    matrix_options = MtmAnalyticsOptions(
        price_history=price_history,
        slot_caps=slot_caps,
        configured_max_slots=configured_max_slots,
    )
    matrix_rows, portfolio_row, portfolio_models_rows = (
        calculate_monthly_matrix_data_with_options(
            dataframe, selected_year, STRATEGY_GROUPS, options=matrix_options
        )
    )
    benchmark_rows = _fetch_benchmark_rows(service.market_repository, selected_year)

    return render_template(
        "analytics_monthly_matrix.html",
        selected_year=selected_year,
        available_years=available_years,
        months=month_names,
        matrix_rows=matrix_rows,
        portfolio_row=portfolio_row,
        portfolio_models_rows=portfolio_models_rows,
        benchmark_rows=benchmark_rows,
        strategy_color_pills=STRATEGY_BG_COLORS,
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


def _resolve_sizing_reference_capital(service: TradeViewService) -> float:
    """Fetches broker net_liquidation and rounds it up to the next 10,000 USD."""
    broker_repository = service.broker_repository
    if broker_repository is None:
        return DEFAULT_INITIAL_CAPITAL

    account_metrics = broker_repository.get_account_metrics()
    if not isinstance(account_metrics, Mapping) or hasattr(
        account_metrics, "_mock_return_value"
    ):
        return DEFAULT_INITIAL_CAPITAL

    raw_net_liquidation: object = account_metrics.get("net_liquidation")
    if not isinstance(raw_net_liquidation, Decimal | int | float):
        return DEFAULT_INITIAL_CAPITAL

    return resolve_sizing_reference_capital(
        raw_net_liquidation, fallback_capital=DEFAULT_INITIAL_CAPITAL
    )


def _load_mtm_price_history(
    dataframe: pd.DataFrame,
    market_repository: MarketRepository,
) -> pd.DataFrame:
    """Loads daily market close history for all symbols present in dataframe."""
    if dataframe.empty or "symbol" not in dataframe.columns:
        return pd.DataFrame()

    symbols = sorted(
        {str(symbol) for symbol in dataframe["symbol"].dropna().unique() if symbol}
    )
    if not symbols:
        return pd.DataFrame()

    entry_dates = pd.to_datetime(dataframe["entry_date"], errors="coerce").dropna()
    start_str = (
        (entry_dates.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        if not entry_dates.empty
        else "2020-01-01"
    )
    try:
        return market_repository.get_batch_history_raw(
            symbols=symbols, start_date=start_str
        )
    except Exception as fetch_error:
        logger.warning(
            "Failed to load market history for Active-Vol sizing MTM: %s",
            fetch_error,
        )
        return pd.DataFrame()


def _build_active_vol_sizing_data(
    dataframe: pd.DataFrame,
    market_repository: MarketRepository,
    initial_capital: float,
    *,
    mtm_options: MtmAnalyticsOptions | None = None,
) -> ActiveVolSizingDashboardData:
    """Loads daily market prices for MTM reconstruction and delegates sizing logic."""
    if dataframe.empty or "symbol" not in dataframe.columns:
        return calculate_active_vol_sizing_dashboard(
            dataframe, price_history=None, initial_capital=initial_capital
        )

    resolved_options = mtm_options if mtm_options is not None else MtmAnalyticsOptions()
    price_input = (
        resolved_options.precomputed_price_pivot
        if resolved_options.precomputed_price_pivot is not None
        else _load_mtm_price_history(dataframe, market_repository)
    )

    configured_slot_budgets = {
        strategy_enum: float(settings.app.portfolio.get_budget(strategy_enum.value))
        for strategy_enum in STRATEGY_MAX_SLOTS
    }
    return calculate_active_vol_sizing_dashboard(
        dataframe,
        price_history=price_input,
        initial_capital=initial_capital,
        configured_slot_budgets=configured_slot_budgets,
        configured_max_slots=resolved_options.configured_max_slots,
    )
