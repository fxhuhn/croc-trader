"""Public facade re-exporting decomposed portfolio analytics modules.

Preserves backwards compatibility for all callers importing from
``app.tools.portfolio_analytics`` while delegating implementation to
strictly typed submodules under ``app.tools.analytics``.
"""

from .analytics.active_vol_sizing import (
    ActiveVolScenarioKpis,
    ActiveVolSizingDashboardData,
    ActiveVolStrategyRow,
    ExcludedStrategyRow,
    calculate_active_vol_group_allocations,
    calculate_active_vol_sizing_dashboard,
)
from .analytics.allocations import (
    calculate_evm_allocations,
    calculate_mean_variance_allocations,
    calculate_win_loss_rois,
    extract_calendar_daily_returns,
)
from .analytics.models import (
    CALC_EPSILON,
    GERMAN_MONTH_NAMES,
    MIN_SERIES_LEN,
    SATURDAY_DAY_OF_WEEK,
    MonthlyDrawdownData,
    MonthlyMatrixRow,
    MonthlyTrendData,
    PortfolioModelMatrixRow,
    StrategyGroups,
    TradeMapping,
    _calculate_concurrency_percentiles,
    _collect_trade_events,
    calculate_active_months,
    calculate_concurrent_exposure,
    calculate_unweighted_monthly_pct,
    extract_roi_series,
    resolve_strategy_name,
    resolve_strategy_series,
)
from .analytics.monthly import (
    calculate_benchmark_monthly_returns,
    calculate_monthly_drawdown_max_intramonth,
    calculate_monthly_matrix_data,
    calculate_monthly_trend_data,
    calculate_rolling_3m_metrics,
)
from .analytics.mtm_returns import (
    build_group_daily_mtm_returns,
    compound_daily_returns_pct,
    pivot_raw_price_history,
)

__all__ = [
    "CALC_EPSILON",
    "GERMAN_MONTH_NAMES",
    "MIN_SERIES_LEN",
    "SATURDAY_DAY_OF_WEEK",
    "ActiveVolScenarioKpis",
    "ActiveVolSizingDashboardData",
    "ActiveVolStrategyRow",
    "ExcludedStrategyRow",
    "MonthlyDrawdownData",
    "MonthlyMatrixRow",
    "MonthlyTrendData",
    "PortfolioModelMatrixRow",
    "StrategyGroups",
    "TradeMapping",
    "_calculate_concurrency_percentiles",
    "_collect_trade_events",
    "build_group_daily_mtm_returns",
    "calculate_active_months",
    "calculate_active_vol_group_allocations",
    "calculate_active_vol_sizing_dashboard",
    "calculate_benchmark_monthly_returns",
    "calculate_concurrent_exposure",
    "calculate_evm_allocations",
    "calculate_mean_variance_allocations",
    "calculate_monthly_drawdown_max_intramonth",
    "calculate_monthly_matrix_data",
    "calculate_monthly_trend_data",
    "calculate_rolling_3m_metrics",
    "calculate_unweighted_monthly_pct",
    "calculate_win_loss_rois",
    "compound_daily_returns_pct",
    "extract_calendar_daily_returns",
    "extract_roi_series",
    "pivot_raw_price_history",
    "resolve_strategy_name",
    "resolve_strategy_series",
]
