"""Public thin facade re-exporting decomposed Reality Check domain modules.

Preserves 100% backwards compatibility for all callers importing from
``app.services.trade_manager.reality_check`` while delegating implementation to
strictly typed submodules under ``app.services.trade_manager.reality_check_core``.
"""

from .reality_check_core.matching import (
    match_active_positions,
    match_closed_history,
)
from .reality_check_core.metrics import (
    ACCOUNT_CREDIT_INTEREST_CATEGORIES,
    ACCOUNT_MARGIN_CATEGORIES,
    ACCOUNT_MARKET_DATA_CATEGORIES,
    TRADE_BORROW_CATEGORIES,
    TRADE_COMMISSION_CATEGORIES,
    TRADE_DIVIDEND_CATEGORIES,
    compute_broker_cost_breakdown,
    compute_dual_equity_curve,
    compute_reality_check_summary,
)
from .reality_check_core.models import (
    DEFAULT_MONEY_QUANTUM,
    FUTURES_STRATEGY_MAP,
    MAX_MATCH_DRIFT_DAYS,
    MIN_PARTS_FOR_STRATEGY_EXTRACTION,
    STRATEGY_DISPLAY_MAP,
    BrokerCostBreakdown,
    CashLedgerCategorySummary,
    EquityPoint,
    HistoryRealityCheck,
    PositionRealityCheck,
    RealityCheckSummary,
    RecordMapping,
    cast_executions,
    check_timing_drift,
    extract_strategy_from_trade_group_id,
    is_future_strategy,
    matches_strategy_filter,
    parse_trade_id_from_trade_group_id,
    resolve_strategy_meta,
    to_decimal,
)

__all__ = [
    "ACCOUNT_CREDIT_INTEREST_CATEGORIES",
    "ACCOUNT_MARGIN_CATEGORIES",
    "ACCOUNT_MARKET_DATA_CATEGORIES",
    "DEFAULT_MONEY_QUANTUM",
    "FUTURES_STRATEGY_MAP",
    "MAX_MATCH_DRIFT_DAYS",
    "MIN_PARTS_FOR_STRATEGY_EXTRACTION",
    "STRATEGY_DISPLAY_MAP",
    "TRADE_BORROW_CATEGORIES",
    "TRADE_COMMISSION_CATEGORIES",
    "TRADE_DIVIDEND_CATEGORIES",
    "BrokerCostBreakdown",
    "CashLedgerCategorySummary",
    "EquityPoint",
    "HistoryRealityCheck",
    "PositionRealityCheck",
    "RealityCheckSummary",
    "RecordMapping",
    "cast_executions",
    "check_timing_drift",
    "compute_broker_cost_breakdown",
    "compute_dual_equity_curve",
    "compute_reality_check_summary",
    "extract_strategy_from_trade_group_id",
    "is_future_strategy",
    "match_active_positions",
    "match_closed_history",
    "matches_strategy_filter",
    "parse_trade_id_from_trade_group_id",
    "resolve_strategy_meta",
    "to_decimal",
]
