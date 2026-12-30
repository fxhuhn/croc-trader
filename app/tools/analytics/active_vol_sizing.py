"""Pure functional-core calculations for 1/Active-Vol portfolio sizing.

Implements the simple, formula-based portfolio allocation model using
mark-to-market active-day volatility, probation capping for small samples,
single-strategy concentration limits, and exogenous overnight-gap stress tests.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from typing import TypedDict

import numpy as np
import pandas as pd

from ...const import (
    STRATEGY_REGISTRY,
    Strategies,
    get_strategy_variant_display_name,
    resolve_strategy_enum,
)
from .models import CALC_EPSILON, StrategyGroups
from .mtm_returns import (
    SHORT_STRATEGIES,
    STRATEGY_MAX_SLOTS,
    align_price_pivot,
    build_daily_mtm_and_exposure,
    build_trading_calendar,
    prepare_mtm_trade_records,
)

ANNUALIZATION_FACTOR: float = float(np.sqrt(252.0))
MIN_ACTIVE_TRADES_FOR_CORE: int = 15
MIN_STD_SAMPLE_SIZE: int = 2
MIN_EWMA_SAMPLE_SIZE: int = 5
EWMA_ACTIVE_VOL_HALFLIFE: int = 30
MAX_P90_EXPOSURE_LIMIT_PCT: float = 100.0
PROBATION_BASE_WEIGHT: float = 0.05
MAX_CORE_BASE_WEIGHT: float = 0.35
MIN_CORE_BASE_WEIGHT_CAP: float = 0.20
CORE_CAP_MULTIPLIER: float = 1.5
MIN_ACTIVE_VOL_FLOOR: float = 0.003
INDEX_GAP_SHOCK: float = 0.10
STOCK_GAP_SHOCK: float = 0.15
REG_T_MAINTENANCE_RATIO: float = 0.25
REG_T_SHORT_MAINTENANCE_RATIO: float = 0.30
SLOT_USD_ROUNDING_STEP: float = 100.0
REFERENCE_CAPITAL_ROUNDING_STEP: Decimal = Decimal("10000")
SCENARIO_FACTOR_15: float = 1.5
SCENARIO_FACTOR_18: float = 1.8
SCENARIO_FACTOR_20: float = 2.0

TURNOVER_FAMILY: tuple[Strategies, Strategies] = (
    Strategies.TurnOverTiming_05,
    Strategies.TurnOverTiming_10,
)

INDEX_CLUSTER_STRATEGIES: frozenset[Strategies] = frozenset(
    {
        Strategies.BounceBandit,
        Strategies.BridgeScout,
        Strategies.TGIM,
        Strategies.TwoPercent,
    }
)

EXCLUDED_STRATEGY_REASONS: dict[Strategies, str] = {
    Strategies.HoldTarget: "Deprecated / negativer Netto-Erwartungswert",
    Strategies.SplitTarget: "Deprecated / negativer Netto-Erwartungswert",
    Strategies.CrocSetup: "Deprecated",
}


@dataclass(frozen=True)
class _StrategySizingMetrics:
    """Aggregated per-strategy sizing statistics passed to row serialization."""

    base_weights: dict[Strategies, float]
    active_vols: dict[Strategies, float]
    active_days_map: dict[Strategies, int]
    trade_counts: dict[Strategies, int]


class ActiveVolStrategyRow(TypedDict):
    """Serialized sizing recommendation row for a single eligible strategy."""

    strategy_key: str
    display_name: str
    bg_color_class: str
    status: str
    is_probation: bool
    trade_count: int
    active_days: int
    active_vol_pct: float
    base_weight_pct: float
    max_slots: int
    budget_pct_15: float
    slot_budget_pct_15: float
    slot_budget_usd_15: float
    budget_pct_18: float
    slot_budget_pct_18: float
    slot_budget_usd_18: float
    budget_pct_20: float
    slot_budget_pct_20: float
    slot_budget_usd_20: float
    configured_slot_budget_usd: float | None


class ActiveVolScenarioKpis(TypedDict):
    """Portfolio-level MTM risk and exposure KPIs for one budget multiplier."""

    factor: float
    mtm_max_drawdown_pct: float
    exposure_p90_pct: float
    exposure_peak_pct: float
    gap_drawdown_pct: float
    gap_buffer_reg_t_pct: float
    p90_within_limit: bool


class ExcludedStrategyRow(TypedDict):
    """Summary entry for an excluded strategy shown in the collapsible footer."""

    display_name: str
    trade_count: int
    reason: str


class ActiveVolSizingDashboardData(TypedDict):
    """Complete payload for Section 7 of the Analytics Overview dashboard."""

    has_data: bool
    is_mtm: bool
    initial_capital: float
    effective_core_cap_pct: float
    strategies: list[ActiveVolStrategyRow]
    excluded: list[ExcludedStrategyRow]
    scenario_15: ActiveVolScenarioKpis
    scenario_18: ActiveVolScenarioKpis
    scenario_20: ActiveVolScenarioKpis


def resolve_sizing_reference_capital(
    net_liquidation: Decimal | float | int | None,
    *,
    fallback_capital: float = 100_000.0,
) -> float:
    """Rounds broker Net Liquidation up to the next 10,000 USD step for sizing budgets.

    Falls back to ``fallback_capital`` when no valid positive broker account equity
    is available.
    """
    if net_liquidation is None or isinstance(net_liquidation, bool):
        return fallback_capital
    try:
        equity = Decimal(str(net_liquidation))
    except InvalidOperation:
        return fallback_capital
    if not equity.is_finite() or equity <= Decimal("0"):
        return fallback_capital
    steps = (equity / REFERENCE_CAPITAL_ROUNDING_STEP).to_integral_value(
        rounding=ROUND_CEILING
    )
    return float(steps * REFERENCE_CAPITAL_ROUNDING_STEP)


def calculate_active_vol_sizing_dashboard(
    closed_trades_dataframe: pd.DataFrame,
    price_history: pd.DataFrame | None = None,
    initial_capital: float = 100_000.0,
    *,
    configured_slot_budgets: dict[Strategies, float] | None = None,
    configured_max_slots: Mapping[Strategies, int] | None = None,
) -> ActiveVolSizingDashboardData:
    """Computes the formula-based 1/Active-Vol sizing recommendation and MTM KPIs.

    Args:
        closed_trades_dataframe: DataFrame of closed trades with strategy, symbol,
            entry/exit dates, entry/exit prices, initial_size, and realized_pnl.
        price_history: Optional raw or pre-pivoted daily close price DataFrame
            for mark-to-market reconstruction.
        initial_capital: Reference account equity in USD for slot dollar budgets.
        configured_slot_budgets: Optional currently configured per-slot USD budgets.
        configured_max_slots: Optional per-strategy max slot counts from settings.yaml.

    Returns:
        Structured dictionary ready for Jinja template rendering.
    """
    if closed_trades_dataframe.empty:
        return _build_empty_dashboard(initial_capital)

    prepared = _prepare_trade_records(closed_trades_dataframe)
    if prepared.empty:
        return _build_empty_dashboard(initial_capital)

    effective_max_slots: dict[Strategies, int] = {
        **STRATEGY_MAX_SLOTS,
        **(dict(configured_max_slots) if configured_max_slots is not None else {}),
    }
    effective_slot_caps: dict[str, float] = {
        strategy.value: float(slots) for strategy, slots in effective_max_slots.items()
    }

    excluded_rows = _collect_excluded_strategies(prepared)
    eligible = prepared[prepared["strategy_enum"].isin(STRATEGY_MAX_SLOTS)].copy()
    if eligible.empty:
        empty_payload = _build_empty_dashboard(initial_capital)
        empty_payload["excluded"] = excluded_rows
        return empty_payload

    calendar = build_trading_calendar(eligible)
    price_pivot = align_price_pivot(price_history, calendar)
    is_mtm = not price_pivot.empty

    strategies_present = sorted(
        eligible["strategy_enum"].unique().tolist(), key=lambda item: item.value
    )
    daily_returns, overnight_exposure = build_daily_mtm_and_exposure(
        eligible,
        [item.value for item in strategies_present],
        calendar,
        price_pivot,
        slot_caps=effective_slot_caps,
    )
    strategies_present, turnover_excluded = _select_best_turnover_variant(
        eligible, strategies_present, daily_returns
    )
    if turnover_excluded is not None:
        excluded_rows.insert(0, turnover_excluded)

    sizing_metrics = _compute_active_vol_weights(
        eligible, strategies_present, daily_returns, overnight_exposure
    )

    strategy_rows = _build_strategy_rows(
        strategies_present,
        sizing_metrics,
        initial_capital=initial_capital,
        configured_slot_budgets=configured_slot_budgets,
        max_slots_by_strategy=effective_max_slots,
    )
    scenario_15 = _evaluate_scenario_kpis(
        strategies_present,
        daily_returns,
        overnight_exposure,
        sizing_metrics.base_weights,
        factor=SCENARIO_FACTOR_15,
    )
    scenario_18 = _evaluate_scenario_kpis(
        strategies_present,
        daily_returns,
        overnight_exposure,
        sizing_metrics.base_weights,
        factor=SCENARIO_FACTOR_18,
    )
    scenario_20 = _evaluate_scenario_kpis(
        strategies_present,
        daily_returns,
        overnight_exposure,
        sizing_metrics.base_weights,
        factor=SCENARIO_FACTOR_20,
    )

    core_count = sum(
        1
        for count in sizing_metrics.trade_counts.values()
        if count >= MIN_ACTIVE_TRADES_FOR_CORE
    )
    effective_core_cap = _calculate_dynamic_core_cap(core_count)

    return {
        "has_data": True,
        "is_mtm": is_mtm,
        "initial_capital": initial_capital,
        "effective_core_cap_pct": effective_core_cap * 100.0,
        "strategies": strategy_rows,
        "excluded": excluded_rows,
        "scenario_15": scenario_15,
        "scenario_18": scenario_18,
        "scenario_20": scenario_20,
    }


def calculate_active_vol_group_allocations(
    closed_trades_dataframe: pd.DataFrame,
    strategy_groups: StrategyGroups,
    *,
    precomputed_price_pivot: pd.DataFrame | None = None,
    configured_max_slots: Mapping[Strategies, int] | None = None,
) -> dict[str, float]:
    """Computes normalized 1/Active-Vol weights mapped to UI strategy_groups keys.

    Used by the Monthly Matrix walk-forward portfolio model comparison table so
    1/Active-Vol can be evaluated side-by-side with Standard, EV/M, Max-Sharpe,
    and Risk Parity on the same strategy-group monthly return series.

    Args:
        closed_trades_dataframe: Historical closed trades up to the cutoff date.
        strategy_groups: Mapping of group display names to strategy enum filters.
        precomputed_price_pivot: Optional pre-pivoted daily close price matrix
            to avoid repeated pivot_table calls inside walk-forward loops.
        configured_max_slots: Optional per-strategy max slot counts from settings.yaml.

    Returns:
        Dictionary mapping every strategy group name to a weight summing to 1.0.
    """
    if not strategy_groups:
        return {}
    equal_fallback = dict.fromkeys(strategy_groups, 1.0 / len(strategy_groups))
    if closed_trades_dataframe.empty:
        return equal_fallback

    dashboard = calculate_active_vol_sizing_dashboard(
        closed_trades_dataframe,
        price_history=precomputed_price_pivot,
        configured_max_slots=configured_max_slots,
    )
    if not dashboard["has_data"]:
        return equal_fallback

    enum_to_group: dict[Strategies, str] = {}
    for group_name, filters in strategy_groups.items():
        for raw_filter in filters:
            resolved = resolve_strategy_enum(str(raw_filter))
            if resolved is not None:
                enum_to_group[resolved] = group_name

    group_weights: dict[str, float] = dict.fromkeys(strategy_groups, 0.0)
    for row in dashboard["strategies"]:
        resolved = resolve_strategy_enum(row["strategy_key"])
        if resolved is not None and resolved in enum_to_group:
            group_weights[enum_to_group[resolved]] += row["base_weight_pct"] / 100.0

    total = sum(group_weights.values())
    if total <= 0.0:
        return equal_fallback
    return {name: val / total for name, val in group_weights.items()}


def _build_empty_dashboard(initial_capital: float) -> ActiveVolSizingDashboardData:
    """Returns an empty fallback payload when no eligible trades exist."""
    return {
        "has_data": False,
        "is_mtm": False,
        "initial_capital": initial_capital,
        "effective_core_cap_pct": MAX_CORE_BASE_WEIGHT * 100.0,
        "strategies": [],
        "excluded": [],
        "scenario_15": _empty_scenario_kpis(SCENARIO_FACTOR_15),
        "scenario_18": _empty_scenario_kpis(SCENARIO_FACTOR_18),
        "scenario_20": _empty_scenario_kpis(SCENARIO_FACTOR_20),
    }


def _empty_scenario_kpis(factor: float) -> ActiveVolScenarioKpis:
    """Returns zeroed KPI metrics for a given budget multiplier."""
    return {
        "factor": factor,
        "mtm_max_drawdown_pct": 0.0,
        "exposure_p90_pct": 0.0,
        "exposure_peak_pct": 0.0,
        "gap_drawdown_pct": 0.0,
        "gap_buffer_reg_t_pct": 100.0,
        "p90_within_limit": True,
    }


def _prepare_trade_records(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Normalizes trade columns, dates, notionals, and net trade returns."""
    required_cols = (
        "strategy",
        "symbol",
        "entry_date",
        "exit_date",
        "entry_price",
        "initial_size",
        "realized_pnl",
    )
    if any(col not in dataframe.columns for col in required_cols):
        return pd.DataFrame()

    return prepare_mtm_trade_records(
        dataframe, include_costs=True, require_known_strategy=True
    )


def _collect_excluded_strategies(prepared: pd.DataFrame) -> list[ExcludedStrategyRow]:
    """Lists excluded strategies observed in trades plus 0-trade active strategies."""
    excluded_rows: list[ExcludedStrategyRow] = []
    counts_by_enum = prepared["strategy_enum"].value_counts().to_dict()

    for strategy_enum, reason in EXCLUDED_STRATEGY_REASONS.items():
        trade_count = int(counts_by_enum.get(strategy_enum, 0))
        if trade_count > 0:
            excluded_rows.append(
                {
                    "display_name": get_strategy_variant_display_name(strategy_enum),
                    "trade_count": trade_count,
                    "reason": reason,
                }
            )

    for strategy_enum, metadata in STRATEGY_REGISTRY.items():
        if not metadata.is_active_group:
            continue
        if strategy_enum in (
            Strategies.TurnOverTiming,
            Strategies.TurnOverTiming_05,
        ):
            continue
        if int(counts_by_enum.get(strategy_enum, 0)) == 0:
            excluded_rows.append(
                {
                    "display_name": get_strategy_variant_display_name(strategy_enum),
                    "trade_count": 0,
                    "reason": "Keine abgeschlossenen Trades (N = 0)",
                }
            )

    return excluded_rows


def _select_best_turnover_variant(
    eligible: pd.DataFrame,
    strategies: list[Strategies],
    daily_returns: pd.DataFrame,
) -> tuple[list[Strategies], ExcludedStrategyRow | None]:
    """Keeps the stronger Turnover variant by MTM Sharpe when both are active."""
    variant_a, variant_b = TURNOVER_FAMILY
    if variant_a not in strategies or variant_b not in strategies:
        return strategies, None

    sharpe_a = _compute_series_sharpe(daily_returns[variant_a.value].values)
    sharpe_b = _compute_series_sharpe(daily_returns[variant_b.value].values)
    winner, loser = (
        (variant_a, variant_b) if sharpe_a > sharpe_b else (variant_b, variant_a)
    )
    filtered = [item for item in strategies if item != loser]
    loser_count = int((eligible["strategy_enum"] == loser).sum())
    winner_label = get_strategy_variant_display_name(winner)
    excluded_entry: ExcludedStrategyRow = {
        "display_name": get_strategy_variant_display_name(loser),
        "trade_count": loser_count,
        "reason": f"Redundante Turnover-Variante (schwächerer MTM-Sharpe vs. {winner_label})",
    }
    return filtered, excluded_entry


def _compute_series_sharpe(returns: np.ndarray) -> float:
    """Computes annualized Sharpe ratio for variant comparison."""
    if len(returns) < MIN_STD_SAMPLE_SIZE:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= CALC_EPSILON:
        return 0.0
    return float(np.mean(returns)) / std * ANNUALIZATION_FACTOR


def _compute_active_vol_weights(
    eligible: pd.DataFrame,
    strategies: list[Strategies],
    daily_returns: pd.DataFrame,
    overnight_exposure: pd.DataFrame,
) -> _StrategySizingMetrics:
    """Calculates 1/Active-Vol weights with probation and single-strategy caps."""
    trade_counts: dict[Strategies, int] = {}
    active_days_map: dict[Strategies, int] = {}
    active_vols: dict[Strategies, float] = {}
    raw_scores: dict[Strategies, float] = {}

    for strategy_enum in strategies:
        col_name = strategy_enum.value
        count = int((eligible["strategy_enum"] == strategy_enum).sum())
        trade_counts[strategy_enum] = count

        returns_array = daily_returns[col_name].values
        exposure_array = overnight_exposure[col_name].values
        active_mask = (exposure_array > 0.0) | (returns_array != 0.0)
        active_count = int(active_mask.sum())
        active_days_map[strategy_enum] = active_count

        sample = (
            returns_array[active_mask]
            if active_count >= MIN_STD_SAMPLE_SIZE
            else returns_array
        )
        daily_vol = _estimate_active_daily_vol(sample)
        active_vols[strategy_enum] = daily_vol * ANNUALIZATION_FACTOR
        raw_scores[strategy_enum] = 1.0 / max(daily_vol, MIN_ACTIVE_VOL_FLOOR)

    weights = _allocate_with_probation_and_caps(strategies, trade_counts, raw_scores)
    return _StrategySizingMetrics(
        base_weights=weights,
        active_vols=active_vols,
        active_days_map=active_days_map,
        trade_counts=trade_counts,
    )


def _estimate_active_daily_vol(sample: np.ndarray) -> float:
    """Estimates daily volatility with EWMA recency weighting (HL=30 active days)."""
    if len(sample) < MIN_STD_SAMPLE_SIZE:
        return 0.0
    if len(sample) >= MIN_EWMA_SAMPLE_SIZE:
        ewma_std = float(
            pd.Series(sample)
            .ewm(halflife=EWMA_ACTIVE_VOL_HALFLIFE, min_periods=MIN_STD_SAMPLE_SIZE)
            .std()
            .iloc[-1]
        )
        if np.isfinite(ewma_std):
            return ewma_std
    return float(np.std(sample, ddof=1))


def _allocate_with_probation_and_caps(
    strategies: list[Strategies],
    trade_counts: dict[Strategies, int],
    raw_scores: dict[Strategies, float],
) -> dict[Strategies, float]:
    """Assigns fixed probation weights (N < 15) and capped inverse-vol core weights."""
    probation = [
        item for item in strategies if trade_counts[item] < MIN_ACTIVE_TRADES_FOR_CORE
    ]
    core = [
        item for item in strategies if trade_counts[item] >= MIN_ACTIVE_TRADES_FOR_CORE
    ]

    weights: dict[Strategies, float] = dict.fromkeys(strategies, 0.0)
    if not core:
        total_score = sum(raw_scores[item] for item in strategies) or 1.0
        for item in strategies:
            weights[item] = raw_scores[item] / total_score
        return weights

    max_prob_total = min(0.50, PROBATION_BASE_WEIGHT * len(probation))
    prob_each = (max_prob_total / len(probation)) if probation else 0.0
    for item in probation:
        weights[item] = prob_each

    remaining = max(1.0 - sum(weights.values()), 0.0)
    core_scores = np.array([raw_scores[item] for item in core], dtype=float)
    core_weights = core_scores / max(float(core_scores.sum()), 1e-12) * remaining
    dynamic_cap = _calculate_dynamic_core_cap(len(core))
    core_weights = _apply_upper_cap(core_weights, dynamic_cap)

    for item, weight_val in zip(core, core_weights, strict=True):
        weights[item] = float(weight_val)

    total_weight = sum(weights.values())
    if total_weight > 0.0:
        return {item: val / total_weight for item, val in weights.items()}
    return weights


def _calculate_dynamic_core_cap(core_count: int) -> float:
    """Computes dynamic single-strategy cap: clip(1.5 / M_core, 0.20, 0.35)."""
    if core_count <= 0:
        return MAX_CORE_BASE_WEIGHT
    return float(
        np.clip(
            CORE_CAP_MULTIPLIER / core_count,
            MIN_CORE_BASE_WEIGHT_CAP,
            MAX_CORE_BASE_WEIGHT,
        )
    )


def _apply_upper_cap(weights: np.ndarray, upper_cap: float) -> np.ndarray:
    """Redistributes weight exceeding upper_cap proportionally to uncapped entries."""
    capped = weights.copy()
    total_weight = float(capped.sum())
    if len(capped) > 0 and len(capped) * upper_cap < total_weight:
        return np.full(len(capped), total_weight / len(capped), dtype=float)
    pinned = np.zeros(len(capped), dtype=bool)
    for _ in range(len(capped) + 1):
        over = (~pinned) & (capped > upper_cap)
        if not np.any(over):
            break
        excess = float((capped[over] - upper_cap).sum())
        capped[over] = upper_cap
        pinned |= over
        free = ~pinned
        free_sum = float(capped[free].sum())
        if np.any(free) and free_sum > 0.0:
            capped[free] += excess * (capped[free] / free_sum)
    return capped


def _compute_budget_triple(
    base_weight: float,
    slots: int,
    initial_capital: float,
    factor: float,
) -> tuple[float, float, float]:
    """Calculates (budget_pct, slot_budget_pct, slot_budget_usd) for a scenario factor."""
    budget = base_weight * factor
    slot_fraction = budget / slots
    slot_usd = _round_up_to_100(initial_capital * slot_fraction)
    return budget * 100.0, slot_fraction * 100.0, slot_usd


def _round_up_to_100(amount: float) -> float:
    """Rounds a positive dollar slot budget up to the next multiple of 100 USD."""
    if amount <= 0.0:
        return 0.0
    return float(
        math.ceil((amount - 1e-9) / SLOT_USD_ROUNDING_STEP) * SLOT_USD_ROUNDING_STEP
    )


def _build_strategy_rows(
    strategies: list[Strategies],
    sizing_metrics: _StrategySizingMetrics,
    *,
    initial_capital: float,
    configured_slot_budgets: dict[Strategies, float] | None = None,
    max_slots_by_strategy: Mapping[Strategies, int] | None = None,
) -> list[ActiveVolStrategyRow]:
    """Formats sorted strategy sizing rows for UI rendering."""
    ordered = sorted(
        strategies,
        key=lambda item: (
            sizing_metrics.trade_counts[item] < MIN_ACTIVE_TRADES_FOR_CORE,
            -sizing_metrics.base_weights[item],
            item.value,
        ),
    )
    slot_lookup = (
        max_slots_by_strategy
        if max_slots_by_strategy is not None
        else STRATEGY_MAX_SLOTS
    )
    rows: list[ActiveVolStrategyRow] = []
    for strategy_enum in ordered:
        base_weight = sizing_metrics.base_weights[strategy_enum]
        slots = slot_lookup.get(strategy_enum, 1)
        is_probation = (
            sizing_metrics.trade_counts[strategy_enum] < MIN_ACTIVE_TRADES_FOR_CORE
        )
        metadata = STRATEGY_REGISTRY.get(strategy_enum)
        bg_color = metadata.bg_color_class if metadata is not None else "bg-slate-500"

        budget_pct_15, slot_pct_15, slot_usd_15 = _compute_budget_triple(
            base_weight, slots, initial_capital, SCENARIO_FACTOR_15
        )
        budget_pct_18, slot_pct_18, slot_usd_18 = _compute_budget_triple(
            base_weight, slots, initial_capital, SCENARIO_FACTOR_18
        )
        budget_pct_20, slot_pct_20, slot_usd_20 = _compute_budget_triple(
            base_weight, slots, initial_capital, SCENARIO_FACTOR_20
        )

        raw_configured = (
            configured_slot_budgets.get(strategy_enum)
            if configured_slot_budgets is not None
            else None
        )
        configured_usd = (
            float(raw_configured)
            if raw_configured is not None and raw_configured > 0.0
            else None
        )

        rows.append(
            {
                "strategy_key": strategy_enum.value,
                "display_name": get_strategy_variant_display_name(strategy_enum),
                "bg_color_class": bg_color,
                "status": "Bewährung" if is_probation else "Aktiv",
                "is_probation": is_probation,
                "trade_count": sizing_metrics.trade_counts[strategy_enum],
                "active_days": sizing_metrics.active_days_map[strategy_enum],
                "active_vol_pct": sizing_metrics.active_vols[strategy_enum] * 100.0,
                "base_weight_pct": base_weight * 100.0,
                "max_slots": slots,
                "budget_pct_15": budget_pct_15,
                "slot_budget_pct_15": slot_pct_15,
                "slot_budget_usd_15": slot_usd_15,
                "budget_pct_18": budget_pct_18,
                "slot_budget_pct_18": slot_pct_18,
                "slot_budget_usd_18": slot_usd_18,
                "budget_pct_20": budget_pct_20,
                "slot_budget_pct_20": slot_pct_20,
                "slot_budget_usd_20": slot_usd_20,
                "configured_slot_budget_usd": configured_usd,
            }
        )
    return rows


def _compute_reg_t_gap_stress(
    strategies: list[Strategies],
    exposure_matrix: np.ndarray,
) -> tuple[float, float]:
    """Computes worst adverse gap drawdown and minimum Reg-T buffer across all days."""
    if exposure_matrix.size == 0 or exposure_matrix.shape[0] == 0:
        return 0.0, 100.0

    shock_vector = np.array(
        [
            INDEX_GAP_SHOCK if item in INDEX_CLUSTER_STRATEGIES else STOCK_GAP_SHOCK
            for item in strategies
        ],
        dtype=float,
    )
    short_mask = np.array([item in SHORT_STRATEGIES for item in strategies], dtype=bool)
    long_mask = ~short_mask

    long_exposure = exposure_matrix[:, long_mask]
    short_exposure = exposure_matrix[:, short_mask]

    long_gap_losses = long_exposure @ shock_vector[long_mask]
    short_gap_losses = short_exposure @ shock_vector[short_mask]
    total_gap_losses = long_gap_losses + short_gap_losses

    long_market_value_after = np.maximum(
        long_exposure.sum(axis=1) - long_gap_losses, 0.0
    )
    short_market_value_after = short_exposure.sum(axis=1) + short_gap_losses
    maintenance_requirement = (
        REG_T_MAINTENANCE_RATIO * long_market_value_after
        + REG_T_SHORT_MAINTENANCE_RATIO * short_market_value_after
    )
    reg_t_buffers = (1.0 - total_gap_losses) - maintenance_requirement

    worst_gap_drawdown_pct = -float(np.max(total_gap_losses)) * 100.0
    min_reg_t_buffer_pct = float(np.min(reg_t_buffers)) * 100.0
    return worst_gap_drawdown_pct, min_reg_t_buffer_pct


def _evaluate_scenario_kpis(
    strategies: list[Strategies],
    daily_returns: pd.DataFrame,
    overnight_exposure: pd.DataFrame,
    base_weights: dict[Strategies, float],
    *,
    factor: float,
) -> ActiveVolScenarioKpis:
    """Calculates portfolio MTM Max DD, exposure percentiles, and Reg-T gap buffer."""
    columns = [item.value for item in strategies]
    weight_vector = np.array([base_weights[item] * factor for item in strategies])

    portfolio_returns = daily_returns[columns].values @ weight_vector
    equity_curve = np.concatenate(
        ([1.0], np.cumprod(np.maximum(0.0, 1.0 + portfolio_returns)))
    )
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = np.where(running_peak > 0.0, (equity_curve / running_peak) - 1.0, 0.0)
    max_drawdown_pct = float(np.min(drawdowns)) * 100.0 if len(drawdowns) > 0 else 0.0

    exposure_matrix = overnight_exposure[columns].values * weight_vector[None, :]
    total_exposure = exposure_matrix.sum(axis=1)
    p90_exposure = (
        float(np.quantile(total_exposure, 0.90)) if len(total_exposure) else 0.0
    )
    peak_exposure = float(np.max(total_exposure)) if len(total_exposure) else 0.0
    gap_drawdown_pct, gap_buffer_reg_t_pct = _compute_reg_t_gap_stress(
        strategies, exposure_matrix
    )

    return {
        "factor": factor,
        "mtm_max_drawdown_pct": max_drawdown_pct,
        "exposure_p90_pct": p90_exposure * 100.0,
        "exposure_peak_pct": peak_exposure * 100.0,
        "gap_drawdown_pct": gap_drawdown_pct,
        "gap_buffer_reg_t_pct": gap_buffer_reg_t_pct,
        "p90_within_limit": (p90_exposure * 100.0) <= MAX_P90_EXPOSURE_LIMIT_PCT,
    }
