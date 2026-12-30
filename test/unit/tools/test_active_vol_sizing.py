"""Unit and boundary tests for the 1/Active-Vol portfolio sizing module."""

from decimal import Decimal

import pandas as pd
import pytest

from app.const import Strategies, get_strategy_groups
from app.tools.analytics.active_vol_sizing import (
    MAX_CORE_BASE_WEIGHT,
    PROBATION_BASE_WEIGHT,
    _apply_upper_cap,
    _evaluate_scenario_kpis,
    calculate_active_vol_group_allocations,
    calculate_active_vol_sizing_dashboard,
    resolve_sizing_reference_capital,
)
from app.tools.analytics.mtm_returns import pivot_raw_price_history


def _make_trade(
    strategy: Strategies,
    symbol: str,
    entry_date: str,
    exit_date: str,
    *,
    entry_price: float = 100.0,
    exit_price: float = 102.0,
    initial_size: float = 10.0,
) -> dict[str, object]:
    return {
        "strategy": strategy.value,
        "symbol": symbol,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "initial_size": initial_size,
        "realized_pnl": (exit_price - entry_price) * initial_size,
    }


def _make_series_of_trades(
    strategy: Strategies,
    symbol: str,
    count: int,
    *,
    pnl_steps: list[float],
) -> list[dict[str, object]]:
    start = pd.Timestamp("2026-01-05")
    trades: list[dict[str, object]] = []
    for idx in range(count):
        ent = start + pd.offsets.BDay(idx * 2)
        ext = ent + pd.offsets.BDay(1)
        delta = pnl_steps[idx % len(pnl_steps)]
        trades.append(
            _make_trade(
                strategy,
                symbol,
                ent.strftime("%Y-%m-%d"),
                ext.strftime("%Y-%m-%d"),
                entry_price=100.0,
                exit_price=100.0 + delta,
                initial_size=10.0,
            )
        )
    return trades


def test_empty_dataframe_returns_empty_payload() -> None:
    result = calculate_active_vol_sizing_dashboard(pd.DataFrame())
    assert result["has_data"] is False
    assert result["is_mtm"] is False
    assert result["strategies"] == []
    assert result["scenario_15"]["p90_within_limit"] is True


def test_only_excluded_strategies_returns_empty_eligible_with_reasons() -> None:
    trades = [
        _make_trade(Strategies.HoldTarget, "MSFT", "2026-01-05", "2026-01-06"),
        _make_trade(Strategies.SplitTarget, "NVDA", "2026-01-05", "2026-01-06"),
    ]
    result = calculate_active_vol_sizing_dashboard(pd.DataFrame(trades))
    assert result["has_data"] is False
    excluded_names = {row["display_name"] for row in result["excluded"]}
    assert "Croc Setup" in excluded_names


def test_probation_cap_core_cap_and_ndx_five_slots() -> None:
    trades: list[dict[str, object]] = []
    # Core strategies (N >= 15)
    trades.extend(
        _make_series_of_trades(
            Strategies.TwoPercent, "QQQ", 16, pnl_steps=[1.0, 1.5, -0.5]
        )
    )
    trades.extend(
        _make_series_of_trades(
            Strategies.BounceBandit, "QQQ", 16, pnl_steps=[1.2, -0.8, 1.4]
        )
    )
    trades.extend(
        _make_series_of_trades(
            Strategies.DipBuyer, "AAPL", 20, pnl_steps=[3.0, -2.0, 2.5]
        )
    )
    trades.extend(
        _make_series_of_trades(
            Strategies.TurnOverTiming_10, "MSFT", 16, pnl_steps=[4.0, -3.5, 5.0]
        )
    )
    # Probation strategies (N < 15)
    trades.extend(
        _make_series_of_trades(Strategies.NDXMomentum, "NVDA", 6, pnl_steps=[8.0, -6.0])
    )
    trades.extend(
        _make_series_of_trades(Strategies.TGIM, "QQQ", 5, pnl_steps=[0.8, 0.9])
    )
    # Excluded strategy present in DB
    trades.extend(
        _make_series_of_trades(
            Strategies.TurnOverTiming_05, "AMD", 18, pnl_steps=[2.0, -2.5]
        )
    )

    result = calculate_active_vol_sizing_dashboard(
        pd.DataFrame(trades), initial_capital=100_000.0
    )

    assert result["has_data"] is True
    assert result["is_mtm"] is False

    by_key = {row["strategy_key"]: row for row in result["strategies"]}
    assert Strategies.TurnOverTiming_05.value not in by_key

    # Weights sum to 100%
    total_weight = sum(row["base_weight_pct"] for row in result["strategies"])
    assert total_weight == pytest.approx(100.0, abs=1e-6)

    # Probation strategies get exact 5% base weight and status "Bewährung"
    ndx_row = by_key[Strategies.NDXMomentum.value]
    assert ndx_row["is_probation"] is True
    assert ndx_row["base_weight_pct"] == pytest.approx(PROBATION_BASE_WEIGHT * 100.0)
    assert ndx_row["max_slots"] == 5
    assert ndx_row["budget_pct_15"] == pytest.approx(7.5)
    assert ndx_row["slot_budget_pct_15"] == pytest.approx(1.5)
    assert ndx_row["slot_budget_usd_15"] == pytest.approx(1500.0)
    assert ndx_row["budget_pct_20"] == pytest.approx(10.0)
    assert ndx_row["slot_budget_pct_20"] == pytest.approx(2.0)
    assert ndx_row["slot_budget_usd_20"] == pytest.approx(2000.0)

    # Core strategies respect 35% cap
    for key in (
        Strategies.TwoPercent.value,
        Strategies.BounceBandit.value,
        Strategies.DipBuyer.value,
        Strategies.TurnOverTiming_10.value,
    ):
        assert by_key[key]["is_probation"] is False
        assert by_key[key]["base_weight_pct"] <= MAX_CORE_BASE_WEIGHT * 100.0 + 1e-6


def test_zero_volatility_boundary_does_not_raise() -> None:
    trades = [
        _make_trade(
            Strategies.BridgeScout,
            "QQQ",
            "2026-01-05",
            "2026-01-06",
            entry_price=100.0,
            exit_price=100.0,
        )
    ]
    result = calculate_active_vol_sizing_dashboard(pd.DataFrame(trades))
    assert result["has_data"] is True
    assert len(result["strategies"]) == 1
    assert result["strategies"][0]["base_weight_pct"] == pytest.approx(100.0)


def test_mtm_reconstruction_captures_intratrade_drawdown() -> None:
    # Trade enters at 100 on Mon, drops to 85 on Tue/Wed, recovers to 102 on Thu exit.
    trades = [
        _make_trade(
            Strategies.BounceBandit,
            "QQQ",
            "2026-01-05",
            "2026-01-08",
            entry_price=100.0,
            exit_price=102.0,
            initial_size=10.0,
        )
    ]
    price_history = pd.DataFrame(
        [
            {"symbol": "QQQ", "date": "2026-01-05", "close": 95.0},
            {"symbol": "QQQ", "date": "2026-01-06", "close": 85.0},
            {"symbol": "QQQ", "date": "2026-01-07", "close": 90.0},
            {"symbol": "QQQ", "date": "2026-01-08", "close": 102.0},
        ]
    )

    closed_only = calculate_active_vol_sizing_dashboard(pd.DataFrame(trades))
    with_mtm = calculate_active_vol_sizing_dashboard(
        pd.DataFrame(trades), price_history=price_history
    )

    assert closed_only["is_mtm"] is False
    assert with_mtm["is_mtm"] is True
    assert closed_only["scenario_15"]["mtm_max_drawdown_pct"] == pytest.approx(0.0)
    # Day 1: -5% * 1.5x = -7.5% (NAV=0.95); Day 2: (-10/95) * 1.5x = -15.789% => 0.925 * 0.842105 - 1 = -22.105%
    assert with_mtm["scenario_15"]["mtm_max_drawdown_pct"] == pytest.approx(
        -22.1053, abs=0.05
    )
    # Higher budget factors have strictly tighter Reg-T buffer (2.0x < 1.8x < 1.5x)
    assert (
        with_mtm["scenario_20"]["gap_buffer_reg_t_pct"]
        < with_mtm["scenario_18"]["gap_buffer_reg_t_pct"]
        < with_mtm["scenario_15"]["gap_buffer_reg_t_pct"]
    )


def test_wounded_bull_sprint_included_with_trades_and_excluded_when_zero() -> None:
    core_trades = _make_series_of_trades(
        Strategies.DipBuyer, "AAPL", 16, pnl_steps=[2.0, -1.0]
    )
    without_wbs = calculate_active_vol_sizing_dashboard(pd.DataFrame(core_trades))
    excluded_names = {row["display_name"] for row in without_wbs["excluded"]}
    assert "Wounded Bull Sprint" in excluded_names

    wbs_trades = core_trades + [
        _make_trade(Strategies.WoundedBullSprint, "NVDA", "2026-01-05", "2026-01-07")
    ]
    with_wbs = calculate_active_vol_sizing_dashboard(pd.DataFrame(wbs_trades))
    by_key = {row["strategy_key"]: row for row in with_wbs["strategies"]}
    assert Strategies.WoundedBullSprint.value in by_key
    assert by_key[Strategies.WoundedBullSprint.value]["max_slots"] == 5
    assert by_key[Strategies.WoundedBullSprint.value]["is_probation"] is True


def test_active_vol_group_allocations_sums_to_one_and_handles_empty() -> None:
    groups = get_strategy_groups()
    empty_weights = calculate_active_vol_group_allocations(pd.DataFrame(), groups)
    assert sum(empty_weights.values()) == pytest.approx(1.0)

    trades = _make_series_of_trades(
        Strategies.DipBuyer, "AAPL", 16, pnl_steps=[2.0, -1.0]
    ) + _make_series_of_trades(
        Strategies.TurnOverTiming_10, "MSFT", 16, pnl_steps=[3.0, -2.0]
    )
    weights = calculate_active_vol_group_allocations(pd.DataFrame(trades), groups)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["Dip Buyer"] > 0.0
    assert weights["Turnover"] > 0.0
    assert weights["TGIM"] == 0.0


def test_ewma_active_vol_penalizes_recent_volatility_more_than_old_volatility() -> None:
    # Strategy A had large swings early and became calm recently.
    early_wild = [8.0, -7.0, 9.0, -8.0] * 3 + [0.5, -0.4, 0.5, -0.4] * 3
    # Strategy B was calm early and had large swings recently (exact reverse).
    recent_wild = list(reversed(early_wild))

    trades = _make_series_of_trades(
        Strategies.BounceBandit, "QQQ", len(early_wild), pnl_steps=early_wild
    ) + _make_series_of_trades(
        Strategies.BridgeScout, "QQQ", len(recent_wild), pnl_steps=recent_wild
    )
    result = calculate_active_vol_sizing_dashboard(pd.DataFrame(trades))
    by_key = {row["strategy_key"]: row for row in result["strategies"]}

    # Both have max_slots=1; recent-wild strategy must have strictly higher EWMA vol
    assert (
        by_key[Strategies.BridgeScout.value]["active_vol_pct"]
        > by_key[Strategies.BounceBandit.value]["active_vol_pct"]
    )


def test_dynamic_core_cap_tightens_automatically_with_more_core_strategies() -> None:
    core_strats = [
        Strategies.TwoPercent,
        Strategies.BounceBandit,
        Strategies.DipBuyer,
        Strategies.TurnOverTiming_10,
        Strategies.BridgeScout,
        Strategies.TGIM,
    ]
    trades: list[dict[str, object]] = []
    for idx, strat in enumerate(core_strats):
        step = 0.4 + idx * 1.5
        trades.extend(
            _make_series_of_trades(strat, "QQQ", 16, pnl_steps=[step, -step * 0.8])
        )

    result = calculate_active_vol_sizing_dashboard(pd.DataFrame(trades))
    # With 6 core strategies: clip(1.5 / 6, 0.20, 0.35) = 25%
    assert result["effective_core_cap_pct"] == pytest.approx(25.0)
    for row in result["strategies"]:
        assert row["base_weight_pct"] <= 25.0 + 1e-6
        for key in ("slot_budget_usd_15", "slot_budget_usd_18", "slot_budget_usd_20"):
            val = float(row[key])
            assert val > 0.0
            assert val % 100.0 == 0.0


def test_turnover_family_selects_stronger_variant_automatically() -> None:
    # Make Turnover 0.5 clearly stronger than Turnover 1.0 -> 0.5 must win
    tt05_strong = _make_series_of_trades(
        Strategies.TurnOverTiming_05, "AAPL", 16, pnl_steps=[4.0, 3.0, 2.5]
    )
    tt10_weak = _make_series_of_trades(
        Strategies.TurnOverTiming_10, "MSFT", 16, pnl_steps=[-3.0, 1.0, -2.0]
    )
    result = calculate_active_vol_sizing_dashboard(
        pd.DataFrame(tt05_strong + tt10_weak)
    )
    active_keys = {row["strategy_key"] for row in result["strategies"]}
    excluded_names = {row["display_name"] for row in result["excluded"]}

    assert Strategies.TurnOverTiming_05.value in active_keys
    assert Strategies.TurnOverTiming_10.value not in active_keys
    assert "Turnover 1.0" in excluded_names


def test_ikarus_fade_short_mtm_captures_adverse_rally_drawdown() -> None:
    # Short entry at 100 on Mon, rallies adversely to 120 on Tue, covers profitably at 90 on Thu
    short_trade = {
        "strategy": Strategies.IkarusFade.value,
        "symbol": "NVDA",
        "entry_date": "2026-01-05",
        "exit_date": "2026-01-08",
        "entry_price": 100.0,
        "exit_price": 90.0,
        "initial_size": 10.0,
        "realized_pnl": 100.0,
    }
    price_history = pd.DataFrame(
        [
            {"symbol": "NVDA", "date": "2026-01-05", "close": 105.0},
            {"symbol": "NVDA", "date": "2026-01-06", "close": 120.0},
            {"symbol": "NVDA", "date": "2026-01-07", "close": 110.0},
            {"symbol": "NVDA", "date": "2026-01-08", "close": 90.0},
        ]
    )
    with_mtm = calculate_active_vol_sizing_dashboard(
        pd.DataFrame([short_trade]),
        price_history=price_history,
        configured_slot_budgets={Strategies.IkarusFade: 10_000.0},
    )
    assert with_mtm["has_data"] is True
    assert with_mtm["is_mtm"] is True
    assert with_mtm["strategies"][0]["configured_slot_budget_usd"] == pytest.approx(
        10_000.0
    )
    # Adverse +20% rally on a short with 8 slots & 1.5x factor -> negative MTM drawdown
    assert with_mtm["scenario_15"]["mtm_max_drawdown_pct"] < -2.0


@pytest.mark.parametrize(
    ("net_liquidation", "expected_capital"),
    [
        (Decimal("100000.00"), 100_000.0),
        (Decimal("100000.01"), 110_000.0),
        (Decimal("99999.99"), 100_000.0),
        (Decimal("123456.78"), 130_000.0),
        (Decimal("5432.10"), 10_000.0),
        (145_000.5, 150_000.0),
        (200_000, 200_000.0),
        (None, 100_000.0),
        (Decimal("0"), 100_000.0),
        (Decimal("-5000.00"), 100_000.0),
        (Decimal("NaN"), 100_000.0),
        (Decimal("Infinity"), 100_000.0),
        (float("nan"), 100_000.0),
        (True, 100_000.0),
        (False, 100_000.0),
    ],
)
def test_resolve_sizing_reference_capital_rounds_up_to_10k_and_falls_back(
    net_liquidation: Decimal | float | int | None,
    expected_capital: float,
) -> None:
    assert resolve_sizing_reference_capital(net_liquidation) == pytest.approx(
        expected_capital
    )


def test_reg_t_gap_stress_finds_minimum_buffer_across_all_days_and_handles_shorts() -> (
    None
):
    """Regression F7: evaluates worst gap loss and minimum Reg-T buffer across all days."""
    calendar = pd.bdate_range("2026-01-05", periods=2)
    daily_returns = pd.DataFrame(
        {"tgim": [0.0, 0.0], "dip_buyer": [0.0, 0.0]}, index=calendar
    )
    # Day 0: 200% Index Long (-20% gap, MV=180%, Maint=45%, Buffer=+35.0%)
    # Day 1: 140% Stock Long (-21% gap, MV=119%, Maint=29.75%, Buffer=+49.25%)
    overnight_exposure = pd.DataFrame(
        {"tgim": [2.0, 0.0], "dip_buyer": [0.0, 1.4]}, index=calendar
    )
    kpi = _evaluate_scenario_kpis(
        [Strategies.TGIM, Strategies.DipBuyer],
        daily_returns,
        overnight_exposure,
        {Strategies.TGIM: 1.0, Strategies.DipBuyer: 1.0},
        factor=1.0,
    )
    assert kpi["gap_drawdown_pct"] == pytest.approx(-21.0)
    assert kpi["gap_buffer_reg_t_pct"] == pytest.approx(35.0)

    # Short strategy (IkarusFade): 100% Short -> adverse +15% gap => MV=115%, 30% Maint=34.5%, Buffer=85-34.5=50.5%
    short_returns = pd.DataFrame({"ikarus_fade": [0.0]}, index=calendar[:1])
    short_exposure = pd.DataFrame({"ikarus_fade": [1.0]}, index=calendar[:1])
    short_kpi = _evaluate_scenario_kpis(
        [Strategies.IkarusFade],
        short_returns,
        short_exposure,
        {Strategies.IkarusFade: 1.0},
        factor=1.0,
    )
    assert short_kpi["gap_drawdown_pct"] == pytest.approx(-15.0)
    assert short_kpi["gap_buffer_reg_t_pct"] == pytest.approx(50.5)


def test_apply_upper_cap_falls_back_to_equal_weights_when_infeasible() -> None:
    """Regression F12: infeasible cap (2 * 0.35 < 1.0) distributes equally."""
    import numpy as np

    capped = _apply_upper_cap(np.array([0.85, 0.15]), 0.35)
    assert capped.tolist() == pytest.approx([0.5, 0.5])


def test_active_vol_group_allocations_accepts_precomputed_price_pivot() -> None:
    """Regression F11: precomputed_price_pivot produces valid MTM-based group weights."""
    groups = get_strategy_groups()
    trades = _make_series_of_trades(
        Strategies.DipBuyer, "AAPL", 16, pnl_steps=[2.0, -1.0]
    ) + _make_series_of_trades(
        Strategies.TurnOverTiming_10, "MSFT", 16, pnl_steps=[3.0, -2.0]
    )
    price_history = pd.DataFrame(
        [
            {"symbol": "AAPL", "date": "2026-01-05", "close": 100.0},
            {"symbol": "AAPL", "date": "2026-01-06", "close": 102.0},
            {"symbol": "MSFT", "date": "2026-01-05", "close": 100.0},
            {"symbol": "MSFT", "date": "2026-01-06", "close": 103.0},
        ]
    )
    pivot = pivot_raw_price_history(price_history)
    weights = calculate_active_vol_group_allocations(
        pd.DataFrame(trades), groups, precomputed_price_pivot=pivot
    )
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["Dip Buyer"] > 0.0
    assert weights["Turnover"] > 0.0


def test_active_vol_sizing_respects_configured_max_slots_override() -> None:
    """configured_max_slots overrides STRATEGY_MAX_SLOTS for row display and slot budgets."""
    trades = _make_series_of_trades(
        Strategies.DipBuyer, "AAPL", 16, pnl_steps=[2.0, -1.0]
    )
    result = calculate_active_vol_sizing_dashboard(
        pd.DataFrame(trades),
        initial_capital=100_000.0,
        configured_max_slots={Strategies.DipBuyer: 4},
    )
    row = result["strategies"][0]
    assert row["max_slots"] == 4
    # 100% weight * 2.0x = 200% budget / 4 slots = 50% per slot
    assert row["slot_budget_pct_20"] == pytest.approx(50.0)
