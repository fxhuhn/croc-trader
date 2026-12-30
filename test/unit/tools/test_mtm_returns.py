"""Unit tests for the shared daily Gross/Net MTM returns engine."""

import pandas as pd
import pytest

from app.const import Strategies
from app.tools.analytics.mtm_returns import (
    build_group_daily_mtm_returns,
    compound_daily_returns_pct,
    pivot_raw_price_history,
)


def test_gross_mtm_preserves_telescoping_return_for_long_and_short() -> None:
    """Gross MTM daily increments telescope cleanly to exact slot-normalized return."""
    trades = pd.DataFrame(
        [
            {
                "strategy": Strategies.BounceBandit.value,  # 1 slot, Long
                "symbol": "QQQ",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-07",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "initial_size": 10.0,
                "realized_pnl": 100.0,
            },
            {
                "strategy": Strategies.IkarusFade.value,  # 8 slots, Short
                "symbol": "NVDA",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-07",
                "entry_price": 100.0,
                "exit_price": 84.0,
                "initial_size": 10.0,
                "realized_pnl": 160.0,
            },
        ]
    )
    prices = pd.DataFrame(
        [
            {"symbol": "QQQ", "date": "2026-01-05", "close": 104.0},
            {"symbol": "QQQ", "date": "2026-01-06", "close": 102.0},
            {"symbol": "QQQ", "date": "2026-01-07", "close": 110.0},
            {"symbol": "NVDA", "date": "2026-01-05", "close": 108.0},
            {"symbol": "NVDA", "date": "2026-01-06", "close": 92.0},
            {"symbol": "NVDA", "date": "2026-01-07", "close": 84.0},
        ]
    )
    groups = {
        "Bounce Bandit": [Strategies.BounceBandit],
        "Ikarus Fade": [Strategies.IkarusFade],
    }
    pivot = pivot_raw_price_history(prices)
    daily = build_group_daily_mtm_returns(
        trades, groups, precomputed_price_pivot=pivot, include_costs=False
    )

    # Bounce Bandit (1 slot): +4%, -2%, +8% -> linear sum = +10%
    assert daily["Bounce Bandit"].sum() == pytest.approx(0.10)
    # Ikarus Fade (8 slots, Short): (-8%, +16%, +8%) / 8 -> linear sum = +16% / 8 = +2%
    assert daily["Ikarus Fade"].sum() == pytest.approx(0.02)
    # Adverse short rally on Day 1 is negative
    assert daily.loc[pd.Timestamp("2026-01-05"), "Ikarus Fade"] == pytest.approx(-0.01)


def test_gross_mtm_compounds_multiple_sequential_trades_instead_of_averaging() -> None:
    """10 sequential +2% trades on a 1-slot strategy compound to ~+21.9%, not +2.0%."""
    start = pd.Timestamp("2026-01-05")
    trades = []
    for idx in range(10):
        day = (start + pd.offsets.BDay(idx)).strftime("%Y-%m-%d")
        trades.append(
            {
                "strategy": Strategies.TGIM.value,  # 1 slot
                "symbol": "QQQ",
                "entry_date": day,
                "exit_date": day,
                "entry_price": 100.0,
                "exit_price": 102.0,
                "initial_size": 10.0,
                "realized_pnl": 20.0,
            }
        )
    daily = build_group_daily_mtm_returns(
        pd.DataFrame(trades), {"TGIM": [Strategies.TGIM]}, include_costs=False
    )
    compounded = compound_daily_returns_pct(daily["TGIM"])
    assert compounded == pytest.approx((1.02**10 - 1.0) * 100.0, abs=1e-4)


def test_gross_mtm_averages_multiple_active_variants_in_combined_turnover_group() -> (
    None
):
    """Combined Turnover group averages active 0.5 and 1.0 variants instead of double-counting."""
    trades = pd.DataFrame(
        [
            {
                "strategy": Strategies.TurnOverTiming_05.value,  # 5 slots -> +10% / 5 = +2%
                "symbol": "AAPL",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-05",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "initial_size": 10.0,
                "realized_pnl": 100.0,
            },
            {
                "strategy": Strategies.TurnOverTiming_10.value,  # 4 slots -> +8% / 4 = +2%
                "symbol": "MSFT",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-05",
                "entry_price": 100.0,
                "exit_price": 108.0,
                "initial_size": 10.0,
                "realized_pnl": 80.0,
            },
        ]
    )
    daily = build_group_daily_mtm_returns(
        trades,
        {"Turnover": [Strategies.TurnOverTiming_05, Strategies.TurnOverTiming_10]},
        include_costs=False,
    )
    assert daily.loc[pd.Timestamp("2026-01-05"), "Turnover"] == pytest.approx(0.02)


def test_configured_max_slots_from_portfolio_config_overrides_default_slot_cap() -> (
    None
):
    """Configured max_slots in PortfolioConfig overrides the fallback slot cap."""
    from app.config import _parse_portfolio_config

    portfolio = _parse_portfolio_config(
        {
            "strategies": {
                "dip_buyer": {"budget": 6000.0, "max_slots": 4},
                "turnover_timing": {"budget": 3000.0, "max_slots": 5},
                "turnover_timing_0.5": {"budget": 1500.0, "max_slots": 3},
                "tgim": {"budget": 10000.0, "max_slots": 0},
            }
        }
    )
    assert portfolio.get_max_slots("dip_buyer", default=8) == 4
    assert portfolio.get_max_slots("turnover_timing_0.5", default=5) == 3
    # Non-positive max_slots falls back to default
    assert portfolio.get_max_slots("tgim", default=1) == 1
    # Unconfigured strategy falls back to default
    assert portfolio.get_max_slots("anchor_rui", default=15) == 15

    trades = pd.DataFrame(
        [
            {
                "strategy": Strategies.DipBuyer.value,
                "symbol": "AAPL",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-05",
                "entry_price": 100.0,
                "exit_price": 108.0,
                "initial_size": 10.0,
                "realized_pnl": 80.0,  # +8% trade ROI
            }
        ]
    )
    daily_custom = build_group_daily_mtm_returns(
        trades,
        {"Dip Buyer": [Strategies.DipBuyer]},
        slot_caps={Strategies.DipBuyer.value: 4.0},
    )
    # With 4 slots: +8% / 4 = +2% (instead of +1% with default 8 slots)
    assert daily_custom.loc[pd.Timestamp("2026-01-05"), "Dip Buyer"] == pytest.approx(
        0.02
    )
