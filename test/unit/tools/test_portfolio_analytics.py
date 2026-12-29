from typing import Any

import pandas as pd
import pytest

from app.const import Strategies
from app.tools.portfolio_analytics import (
    AllocationRecommendationContext,
    _calculate_concurrency_percentiles,
    _collect_trade_events,
    apply_depot_and_ev_allocations,
    calculate_active_months,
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
    calculate_unweighted_monthly_pct,
    calculate_win_loss_rois,
    extract_calendar_daily_returns,
    extract_roi_series,
)


@pytest.fixture
def sample_trade_dataframe() -> pd.DataFrame:
    """Fixture providing sample multi-strategy closed trades DataFrame."""
    return pd.DataFrame(
        [
            {
                "strategy": "croc_setup",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-15",
                "exit_date_dt": pd.Timestamp("2026-01-15"),
                "entry_price": 100.0,
                "initial_size": 10.0,
                "stop_loss": 95.0,
                "realized_pnl": 50.0,
            },
            {
                "strategy": "croc_setup",
                "entry_date": "2026-01-10",
                "exit_date": "2026-01-20",
                "exit_date_dt": pd.Timestamp("2026-01-20"),
                "entry_price": 105.0,
                "initial_size": 10.0,
                "stop_loss": 100.0,
                "realized_pnl": -20.0,
            },
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-01-08",
                "exit_date": "2026-01-18",
                "exit_date_dt": pd.Timestamp("2026-01-18"),
                "entry_price": 50.0,
                "initial_size": 20.0,
                "stop_loss": 45.0,
                "realized_pnl": 80.0,
            },
            {
                "strategy": "turnover_timing",
                "entry_date": "2026-02-01",
                "exit_date": "2026-02-10",
                "exit_date_dt": pd.Timestamp("2026-02-10"),
                "entry_price": 200.0,
                "initial_size": 5.0,
                "stop_loss": 190.0,
                "realized_pnl": 100.0,
            },
        ]
    )


@pytest.fixture
def strategy_groups() -> dict[str, list[object]]:
    return {
        "Croc Setup": [Strategies.CrocSetup],
        "Dip Buyer": [Strategies.DipBuyer],
        "Turnover": [Strategies.TurnOverTiming],
    }


def test_calculate_unweighted_monthly_pct_empty_and_valid() -> None:
    assert calculate_unweighted_monthly_pct(pd.DataFrame()) == 0.0

    df = pd.DataFrame(
        {
            "realized_pnl": [50.0, -20.0],
            "entry_price": [100.0, 100.0],
            "initial_size": [10.0, 10.0],
        }
    )
    # Invested = 1000 each. ROI = 50/1000 = 5%, -20/1000 = -2%. Mean = 1.5%
    assert pytest.approx(calculate_unweighted_monthly_pct(df)) == 1.5


def test_extract_calendar_daily_returns(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    """Verifies calendar-synchronized daily returns generation across strategies."""
    daily_df = extract_calendar_daily_returns(sample_trade_dataframe, strategy_groups)
    assert not daily_df.empty
    # Must have columns for all requested strategy groups
    assert list(daily_df.columns) == list(strategy_groups.keys())
    # Dates present in fixture are Jan 15, Jan 18, Jan 20, Feb 10
    assert len(daily_df) == 4

    # Croc Setup traded on Jan 15 (+50 PnL, 1000 inv -> +0.05) and Jan 20 (-20 PnL, 1050 inv -> -0.0190)
    assert pytest.approx(daily_df.loc[pd.Timestamp("2026-01-15"), "Croc Setup"]) == 0.05
    # On Jan 18, Croc Setup had no exits -> 0.0
    assert daily_df.loc[pd.Timestamp("2026-01-18"), "Croc Setup"] == 0.0
    # Dip Buyer traded on Jan 18 (+80 PnL, 1000 inv -> +0.08)
    assert pytest.approx(daily_df.loc[pd.Timestamp("2026-01-18"), "Dip Buyer"]) == 0.08


def test_calculate_active_months(sample_trade_dataframe: pd.DataFrame) -> None:
    assert calculate_active_months(pd.DataFrame()) == 1.0
    months = calculate_active_months(sample_trade_dataframe)
    assert months >= 1.0


def test_extract_roi_series(sample_trade_dataframe: pd.DataFrame) -> None:
    empty_res = extract_roi_series(pd.DataFrame())
    assert empty_res.empty

    roi = extract_roi_series(sample_trade_dataframe)
    assert len(roi) == 4
    # First trade: 50 / (100 * 10) = 0.05
    assert pytest.approx(roi.iloc[0]) == 0.05


def test_calculate_evm_allocations(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    # Empty DataFrame fallback to equal weights
    empty_alloc = calculate_evm_allocations(pd.DataFrame(), strategy_groups)
    assert len(empty_alloc) == 3
    assert pytest.approx(sum(empty_alloc.values()), abs=1e-5) == 1.0

    # Populated allocation
    alloc = calculate_evm_allocations(sample_trade_dataframe, strategy_groups)
    assert pytest.approx(sum(alloc.values()), abs=1e-5) == 1.0
    assert all(val >= 0.0 for val in alloc.values())


def test_calculate_mean_variance_allocations(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    empty_alloc = calculate_mean_variance_allocations(pd.DataFrame(), strategy_groups)
    assert pytest.approx(sum(empty_alloc.values()), abs=1e-5) == 1.0

    # Test Max Sharpe and Risk Parity
    ms_alloc = calculate_mean_variance_allocations(
        sample_trade_dataframe, strategy_groups, model_type="max_sharpe"
    )
    assert pytest.approx(sum(ms_alloc.values()), abs=1e-5) == 1.0

    rp_alloc = calculate_mean_variance_allocations(
        sample_trade_dataframe, strategy_groups, model_type="risk_parity"
    )
    assert pytest.approx(sum(rp_alloc.values()), abs=1e-5) == 1.0


def test_calculate_mean_variance_dashboard_data(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    empty_data = calculate_mean_variance_dashboard_data(pd.DataFrame(), strategy_groups)
    assert empty_data["has_low_data"] is True
    assert len(empty_data["strategies"]) == 3

    data = calculate_mean_variance_dashboard_data(
        sample_trade_dataframe, strategy_groups
    )
    assert len(data["strategies"]) == 3
    assert "mu" in data["strategies"][0]
    assert "weight_max_sharpe" in data["strategies"][0]


@pytest.mark.tier1
def test_mean_variance_dashboard_timescale_consistency(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    """Regression W3_tools-04: Dashboard Max-Sharpe weights match daily allocator and monthly Sharpe."""
    import math

    dashboard = calculate_mean_variance_dashboard_data(
        sample_trade_dataframe, strategy_groups
    )
    alloc = calculate_mean_variance_allocations(
        sample_trade_dataframe, strategy_groups, model_type="max_sharpe"
    )

    for row in dashboard["strategies"]:
        assert row["weight_max_sharpe"] == pytest.approx(
            alloc[row["name"]] * 100.0, abs=1e-4
        )

    # Verify Croc Setup (2 trades in sample_trade_dataframe) uses monthly-scaled sigma = std * sqrt(t_per_m)
    croc_row = next(r for r in dashboard["strategies"] if r["name"] == "Croc Setup")
    croc_df = sample_trade_dataframe[sample_trade_dataframe["strategy"] == "croc_setup"]
    roi_series = extract_roi_series(croc_df)
    expected_sigma_monthly = (
        float(roi_series.std(ddof=1)) * math.sqrt(croc_row["trades_per_month"]) * 100.0
    )
    assert croc_row["sigma"] == pytest.approx(expected_sigma_monthly, rel=1e-4)
    assert croc_row["sharpe"] == pytest.approx(
        croc_row["mu"] / croc_row["sigma"], rel=1e-4
    )


def test_calculate_concurrent_exposure(sample_trade_dataframe: pd.DataFrame) -> None:
    max_c, p95, p90 = calculate_concurrent_exposure(pd.DataFrame(), [])
    assert max_c == 0
    assert p95 == 0
    assert p90 == 0

    active = [{"entry_date": "2026-01-12"}]
    max_c, p95, p90 = calculate_concurrent_exposure(sample_trade_dataframe, active)
    assert max_c >= 1
    assert p95 >= 0
    assert p90 >= 0
    assert p90 <= p95 <= max_c


def test_calculate_monthly_matrix_data(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    matrix_rows, portfolio_row, model_rows = calculate_monthly_matrix_data(
        sample_trade_dataframe, selected_year=2026, strategy_groups=strategy_groups
    )
    assert len(matrix_rows) == 3
    assert portfolio_row["name"] == "Portfolio"
    assert len(portfolio_row["months"]) == 12
    assert len(model_rows) == 6
    assert [m["key"] for m in model_rows] == [
        "standard",
        "evm",
        "max_sharpe",
        "risk_parity",
        "active_vol_10",
        "active_vol_20",
    ]
    for model in model_rows:
        assert "key" in model
        assert "weights" in model
        assert isinstance(model["weights"], dict)


def test_calculate_allocation_recommendation_standard(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    """Verifies allocation recommendation structure and calculation with standard model."""
    _matrix_rows, _portfolio_row, model_rows = calculate_monthly_matrix_data(
        sample_trade_dataframe, selected_year=2026, strategy_groups=strategy_groups
    )
    best_model = model_rows[0]
    context = AllocationRecommendationContext(
        model_key=best_model["key"],
        model_name=best_model["name"],
        ytd_return_pct=best_model["gesamt"],
        weights=best_model["weights"],
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=sample_trade_dataframe,
        active_trades=[],
        strategy_groups=strategy_groups,
    )
    assert payload["model_name"] == "Standard (Equal Weight)"
    assert payload["model_key"] == "standard"
    assert payload["reference_capital"] == 100_000.0
    assert len(payload["rows"]) == len(strategy_groups)
    assert payload["total_slots"] == sum(r["slots"] for r in payload["rows"])
    assert payload["total_slots_p90"] == sum(r["slots_p90"] for r in payload["rows"])
    assert payload["satellite_silo_slots"] >= 1
    assert payload["satellite_silo_slots_p90"] >= 1
    assert payload["satellite_global_slots"] >= 1
    assert payload["satellite_budget_per_trade"] > 0.0
    assert payload["global_slots"] == payload["satellite_global_slots"]
    assert payload["global_budget_per_trade"] == payload["satellite_budget_per_trade"]
    assert 0.0 <= payload["efficiency_gain_pct"] <= 100.0
    for row in payload["rows"]:
        assert row["name"] in strategy_groups
        assert row["slots"] >= 1
        assert row["slots_p90"] >= 1
        assert 0.0 <= row["share_pct"] <= 100.0
        assert row["budget_per_trade_dollar"] >= 0.0


def test_calculate_allocation_recommendation_core_satellite() -> None:
    """Verifies that NDX Momentum is identified as core with dedicated slots and budget."""
    trade_df = pd.DataFrame(
        [
            {
                "strategy": "ndx_momentum",
                "entry_date": "2026-01-01",
                "exit_date": "2026-01-30",
                "realized_pnl": 500.0,
                "entry_price": 100.0,
                "initial_size": 10,
            },
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-01-10",
                "exit_date": "2026-01-20",
                "realized_pnl": 200.0,
                "entry_price": 50.0,
                "initial_size": 10,
            },
        ]
    )
    groups = {
        "NDX Momentum": ["ndx_momentum"],
        "Dip Buyer": ["dip_buyer"],
    }
    context = AllocationRecommendationContext(
        model_key="standard",
        model_name="Standard (Equal Weight)",
        ytd_return_pct=15.0,
        weights={"NDX Momentum": 0.5, "Dip Buyer": 0.5},
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=trade_df,
        active_trades=[],
        strategy_groups=groups,
    )
    assert payload["core_strategy_name"] == "NDX Momentum"
    assert payload["core_capital"] == 40_000.0
    assert payload["core_share_pct"] == 40.0
    assert payload["satellite_capital"] == 60_000.0
    assert payload["satellite_share_pct"] == 60.0
    assert payload["satellite_silo_slots"] >= 1
    assert payload["satellite_global_slots"] >= 1
    core_row = next(r for r in payload["rows"] if r["name"] == "NDX Momentum")
    assert core_row["is_core"] is True
    assert core_row["share_pct"] == 40.0
    sat_row = next(r for r in payload["rows"] if r["name"] == "Dip Buyer")
    assert sat_row["is_core"] is False
    assert sat_row["share_pct"] == 60.0

    # Also test explicit core_share override (e.g., 50%)
    custom_payload = calculate_allocation_recommendation(
        context=context,
        dataframe=trade_df,
        active_trades=[],
        strategy_groups=groups,
        core_share=0.50,
    )
    assert custom_payload["core_capital"] == 50_000.0
    assert custom_payload["core_share_pct"] == 50.0
    assert custom_payload["satellite_capital"] == 50_000.0
    assert custom_payload["satellite_share_pct"] == 50.0


def test_calculate_allocation_recommendation_global_concurrency_staggered() -> None:
    """Verifies that time-staggered strategies result in lower global slots and positive efficiency gain."""
    staggered_df = pd.DataFrame(
        [
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-01-01",
                "exit_date": "2026-01-10",
                "realized_pnl": 100.0,
                "entry_price": 50.0,
                "initial_size": 10,
            },
            {
                "strategy": "turnover_timing",
                "entry_date": "2026-02-01",
                "exit_date": "2026-02-10",
                "realized_pnl": 150.0,
                "entry_price": 60.0,
                "initial_size": 10,
            },
        ]
    )
    strategy_groups = {
        "Dip Buyer": ["dip_buyer"],
        "Turnover": ["turnover_timing"],
    }
    context = AllocationRecommendationContext(
        model_key="standard",
        model_name="Standard",
        ytd_return_pct=10.0,
        weights={"Dip Buyer": 0.5, "Turnover": 0.5},
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=staggered_df,
        active_trades=[],
        strategy_groups=strategy_groups,
    )
    # Each strategy needs 1 slot -> silo sum = 2
    assert payload["total_slots"] == 2
    # At any point in time, only 1 trade is active -> global peak = 1
    assert payload["global_slots"] == 1
    assert payload["global_max_concurrent"] == 1
    assert payload["global_budget_per_trade"] == 100_000.0
    assert payload["efficiency_gain_pct"] == 50.0


def test_calculate_allocation_recommendation_empty_data(
    strategy_groups: dict[str, list[object]],
) -> None:
    """Verifies allocation recommendation handles empty data without error."""
    context = AllocationRecommendationContext(
        model_key="standard",
        model_name="Standard",
        ytd_return_pct=0.0,
        weights={"Dip Buyer": 0.5, "Turnover": 0.5},
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=pd.DataFrame(),
        active_trades=[],
        strategy_groups=strategy_groups,
    )
    assert payload["model_key"] == "standard"
    assert payload["total_slots"] == len(strategy_groups)
    for row in payload["rows"]:
        assert row["slots"] == 1


def test_calculate_allocation_recommendation_with_active_trades(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    """Verifies allocation recommendation includes active trades in slot calculation."""
    active_trades = [
        {"strategy": "dip_buyer", "entry_date": "2026-03-01"},
        {"strategy": "dip_buyer", "entry_date": "2026-03-02"},
    ]
    context = AllocationRecommendationContext(
        model_key="standard",
        model_name="Standard",
        ytd_return_pct=15.0,
        weights={"Dip Buyer": 0.5, "Turnover": 0.5},
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=sample_trade_dataframe,
        active_trades=active_trades,
        strategy_groups=strategy_groups,
    )
    dip_row = next(r for r in payload["rows"] if r["name"] == "Dip Buyer")
    assert dip_row["slots"] >= 1
    assert dip_row["budget_per_trade_dollar"] > 0.0


def test_calculate_kelly_metrics_and_win_loss_rois(
    sample_trade_dataframe: pd.DataFrame,
) -> None:
    """Verifies Kelly criterion, win rate, and win/loss ROI calculations."""
    croc_trades = sample_trade_dataframe[
        sample_trade_dataframe["strategy"] == "croc_setup"
    ]
    roi_series = extract_roi_series(croc_trades)
    win_rate, rrr, kelly = calculate_kelly_metrics(roi_series, [])
    assert 0.0 <= win_rate <= 100.0
    assert rrr >= 0.0

    win_roi, loss_roi = calculate_win_loss_rois(croc_trades)
    assert win_roi > 0.0
    assert loss_roi < 0.0

    empty_win, empty_loss = calculate_win_loss_rois(pd.DataFrame())
    assert empty_win == 0.0
    assert empty_loss == 0.0


def test_apply_depot_and_ev_allocations() -> None:
    """Verifies Kelly and EV allocation scaling across strategies."""
    strategies_data: list[dict[str, Any]] = [
        {
            "name": "Strategy A",
            "metrics": {
                "kelly_criterion": 0.8,
                "ev_per_month": 500.0,
            },
        },
        {
            "name": "Strategy B",
            "metrics": {
                "kelly_criterion": 0.6,
                "ev_per_month": 500.0,
            },
        },
    ]
    result = apply_depot_and_ev_allocations(strategies_data, initial_capital=100_000.0)

    # Pure core contract W3_tools-06: input dicts must NOT be mutated in place
    assert "suggested_allocation" not in strategies_data[0]["metrics"]
    assert "ev_allocation" not in strategies_data[0]["metrics"]

    # Total proposed = 1.4 > 1.0, should scale down
    metrics_a: dict[str, Any] = result[0]["metrics"]
    metrics_b: dict[str, Any] = result[1]["metrics"]
    alloc_a = float(metrics_a["suggested_allocation"])
    alloc_b = float(metrics_b["suggested_allocation"])
    assert pytest.approx(alloc_a + alloc_b, abs=1e-5) == 1.0
    assert float(metrics_a["ev_allocation"]) == 0.5
    assert float(metrics_a["ev_allocation_100k"]) == 50_000.0


def test_calculate_benchmark_monthly_returns() -> None:
    """Verifies benchmark returns calculation from price series."""
    empty_benchmark = calculate_benchmark_monthly_returns(pd.DataFrame(), "SPY", 2026)
    assert empty_benchmark["name"] == "SPY"
    assert len(empty_benchmark["months"]) == 12
    assert empty_benchmark["gesamt"] == 0.0

    prices_df = pd.DataFrame(
        [
            {"date": "2026-01-02", "open": 100.0, "close": 105.0},
            {"date": "2026-01-30", "open": 106.0, "close": 110.0},
            {"date": "2026-02-02", "open": 110.0, "close": 112.0},
            {"date": "2026-02-27", "open": 112.0, "close": 120.0},
        ]
    )
    res = calculate_benchmark_monthly_returns(prices_df, "SPY (S&P 500)", 2026)
    assert res["name"] == "SPY (S&P 500)"
    assert res["months"][0] == 10.0  # (110 - 100) / 100 = 10%
    assert res["months"][1] == pytest.approx(9.1, abs=0.1)  # (120 - 110) / 110
    assert res["gesamt"] == 20.0  # (120 - 100) / 100 = 20%


def test_calculate_monthly_trend_data(
    sample_trade_dataframe: pd.DataFrame, strategy_groups: dict[str, list[object]]
) -> None:
    """Verifies monthly trend cumulative PnL series calculation."""
    eval_date = pd.Timestamp("2026-03-15")
    empty_res = calculate_monthly_trend_data(pd.DataFrame(), strategy_groups, eval_date)
    assert len(empty_res["dates"]) == 3
    assert len(empty_res["month_labels"]) == 3
    assert empty_res["aggregate"] == [0.0, 0.0, 0.0]
    assert all(ser == [0.0, 0.0, 0.0] for ser in empty_res["strategies"].values())

    res = calculate_monthly_trend_data(
        sample_trade_dataframe, strategy_groups, eval_date
    )
    assert len(res["dates"]) == 3
    # Jan: croc (50 - 20) + dip (80) = 110. Feb: turnover (100) + 110 = 210. Mar: 210
    assert res["aggregate"][0] == 110.0
    assert res["aggregate"][1] == 210.0
    assert res["aggregate"][2] == 210.0
    assert res["strategies"]["Croc Setup"][0] == 30.0
    assert res["strategies"]["Dip Buyer"][0] == 80.0
    assert res["strategies"]["Turnover"][1] == 100.0


def test_calculate_monthly_drawdown_max_intramonth(
    sample_trade_dataframe: pd.DataFrame,
) -> None:
    """Verifies max intramonth drawdown series calculation."""
    eval_date = pd.Timestamp("2026-03-15")
    empty_res = calculate_monthly_drawdown_max_intramonth(
        pd.DataFrame(), initial_capital=100_000.0, today=eval_date
    )
    assert len(empty_res["dates"]) == 3
    assert empty_res["aggregate"] == [0.0, 0.0, 0.0]

    # Custom trades with a known drawdown path in January:
    # 100,000 -> Jan 5: -5,000 (DD = -5%), Jan 10: +8,000 (Eq = 103k, DD = 0%), Jan 15: -2,000 (Eq = 101k, DD = -1.94%)
    trades_df = pd.DataFrame(
        [
            {
                "exit_date_dt": pd.Timestamp("2026-01-05"),
                "realized_pnl": -5000.0,
            },
            {
                "exit_date_dt": pd.Timestamp("2026-01-10"),
                "realized_pnl": 8000.0,
            },
            {
                "exit_date_dt": pd.Timestamp("2026-01-15"),
                "realized_pnl": -2000.0,
            },
            {
                "exit_date_dt": pd.Timestamp("2026-02-10"),
                "realized_pnl": 5000.0,
            },
        ]
    )
    res = calculate_monthly_drawdown_max_intramonth(
        trades_df, initial_capital=100_000.0, today=eval_date
    )
    assert len(res["aggregate"]) == 3
    # In Jan, the worst intramonth DD was -5% (-0.05)
    assert res["aggregate"][0] == pytest.approx(-0.05, abs=1e-4)
    # In Feb, entered at 101k (Peak 103k -> start DD ~ -1.94%), then +5k -> Eq 106k (DD = 0).
    # Worst DD in Feb was the starting -1.94%
    assert res["aggregate"][1] == pytest.approx(-0.0194, abs=1e-4)
    # In Mar, entered at peak (106k), no trades -> DD = 0.0
    assert res["aggregate"][2] == 0.0


def test_calculate_monthly_trend_data_edge_cases(
    strategy_groups: dict[str, list[object]],
) -> None:
    """Verifies edge cases in calculate_monthly_trend_data."""
    eval_date = pd.Timestamp("2026-02-15")

    # Missing exit_date_dt column
    df_no_dt = pd.DataFrame([{"strategy": "croc_setup", "realized_pnl": 100.0}])
    res_no_dt = calculate_monthly_trend_data(df_no_dt, strategy_groups, eval_date)
    assert res_no_dt["aggregate"] == [0.0, 0.0]

    # Prior year trades excluded
    df_prior = pd.DataFrame(
        [
            {
                "strategy": "croc_setup",
                "exit_date_dt": pd.Timestamp("2025-12-31"),
                "realized_pnl": 100.0,
            }
        ]
    )
    res_prior = calculate_monthly_trend_data(df_prior, strategy_groups, eval_date)
    assert res_prior["aggregate"] == [0.0, 0.0]


def test_calculate_monthly_drawdown_max_intramonth_edge_cases() -> None:
    """Verifies edge cases in calculate_monthly_drawdown_max_intramonth."""
    eval_date = pd.Timestamp("2026-02-15")

    # Zero or negative capital
    res_zero_cap = calculate_monthly_drawdown_max_intramonth(
        pd.DataFrame(
            [{"exit_date_dt": pd.Timestamp("2026-01-10"), "realized_pnl": -50.0}]
        ),
        initial_capital=0.0,
        today=eval_date,
    )
    assert res_zero_cap["aggregate"] == [0.0, 0.0]

    # Missing exit_date_dt
    res_no_col = calculate_monthly_drawdown_max_intramonth(
        pd.DataFrame([{"realized_pnl": -50.0}]),
        initial_capital=10_000.0,
        today=eval_date,
    )
    assert res_no_col["aggregate"] == [0.0, 0.0]

    # Trade with zero pnl
    df_zero_pnl = pd.DataFrame(
        [{"exit_date_dt": pd.Timestamp("2026-01-10"), "realized_pnl": 0.0}]
    )
    res_zero = calculate_monthly_drawdown_max_intramonth(
        df_zero_pnl, initial_capital=10_000.0, today=eval_date
    )
    assert res_zero["aggregate"] == [0.0, 0.0]


def test_calculate_rolling_3m_metrics_empty_and_valid() -> None:
    """Verifies rolling 3-month KPI calculations."""
    eval_date = pd.Timestamp("2026-04-15")
    empty_res = calculate_rolling_3m_metrics(
        pd.DataFrame(), initial_capital=100_000.0, as_of_date=eval_date
    )
    assert empty_res["trades_count"] == 0
    assert empty_res["return_pct"] == 0.0
    assert empty_res["net_pnl"] == 0.0
    assert empty_res["sharpe_ratio"] == 0.0
    assert empty_res["profit_factor"] == 0.0
    assert empty_res["sortino_ratio"] == 0.0
    assert empty_res["avg_roi"] == 0.0

    # Trades:
    # 2025-12-01 (older than 3m from 2026-04-15, start is 2026-01-15) -> excluded
    # 2026-02-01: invested = 1000, pnl = +100 -> ROI = 10%
    # 2026-03-01: invested = 1000, pnl = -50 -> ROI = -5%
    trades_df = pd.DataFrame(
        [
            {
                "exit_date_dt": pd.Timestamp("2025-12-01"),
                "realized_pnl": 500.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
            {
                "exit_date_dt": pd.Timestamp("2026-02-01"),
                "realized_pnl": 100.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
            {
                "exit_date_dt": pd.Timestamp("2026-03-01"),
                "realized_pnl": -50.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
        ]
    )

    res = calculate_rolling_3m_metrics(
        trades_df, initial_capital=10_000.0, as_of_date=eval_date
    )
    assert res["trades_count"] == 2
    assert res["win_count"] == 1
    assert res["loss_count"] == 1
    assert res["net_pnl"] == 50.0
    assert res["return_pct"] == pytest.approx(
        4.5
    )  # (1 + 0.10) * (1 - 0.05) - 1 = +4.5%
    assert res["profit_factor"] == pytest.approx(2.0)  # 100 / 50 = 2.0
    assert res["avg_roi"] == pytest.approx(2.5)  # mean(10%, -5%) = 2.5%
    assert res["start_date"] == "15.01.2026"
    assert res["end_date"] == "15.04.2026"
    assert res["date_range_label"] == "15.01.2026 – 15.04.2026"

    # Test with strategy groups matching overview methodology
    strategy_groups = {"GroupA": ["strat_a"]}
    trades_df_strat = trades_df.copy()
    trades_df_strat["strategy"] = "strat_a"
    res_strat = calculate_rolling_3m_metrics(
        trades_df_strat,
        initial_capital=10_000.0,
        as_of_date=eval_date,
        strategy_groups=strategy_groups,
    )
    assert res_strat["return_pct"] == pytest.approx(4.5)
    assert res_strat["trades_count"] == 2


def test_concurrency_percentiles_uses_ceil() -> None:
    """Verifies that _calculate_concurrency_percentiles applies conservative ceil."""
    # 20 business days: 19 days with 5 open trades, 1 day with 6 open trades
    # np.percentile([5]*19 + [6], 95) = 5.05
    # round(5.05) would be 5, but ceil(5.05) is 6!
    events: list[tuple[pd.Timestamp, int]] = []
    business_days = pd.bdate_range("2026-01-05", periods=20)
    for i, day in enumerate(business_days):
        # 5 entries in the morning
        events.append((day, 5))
        if i == 19:
            # 1 extra trade on the 20th business day
            events.append((day, 1))
            events.append((day + pd.Timedelta(hours=1), -6))
        else:
            events.append((day + pd.Timedelta(hours=1), -5))

    p95, p90 = _calculate_concurrency_percentiles(events)
    assert p95 == 6
    assert p90 == 5


def test_collect_trade_events_ignores_null_entry_date() -> None:
    """Verifies that trades without entry_date never produce orphaned exit events."""
    df = pd.DataFrame(
        [
            {
                "symbol": "TSLA",
                "entry_date": None,
                "exit_date": "2026-01-05",
                "exit_reason": "EXPIRED",
            },
            {
                "symbol": "NVDA",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-10",
                "exit_reason": "TIME_STOP",
            },
        ]
    )
    events = _collect_trade_events(df, [])
    # Only NVDA should produce events: 1 entry (+1) and 1 exit (-1)
    assert len(events) == 2
    assert events[0][1] == 1
    assert events[1][1] == -1


def test_calculate_allocation_recommendation_total_global_pool() -> None:
    """Verifies that calculate_allocation_recommendation includes total global pool metrics."""
    trade_df = pd.DataFrame(
        [
            {
                "strategy": "ndx_momentum",
                "entry_date": "2026-01-01",
                "exit_date": "2026-01-15",
                "realized_pnl": 500.0,
                "entry_price": 100.0,
                "initial_size": 10,
            },
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-01-16",
                "exit_date": "2026-01-30",
                "realized_pnl": 200.0,
                "entry_price": 50.0,
                "initial_size": 10,
            },
        ]
    )
    groups = {
        "NDX Momentum": ["ndx_momentum"],
        "Dip Buyer": ["dip_buyer"],
    }
    context = AllocationRecommendationContext(
        model_key="standard",
        model_name="Standard",
        ytd_return_pct=15.0,
        weights={"NDX Momentum": 0.5, "Dip Buyer": 0.5},
        reference_capital=100_000.0,
    )
    payload = calculate_allocation_recommendation(
        context=context,
        dataframe=trade_df,
        active_trades=[],
        strategy_groups=groups,
    )
    assert "total_global_slots" in payload
    assert "total_global_slots_p90" in payload
    assert "total_global_max_concurrent" in payload
    assert "total_efficiency_gain_pct" in payload
    assert "satellite_global_slots_p90" in payload
    assert payload["total_global_slots"] >= 1
    assert payload["total_global_slots_p90"] >= 1
    assert payload["total_efficiency_gain_pct"] >= 0.0


def test_monthly_matrix_excludes_empty_strategies_and_zero_trade_risk_parity() -> None:
    """Empty strategies (0 trades) must not dilute Portfolio or receive Risk Parity weight."""
    trade_df = pd.DataFrame(
        [
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-01-05",
                "exit_date": "2026-01-15",
                "exit_date_dt": pd.Timestamp("2026-01-15"),
                "realized_pnl": 100.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
            {
                "strategy": "dip_buyer",
                "entry_date": "2026-02-05",
                "exit_date": "2026-02-15",
                "exit_date_dt": pd.Timestamp("2026-02-15"),
                "realized_pnl": 50.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
            {
                "strategy": "turnover_timing_0.5",
                "entry_date": "2026-01-06",
                "exit_date": "2026-01-16",
                "exit_date_dt": pd.Timestamp("2026-01-16"),
                "realized_pnl": 60.0,
                "entry_price": 100.0,
                "initial_size": 10.0,
            },
        ]
    )
    groups = {
        "Dip Buyer": ["dip_buyer"],
        "Turnover": ["turnover_timing_0.5"],
        "Anchor RUI": ["anchor_rui"],
    }

    matrix_rows, portfolio_row, _model_rows = calculate_monthly_matrix_data(
        trade_df, selected_year=2026, strategy_groups=groups
    )

    assert [row["name"] for row in matrix_rows] == ["Dip Buyer", "Turnover"]
    # Month 1: Dip Buyer +10.0%, Turnover +6.0% -> Portfolio average = +8.0% (not diluted by Anchor RUI)
    assert portfolio_row["months"][0] == pytest.approx(8.0)

    rp_weights = calculate_mean_variance_allocations(
        trade_df, groups, model_type="risk_parity"
    )
    assert rp_weights["Anchor RUI"] == 0.0
    assert sum(rp_weights.values()) == pytest.approx(1.0)


def test_benchmark_monthly_returns_close_to_close_preserves_overnight_gaps() -> None:
    """Close-to-close monthly benchmark returns must include overnight gaps and match gesamt."""
    prices_df = pd.DataFrame(
        [
            {"date": "2025-12-31", "open": 99.0, "close": 100.0},
            {"date": "2026-01-02", "open": 105.0, "close": 106.0},
            {"date": "2026-01-30", "open": 108.0, "close": 110.0},
            # Overnight gap between Jan close (110) and Feb open (115)
            {"date": "2026-02-02", "open": 115.0, "close": 116.0},
            {"date": "2026-02-27", "open": 118.0, "close": 121.0},
        ]
    )

    res = calculate_benchmark_monthly_returns(prices_df, "SPY (S&P 500)", 2026)

    # Jan: (110 - 100) / 100 = +10.0%; Feb: (121 - 110) / 110 = +10.0%; Gesamt: (121 - 100) / 100 = +21.0%
    assert res["months"][0] == pytest.approx(10.0)
    assert res["months"][1] == pytest.approx(10.0)
    assert res["gesamt"] == pytest.approx(21.0)


def test_monthly_matrix_compounds_unrounded_monthly_returns() -> None:
    """Verifies gesamt compounds unrounded monthly returns without 0.1% rounding drift."""
    # Each of 10 months has +0.04% (rounds to 0.0% for display, but unrounded compounds to +0.4%)
    rows = [
        {
            "strategy": "dip_buyer",
            "entry_date": f"2026-{month:02d}-05",
            "exit_date": f"2026-{month:02d}-10",
            "exit_date_dt": pd.Timestamp(f"2026-{month:02d}-10"),
            "realized_pnl": 0.4,
            "entry_price": 100.0,
            "initial_size": 10.0,
        }
        for month in range(1, 11)
    ]
    trade_df = pd.DataFrame(rows)
    groups = {"Dip Buyer": ["dip_buyer"]}

    matrix_rows, _portfolio_row, _model_rows = calculate_monthly_matrix_data(
        trade_df, selected_year=2026, strategy_groups=groups
    )

    assert all(val == 0.0 for val in matrix_rows[0]["months"][:10])
    assert matrix_rows[0]["gesamt"] == pytest.approx(0.4)


def test_resolve_strategy_series_normalizes_aliases_and_preserves_unknown() -> None:
    """Verifies resolve_strategy_series normalizes canonical aliases and falls back safely."""
    from app.tools.portfolio_analytics import (
        resolve_strategy_name,
        resolve_strategy_series,
    )

    assert resolve_strategy_name("DipBuyer") == "dip_buyer"
    assert resolve_strategy_name("TurnoverTiming_1.0") == "turnover_timing_1.0"
    assert resolve_strategy_name(" Custom_Unknown ") == "custom_unknown"

    series = pd.Series(["DipBuyer", "turnover 0.5", "UnknownStrat"])
    resolved = resolve_strategy_series(series)
    assert resolved.tolist() == ["dip_buyer", "turnover_timing_0.5", "unknownstrat"]


def test_calculate_monthly_matrix_data_include_models_false_matches_portfolio_row() -> (
    None
):
    """Verifies include_models=False skips model rows while preserving matrix and portfolio_row."""
    rows = [
        {
            "strategy": "dip_buyer",
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-10",
            "exit_date_dt": pd.Timestamp("2026-01-10"),
            "realized_pnl": 50.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "dip_buyer",
            "entry_date": "2026-02-05",
            "exit_date": "2026-02-10",
            "exit_date_dt": pd.Timestamp("2026-02-10"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]
    trade_df = pd.DataFrame(rows)
    groups = {"Dip Buyer": ["dip_buyer"]}

    full_matrix, full_portfolio, full_models = calculate_monthly_matrix_data(
        trade_df, selected_year=2026, strategy_groups=groups, include_models=True
    )
    fast_matrix, fast_portfolio, fast_models = calculate_monthly_matrix_data(
        trade_df, selected_year=2026, strategy_groups=groups, include_models=False
    )

    assert fast_matrix == full_matrix
    assert fast_portfolio == full_portfolio
    assert len(full_models) > 0
    assert fast_models == []


def test_monthly_matrix_january_uses_prior_year_walk_forward_weights() -> None:
    """January of a subsequent year must weight models using prior-year history."""
    rows = [
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2026-03-02",
            "exit_date": "2026-03-10",
            "exit_date_dt": pd.Timestamp("2026-03-10"),
            "realized_pnl": 150.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "dip_buyer",
            "symbol": "MSFT",
            "entry_date": "2026-09-01",
            "exit_date": "2026-09-10",
            "exit_date_dt": pd.Timestamp("2026-09-10"),
            "realized_pnl": 120.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "NVDA",
            "entry_date": "2026-04-01",
            "exit_date": "2026-04-10",
            "exit_date_dt": pd.Timestamp("2026-04-10"),
            "realized_pnl": -80.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "META",
            "entry_date": "2026-10-01",
            "exit_date": "2026-10-10",
            "exit_date_dt": pd.Timestamp("2026-10-10"),
            "realized_pnl": -60.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        # January 2027 realized returns: Dip Buyer +10.0%, Turnover -2.0%
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-12",
            "exit_date_dt": pd.Timestamp("2027-01-12"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "NVDA",
            "entry_date": "2027-01-05",
            "exit_date": "2027-01-15",
            "exit_date_dt": pd.Timestamp("2027-01-15"),
            "realized_pnl": -20.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]
    trades_dataframe = pd.DataFrame(rows)
    groups = {
        "Dip Buyer": ["dip_buyer"],
        "Turnover": ["turnover_timing_0.5"],
    }

    _, _, model_rows = calculate_monthly_matrix_data(
        trades_dataframe, selected_year=2027, strategy_groups=groups
    )
    models_by_key = {row["key"]: row for row in model_rows}

    # Equal Weight: (10.0 + (-2.0)) / 2 = +4.0%
    assert models_by_key["standard"]["months"][0] == pytest.approx(4.0)
    # EV/M assigns 100% weight to Dip Buyer (positive EV in 2026) -> +10.0%
    assert models_by_key["evm"]["months"][0] == pytest.approx(10.0)
    assert models_by_key["evm"]["gesamt"] == pytest.approx(10.0)
    # Max-Sharpe favors positive-mean Dip Buyer over negative-mean Turnover
    assert (
        models_by_key["max_sharpe"]["months"][0]
        > models_by_key["standard"]["months"][0]
    )


def test_monthly_matrix_january_includes_year_end_intraday_timestamp_and_blocks_lookahead() -> (
    None
):
    """Dec 31 intraday timestamps belong to Jan walk-forward; future 2027 trades must not."""
    base_rows = [
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2026-12-20",
            "exit_date": "2026-12-31 16:00:00",
            "exit_date_dt": pd.Timestamp("2026-12-31 16:00:00"),
            "realized_pnl": 200.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "NVDA",
            "entry_date": "2026-12-20",
            "exit_date": "2026-12-31 16:00:00",
            "exit_date_dt": pd.Timestamp("2026-12-31 16:00:00"),
            "realized_pnl": -100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-12",
            "exit_date_dt": pd.Timestamp("2027-01-12"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "NVDA",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-12",
            "exit_date_dt": pd.Timestamp("2027-01-12"),
            "realized_pnl": -20.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]
    future_row = {
        "strategy": "turnover_timing_0.5",
        "symbol": "NVDA",
        "entry_date": "2027-02-01",
        "exit_date": "2027-02-10",
        "exit_date_dt": pd.Timestamp("2027-02-10"),
        "realized_pnl": 50000.0,
        "entry_price": 100.0,
        "initial_size": 10.0,
    }
    groups = {
        "Dip Buyer": ["dip_buyer"],
        "Turnover": ["turnover_timing_0.5"],
    }

    _, _, baseline_models = calculate_monthly_matrix_data(
        pd.DataFrame(base_rows), selected_year=2027, strategy_groups=groups
    )
    _, _, perturbed_models = calculate_monthly_matrix_data(
        pd.DataFrame([*base_rows, future_row]),
        selected_year=2027,
        strategy_groups=groups,
    )

    baseline_by_key = {row["key"]: row for row in baseline_models}
    perturbed_by_key = {row["key"]: row for row in perturbed_models}

    # Dec 31 16:00 trade must be included -> EV/M gives 100% to Dip Buyer (+10.0%)
    assert baseline_by_key["evm"]["months"][0] == pytest.approx(10.0)
    # Future Feb 2027 outlier must not alter any model's January 2027 return
    for key in (
        "standard",
        "evm",
        "max_sharpe",
        "risk_parity",
        "active_vol_10",
        "active_vol_20",
    ):
        assert perturbed_by_key[key]["months"][0] == pytest.approx(
            baseline_by_key[key]["months"][0]
        )


def test_monthly_matrix_january_falls_back_to_equal_weight_without_prior_history() -> (
    None
):
    """When no prior-year trades exist, all January models fall back to Equal Weight."""
    rows = [
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-12",
            "exit_date_dt": pd.Timestamp("2027-01-12"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "turnover_timing_0.5",
            "symbol": "NVDA",
            "entry_date": "2027-01-05",
            "exit_date": "2027-01-15",
            "exit_date_dt": pd.Timestamp("2027-01-15"),
            "realized_pnl": -20.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]
    groups = {
        "Dip Buyer": ["dip_buyer"],
        "Turnover": ["turnover_timing_0.5"],
    }

    _, _, model_rows = calculate_monthly_matrix_data(
        pd.DataFrame(rows), selected_year=2027, strategy_groups=groups
    )
    models_by_key = {row["key"]: row for row in model_rows}

    assert models_by_key["standard"]["months"][0] == pytest.approx(4.0)
    for key in ("evm", "max_sharpe", "risk_parity", "active_vol_10"):
        assert models_by_key[key]["months"][0] == pytest.approx(4.0)
    assert models_by_key["active_vol_20"]["months"][0] == pytest.approx(8.0)


def test_monthly_matrix_january_unseen_strategy_gets_zero_weight_without_lookahead() -> (
    None
):
    """A strategy with 0 trades in 2026 must receive 0% walk-forward weight in Jan 2027."""
    rows = [
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2026-06-01",
            "exit_date": "2026-06-10",
            "exit_date_dt": pd.Timestamp("2026-06-10"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "dip_buyer",
            "symbol": "MSFT",
            "entry_date": "2026-09-01",
            "exit_date": "2026-09-10",
            "exit_date_dt": pd.Timestamp("2026-09-10"),
            "realized_pnl": 80.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        # Jan 2027: Dip Buyer +10.0%, brand-new Anchor RUI -6.0%
        {
            "strategy": "dip_buyer",
            "symbol": "AAPL",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-12",
            "exit_date_dt": pd.Timestamp("2027-01-12"),
            "realized_pnl": 100.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "strategy": "anchor_rui",
            "symbol": "JNJ",
            "entry_date": "2027-01-04",
            "exit_date": "2027-01-20",
            "exit_date_dt": pd.Timestamp("2027-01-20"),
            "realized_pnl": -60.0,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]
    groups = {
        "Dip Buyer": ["dip_buyer"],
        "Anchor RUI": ["anchor_rui"],
    }

    _, _, model_rows = calculate_monthly_matrix_data(
        pd.DataFrame(rows), selected_year=2027, strategy_groups=groups
    )
    models_by_key = {row["key"]: row for row in model_rows}

    assert models_by_key["standard"]["months"][0] == pytest.approx(2.0)
    for key in ("evm", "max_sharpe", "risk_parity", "active_vol_10"):
        assert models_by_key[key]["months"][0] == pytest.approx(10.0)
    assert models_by_key["active_vol_20"]["months"][0] == pytest.approx(20.0)
