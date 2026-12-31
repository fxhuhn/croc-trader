"""Extended unit tests for app/services/portfolio/allocator.py."""

from app.config import PortfolioConfig, PortfolioStrategyConfig
from app.services.portfolio.allocator import AllocationResult, PortfolioAllocator


def test_allocator_prefix_turnover_matching() -> None:
    """Tests strategy resolution using prefix matching for Turnover variants."""
    allocator = PortfolioAllocator()
    trade = {
        "symbol": "AAPL",
        "strategy": "turnover_timing_custom_variant_v1",
        "entry_price": 50.0,
    }
    res = allocator.allocate(trade)
    assert res.size == 50  # 2500 / 50
    assert "Turnover Budget" in res.reason


def test_allocator_context_decoding_and_dict() -> None:
    """Tests signal_context decoding error handling and raw dict context."""
    allocator = PortfolioAllocator()

    # Invalid JSON string in signal_context
    trade_bad_json = {
        "symbol": "AAPL",
        "strategy": "hold_target",
        "entry_price": 100.0,
        "current_stop_loss": 90.0,
        "signal_context": "{invalid_json: ",
    }
    res_bad = allocator.allocate(trade_bad_json)
    assert res_bad.size == 10  # Risk: 100 / (100 - 90) = 10 shares

    # Dict signal_context for short position
    trade_short = {
        "symbol": "AAPL",
        "strategy": "hold_target",
        "entry_price": 100.0,
        "current_stop_loss": 110.0,
        "signal_context": {"direction": "short"},
    }
    res_short = allocator.allocate(trade_short)
    assert res_short.size == 10  # Risk: 100 / (110 - 100) = 10 shares

    # Invalid SL for short position (SL <= entry)
    trade_short_bad_sl = {
        "symbol": "AAPL",
        "strategy": "hold_target",
        "entry_price": 100.0,
        "current_stop_loss": 95.0,
        "signal_context": {"direction": "short"},
    }
    res_short_bad = allocator.allocate(trade_short_bad_sl)
    assert res_short_bad.reason == "Invalid Stop Loss"


def test_allocator_croc_setup_and_zero_risk_amount() -> None:
    """Tests risk amount fallback when risk_amount <= 0 or croc_setup/split_target strategy_key."""
    cfg = PortfolioConfig(hold_target=PortfolioStrategyConfig(risk_amount=0.0))
    allocator = PortfolioAllocator(portfolio_config=cfg)

    trade_croc = {
        "symbol": "AAPL",
        "strategy": "croc_setup",
        "entry_price": 100.0,
        "current_stop_loss": 90.0,
    }
    res = allocator.allocate(trade_croc)
    assert res.risk_amount == 100.0  # Fallback to 100.0
    assert res.size == 10


def test_allocator_budget_exceeded_for_all_fixed_budget_strategies() -> None:
    """Tests price > budget branch (size < 1) across all fixed budget strategies."""
    cfg = PortfolioConfig(
        two_percent=PortfolioStrategyConfig(budget=10.0),
        ndx_momentum=PortfolioStrategyConfig(budget=10.0),
        tgim=PortfolioStrategyConfig(budget=10.0),
        bridge_scout=PortfolioStrategyConfig(budget=10.0),
        bounce_bandit=PortfolioStrategyConfig(budget=10.0),
    )
    allocator = PortfolioAllocator(portfolio_config=cfg)

    for strat_name in [
        "two_percent",
        "ndx_momentum",
        "tgim",
        "bridge_scout",
        "bounce_bandit",
    ]:
        trade = {
            "symbol": "HIGH_PRICE",
            "strategy": strat_name,
            "entry_price": 100.0,  # Price 100 > Budget 10
        }
        res = allocator.allocate(trade)
        assert res.size == 0
        assert res.reason == "Price > Budget"


def test_allocator_valid_allocations_for_all_strategies() -> None:
    """Tests successful allocation for TwoPercent, NDXMomentum, TGIM, BridgeScout, BounceBandit."""
    allocator = PortfolioAllocator()

    for strat_name in [
        "two_percent",
        "ndx_momentum",
        "tgim",
        "bridge_scout",
        "bounce_bandit",
    ]:
        trade = {
            "symbol": "AAPL",
            "strategy": strat_name,
            "entry_price": 100.0,
        }
        res = allocator.allocate(trade)
        assert res.size > 0
        assert isinstance(res, AllocationResult)


def test_allocator_exact_boundary_mutants_size_one_stop_loss_and_strategy_keys() -> (
    None
):
    """Closes logic mutants: size == 1, stop_loss == 0 / == entry_price, CrocSetup risk key, and result fields."""
    from decimal import Decimal
    from unittest.mock import MagicMock

    # 1. Exact size == 1 in risk-based allocation (kills size < 1 -> size <= 1 / size < 2)
    mock_config = MagicMock()
    mock_config.get_risk_amount.side_effect = lambda key: (
        Decimal("50.0") if key == "hold_target" else Decimal("10.0")
    )
    allocator = PortfolioAllocator(portfolio_config=mock_config)

    exact_one_share = allocator.allocate(
        {
            "symbol": "ONE",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 50.0,  # risk_per_share == 50 == risk_amount -> size == 1
        }
    )
    assert exact_one_share.size == 1
    assert exact_one_share.budget_used == Decimal("100.0")
    assert exact_one_share.risk_amount == Decimal("50.0")

    # 2. CrocSetup / SplitTarget must resolve risk_amount via 'hold_target' key (kills in -> not in)
    croc_res = allocator.allocate(
        {
            "symbol": "CROC",
            "strategy": "croc_setup",
            "entry_price": 100.0,
            "current_stop_loss": 90.0,
        }
    )
    assert croc_res.size == 5  # 50.0 / 10.0, NOT 10.0 / 10.0 == 1
    mock_config.get_risk_amount.assert_called_with("hold_target")

    # 3. Stop-loss exact boundaries: stop_loss == 0 and stop_loss == entry_price (Long & Short)
    for trade in [
        {
            "symbol": "L0",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 0.0,
        },
        {
            "symbol": "LEQ",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 100.0,
        },
        {
            "symbol": "S0",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 0.0,
            "signal_context": '{"direction": "short"}',
        },
        {
            "symbol": "SEQ",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 100.0,
            "signal_context": '{"direction": "short"}',
        },
    ]:
        invalid = allocator.allocate(trade)
        assert invalid.size == 0
        assert invalid.budget_used == Decimal("0.00")
        assert invalid.risk_amount == Decimal("0.00")
        assert invalid.reason == "Invalid Stop Loss"

    # 4. Risk/Share > Risk Amount exact return fields
    too_risky = allocator.allocate(
        {
            "symbol": "BIGRISK",
            "strategy": "hold_target",
            "entry_price": 100.0,
            "current_stop_loss": 40.0,  # risk/share 60 > risk_amount 50 -> size 0
        }
    )
    assert too_risky.size == 0
    assert too_risky.budget_used == Decimal("0.00")
    assert too_risky.risk_amount == Decimal("0.00")
    assert too_risky.reason == "Risk/Share > Risk Amount"

    # 5. Unknown Strategy exact return fields
    unknown = allocator.allocate(
        {"symbol": "UNK", "strategy": "totally_unknown", "entry_price": 100.0}
    )
    assert unknown.size == 0
    assert unknown.budget_used == Decimal("0.00")
    assert unknown.risk_amount == Decimal("0.00")
    assert unknown.reason == "Unknown Strategy"
