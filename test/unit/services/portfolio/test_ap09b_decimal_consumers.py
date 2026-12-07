"""Platin boundary, property, and precision tests for AP-09b Decimal consumers."""

from decimal import ROUND_DOWN, Decimal
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.config import PortfolioConfig, PortfolioStrategyConfig
from app.mcp.tools.portfolio import get_portfolio_summary
from app.services.portfolio.allocator import PortfolioAllocator
from app.services.trade_manager.reality_check import to_decimal


def test_allocator_returns_exact_decimal_budget_and_risk() -> None:
    """Verifies AllocationResult exposes exact Decimal budget_used and risk_amount."""
    config = PortfolioConfig(
        dip_buyer=PortfolioStrategyConfig(budget=2500.50),
        hold_target=PortfolioStrategyConfig(risk_amount=125.75),
    )
    allocator = PortfolioAllocator(portfolio_config=config)

    budget_result = allocator.allocate(
        {"symbol": "AAPL", "strategy": "dip_buyer", "entry_price": Decimal("100.10")}
    )
    assert budget_result.size == 24
    assert isinstance(budget_result.budget_used, Decimal)
    assert isinstance(budget_result.risk_amount, Decimal)
    assert budget_result.budget_used == Decimal("2500.5")
    assert budget_result.risk_amount == Decimal("0")

    risk_result = allocator.allocate(
        {
            "symbol": "MSFT",
            "strategy": "hold_target",
            "entry_price": Decimal("100.30"),
            "current_stop_loss": Decimal("90.30"),
        }
    )
    assert risk_result.size == 12
    assert isinstance(risk_result.budget_used, Decimal)
    assert isinstance(risk_result.risk_amount, Decimal)
    assert risk_result.budget_used == Decimal("1203.60")
    assert risk_result.risk_amount == Decimal("125.75")


@pytest.mark.parametrize(
    "bad_price",
    [None, float("nan"), float("inf"), Decimal("NaN"), Decimal("-10.0"), "bad"],
)
def test_allocator_rejects_degenerate_entry_price(bad_price: object) -> None:
    """Verifies degenerate entry_price values never crash allocator."""
    allocator = PortfolioAllocator()
    result = allocator.allocate(
        {"symbol": "AAPL", "strategy": "dip_buyer", "entry_price": bad_price}
    )
    assert result.size == 0
    assert result.budget_used == Decimal("0")
    assert result.risk_amount == Decimal("0")
    assert result.reason == "Invalid Entry Price"


@given(
    budget=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("100000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    entry_price=st.decimals(
        min_value=Decimal("1.00"),
        max_value=Decimal("10000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_allocator_budget_sizing_never_exceeds_budget(
    budget: Decimal,
    entry_price: Decimal,
) -> None:
    """Property: allocated size * entry_price never exceeds configured strategy budget."""
    config = PortfolioConfig(
        dip_buyer=PortfolioStrategyConfig(budget=float(budget)),
    )
    allocator = PortfolioAllocator(portfolio_config=config)
    result = allocator.allocate(
        {"symbol": "SPY", "strategy": "dip_buyer", "entry_price": entry_price}
    )
    assert isinstance(result.budget_used, Decimal)
    assert Decimal(result.size) * entry_price <= Decimal(str(float(budget)))


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (Decimal("2.345"), Decimal("2.35")),
        (Decimal("2.355"), Decimal("2.36")),
        ("0.005", Decimal("0.01")),
        (0.005, Decimal("0.01")),
        (None, Decimal("0.00")),
        (True, Decimal("0.00")),
        (float("nan"), Decimal("0.00")),
        (float("inf"), Decimal("0.00")),
        ("not-a-number", Decimal("0.00")),
    ],
)
def test_reality_check_to_decimal_uses_explicit_half_up_rounding(
    raw_value: object,
    expected: Decimal,
) -> None:
    """Verifies to_decimal applies ROUND_HALF_UP and handles degenerate inputs."""
    assert to_decimal(raw_value) == expected


def test_reality_check_to_decimal_supports_custom_quantum_and_rounding() -> None:
    """Verifies explicit tick-size quantization and unrounded preservation."""
    assert to_decimal("1.23456", quantum=Decimal("0.0001")) == Decimal("1.2346")
    assert to_decimal(
        "1.23456", quantum=Decimal("0.0001"), rounding=ROUND_DOWN
    ) == Decimal("1.2345")
    assert to_decimal("1.234567", quantum=None) == Decimal("1.234567")


def test_mcp_portfolio_summary_rounds_strategy_breakdown_without_float_drift() -> None:
    """Verifies get_portfolio_summary accumulates in Decimal and rounds per strategy."""
    fake_service = MagicMock()
    fake_service.get_trades.return_value = [
        {
            "strategy": "dip_buyer",
            "current_size": 1,
            "entry_price": Decimal("0.10"),
            "unrealized_pnl": Decimal("0.105"),
        },
        {
            "strategy": "dip_buyer",
            "current_size": 1,
            "entry_price": Decimal("0.20"),
            "unrealized_pnl": Decimal("0.205"),
        },
    ]

    with patch(
        "app.mcp.tools.portfolio.get_trade_view_service", return_value=fake_service
    ):
        summary = get_portfolio_summary()

    assert summary["active_positions_count"] == 2
    assert summary["total_invested"] == 0.3
    assert summary["total_unrealized_pnl"] == 0.31
    assert summary["strategy_breakdown"]["dip_buyer"] == {
        "count": 2,
        "invested": 0.3,
        "unrealized_pnl": 0.31,
    }
