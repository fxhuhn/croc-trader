"""Unit and property tests for AP-09c Decimal config, TradeData types, and BaseTradeStrategy."""

from decimal import Decimal
from typing import get_args

import pytest

from app.config import PortfolioConfig, PortfolioStrategyConfig, _parse_portfolio_config
from app.services.trade_manager.strategies.dip_buyer import DipBuyerStrategy
from app.types import TimeInForce, TradeData


def test_portfolio_config_uses_exact_decimal_fields() -> None:
    """Verifies PortfolioStrategyConfig and PortfolioConfig expose exact Decimal values."""
    config = PortfolioConfig()
    assert isinstance(config.dip_buyer.budget, Decimal)
    assert config.get_budget("dip_buyer") == Decimal("2500")
    assert config.get_budget("turnover_timing_0.5") == Decimal("2500")
    assert config.get_risk_amount("hold_target") == Decimal("100")
    assert config.get_budget("nonexistent_strategy") == Decimal("0")
    assert config.get_risk_amount("nonexistent_strategy") == Decimal("0")


@pytest.mark.parametrize(
    ("raw_budget", "raw_risk", "expected_budget", "expected_risk"),
    [
        (2500.25, 100.5, Decimal("2500.25"), Decimal("100.5")),
        ("3000.75", "75.25", Decimal("3000.75"), Decimal("75.25")),
        (Decimal("1234.56"), Decimal("50"), Decimal("1234.56"), Decimal("50")),
        (None, float("nan"), Decimal("0"), Decimal("0")),
        (True, float("inf"), Decimal("0"), Decimal("0")),
    ],
)
def test_portfolio_strategy_config_normalizes_inputs_to_decimal(
    raw_budget: object,
    raw_risk: object,
    expected_budget: Decimal,
    expected_risk: Decimal,
) -> None:
    """Verifies __post_init__ safely normalizes legacy numeric/degenerate values to Decimal."""
    parsed = _parse_portfolio_config(
        {
            "strategies": {
                "dip_buyer": {"budget": raw_budget, "risk_amount": raw_risk},
            }
        }
    )
    assert parsed.dip_buyer == PortfolioStrategyConfig(
        budget=expected_budget, risk_amount=expected_risk
    )
    assert isinstance(parsed.dip_buyer.budget, Decimal)
    assert isinstance(parsed.dip_buyer.risk_amount, Decimal)


def test_time_in_force_includes_gtd_and_trade_data_accepts_decimal() -> None:
    """Verifies TimeInForce includes GTD and TradeData supports int id and Decimal money."""
    assert "GTD" in get_args(TimeInForce)
    sample: TradeData = {
        "id": 42,
        "symbol": "AAPL",
        "strategy": "dip_buyer",
        "entry_price": Decimal("150.25"),
        "budget": Decimal("2500.00"),
        "realized_pnl": Decimal("12.50"),
    }
    assert sample["id"] == 42
    assert sample["realized_pnl"] == Decimal("12.50")


def test_base_trade_strategy_preserves_decimal_in_transitions_and_budget() -> None:
    """Verifies BaseTradeStrategy emits Decimal realized_pnl and budget without float downgrade."""
    strategy = DipBuyerStrategy()
    trade: TradeData = {
        "id": 7,
        "symbol": "AAPL",
        "strategy": "dip_buyer",
        "entry_price": Decimal("100.10"),
        "current_size": 10,
        "realized_pnl": Decimal("0.10"),
    }

    closed = strategy._close_trade(trade, 100.30, "TARGET", "2026-08-28")
    assert isinstance(closed.updates["realized_pnl"], Decimal)
    assert closed.updates["realized_pnl"] == Decimal("2.10")

    invalidated = strategy._build_invalidation_transition("2026-08-28", "EXPIRED")
    assert isinstance(invalidated.updates["realized_pnl"], Decimal)
    assert invalidated.updates["realized_pnl"] == Decimal("0")

    budget = strategy._get_strategy_budget(trade, Decimal("1234.56"))
    assert isinstance(budget, Decimal)
    assert budget == Decimal("1234.56")


def test_config_manager_default_yaml_roundtrip_is_safe_loadable(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: generated default settings.yaml must not contain !!python/object tags."""
    from pathlib import Path

    import app.config as config_module

    temp_config = Path(str(tmp_path)) / "settings.yaml"
    monkeypatch.setattr(config_module, "CONFIG_FILE", temp_config)

    # First instantiation creates default settings.yaml
    first = config_module.ConfigManager()
    assert temp_config.exists()
    raw_yaml = temp_config.read_text(encoding="utf-8")
    assert "!!python/object" not in raw_yaml

    # Second instantiation reloads it via yaml.safe_load without ConstructorError
    second = config_module.ConfigManager()
    assert second.app.portfolio.get_budget(
        "dip_buyer"
    ) == first.app.portfolio.get_budget("dip_buyer")
    assert second.app.portfolio.get_budget("dip_buyer") == Decimal("2500")
