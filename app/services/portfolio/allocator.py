import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ...config import PortfolioConfig
from ...const import STRATEGY_REGISTRY, Strategies, resolve_strategy_enum
from ...database.repositories.base import to_boundary_decimal_or_zero
from ...tools.formatting import parse_signal_context

logger = logging.getLogger(__name__)

_ZERO_DECIMAL = Decimal("0")


@dataclass(frozen=True)
class AllocationResult:
    size: int
    budget_used: Decimal
    risk_amount: Decimal
    reason: str


class PortfolioAllocator:
    """Calculates the position size based on Strategy Rules."""

    def __init__(self, portfolio_config: PortfolioConfig | None = None) -> None:
        """Initializes allocator with optional custom sizing limits."""
        self.portfolio_config = portfolio_config or PortfolioConfig()

    def allocate(self, trade: dict[str, Any]) -> AllocationResult:
        """Allocates position sizing and risk budget based on trade strategy."""
        raw_strategy = str(trade.get("strategy", "")).lower()
        strategy_enum = self._resolve_strategy_enum(raw_strategy)
        symbol = str(trade.get("symbol", "UNKNOWN"))
        entry_price = to_boundary_decimal_or_zero(trade.get("entry_price"))

        if entry_price <= _ZERO_DECIMAL:
            return AllocationResult(
                0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Invalid Entry Price"
            )

        if not strategy_enum:
            logger.warning(
                "[%s] Unknown Strategy for Allocation: %s", symbol, raw_strategy
            )
            return AllocationResult(0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Unknown Strategy")

        if strategy_enum in (
            Strategies.HoldTarget,
            Strategies.CrocSetup,
            Strategies.SplitTarget,
        ):
            return self._allocate_risk_strategy(
                trade, symbol, strategy_enum, entry_price
            )

        metadata = STRATEGY_REGISTRY.get(strategy_enum)
        label = metadata.allocator_label if metadata else ""
        if label:
            return self._allocate_budget_strategy(strategy_enum, entry_price, label)

        logger.warning("[%s] Unhandled Strategy Enum: %s", symbol, strategy_enum)
        return AllocationResult(0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Unhandled Strategy")

    def _resolve_strategy_enum(self, raw_strategy: str) -> Strategies | None:
        """Resolves strategy string to canonical Strategies enum."""
        resolved = resolve_strategy_enum(raw_strategy)
        if resolved is not None:
            return resolved

        for option in Strategies:
            if raw_strategy.startswith(option.value):
                return option

        return None

    def _allocate_budget_strategy(
        self,
        strategy_enum: Strategies,
        entry_price: Decimal,
        label: str,
    ) -> AllocationResult:
        """Allocates sizing for budget-based strategies."""
        budget = to_boundary_decimal_or_zero(
            self.portfolio_config.get_budget(strategy_enum.value)
        )
        size = int(budget / entry_price)
        if size < 1:
            return AllocationResult(0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Price > Budget")

        return AllocationResult(
            size=size,
            budget_used=budget,
            risk_amount=_ZERO_DECIMAL,
            reason=f"{label} Budget ({budget})",
        )

    def _allocate_risk_strategy(
        self,
        trade: dict[str, Any],
        symbol: str,
        strategy_enum: Strategies,
        entry_price: Decimal,
    ) -> AllocationResult:
        """Allocates sizing for fixed-risk strategies (HoldTarget, CrocSetup, SplitTarget)."""
        stop_loss = to_boundary_decimal_or_zero(trade.get("current_stop_loss"))
        direction = self._extract_direction(trade, symbol)

        if direction == "short":
            is_invalid_stop_loss = (
                stop_loss <= _ZERO_DECIMAL or stop_loss <= entry_price
            )
        else:
            is_invalid_stop_loss = (
                stop_loss <= _ZERO_DECIMAL or stop_loss >= entry_price
            )

        if is_invalid_stop_loss:
            logger.warning(
                "[%s] Invalid SL (%s) for Risk Calculation. Entry: %s, Direction: %s",
                symbol,
                stop_loss,
                entry_price,
                direction,
            )
            return AllocationResult(
                0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Invalid Stop Loss"
            )

        risk_per_share = abs(entry_price - stop_loss)
        strategy_key = (
            Strategies.HoldTarget.value
            if strategy_enum in (Strategies.CrocSetup, Strategies.SplitTarget)
            else strategy_enum.value
        )
        risk_amount = to_boundary_decimal_or_zero(
            self.portfolio_config.get_risk_amount(strategy_key)
        )
        if risk_amount <= _ZERO_DECIMAL:
            risk_amount = Decimal("100.0")

        size = int(risk_amount / risk_per_share)
        if size < 1:
            return AllocationResult(
                0, _ZERO_DECIMAL, _ZERO_DECIMAL, "Risk/Share > Risk Amount"
            )

        total_budget = Decimal(str(size)) * entry_price
        return AllocationResult(
            size=size,
            budget_used=total_budget,
            risk_amount=risk_amount,
            reason=f"HoldTarget Fixed Risk ({risk_amount})",
        )

    def _extract_direction(self, trade: dict[str, Any], symbol: str) -> str:
        """Extracts order direction from trade context."""
        try:
            context = parse_signal_context(
                trade.get("signal_context"), raise_on_error=True
            )
        except ValueError as decode_error:
            logger.warning(
                "[%s] Failed to decode signal_context: %s",
                symbol,
                decode_error,
            )
            return "long"
        return str(context.get("direction", "long"))
