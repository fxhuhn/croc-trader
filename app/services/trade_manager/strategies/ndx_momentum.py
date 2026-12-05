import logging
import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import final, override

import pandas as pd

from ....const import Strategies
from ....models import Order
from ....types import TradeData
from ...screener.strategies.ndx_momentum import NDXMomentumConfiguration
from ..types import TradeTransition
from .abstract import (
    BaseTradeStrategy,
    OrderOptions,
    calculate_budget_position_quantity,
)

logger = logging.getLogger(__name__)


def _extract_valid_open_price(candle: pd.Series) -> float | None:
    """Extracts a finite, strictly positive open price from a candle, or None."""
    raw_open = candle.get("open")
    if raw_open is None or pd.isna(raw_open):
        return None
    try:
        fill_price = float(raw_open)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fill_price) or fill_price <= 0:
        return None
    return fill_price


def ndx_created_trade_sort_key(trade: dict[str, object]) -> tuple[float, str]:
    """Deterministic sort key ordering CREATED NDX trades by momentum_score descending."""
    raw_score = BaseTradeStrategy._get_context_value(trade, "momentum_score")
    try:
        score = float(str(raw_score)) if raw_score is not None else float("-inf")
    except (ValueError, TypeError):
        score = float("-inf")
    return (-score, str(trade.get("symbol", "")))


@dataclass(frozen=True)
class _RebalanceCache:
    """Typed immutable cache for the monthly rebalance leader lookup."""

    cache_key: str
    latest_signal_date: str
    leaders_symbols: frozenset[str] = field(default_factory=frozenset)


@final
class NDXMomentumTradeStrategy(BaseTradeStrategy):
    """NDX Momentum Strategy implementation for monthly rebalancing."""

    name = Strategies.NDXMomentum
    MIN_HISTORY_FOR_MONTH_SWITCH: int = 2
    _rebalance_cache: _RebalanceCache | None = None

    def __init__(
        self,
        configuration: NDXMomentumConfiguration | None = None,
    ) -> None:
        super().__init__()
        self.configuration = configuration or NDXMomentumConfiguration()

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Evaluates and executes entry for a candidate trade.

        This method checks for market regime favorability (based on regime_mode)
        and ensures no duplicate positions exist before activating a trade
        at the current market open.

        Args:
            trade: The candidate trade data.
            candle: The current daily price candle.
            dataframe_history: The historical data leading up to the target date.
            active_symbols: Set of symbols with currently active positions.

        Returns:
            TradeTransition | None: Computed transition if entry occurred.
        """
        # 1. Regime Check
        symbol = trade.get("symbol")
        regime_rejection = self._evaluate_regime_rejection_reason(trade)
        if regime_rejection is not None:
            return self._reject_setup(trade, str(candle["date"]), regime_rejection)

        # 2. Duplicate Check (Active positions in the same strategy)
        if active_symbols and symbol in active_symbols:
            return self._reject_setup(
                trade, str(candle["date"]), "Position already exists"
            )

        # 3. Execution (Market On Open)
        # We ensure at least one trading day has passed since the signal
        # to avoid look-ahead bias (entering on the same day as the screen).
        trading_days_passed = self._get_trading_days_post_signal(
            trade, dataframe_history
        )
        if trading_days_passed < 1:
            return None

        # 4. Portfolio Capacity Check (evaluated after Tag-1 exits have settled)
        max_positions = self.configuration.maximum_ticker_count
        if active_symbols is not None and len(active_symbols) >= max_positions:
            return self._reject_setup(
                trade,
                str(candle["date"]),
                f"Max positions reached ({max_positions})",
            )

        date_string = str(candle["date"])
        fill_price = _extract_valid_open_price(candle)
        if fill_price is None:
            return None

        return self._execute_activation(
            trade, fill_price, "REBALANCE_ENTRY", date_string
        )

    def _is_month_switch(self, dataframe_history: pd.DataFrame) -> bool:
        """Determines if the current candle represents a month transition.

        Args:
            dataframe_history: Historical price data.

        Returns:
            bool: True if the current date is in a different month/year
                than the previous date.
        """
        if len(dataframe_history) < self.MIN_HISTORY_FOR_MONTH_SWITCH:
            return False

        current_candle = dataframe_history.iloc[-1]
        previous_candle = dataframe_history.iloc[-2]
        current_date = pd.Timestamp(current_candle["date"])
        previous_date = pd.Timestamp(previous_candle["date"])

        return bool(
            current_date.month != previous_date.month
            or current_date.year != previous_date.year
        )

    def _is_month_switch_order(
        self, dataframe_history: pd.DataFrame, reference_date: str | None
    ) -> bool:
        """Determines if there is a month switch between last historical date and target date.

        Used in order generation to correctly identify a month switch before the new month's
        first daily candle has been recorded in the database.
        """
        if dataframe_history.empty:
            return False

        last_candle_date_str = str(dataframe_history.iloc[-1]["date"])
        try:
            last_date = pd.Timestamp(last_candle_date_str)
        except (ValueError, TypeError):
            return False

        if reference_date:
            try:
                reference_timestamp = pd.Timestamp(reference_date)
                return bool(
                    reference_timestamp.month != last_date.month
                    or reference_timestamp.year != last_date.year
                )

            except (ValueError, TypeError) as error:
                logger.warning(
                    "Failed to parse reference_date '%s' for month switch check: %s",
                    reference_date,
                    error,
                )

        # Fallback to the standard candle-to-candle comparison
        return self._is_month_switch(dataframe_history)

    @staticmethod
    def extract_latest_leaders(
        all_strategy_trades: list[dict[str, object]],
    ) -> set[str]:
        """Pure helper to extract the latest signal date's leaders from strategy trades."""
        latest_signal_date = "0000-00-00"
        leaders_symbols: set[str] = set()

        for trade in all_strategy_trades:
            date_value = BaseTradeStrategy._get_context_value(trade, "date")
            date_str = str(date_value) if date_value else "0000-00-00"
            symbol_str = str(trade.get("symbol", ""))
            if not symbol_str:
                continue
            if date_str > latest_signal_date:
                latest_signal_date = date_str
                leaders_symbols = {symbol_str}
            elif date_str == latest_signal_date:
                leaders_symbols.add(symbol_str)
        return leaders_symbols

    @override
    def _do_manage_active_trade(
        self,
        trade: TradeData,
        current_candle: pd.Series,
        date_string: str,
        dataframe_history: pd.DataFrame,
        latest_leaders: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Manages an active position during the monthly rebalance cycle.
        """
        if not self._is_month_switch(dataframe_history):
            return None

        symbol = trade.get("symbol")

        leaders_symbols = latest_leaders or set()

        # 2. Check if current trade symbol is still in the latest batch of leaders
        # We only exit if the symbol is NOT in the latest winners list.
        # This allows positions to persist across months without unnecessary turnover.
        if symbol not in leaders_symbols:
            logger.info(
                "[%s] Symbol %s dropped from leaders list in rebalance",
                self.name,
                symbol,
            )
            exit_price = float(current_candle["open"])
            return self._close_trade(trade, exit_price, "REBALANCE_EXIT", date_string)

        return None

    @override
    def _generate_exit_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        symbol = trade.get("symbol", "UNKNOWN")

        if not self._is_month_switch_order(dataframe_history, reference_date):
            return None

        leaders_symbols = created_symbols or set()

        if symbol not in leaders_symbols:
            quantity = int(trade.get("current_size") or 0)
            if quantity <= 0:
                return None

            return self._create_exit_order(
                symbol=symbol,
                quantity=quantity,
                price=Decimal("0.0"),
                options=OrderOptions(
                    order_type="MKT",
                    time_in_force="OPG",
                    order_id=f"{symbol}_{self.name}_EXIT",
                ),
            )
        return None

    def _evaluate_regime_rejection_reason(self, trade: TradeData) -> str | None:
        """Evaluates whether the trade fails the configured market regime filter.

        Returns a rejection reason when the regime gate blocks entry, or None
        when entry is permitted.
        """
        regime_mode = self.configuration.regime_mode
        if regime_mode == "none":
            return None

        qqq_regime = self._get_context_value(trade, "qqq_regime")
        breadth_regime = self._get_context_value(trade, "breadth_regime")

        if regime_mode == "combined":
            if qqq_regime != "BULL" or breadth_regime != "BULL":
                return f"Combined Regime: QQQ={qqq_regime}, Breadth={breadth_regime}"
        elif regime_mode == "breadth_only":
            if breadth_regime != "BULL":
                return f"Breadth Regime: {breadth_regime}"
        elif qqq_regime != "BULL":
            return f"QQQ Regime: {qqq_regime}"

        return None

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        symbol = trade.get("symbol", "UNKNOWN")

        regime_rejection = self._evaluate_regime_rejection_reason(trade)
        if regime_rejection is not None:
            logger.info(
                "[%s] Skipping entry order for %s (%s)",
                self.name,
                symbol,
                regime_rejection,
            )
            return None

        # Determine specific budget for this position
        trade_budget = self._get_strategy_budget(trade, budget)

        # Calculate quantity based on the most recent closing price
        if dataframe_history.empty:
            return None

        last_closing_price = float(dataframe_history.iloc[-1]["close"])
        if last_closing_price <= 0:
            return None

        shares_quantity = calculate_budget_position_quantity(
            Decimal(str(trade_budget)), Decimal(str(last_closing_price))
        )
        if shares_quantity <= 0:
            return None

        return self._create_entry_order(
            symbol=symbol,
            quantity=shares_quantity,
            entry_price=Decimal("0.0"),
            options=OrderOptions(
                order_type="MKT",
                time_in_force="OPG",
                order_id=f"{symbol}_{self.name}",
            ),
        )
