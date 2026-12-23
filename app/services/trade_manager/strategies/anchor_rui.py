"""Anchor RUI Trade Manager strategy for monthly low-volatility rebalancing."""

import logging
import math
from decimal import Decimal
from typing import final, override

import pandas as pd

from ....const import Strategies
from ....models import Order
from ....types import TradeData
from ...screener.strategies.anchor_rui import AnchorRUIConfiguration
from ..types import TradeTransition
from .abstract import (
    BaseTradeStrategy,
    OrderOptions,
    calculate_budget_position_quantity,
    extract_valid_open_price,
)

logger = logging.getLogger(__name__)


def anchor_rui_created_trade_sort_key(
    trade: dict[str, object],
) -> tuple[int, float, str]:
    """Deterministic sort key ordering CREATED Anchor RUI trades by rank ascending."""
    raw_rank = BaseTradeStrategy._get_context_value(trade, "rank")
    try:
        rank = int(str(raw_rank)) if raw_rank is not None else 10_000
    except (ValueError, TypeError):
        rank = 10_000

    raw_volatility = BaseTradeStrategy._get_context_value(trade, "daily_volatility")
    try:
        volatility = (
            float(str(raw_volatility)) if raw_volatility is not None else float("inf")
        )
    except (ValueError, TypeError):
        volatility = float("inf")

    return (rank, volatility, str(trade.get("symbol", "")))


@final
class AnchorRUITradeStrategy(BaseTradeStrategy):
    """Trade Manager handler for monthly Anchor RUI portfolio rebalancing."""

    name = Strategies.AnchorRUI
    MIN_HISTORY_FOR_MONTH_SWITCH: int = 2

    def __init__(
        self,
        configuration: AnchorRUIConfiguration | None = None,
    ) -> None:
        super().__init__()
        self.configuration = configuration or AnchorRUIConfiguration()

    @staticmethod
    def extract_latest_leaders(
        all_strategy_trades: list[dict[str, object]],
    ) -> set[str]:
        """Extracts symbols from the latest signal date permitted to be held.

        When the latest month-end signal has market_regime == 'CASH', returns
        an empty set so all active positions exit at the next month open.
        """
        latest_signal_date = "0000-00-00"
        latest_trades: list[dict[str, object]] = []

        for trade in all_strategy_trades:
            date_value = BaseTradeStrategy._get_context_value(trade, "date")
            date_string = str(date_value) if date_value else "0000-00-00"
            if date_string > latest_signal_date:
                latest_signal_date = date_string
                latest_trades = [trade]
            elif date_string == latest_signal_date:
                latest_trades.append(trade)

        leaders: set[str] = set()
        for trade in latest_trades:
            symbol = str(trade.get("symbol", "")).strip()
            regime = BaseTradeStrategy._get_context_value(trade, "market_regime")
            if symbol and regime == "INVEST":
                leaders.add(symbol)
        return leaders

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """Evaluates and activates a CREATED Anchor RUI setup at the next open."""
        date_string = str(candle["date"])

        regime_rejection = self._evaluate_regime_rejection_reason(trade)
        if regime_rejection is not None:
            return self._reject_setup(trade, date_string, regime_rejection)

        if guard := self._check_active_symbol_guard(
            trade, date_string, active_symbols, reason="Position already exists"
        ):
            return guard

        if self._get_trading_days_post_signal(trade, dataframe_history) < 1:
            return None

        max_positions = self.configuration.maximum_ticker_count
        if guard := self._check_max_positions_guard(
            trade,
            date_string,
            active_symbols,
            max_positions,
            reason=f"Max positions reached ({max_positions})",
        ):
            return guard

        fill_price = extract_valid_open_price(candle)
        if fill_price is None:
            return None

        return self._execute_activation(
            trade, fill_price, "REBALANCE_ENTRY", date_string
        )

    @override
    def _do_manage_active_trade(
        self,
        trade: TradeData,
        current_candle: pd.Series,
        date_string: str,
        dataframe_history: pd.DataFrame,
        latest_leaders: set[str] | None = None,
    ) -> TradeTransition | None:
        """Exits an active position on month switch if dropped or in CASH regime."""
        if not self._is_month_switch(dataframe_history):
            return None

        symbol = str(trade.get("symbol", ""))
        leaders_symbols = latest_leaders or set()
        if symbol not in leaders_symbols:
            exit_price = extract_valid_open_price(current_candle)
            if exit_price is None:
                return None
            logger.info(
                "[%s] Symbol %s exiting on monthly rebalance.",
                self.name,
                symbol,
            )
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
        """Generates a MKT/OPG exit order when an active position leaves the leaders."""
        del budget
        symbol = str(trade.get("symbol", "UNKNOWN"))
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

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """Generates a MKT/OPG entry order sized with floor rounding at 100% slot budget."""
        del created_symbols, reference_date
        symbol = str(trade.get("symbol", "UNKNOWN"))

        regime_rejection = self._evaluate_regime_rejection_reason(trade)
        if regime_rejection is not None:
            logger.info(
                "[%s] Skipping entry order for %s (%s)",
                self.name,
                symbol,
                regime_rejection,
            )
            return None

        if dataframe_history.empty:
            return None

        last_closing_price = float(dataframe_history.iloc[-1]["close"])
        if not math.isfinite(last_closing_price) or last_closing_price <= 0:
            return None

        trade_budget = self._get_strategy_budget(trade, budget)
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

    def _evaluate_regime_rejection_reason(self, trade: TradeData) -> str | None:
        """Returns a rejection reason when the stored market regime is not INVEST."""
        if not self.configuration.market_filter_enabled:
            return None
        market_regime = self._get_context_value(trade, "market_regime")
        if market_regime != "INVEST":
            return f"Market Filter Cash Regime ({market_regime})"
        return None
