"""Ikarus Fade Short Strategy — Trade Manager Lifecycle & Order Generation."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Literal, override

import pandas as pd

from ....const import ExitReason, Strategies
from ....models import Order
from ....services.screener.strategies.ikarus_fade import (
    IkarusFadeConfiguration,
    is_ikarus_exit_due,
)
from ....tools.symbol_filter import SymbolFilter
from ....types import TradeData
from ..types import TradeTransition
from .abstract import BaseTradeStrategy, OrderOptions

logger = logging.getLogger(__name__)


class IkarusFadeTradeStrategy(BaseTradeStrategy):
    """Trade management logic for the Ikarus Fade Short Strategy.

    Lifecycle:
        - Entry (CREATED -> ACTIVE): Short limit filled on T+1 when
          ``High >= entry_limit`` at ``max(Open, entry_limit)``; otherwise
          expires to terminal ``INVALIDATED``.
        - Runtime updates: Evaluates ``Close < Close[1]`` or ``BarsHeld >= 4``
          via shared ``is_ikarus_exit_due()`` and records ``exit_signal_date``.
        - Exit (ACTIVE -> CLOSED): Idempotently closes at ``Open`` on the first
          trading day strictly after ``exit_signal_date``.
        - Orders: Entry ``SELL LMT (DAY)``, Exit ``BUY MKT (OPG)``.
    """

    name: Strategies = Strategies.IkarusFade
    trade_direction: Literal["long", "short"] = "short"

    def __init__(
        self,
        *,
        configuration: IkarusFadeConfiguration | None = None,
        symbol_filter: SymbolFilter | None = None,
    ) -> None:
        self.configuration = configuration or IkarusFadeConfiguration()
        self.symbol_filter = symbol_filter or SymbolFilter()

    def _has_related_active_symbol(
        self, symbol: str, active_symbols: set[str] | None
    ) -> bool:
        """Checks whether symbol or any related share class is already active."""
        if not active_symbols:
            return False
        normalized_active = {item.upper().strip() for item in active_symbols}
        return bool(self.symbol_filter.get_related_symbols(symbol) & normalized_active)

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """Evaluates next-day Short Limit entry fill or expiration."""
        del dataframe_history
        date_string = str(candle["date"])
        setup_date = self._get_setup_date(trade)
        candle_date = pd.Timestamp(date_string).date()

        if setup_date is not None and candle_date <= setup_date:
            return None

        symbol = str(trade.get("symbol", ""))
        if self._has_related_active_symbol(symbol, active_symbols):
            return self._reject_setup(trade, date_string, "Symbol already active")

        entry_limit = self._extract_entry_price(trade)
        if entry_limit <= 0.0:
            return self._reject_setup(trade, date_string, "Invalid entry limit")

        candle_high = float(candle["high"])
        candle_open = float(candle["open"])

        if candle_high >= entry_limit:
            fill_price = max(candle_open, entry_limit)
            return self._execute_activation(
                trade,
                fill_price=fill_price,
                reason="SHORT LIMIT",
                date_string=date_string,
            )

        return self._expire_trade(trade, date_string)

    @override
    def get_daily_updates(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
    ) -> dict[str, object]:
        """Persists bars_held and idempotent exit_signal_date for active trades.

        Called both on activation (covering 1-day holds where Close < Close[1]
        already occurs on the entry bar) and after daily active-trade checks.
        """
        if dataframe_history.empty or "date" not in dataframe_history.columns:
            return {}

        current_date_str = str(dataframe_history.iloc[-1]["date"])[:10]
        is_due, reason, bars_held = is_ikarus_exit_due(
            trade,
            dataframe_history,
            max_bars_held=self.configuration.max_bars_held,
        )

        existing_signal_date = str(
            self._get_context_value(trade, "exit_signal_date") or ""
        ).strip()
        existing_reason = self._get_context_value(trade, "exit_trigger_reason")

        if existing_signal_date:
            return {
                "bars_held": bars_held,
                "exit_signal_date": existing_signal_date,
                "exit_trigger_reason": existing_reason,
            }

        if is_due and reason is not None:
            return {
                "bars_held": bars_held,
                "exit_signal_date": current_date_str,
                "exit_trigger_reason": str(reason.value),
            }

        return {
            "bars_held": bars_held,
            "exit_signal_date": None,
            "exit_trigger_reason": None,
        }

    @override
    def _do_manage_active_trade(
        self,
        trade: TradeData,
        current_candle: pd.Series,
        date_string: str,
        dataframe_history: pd.DataFrame,
        latest_leaders: set[str] | None = None,
    ) -> TradeTransition | None:
        """Closes an active Short position at Open on the day after exit_signal_date."""
        del dataframe_history, latest_leaders
        current_date_str = str(date_string)[:10]
        exit_signal_date = str(
            self._get_context_value(trade, "exit_signal_date") or ""
        ).strip()

        if not exit_signal_date or current_date_str <= exit_signal_date:
            return None

        exit_price = float(current_candle["open"])
        stored_reason = self._get_context_value(trade, "exit_trigger_reason")
        exit_reason = (
            str(stored_reason)
            if stored_reason
            else str(ExitReason.CLOSE_BELOW_PREV_CLOSE.value)
        )
        return self._close_trade(trade, exit_price, exit_reason, current_date_str)

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """Generates a Short Limit Entry Order (SELL LMT, DAY)."""
        del dataframe_history, created_symbols, reference_date
        return self._generate_budget_entry_order(
            trade,
            budget,
            options=OrderOptions(order_type="LMT", time_in_force="DAY"),
        )

    @override
    def _generate_exit_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """Generates a Short Cover Order (BUY MKT, OPG) when an exit is due."""
        del budget, created_symbols, reference_date
        quantity = int(trade.get("current_size") or 0)
        if quantity <= 0 or dataframe_history.empty:
            return None

        latest_date_str = str(dataframe_history.iloc[-1]["date"])[:10]
        exit_signal_date = str(
            self._get_context_value(trade, "exit_signal_date") or ""
        ).strip()
        has_active_exit_signal = bool(
            exit_signal_date and exit_signal_date >= latest_date_str
        )
        is_due, _, _ = is_ikarus_exit_due(
            trade,
            dataframe_history,
            max_bars_held=self.configuration.max_bars_held,
        )
        if not has_active_exit_signal and not is_due:
            return None

        return self._create_exit_order(
            symbol=trade["symbol"],
            quantity=quantity,
            price=Decimal("0.0"),
            options=OrderOptions(order_type="MKT", time_in_force="OPG"),
        )
