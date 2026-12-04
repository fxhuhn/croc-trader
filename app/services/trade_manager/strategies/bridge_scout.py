"""Bridge Scout Trade Manager Execution Strategy.

Execution Rules:
1. Entry (CREATED -> ACTIVE):
   - Limit On Close (LOC) on the setup day where Close <= req_close_rsi40.
   - Position size calculated from portfolio budget allocation.
2. Exits (ACTIVE -> CLOSED):
   - Exit on 1st trading day of new calendar month (DateYear(BarDate) != DateYear(EntryDate)
     or DateMonth(BarDate) != DateMonth(EntryDate)).
   - Market On Close (MOC) exit on that day.
"""

import logging
from typing import final, override

import pandas as pd

from ....const import ExitReason, Strategies
from ....models import Order
from ....tools.market_holidays import MarketHolidayChecker
from ....tools.trading_calendar import get_next_trading_day
from ....types import TradeData
from ...screener.strategies.bridge_scout import BridgeScoutConfiguration
from ..types import TradeTransition
from .abstract import BaseTradeStrategy, OrderOptions

logger = logging.getLogger(__name__)


@final
class BridgeScoutTradeStrategy(BaseTradeStrategy):
    """Manages execution and exit lifecycle for the 'Bridge Scout' strategy.

    Rules:
    1. Entry: LOC entry executed on month-end setup close if Close <= req_close_rsi40.
    2. Exit: MOC exit executed on the 1st trading day of the new calendar month.
    """

    STRATEGY_IDENTIFIER = Strategies.BridgeScout
    name = Strategies.BridgeScout

    def __init__(
        self,
        configuration: BridgeScoutConfiguration | None = None,
        holiday_checker: MarketHolidayChecker | None = None,
    ) -> None:
        """Initializes Bridge Scout trade strategy with optional configuration."""
        super().__init__()
        self.configuration = configuration or BridgeScoutConfiguration()
        self.holiday_checker = holiday_checker or MarketHolidayChecker()

    def _resolve_threshold_price(self, trade: TradeData) -> float:
        """Resolves Bridge Scout LOC threshold price from context or fallback entry_price."""
        threshold_price = self._extract_entry_price(trade)
        required_close_value = self._get_context_value(trade, "req_close_rsi40")
        if required_close_value is None:
            return threshold_price
        try:
            parsed_threshold = float(required_close_value)
            if parsed_threshold > 0:
                return parsed_threshold
        except (ValueError, TypeError) as parse_error:
            logger.warning(
                "Invalid req_close_rsi40 '%s' for trade %s: %s",
                required_close_value,
                trade.get("id"),
                parse_error,
            )
        return threshold_price

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """Generates LOC entry order for CREATED trades with threshold price."""
        threshold_price = self._resolve_threshold_price(trade)
        if threshold_price <= 0:
            return None

        return self._generate_budget_entry_order(
            trade=trade,
            budget=budget,
            options=OrderOptions(
                order_type="LOC",
                time_in_force="DAY",
                price_override=threshold_price,
            ),
        )

    def _is_new_calendar_month_session(
        self,
        entry_date_raw: object,
        dataframe_history: pd.DataFrame,
        reference_date: str | None,
    ) -> bool:
        """Checks whether the upcoming execution session is in a new calendar month.

        ``reference_date`` represents the target execution date. When omitted, the
        next trading day after the latest historical candle is used.
        """
        if not entry_date_raw or dataframe_history.empty:
            return False

        try:
            entry_date = pd.Timestamp(str(entry_date_raw)).date()
        except (ValueError, TypeError):
            return False

        try:
            if reference_date:
                execution_date = pd.Timestamp(reference_date).date()
            else:
                last_candle_date = pd.Timestamp(
                    dataframe_history.iloc[-1]["date"]
                ).date()
                execution_date = get_next_trading_day(
                    last_candle_date, holiday_checker=self.holiday_checker
                )
        except (ValueError, TypeError, KeyError) as error:
            logger.warning(
                "Failed to resolve execution date for Bridge Scout exit check: %s",
                error,
            )
            return False

        return (execution_date.year, execution_date.month) != (
            entry_date.year,
            entry_date.month,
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
        """Generates MOC exit orders for ACTIVE trades only on a new calendar month."""
        if not self._is_new_calendar_month_session(
            trade.get("entry_date"), dataframe_history, reference_date
        ):
            return None

        return self._generate_standard_exit_order(
            trade=trade,
            dataframe_history=dataframe_history,
            options=OrderOptions(order_type="MOC", time_in_force="DAY"),
        )

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """Activates entry on month-end setup date MOC if Close <= req_close_rsi40.

        Invalidates setup if entry window is missed or condition fails.
        """
        raw_entry_price = self._extract_entry_price(trade)
        if raw_entry_price <= 0.0:
            return None

        current_close = float(candle["close"])
        candle_date = pd.Timestamp(candle["date"]).date()
        date_string = candle_date.strftime("%Y-%m-%d")

        setup_date = self._get_setup_date(trade)
        threshold_price = self._resolve_threshold_price(trade)

        if setup_date:
            if candle_date < setup_date:
                return None
            if candle_date > setup_date:
                return self._reject_setup(
                    trade,
                    date_string,
                    "Missed Entry Window (Bridge Scout MOC)",
                )

        if current_close <= threshold_price:
            return self._execute_activation(
                trade,
                current_close,
                "Bridge Scout MOC Entry",
                date_string,
            )

        return self._reject_setup(
            trade,
            date_string,
            f"Bridge Scout condition failed: Close {current_close:.2f} > Threshold {threshold_price:.2f}",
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
        """Manages Exits for Bridge Scout:

        Exits MOC when current candle month/year differs from entry date month/year.
        """
        entry_date_string = trade.get("entry_date")
        if not entry_date_string or dataframe_history.empty:
            return None

        entry_date = pd.Timestamp(entry_date_string).date()
        current_date = pd.Timestamp(current_candle["date"]).date()

        if (
            current_date.year != entry_date.year
            or current_date.month != entry_date.month
        ):
            current_close = float(current_candle["close"])
            return self._close_trade(
                trade,
                current_close,
                ExitReason.TIME_STOP,
                date_string,
            )

        return None
