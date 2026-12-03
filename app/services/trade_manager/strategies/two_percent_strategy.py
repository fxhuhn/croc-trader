import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import final, override

import pandas as pd

from ....const import ExitReason, Strategies
from ....models import Order, OrderLeg
from ....tools.market_holidays import MarketHolidayChecker
from ....tools.trading_calendar import SATURDAY
from ....types import TradeData
from ...screener.strategies.two_percent_strategy import TwoPercentConfiguration
from ..types import TradeTransition
from .abstract import (
    BaseTradeStrategy,
    HolidayCheckerProtocol,
    OrderOptions,
    OrderPayload,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TwoPercentEntryContext:
    """Context holding parameters for two-percent entry evaluations."""

    trade: TradeData
    open_price: float
    low_price: float
    limit_price: float
    date_string: str
    is_today_holiday: bool = False


@dataclass(frozen=True)
class LimitEntryReasons:
    """Encapsulates logging reasons for limit entry fill evaluation."""

    gap_reason: str
    limit_reason: str
    missed_reason: str
    skip_invalidation: bool = False


@final
class TwoPercentStrategy(BaseTradeStrategy):
    """
    Manages execution for 'TwoPercent' strategy.

    Rules:
    1. Entry: Limit Buy at Signal Price (Setup Close * 0.99).
       - Special Case: If Monday Open < Limit, Entry = Open.
    2. Exit:
       - Take Profit: Entry + 2%.
       - Timing: Take Profit ONLY active from Day + 1 (Tuesday).
       - Time Stop: End of Week (Friday Close) -> Market Exit.
    """

    STRATEGY_IDENTIFIER = Strategies.TwoPercent
    name = Strategies.TwoPercent
    REWARD_TARGET_MULTIPLIER = 1.02
    SATURDAY_WEEKDAY: int = SATURDAY
    WEEKEND_DAY_OFFSET: int = 3
    DAY_ONE_INDEX: int = 1
    DAY_TWO_INDEX: int = 2

    def __init__(
        self,
        holiday_checker: HolidayCheckerProtocol | None = None,
        configuration: TwoPercentConfiguration | None = None,
    ) -> None:
        """Initializes the strategy with optional holiday checking and configuration.

        Args:
            holiday_checker: Optional holiday checking protocol instance.
            configuration: Optional configuration parameters for the strategy.
        """
        super().__init__()
        self.holiday_checker = holiday_checker or MarketHolidayChecker()
        self.configuration = configuration or TwoPercentConfiguration()

    def _calculate_target_price(self, entry_price: Decimal) -> Decimal:
        """Calculates exact take profit target using Decimal precision and banker's rounding."""
        if entry_price <= Decimal("0"):
            return Decimal("0.0")
        multiplier = Decimal(str(self.configuration.reward_target_multiplier))
        return (entry_price * multiplier).quantize(Decimal("0.01"))

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        return self._generate_budget_entry_order(
            trade=trade,
            budget=budget,
            options=OrderOptions(order_type="LMT", time_in_force="DAY"),
        )

    def _build_target_exit_leg(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        quantity: int,
    ) -> OrderLeg | None:
        """Builds the Priority-1 SELL LMT target leg when eligible (Day 1+ after entry)."""
        entry_date_str = trade.get("entry_date")
        if not entry_date_str:
            return None

        last_date = pd.Timestamp(dataframe_history.iloc[-1]["date"])
        next_day = last_date + pd.Timedelta(days=1)
        entry_date = pd.Timestamp(entry_date_str)
        if next_day.date() <= entry_date.date():
            return None

        entry_price = float(trade.get("entry_price") or 0.0)
        target_price = float(trade.get("current_target") or 0.0)
        if target_price <= 0 and entry_price > 0:
            target_price = float(
                self._calculate_target_price(Decimal(str(entry_price)))
            )
        if target_price <= 0:
            return None

        return OrderLeg(
            action="SELL",
            type="LMT",
            price=Decimal(str(target_price)),
            quantity=quantity,
            time_in_force="DAY",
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
        quantity = int(trade.get("current_size") or 0)
        if quantity <= 0 or dataframe_history.empty:
            return None

        exit_legs: list[OrderLeg] = []

        target_leg = self._build_target_exit_leg(trade, dataframe_history, quantity)
        if target_leg is not None:
            exit_legs.append(target_leg)

        time_stop_order = self._generate_time_stop_exit_order(
            trade, dataframe_history, self.holiday_checker
        )
        if time_stop_order is not None:
            exit_legs.extend(time_stop_order.exits)

        if not exit_legs:
            return None

        return self._create_order(
            OrderPayload(
                symbol=trade["symbol"],
                quantity=quantity,
                mode="Exit",
                exits=exit_legs,
            )
        )

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Checks if the limit entry was filled on the current 'candle'.

        Args:
            trade: The trade record.
            candle: The current price candle.
            dataframe_history: Price history.
            active_symbols: Set of symbols with currently active positions.

        Returns:
            TradeTransition: Activation transition if filled, else None.
        """
        limit_price = float(trade.get("entry_price") or 0.0)
        if limit_price <= 0:
            return None

        open_price = float(candle["open"])
        low_price = float(candle["low"])
        date_string = str(candle["date"])
        current_date_obj = pd.Timestamp(candle["date"]).date()

        days_passed = self._get_trading_days_post_signal(trade, dataframe_history)
        if days_passed == 0:
            return None

        signal_date = self._get_signal_date(trade)
        if not signal_date:
            return None

        calendar_day_1 = (signal_date + pd.Timedelta(days=1)).date()
        if calendar_day_1.weekday() >= self.SATURDAY_WEEKDAY:
            calendar_day_1 = (
                signal_date + pd.Timedelta(days=self.WEEKEND_DAY_OFFSET)
            ).date()

        is_today_holiday = self.holiday_checker.is_holiday(current_date_obj)
        was_day_1_holiday = self.holiday_checker.is_holiday(calendar_day_1)

        entry_context = TwoPercentEntryContext(
            trade=trade,
            open_price=open_price,
            low_price=low_price,
            limit_price=limit_price,
            date_string=date_string,
            is_today_holiday=is_today_holiday,
        )

        if days_passed == self.DAY_ONE_INDEX:
            return self._process_day_one_entry(entry_context)

        if days_passed == self.DAY_TWO_INDEX and was_day_1_holiday:
            return self._process_day_two_entry(entry_context)

        return self._reject_setup(
            trade, date_string, "Missed Entry Window (Stale Signal)"
        )

    def _process_day_one_entry(
        self,
        context: TwoPercentEntryContext,
    ) -> TradeTransition | None:
        """Handles entry logic for the primary entry window (Day 1)."""
        return self._process_limit_entry(
            context,
            LimitEntryReasons(
                gap_reason="Gap Down (Open < Limit)",
                limit_reason="Limit Hit",
                missed_reason="Missed Entry Window (Day 1)",
                skip_invalidation=context.is_today_holiday,
            ),
        )

    def _process_day_two_entry(
        self,
        context: TwoPercentEntryContext,
    ) -> TradeTransition | None:
        """Handles fallback entry logic if Day 1 was a holiday."""
        return self._process_limit_entry(
            context,
            LimitEntryReasons(
                gap_reason="Gap Down (Tuesday-after-Holiday)",
                limit_reason="Limit Hit (Tuesday-after-Holiday)",
                missed_reason="Missed Entry Window (Day 2)",
                skip_invalidation=False,
            ),
        )

    def _process_limit_entry(
        self,
        context: TwoPercentEntryContext,
        reasons: LimitEntryReasons,
    ) -> TradeTransition | None:
        """Consolidated DRY helper to evaluate limit entry fill conditions."""
        if context.open_price < context.limit_price:
            target_price = float(
                self._calculate_target_price(Decimal(str(context.open_price)))
            )
            return self._execute_activation(
                context.trade,
                context.open_price,
                reasons.gap_reason,
                context.date_string,
                extra_updates={"current_target": target_price},
            )

        if context.low_price <= context.limit_price:
            target_price = float(
                self._calculate_target_price(Decimal(str(context.limit_price)))
            )
            return self._execute_activation(
                context.trade,
                context.limit_price,
                reasons.limit_reason,
                context.date_string,
                extra_updates={"current_target": target_price},
            )

        if reasons.skip_invalidation:
            return None

        return self._reject_setup(
            context.trade, context.date_string, reasons.missed_reason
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
        """Manages Exits: Take Profit and Time Stop."""
        entry_price = float(trade.get("entry_price") or 0.0)
        entry_date_string = trade.get("entry_date")
        if not entry_date_string:
            return None

        entry_date_timestamp = pd.Timestamp(entry_date_string)
        current_date_timestamp = pd.Timestamp(current_candle["date"])

        # Target Calculation via Decimal precision
        target_exit_price = float(
            self._calculate_target_price(Decimal(str(entry_price)))
        )

        # Current Stats
        high_price = float(current_candle["high"])
        close_price = float(current_candle["close"])
        open_price = float(current_candle["open"])

        # 1. Take Profit Check (Only from Day + 1)
        # Using .days check for difference in calendar days.
        # Example: Entry Monday (Day 1), Target active from Tuesday (Day 2).
        total_days_since_entry = (
            current_date_timestamp.date() - entry_date_timestamp.date()
        ).days

        if total_days_since_entry >= 1:
            if high_price >= target_exit_price:
                # Benefit from gap ups above target
                exit_execution_price = max(open_price, target_exit_price)
                return self._close_trade(
                    trade,
                    exit_execution_price,
                    ExitReason.TARGET_HIT,
                    date_string,
                )

        # 2. Time Stop (Friday Close or Thursday if Friday is a holiday)
        if self._is_end_of_trading_week(current_date_timestamp, self.holiday_checker):
            return self._close_trade(
                trade, close_price, ExitReason.TIME_STOP, date_string
            )

        return None
