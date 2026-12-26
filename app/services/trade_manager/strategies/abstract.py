import datetime
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Literal, Protocol, cast, final

import pandas as pd

from ....config import settings
from ....const import Strategies
from ....models import Order, OrderLeg
from ....tools.formatting import parse_signal_context
from ....tools.trading_calendar import (
    FRIDAY,
    THURSDAY,
    get_next_trading_day,
    is_last_trading_day_of_week,
)
from ....types import (
    ExitReason,
    OrderAction,
    OrderType,
    TimeInForce,
    TradeData,
    TradeStatus,
)
from ..types import TradeTransition

if TYPE_CHECKING:
    from ....tools.market_holidays import MarketHolidayChecker

logger = logging.getLogger(__name__)


def extract_valid_open_price(candle: pd.Series) -> float | None:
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


def calculate_budget_position_quantity(
    allocated_budget: Decimal,
    entry_price: Decimal,
) -> int:
    """Calculates integer share quantity using strict Decimal floor rounding."""
    if entry_price <= Decimal("0") or allocated_budget <= Decimal("0"):
        return 0

    raw_quantity = (allocated_budget / entry_price).quantize(
        Decimal("1"), rounding=ROUND_FLOOR
    )
    return int(raw_quantity)


@dataclass(frozen=True)
class OrderOptions:
    """Options for customizing order generation."""

    order_type: OrderType = "LMT"
    time_in_force: TimeInForce = "DAY"
    order_id: str | None = None
    price_override: float | None = None


@dataclass(frozen=True)
class OrderPayload:
    """Encapsulates fields required to construct a domain Order."""

    symbol: str
    quantity: int
    mode: str
    entry: OrderLeg | None = None
    exits: list[OrderLeg] | None = None
    order_id: str | None = None


class HolidayCheckerProtocol(Protocol):
    """Protocol defining the required holiday checking interface."""

    def is_holiday(self, check_date: datetime.date) -> bool: ...


class BaseTradeStrategy(ABC):
    """
    Interface and Base Class for all trading strategies.
    Provides shared logic for trade activation, exit management, and position sizing.
    """

    name: str | Strategies = ""
    trade_direction: Literal["long", "short"] = "long"
    FRIDAY_INDEX: int = FRIDAY
    THURSDAY_INDEX: int = THURSDAY
    MIN_HISTORY_FOR_MONTH_SWITCH: int = 2

    def _entry_order_action(self) -> OrderAction:
        """Returns the broker order action for opening a position in this strategy."""
        return "SELL" if self.trade_direction == "short" else "BUY"

    def _exit_order_action(self) -> OrderAction:
        """Returns the broker order action for closing a position in this strategy."""
        return "BUY" if self.trade_direction == "short" else "SELL"

    def _is_end_of_trading_week(
        self,
        current_date: pd.Timestamp,
        holiday_checker: HolidayCheckerProtocol,
    ) -> bool:
        """Checks if today is the last trading day of the week.

        Accounts for Friday holidays by treating Thursday as week-end.
        Delegates to central trading calendar logic (DRY).

        Args:
            current_date: The date to evaluate.
            holiday_checker: An object or protocol implementing `is_holiday(date)`.

        Returns:
            bool: True if this is the last trading day of the week.
        """
        return is_last_trading_day_of_week(
            current_date, holiday_checker=holiday_checker
        )

    def _is_month_switch(self, dataframe_history: pd.DataFrame) -> bool:
        """Checks whether the latest candle begins a new calendar month."""
        if len(dataframe_history) < self.MIN_HISTORY_FOR_MONTH_SWITCH:
            return False
        current_date = pd.Timestamp(dataframe_history.iloc[-1]["date"])
        previous_date = pd.Timestamp(dataframe_history.iloc[-2]["date"])
        return bool(
            current_date.month != previous_date.month
            or current_date.year != previous_date.year
        )

    def _is_month_switch_order(
        self, dataframe_history: pd.DataFrame, reference_date: str | None
    ) -> bool:
        """Checks for a month switch between the latest bar and target order date."""
        if dataframe_history.empty:
            return False
        try:
            last_date = pd.Timestamp(str(dataframe_history.iloc[-1]["date"]))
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

        return self._is_month_switch(dataframe_history)

    def _generate_time_stop_exit_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        holiday_checker: HolidayCheckerProtocol,
    ) -> Order | None:
        """Generates a weekly time stop (MOC) exit order if the next trading day is the end of the week.

        Args:
            trade: The trade data from the database.
            dataframe_history: Historical price data.
            holiday_checker: An object with an `is_holiday(date)` method.

        Returns:
            Order | None: The exit order if the end of the week is reached, otherwise None.
        """
        quantity = int(trade.get("current_size") or 0)
        if quantity <= 0 or dataframe_history.empty:
            return None

        last_date = pd.Timestamp(dataframe_history.iloc[-1]["date"]).date()
        next_trading_day = pd.Timestamp(
            get_next_trading_day(
                last_date,
                holiday_checker=cast("MarketHolidayChecker", holiday_checker),
            )
        )

        if self._is_end_of_trading_week(next_trading_day, holiday_checker):
            return self._create_exit_order(
                symbol=trade["symbol"],
                quantity=quantity,
                price=Decimal("0.0"),
                options=OrderOptions(order_type="MOC", time_in_force="DAY"),
            )

        return None

    def _extract_entry_price(self, trade: TradeData) -> float:
        """Extracts and parses the entry limit price from the trade context.

        Args:
            trade: The trade data from the database.

        Returns:
            float: The parsed entry price or 0.0.
        """
        return float(trade.get("entry_price") or 0.0)

    @abstractmethod
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Checks for CREATED trades if the entry was filled.

        Args:
            trade: The trade data from the database.
            candle: The current price candle.
            dataframe_history: Historical price data.
            active_symbols: Set of symbols with currently active positions.

        Returns:
            TradeTransition | None: The computed transition, or None.
        """
        raise NotImplementedError("Subclasses must implement check_entry")

    @final
    def manage_active_trade(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        latest_leaders: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Manages ACTIVE trades (Exit checks).
        Template method that unpacks data and calls _do_manage_active_trade.

        Args:
            trade: The trade data from the database.
            dataframe_history: Historical price data.
            latest_leaders: Set of leader symbols from the strategy.

        Returns:
            TradeTransition | None: The computed transition, or None.
        """
        if dataframe_history.empty:
            return None

        current_candle = dataframe_history.iloc[-1]
        date_string = str(current_candle["date"])

        return self._do_manage_active_trade(
            trade, current_candle, date_string, dataframe_history, latest_leaders
        )

    @abstractmethod
    def _do_manage_active_trade(
        self,
        trade: TradeData,
        current_candle: pd.Series,
        date_string: str,
        dataframe_history: pd.DataFrame,
        latest_leaders: set[str] | None = None,
    ) -> TradeTransition | None:
        """
        Strategy-specific exit logic.
        """
        pass

    @final
    def generate_orders(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """
        Generates orders for the next trading day.
        Template method branching by trade status.

        Args:
            trade: The trade data from the database.
            dataframe_history: Historical price data.
            budget: Total available budget for the trade.
            created_symbols: Set of symbols with currently pending (CREATED) trades.
            reference_date: The target date for which orders are being generated.

        Returns:
            Order | None: The generated order object or None.
        """
        status = trade.get("status", TradeStatus.CREATED)
        if hasattr(status, "value"):
            status = status.value

        if status == TradeStatus.CREATED:
            return self._generate_entry_order(
                trade, dataframe_history, budget, created_symbols, reference_date
            )
        if status == TradeStatus.ACTIVE:
            return self._generate_exit_order(
                trade, dataframe_history, budget, created_symbols, reference_date
            )
        return None

    @abstractmethod
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        pass

    @abstractmethod
    def _generate_exit_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        pass

    def get_daily_updates(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
    ) -> dict[str, object]:
        """
        Calculates daily state updates (e.g. dynamic thresholds, targets) for the trade.
        Base implementation returns empty updates.

        Args:
            trade: The current trade data.
            dataframe_history: The market history for the traded symbol.

        Returns:
            dict[str, object]: A dictionary containing fields to be merged into signal_context.
        """
        return {}

    # --- Shared Logic & Helpers (DRY) ---

    def _get_strategy_key(self) -> str:
        """Returns the canonical string identifier of this strategy."""
        name_value = getattr(self, "name", "")
        return str(getattr(name_value, "value", name_value))

    def _resolve_portfolio_fallbacks(
        self, trade: TradeData | None = None
    ) -> tuple[Decimal, Decimal]:
        """Resolves fallback (budget, risk_amount) from application portfolio settings."""
        trade_strategy = str(trade.get("strategy") or "").strip() if trade else ""
        strategy_key = trade_strategy or self._get_strategy_key()
        return (
            settings.app.portfolio.get_budget(strategy_key),
            settings.app.portfolio.get_risk_amount(strategy_key),
        )

    def _create_order(self, payload: OrderPayload) -> Order:
        """Universal order factory helper to construct an Order object deterministically."""
        deterministic_id = (
            payload.order_id
            or f"{payload.symbol}_{self._get_strategy_key()}_{payload.mode}"
        )
        return Order(
            id=deterministic_id,
            symbol=payload.symbol,
            quantity=payload.quantity,
            mode=payload.mode,
            entry=payload.entry,
            exits=payload.exits or [],
        )

    def _create_entry_order(
        self,
        symbol: str,
        quantity: int,
        entry_price: Decimal,
        options: OrderOptions | None = None,
    ) -> Order:
        """Generates a directional Entry Order (BUY for long, SELL for short)."""
        resolved_options = options or OrderOptions()
        return self._create_order(
            OrderPayload(
                symbol=symbol,
                quantity=quantity,
                mode="Entry",
                entry=OrderLeg(
                    action=self._entry_order_action(),
                    type=resolved_options.order_type,
                    price=entry_price,
                    quantity=quantity,
                    time_in_force=resolved_options.time_in_force,
                ),
                exits=[],
                order_id=resolved_options.order_id,
            )
        )

    def _create_exit_order(
        self,
        symbol: str,
        quantity: int,
        price: Decimal | None = None,
        options: OrderOptions | None = None,
    ) -> Order:
        """Generates a directional Exit Order (SELL for long, BUY for short)."""
        resolved_options = options or OrderOptions(
            order_type="MKT", time_in_force="OPG"
        )
        return self._create_order(
            OrderPayload(
                symbol=symbol,
                quantity=quantity,
                mode="Exit",
                entry=None,
                exits=[
                    OrderLeg(
                        action=self._exit_order_action(),
                        type=resolved_options.order_type,
                        price=price if price is not None else Decimal("0.0"),
                        quantity=quantity,
                        time_in_force=resolved_options.time_in_force,
                    )
                ],
                order_id=resolved_options.order_id,
            )
        )

    def _get_signal_date(self, trade: TradeData) -> pd.Timestamp | None:
        """Extracts the signal date from the JSON context."""
        date_value = self._get_context_value(trade, "date") or self._get_context_value(
            trade, "setup_date"
        )
        if date_value:
            try:
                return pd.Timestamp(date_value)
            except (ValueError, TypeError) as error:
                logger.warning(
                    "Failed to parse signal date '%s' for trade %s: %s",
                    date_value,
                    trade.get("id"),
                    error,
                )
                return None
        return None

    def _get_setup_date(self, trade: TradeData) -> datetime.date | None:
        """Extracts the setup date from signal context or trade entry date as a standard date."""
        raw_date = (
            self._get_context_value(trade, "setup_date")
            or self._get_context_value(trade, "date")
            or trade.get("entry_date")
        )
        if not raw_date:
            return None
        try:
            return cast(datetime.date, pd.Timestamp(str(raw_date)).date())
        except (ValueError, TypeError) as error:
            logger.warning(
                "Failed to parse setup date '%s' for trade %s: %s",
                raw_date,
                trade.get("id"),
                error,
            )
            return None

    def _generate_budget_entry_order(
        self,
        trade: TradeData,
        budget: Decimal | float,
        options: OrderOptions | None = None,
    ) -> Order | None:
        """Universal DRY helper to generate budget-allocated entry orders."""
        resolved_options = options or OrderOptions()
        entry_price = (
            resolved_options.price_override
            if resolved_options.price_override is not None
            else self._extract_entry_price(trade)
        )
        trade_budget = self._get_strategy_budget(trade, budget)

        if entry_price <= 0 or trade_budget <= Decimal("0"):
            return None

        decimal_entry_price = Decimal(str(entry_price))
        quantity = calculate_budget_position_quantity(trade_budget, decimal_entry_price)
        if quantity < 1:
            return None

        return self._create_entry_order(
            symbol=trade["symbol"],
            quantity=quantity,
            entry_price=decimal_entry_price,
            options=resolved_options,
        )

    def _generate_standard_exit_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        options: OrderOptions | None = None,
    ) -> Order | None:
        """Universal DRY helper to generate standard exit orders for active positions."""
        quantity = int(trade.get("current_size") or 0)
        if quantity <= 0 or dataframe_history.empty:
            return None

        last_candle = dataframe_history.iloc[-1]
        close_price = float(last_candle["close"])
        resolved_options = options or OrderOptions(
            order_type="MKT", time_in_force="DAY"
        )

        return self._create_exit_order(
            symbol=trade["symbol"],
            quantity=quantity,
            price=Decimal(str(close_price)),
            options=resolved_options,
        )

    @staticmethod
    def _get_context_value(
        trade: TradeData | dict[str, object], key: str
    ) -> str | float | int | bool | None:
        """Extracts a single value from the JSON signal_context field.

        Handles both pre-parsed dict and raw JSON string formats
        since the repository layer may or may not have parsed the context.
        """
        context = BaseTradeStrategy._get_full_context(trade)
        value = context.get(key)
        if isinstance(value, str | float | int | bool) or value is None:
            return value
        return str(value)

    @staticmethod
    def _get_full_context(trade: TradeData | dict[str, object]) -> dict[str, object]:
        """Single authoritative parser for the full signal_context dictionary.

        This is the DRY replacement for all per-strategy context parsers.
        It handles both pre-parsed dicts (if the repository already deserialised
        the JSON) and raw JSON strings, so callers never need to branch on the
        type themselves.

        Args:
            trade: The trade data dictionary.

        Returns:
            dict[str, object]: The parsed context, or an empty dict on failure.
        """
        context_data = trade.get("signal_context")
        if not context_data:
            return {}
        try:
            return parse_signal_context(context_data, raise_on_error=True)
        except ValueError as error:
            logger.warning(
                "Failed to parse signal_context for trade %s: %s",
                trade.get("id"),
                error,
            )
            return {}

    def _get_trading_days_post_signal(
        self, trade: TradeData, dataframe_history: pd.DataFrame
    ) -> int:
        """
        Calculates how many trading days have passed since the signal.

        Args:
            trade: The trade data.
            dataframe_history: Market history including the signal day.

        Returns:
            int: Number of trading days (candles) strictly after the signal date.
        """
        signal_date = self._get_signal_date(trade)
        if not signal_date or dataframe_history.empty:
            return 0

        # Ensure signal_date is compared as Timestamp
        # Use history to count valid trading sessions
        history_dates = pd.to_datetime(dataframe_history["date"])
        return len(dataframe_history[history_dates > signal_date])

    def _count_trading_bars_since_entry(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame | None,
        *,
        inclusive: bool = True,
    ) -> int:
        """Counts trading bars in history from the trade's entry date.

        Args:
            trade: The trade data dictionary containing ``entry_date``.
            dataframe_history: Historical price dataframe with a ``date`` column.
            inclusive: If True, entry day counts as bar 1; if False, entry day counts as 0.

        Returns:
            int: Number of trading bars held.
        """
        entry_date_raw = trade.get("entry_date")
        if not entry_date_raw or dataframe_history is None or dataframe_history.empty:
            return 0
        try:
            entry_date = pd.Timestamp(str(entry_date_raw)).date()
        except (ValueError, TypeError):
            return 0
        history_dates = pd.to_datetime(dataframe_history["date"]).dt.date
        bars_from_entry = int((history_dates >= entry_date).sum())
        return bars_from_entry if inclusive else max(0, bars_from_entry - 1)

    def _calculate_position_size(
        self, fill_price: float, stop_loss: float, risk_amount: Decimal | float
    ) -> int:
        """
        Calculates position size based on per-share risk using Decimal floor rounding.

        Args:
            fill_price: The entry price.
            stop_loss: The initial stop loss.
            risk_amount: The dollar amount to risk.

        Returns:
            int: Number of shares.
        """
        decimal_risk = (
            risk_amount
            if isinstance(risk_amount, Decimal)
            else Decimal(str(risk_amount))
        )
        if stop_loss <= 0 or fill_price == stop_loss or decimal_risk <= Decimal("0"):
            return 0
        risk_per_share = abs(Decimal(str(fill_price)) - Decimal(str(stop_loss)))
        return calculate_budget_position_quantity(decimal_risk, risk_per_share)

    def _resolve_position_size(
        self,
        trade: TradeData,
        fill_price: float,
        stop_loss: float = 0.0,
        fallback_budget: Decimal | float = Decimal("0"),
        fallback_risk: Decimal | float = Decimal("100"),
    ) -> int:
        """Determines position size via risk-based or budget-based fallback.

        This is a pure computation function (no direct settings lookup or logging side-effects).
        """
        # 1. Pre-existing size from database
        existing_size = float(
            trade.get("initial_size") or trade.get("current_size") or 0.0
        )
        if existing_size > 0:
            return int(existing_size)

        # 2. Risk-based sizing
        if stop_loss > 0 and fill_price != stop_loss:
            raw_risk = (
                self._get_context_value(trade, "risk_amount")
                or trade.get("risk_amount")
                or fallback_risk
            )
            risk_amount = (
                raw_risk if isinstance(raw_risk, Decimal) else Decimal(str(raw_risk))
            )
            risk_based_size = self._calculate_position_size(
                fill_price, stop_loss, risk_amount
            )
            if risk_based_size > 0:
                return risk_based_size

        # 3. Budget-based fallback
        if fill_price > 0:
            raw_budget = (
                self._get_context_value(trade, "budget")
                or trade.get("budget")
                or fallback_budget
            )
            budget = (
                raw_budget
                if isinstance(raw_budget, Decimal)
                else Decimal(str(raw_budget))
            )
            if budget > Decimal("0"):
                return calculate_budget_position_quantity(
                    budget, Decimal(str(fill_price))
                )

        return 0

    def _calculate_directional_pnl(
        self,
        trade: TradeData,
        entry_price: float,
        exit_price: float,
        quantity: int,
    ) -> Decimal:
        """Calculates realized PnL in Decimal respecting long/short trade direction."""
        decimal_entry_price = Decimal(str(entry_price))
        decimal_exit_price = Decimal(str(exit_price))
        decimal_quantity = Decimal(str(quantity))
        direction = str(self._get_context_value(trade, "direction") or "long").lower()
        if direction == "short":
            return (decimal_entry_price - decimal_exit_price) * decimal_quantity
        return (decimal_exit_price - decimal_entry_price) * decimal_quantity

    def _execute_activation(
        self,
        trade: TradeData,
        fill_price: float,
        reason: str,
        date_string: str,
        extra_updates: dict[str, object] | None = None,
    ) -> TradeTransition:
        """Moves a trade from CREATED to ACTIVE status."""
        fallback_budget, fallback_risk = self._resolve_portfolio_fallbacks(trade)

        stop_loss = float(trade.get("current_stop_loss") or 0.0)
        size = self._resolve_position_size(
            trade,
            fill_price,
            stop_loss,
            fallback_budget=fallback_budget,
            fallback_risk=fallback_risk,
        )

        if size <= 0:
            logger.warning(
                "[%s] No budget found for sizing fallback or size calculated is 0. "
                "Check settings.yaml and signal_context.",
                trade.get("symbol"),
            )
            return TradeTransition(
                updates={},
                reason="ERROR: Zero Size",
                message="ERROR: Zero Size",
            )

        if not (trade.get("initial_size") or trade.get("current_size")):
            logger.debug(
                "Using fallback sizing for %s (size: %s)",
                trade.get("symbol"),
                size,
            )

        update_payload: dict[str, object] = {
            "status": TradeStatus.ACTIVE,
            "entry_date": date_string,
            "entry_price": fill_price,
            "initial_size": size,
            "current_size": size,
        }
        if extra_updates:
            update_payload.update(extra_updates)

        return TradeTransition(
            updates=update_payload,
            reason=f"{reason} FILLED @ {fill_price:.2f}",
            message=f"FILLED @ {fill_price:.2f} ({int(size)} Shares)",
        )

    def _execute_immediate_loss(
        self,
        trade: TradeData,
        fill_price: float,
        reason: str,
        stop_loss: float,
        date_string: str,
    ) -> TradeTransition:
        """Handles Day 1 turnarounds: entry and stop hit on same day."""
        fallback_budget, fallback_risk = self._resolve_portfolio_fallbacks(trade)

        size = self._resolve_position_size(
            trade,
            fill_price,
            stop_loss,
            fallback_budget=fallback_budget,
            fallback_risk=fallback_risk,
        )

        if size <= 0:
            logger.warning(
                "[%s] Sizing failed during immediate loss execution.",
                trade.get("symbol"),
            )
            return TradeTransition(
                updates={},
                reason="ERROR: Zero Size",
                message="ERROR: Zero Size",
            )

        pnl_chunk = self._calculate_directional_pnl(
            trade, fill_price, stop_loss, int(size)
        )

        return TradeTransition(
            updates={
                "status": TradeStatus.CLOSED,
                "entry_date": date_string,
                "entry_price": fill_price,
                "initial_size": size,
                "current_size": 0,
                "exit_date": date_string,
                "exit_price": stop_loss,
                "exit_reason": ExitReason.STOP_LOSS,
                "realized_pnl": pnl_chunk,
            },
            reason=f"{reason} FILLED @ {fill_price:.2f} -> STOPPED @ {stop_loss:.2f}",
            message=(
                f"FILLED @ {fill_price:.2f} -> STOPPED @ {stop_loss:.2f} "
                f"(PnL: {pnl_chunk:.2f})"
            ),
        )

    def _close_trade(
        self,
        trade: TradeData,
        exit_price: float,
        reason: str,
        date_string: str,
    ) -> TradeTransition:
        """Closes a trade and calculates final PnL."""
        entry_price = float(trade.get("entry_price") or 0.0)
        current_size = int(float(trade.get("current_size") or 0.0))
        pnl_chunk = self._calculate_directional_pnl(
            trade, entry_price, exit_price, current_size
        )
        total_pnl = Decimal(str(trade.get("realized_pnl") or "0.0")) + pnl_chunk

        return TradeTransition(
            updates={
                "status": TradeStatus.CLOSED,
                "exit_reason": reason,
                "exit_price": exit_price,
                "exit_date": date_string,
                "realized_pnl": total_pnl,
                "current_size": 0,
            },
            reason=reason,
            message=f"{reason} @ {exit_price:.2f} (PnL: {total_pnl:.2f})",
        )

    def _check_active_symbol_guard(
        self,
        trade: TradeData,
        date_string: str,
        active_symbols: set[str] | None,
        *,
        reason: str = "Symbol already active",
    ) -> TradeTransition | None:
        """Rejects a setup when its symbol is already present in active_symbols."""
        if active_symbols and trade.get("symbol") in active_symbols:
            return self._reject_setup(trade, date_string, reason)
        return None

    def _check_max_positions_guard(
        self,
        trade: TradeData,
        date_string: str,
        active_symbols: set[str] | None,
        max_positions: int,
        *,
        reason: str = "Max positions reached",
    ) -> TradeTransition | None:
        """Rejects a setup when active_symbols has reached the strategy capacity limit."""
        if active_symbols is not None and len(active_symbols) >= max_positions:
            return self._reject_setup(trade, date_string, reason)
        return None

    @staticmethod
    def _build_invalidation_transition(
        date_string: str,
        reason: str,
        message: str | None = None,
    ) -> TradeTransition:
        """Builds a unified terminal INVALIDATED transition for unactivated setups."""
        return TradeTransition(
            updates={
                "status": TradeStatus.INVALIDATED,
                "exit_reason": ExitReason.INVALIDATED,
                "exit_date": date_string,
                "realized_pnl": Decimal("0"),
            },
            reason=reason,
            message=message if message is not None else reason,
        )

    def _invalidate_trade(
        self,
        trade: TradeData,
        low_price: float,
        stop_loss: float,
        date_string: str,
    ) -> TradeTransition:
        """Invalidates a setup before entry."""
        del trade
        outcome_reason = (
            f"SETUP INVALIDATED: Low {low_price:.2f} <= Stop {stop_loss:.2f}"
        )
        return self._build_invalidation_transition(date_string, outcome_reason)

    def _expire_trade(self, trade: TradeData, date_string: str) -> TradeTransition:
        """Signals expiration when entry isn't hit within time limit."""
        del trade
        return self._build_invalidation_transition(
            date_string,
            reason="EXPIRED (Time Limit Exceeded)",
            message="EXPIRED",
        )

    def _reject_setup(
        self,
        trade: TradeData,
        date_string: str,
        reason: str,
    ) -> TradeTransition:
        """Rejects a setup that never became active (e.g. missed entry window)."""
        del trade
        return self._build_invalidation_transition(date_string, f"REJECTED: {reason}")

    def _get_strategy_budget(
        self, trade: TradeData, override_budget: Decimal | float = Decimal("0")
    ) -> Decimal:
        """Centralized DRY helper to resolve budget for the strategy as Decimal."""
        config_budget, _ = self._resolve_portfolio_fallbacks(trade)
        raw_budget = trade.get("budget") or override_budget or config_budget
        return (
            raw_budget if isinstance(raw_budget, Decimal) else Decimal(str(raw_budget))
        )
