"""Bounce Bandit Trade Manager Execution Strategy.

Execution Rules:
1. Entry (CREATED -> ACTIVE):
   - Market On Open (MOO) on the trading session following setup generation (Bar t+1).
   - Entry price = Open of Bar t+1.
   - Position size calculated from portfolio budget allocation.
2. Exits (ACTIVE -> CLOSED):
   - Market On Close (MOC) on any active holding session (evaluated at Close).
   - Exit condition: Close > SMA(8) OR RSI(2) > 75.
   - Evaluated starting on the entry day close (t+1).
"""

import logging
from decimal import ROUND_HALF_UP, Decimal
from typing import final, override

import pandas as pd

from ....const import Strategies
from ....models import Order, OrderLeg
from ....tools.indicators import calculate_rsi, calculate_sma
from ....tools.market_holidays import MarketHolidayChecker
from ....tools.trading_calendar import get_next_trading_day
from ....types import TradeData
from ...screener.strategies.bounce_bandit import BounceBanditConfiguration
from ..types import TradeTransition
from .abstract import (
    BaseTradeStrategy,
    OrderOptions,
    OrderPayload,
    calculate_budget_position_quantity,
)

logger = logging.getLogger(__name__)


_MIN_EXIT_SMA_LENGTH: int = 2


def calculate_required_sma_exit(
    close_series: pd.Series, exit_sma_length: int = 8
) -> float:
    """Pure calculation: computes minimum close price required to exceed exit SMA on current candle."""
    if close_series.empty or exit_sma_length < _MIN_EXIT_SMA_LENGTH:
        return 0.0
    last_closes = close_series.iloc[-(exit_sma_length - 1) :]
    mean_value = float(last_closes.mean())
    if pd.isna(mean_value):
        return 0.0
    return mean_value + 0.01


_MAX_RSI_TARGET: float = 100.0


def calculate_required_rsi_exit(
    close_series: pd.Series,
    rsi_window: int = 2,
    rsi_exit_target: float = 75.0,
) -> float:
    """Pure calculation: computes minimum close price required to exceed RSI exit target on current candle."""
    if close_series.empty or rsi_window < 1:
        return 0.0
    delta = close_series.diff()
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    alpha = 1.0 / float(rsi_window)
    average_gain_series = gain.ewm(alpha=alpha, adjust=False).mean()
    average_loss_series = loss.ewm(alpha=alpha, adjust=False).mean()

    last_average_gain = float(average_gain_series.iloc[-1])
    last_average_loss = float(average_loss_series.iloc[-1])
    last_close = float(close_series.iloc[-1])
    if pd.isna(last_close):
        return 0.0

    target_rs = (
        rsi_exit_target / (_MAX_RSI_TARGET - rsi_exit_target)
        if rsi_exit_target < _MAX_RSI_TARGET
        else 3.0
    )
    required_delta_rsi = max(0.0, (target_rs * last_average_loss) - last_average_gain)
    return last_close + required_delta_rsi + 0.01


def calculate_bounce_bandit_targets(
    close_series: pd.Series,
    exit_sma_length: int = 8,
    rsi_window: int = 2,
    rsi_exit_target: float = 75.0,
) -> dict[str, float]:
    """Pure calculation: computes dynamic daily indicators and exit target prices for Bounce Bandit."""
    if close_series.empty or exit_sma_length < _MIN_EXIT_SMA_LENGTH or rsi_window < 1:
        return {}
    sma_8_series = calculate_sma(close_series, exit_sma_length)
    rsi_2_series = calculate_rsi(close_series, rsi_window)

    if sma_8_series.empty or rsi_2_series.empty:
        return {}

    current_sma_8 = float(sma_8_series.iloc[-1])
    current_rsi_2 = float(rsi_2_series.iloc[-1])
    if pd.isna(current_sma_8) or pd.isna(current_rsi_2):
        return {}

    required_sma_exit = calculate_required_sma_exit(close_series, exit_sma_length)
    required_rsi_exit = calculate_required_rsi_exit(
        close_series,
        rsi_window=rsi_window,
        rsi_exit_target=rsi_exit_target,
    )
    target_price = min(required_sma_exit, required_rsi_exit)

    return {
        "sma_8": round(current_sma_8, 2),
        "rsi_2": round(current_rsi_2, 2),
        "target": round(target_price, 2),
        "target_price": round(target_price, 2),
        "required_sma_exit": round(required_sma_exit, 2),
        "required_rsi_exit": round(required_rsi_exit, 2),
    }


@final
class BounceBanditTradeStrategy(BaseTradeStrategy):
    """Manages execution and exit lifecycle for the 'Bounce Bandit' strategy.

    Rules:
    1. Entry: MOO entry executed on the next trading session open following setup.
    2. Exits: Evaluated at market close. Exit if Close > SMA(8) OR RSI(2) > 75.
    """

    STRATEGY_IDENTIFIER = Strategies.BounceBandit
    name = Strategies.BounceBandit

    EXIT_SMA_LEN = 8
    RSI_EXIT_THRESHOLD = 75.0

    def __init__(
        self,
        configuration: BounceBanditConfiguration | None = None,
        holiday_checker: MarketHolidayChecker | None = None,
    ) -> None:
        """Initializes the Bounce Bandit trade strategy with optional configuration."""
        super().__init__()
        self.configuration = configuration or BounceBanditConfiguration()
        self.holiday_checker = holiday_checker or MarketHolidayChecker()

    def _compute_targets(self, dataframe_history: pd.DataFrame) -> dict[str, float]:
        """Computes dynamic SMA/RSI exit targets when sufficient history is available."""
        if (
            dataframe_history.empty
            or len(dataframe_history) < self.configuration.exit_sma_len
        ):
            return {}
        close_series = dataframe_history["close"].astype(float)
        return calculate_bounce_bandit_targets(
            close_series,
            exit_sma_length=self.configuration.exit_sma_len,
            rsi_window=self.configuration.rsi_window,
            rsi_exit_target=self.configuration.rsi_exit_target,
        )

    @override
    def get_daily_updates(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
    ) -> dict[str, object]:
        """Calculates daily indicator values (SMA_8, RSI_2) and required exit target prices to persist in signal_context."""
        del trade
        return dict(self._compute_targets(dataframe_history))

    @override
    def _generate_entry_order(
        self,
        trade: TradeData,
        dataframe_history: pd.DataFrame,
        budget: float,
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
    ) -> Order | None:
        """Generates MOO entry bracket order with attached LOC TP exit leg for CREATED trades."""
        entry_price = self._extract_entry_price(trade)
        trade_budget = self._get_strategy_budget(trade, budget)

        if entry_price <= 0 or trade_budget <= 0:
            return None

        decimal_entry_price = Decimal(str(entry_price))
        quantity = calculate_budget_position_quantity(
            Decimal(str(trade_budget)), decimal_entry_price
        )
        if quantity < 1:
            return None

        entry_leg = OrderLeg(
            action="BUY",
            type="MKT",
            price=decimal_entry_price,
            quantity=quantity,
            time_in_force="OPG",
        )

        exits: list[OrderLeg] = []
        context = self._get_full_context(trade)
        target_price = (
            context.get("target_price")
            or context.get("target")
            or trade.get("current_target")
            or self._compute_targets(dataframe_history).get("target_price")
        )

        if target_price is not None:
            decimal_target = Decimal(str(target_price)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            if decimal_target > Decimal("0"):
                exits.append(
                    OrderLeg(
                        action="SELL",
                        type="LOC",
                        price=decimal_target,
                        quantity=quantity,
                        time_in_force="DAY",
                    )
                )

        return self._create_order(
            OrderPayload(
                symbol=trade["symbol"],
                quantity=quantity,
                mode="Entry",
                entry=entry_leg,
                exits=exits,
            )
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
        """Generates dynamic LOC exit orders for ACTIVE trades.

        Uses calculate_bounce_bandit_targets to determine the required threshold
        for Close > SMA_8 or RSI_2 > 75 and places a Limit On Close (LOC) order.
        """
        quantity = int(trade.get("current_size") or 0)
        if quantity <= 0:
            return None

        target_price = self._compute_targets(dataframe_history).get("target_price")
        if not target_price or target_price <= 0:
            return None

        return self._create_exit_order(
            symbol=trade["symbol"],
            quantity=quantity,
            price=Decimal(str(target_price)),
            options=OrderOptions(order_type="LOC", time_in_force="DAY"),
        )

    @override
    def check_entry(
        self,
        trade: TradeData,
        candle: pd.Series,
        dataframe_history: pd.DataFrame,
        active_symbols: set[str] | None = None,
    ) -> TradeTransition | None:
        """Activates entry on the open of the next trading session (MOO Entry)."""
        candle_date = (
            pd.Timestamp(candle["date"]).date()
            if isinstance(candle["date"], str)
            else candle["date"].date()
        )

        setup_date = self._get_setup_date(trade)
        date_string = candle_date.strftime("%Y-%m-%d")
        if setup_date:
            if candle_date <= setup_date:
                # Entry setup candle is bar t; MOO entry executes on bar t+1
                return None
            expected_entry_date = get_next_trading_day(
                setup_date, holiday_checker=self.holiday_checker
            )
            if candle_date > expected_entry_date:
                return self._reject_setup(
                    trade,
                    date_string,
                    f"Missed Entry Window (expected {expected_entry_date.isoformat()})",
                )

        open_price = float(candle.get("open") or trade.get("entry_price") or 0.0)
        if open_price <= 0:
            return None

        return self._execute_activation(
            trade,
            open_price,
            "Bounce Bandit MOO Entry",
            date_string,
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
        """Manages Exits for Bounce Bandit:

        Evaluated at market close MOC.
        Exit if Close > SMA(8) OR RSI(2) > 75.
        """
        if (
            dataframe_history.empty
            or len(dataframe_history) < self.configuration.exit_sma_len
        ):
            raise ValueError(
                f"Insufficient price history for Bounce Bandit trade ID {trade.get('id')} ({trade.get('symbol')}): "
                f"expected at least {self.configuration.exit_sma_len} candles, got {len(dataframe_history)}"
            )

        close_series = dataframe_history["close"].astype(float)
        sma_exit_series = calculate_sma(close_series, self.configuration.exit_sma_len)
        rsi_series = calculate_rsi(close_series, self.configuration.rsi_window)

        current_close = float(current_candle["close"])
        current_sma = float(sma_exit_series.iloc[-1])
        current_rsi = float(rsi_series.iloc[-1])

        sma_exit = current_close > current_sma
        rsi_exit = current_rsi > self.configuration.rsi_exit_target

        if sma_exit or rsi_exit:
            if rsi_exit and sma_exit:
                exit_reason = "RSI / SMA"
            elif rsi_exit:
                exit_reason = "RSI"
            else:
                exit_reason = "SMA"

            reason_text = (
                f"Bounce Bandit MOC Exit: {exit_reason} "
                f"(SMA_{self.configuration.exit_sma_len}={current_sma:.2f}, "
                f"RSI_{self.configuration.rsi_window}={current_rsi:.2f})"
            )
            logger.info(
                "Closing Bounce Bandit trade ID %s on %s: %s",
                trade.get("id"),
                date_string,
                reason_text,
            )
            return self._close_trade(
                trade,
                current_close,
                exit_reason,
                date_string,
            )

        return None
