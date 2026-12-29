import datetime
import json
import logging
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from ...config import settings
from ...const import Strategies, resolve_strategy_enum
from ...database.repositories.market import MarketRepository
from ...database.repositories.market_data_provider import MarketDataProvider
from ...database.repositories.trade import TradeRepository
from ...database.session import DatabaseSession
from ...models import Order
from ...services.market.updater import MarketDataUpdater
from ...services.screener.strategies.anchor_rui import AnchorRUIConfiguration
from ...services.screener.strategies.ikarus_fade import (
    DEFAULT_HISTORY_FETCH_DAYS as IKARUS_HISTORY_FETCH_DAYS,
)
from ...services.screener.strategies.ndx_momentum import NDXMomentumConfiguration
from ...services.screener.strategies.wounded_bull_sprint import (
    DEFAULT_HISTORY_FETCH_DAYS,
    DEFAULT_MAX_POSITIONS,
    load_wbs_qualifying_setups,
    normalize_trading_date,
    wbs_created_trade_sort_key,
)
from ...services.telegram import TelegramBot
from ...tools.formatting import format_iso_date, parse_signal_context
from ...tools.market_holidays import MarketHolidayChecker
from ...tools.symbol_filter import SymbolFilter
from ...tools.symbol_lists import ExchangeSymbol
from ...tools.trading_calendar import (
    get_current_us_trading_date,
    get_last_completed_trading_day,
)
from ...types import TradeData, TradeStatus
from .order_export import write_csv_orders_file
from .strategies.abstract import BaseTradeStrategy
from .strategies.anchor_rui import (
    AnchorRUITradeStrategy,
    anchor_rui_created_trade_sort_key,
)
from .strategies.bounce_bandit import BounceBanditTradeStrategy
from .strategies.bridge_scout import BridgeScoutTradeStrategy
from .strategies.dip_buyer import DipBuyerStrategy
from .strategies.hold_target import HoldTargetStrategy
from .strategies.ikarus_fade import IkarusFadeTradeStrategy
from .strategies.ndx_momentum import (
    NDXMomentumTradeStrategy,
    ndx_created_trade_sort_key,
)
from .strategies.tgim import TGIMTradeStrategy
from .strategies.turnover_timing import TurnoverTimingStrategy
from .strategies.two_percent_strategy import TwoPercentStrategy
from .strategies.wounded_bull_sprint import WoundedBullSprintTradeStrategy
from .types import TradeTransition

logger = logging.getLogger(__name__)

_HARDCODED_HISTORY_FALLBACK_DATE = "2024-01-01"

# Strategies that enforce a single position per symbol.
# For these, a CREATED entry order is suppressed when an ACTIVE position
# already exists for the same symbol.
_SINGLE_POSITION_STRATEGIES: frozenset[Strategies] = frozenset(
    {
        Strategies.NDXMomentum,
        Strategies.TurnOverTiming,
        Strategies.TurnOverTiming_10,
        Strategies.TurnOverTiming_05,
        Strategies.TwoPercent,
        Strategies.HoldTarget,
        Strategies.SplitTarget,
        Strategies.DipBuyer,
        Strategies.TGIM,
        Strategies.BridgeScout,
        Strategies.BounceBandit,
        Strategies.WoundedBullSprint,
        Strategies.IkarusFade,
        Strategies.AnchorRUI,
    }
)

# Strategies that explicitly permit a new same-day entry limit order on the
# same symbol when the active position is scheduled to exit at the next Open.
_SAME_DAY_REENTRY_STRATEGIES: frozenset[Strategies] = frozenset(
    {
        Strategies.IkarusFade,
    }
)


type CreatedTradesSorter = Callable[[list[dict[str, object]]], list[dict[str, object]]]


@dataclass(frozen=True)
class _StrategySlotPolicy:
    """Declarative slot-capacity and candidate-sorting policy for a strategy."""

    max_positions: int
    sort_trades: CreatedTradesSorter
    check_related_symbols: bool = False


@dataclass(frozen=True)
class TradeManagerDependencies:
    """Optional shared singletons injected into TradeManager to avoid duplicate sessions."""

    market_data_provider: MarketDataProvider | None = None
    trade_repository: TradeRepository | None = None
    holiday_checker: MarketHolidayChecker | None = None
    symbol_filter: SymbolFilter | None = None


class TradeManager:
    """
    Manages the lifecycle of trades, including entry, exit, and order generation.

    Resolves legacy strategy names to strict Enum constants and orchestrates
    the daily EOD batch processing cycle. Fails closed on database errors.
    """

    def __init__(
        self,
        db_path: Path,
        stocks_db_path: Path,
        telegram_bot: TelegramBot | None = None,
        ibkr_account_id: str | None = None,
        *,
        dependencies: TradeManagerDependencies | None = None,
    ) -> None:
        """Initializes repositories and strategy registry.

        Args:
            db_path: Path to the signals database.
            stocks_db_path: Path to the market data (stocks) database.
            telegram_bot: Optional Telegram notification client.
            ibkr_account_id: IBKR account identifier for CSV order export.
                Falls back to settings if not provided.
            dependencies: Optional shared infrastructure singletons.
        """
        deps = dependencies or TradeManagerDependencies()
        self.db_path = db_path
        self.stocks_db_path = stocks_db_path
        self.telegram = telegram_bot
        self._ibkr_account_id = ibkr_account_id or os.environ.get(
            "IBKR_ACCOUNT_ID", "YOUR_IBKR_ACCOUNT"
        )
        if self._ibkr_account_id == "YOUR_IBKR_ACCOUNT":
            logger.warning(
                "IBKR_ACCOUNT_ID is not configured in the environment. "
                "Using default placeholder: 'YOUR_IBKR_ACCOUNT'"
            )
        else:
            logger.info("TradeManager initialized: IBKR Account found.")

        self.stocks_session = (
            deps.market_data_provider.session
            if deps.market_data_provider is not None
            else DatabaseSession(str(stocks_db_path))
        )
        self.market_repository = MarketRepository(self.stocks_session)
        self.market_data_provider = deps.market_data_provider or MarketDataProvider(
            self.stocks_session
        )
        self.exchange_symbols = ExchangeSymbol()
        self.symbol_filter = deps.symbol_filter or SymbolFilter()

        self.signals_session = (
            deps.trade_repository.session
            if deps.trade_repository is not None
            else DatabaseSession(str(db_path))
        )
        self.trade_repository = deps.trade_repository or TradeRepository(
            self.signals_session
        )
        self.holiday_checker = deps.holiday_checker or MarketHolidayChecker()

        self.strategies: dict[Strategies, BaseTradeStrategy] = {
            Strategies.DipBuyer: DipBuyerStrategy(),
            Strategies.TurnOverTiming: TurnoverTimingStrategy(),
            Strategies.TurnOverTiming_10: TurnoverTimingStrategy(
                strategy_name=str(Strategies.TurnOverTiming_10)
            ),
            Strategies.TurnOverTiming_05: TurnoverTimingStrategy(
                strategy_name=str(Strategies.TurnOverTiming_05)
            ),
            Strategies.HoldTarget: HoldTargetStrategy(),
            Strategies.SplitTarget: HoldTargetStrategy(),  # Fallback for old trades
            Strategies.TwoPercent: TwoPercentStrategy(),
            Strategies.NDXMomentum: NDXMomentumTradeStrategy(
                configuration=NDXMomentumConfiguration(
                    regime_mode=settings.app.portfolio.ndx_momentum.regime_mode,
                )
            ),
            Strategies.TGIM: TGIMTradeStrategy(holiday_checker=self.holiday_checker),
            Strategies.BridgeScout: BridgeScoutTradeStrategy(
                holiday_checker=self.holiday_checker
            ),
            Strategies.BounceBandit: BounceBanditTradeStrategy(),
            Strategies.WoundedBullSprint: WoundedBullSprintTradeStrategy(),
            Strategies.IkarusFade: IkarusFadeTradeStrategy(
                symbol_filter=self.symbol_filter
            ),
            Strategies.AnchorRUI: AnchorRUITradeStrategy(
                configuration=AnchorRUIConfiguration(
                    market_filter_enabled=settings.app.portfolio.anchor_rui.market_filter_enabled,
                )
            ),
        }

        logger.info(
            "TradeManager initialized. Registered strategies: %s",
            list(self.strategies.keys()),
        )

    def _attempt_targeted_market_update(self, symbol: str) -> None:
        """Attempts a targeted market data update for a single active trade symbol."""
        try:
            updater = MarketDataUpdater(self.stocks_session, self.signals_session)
            updater.run_update(specific_symbols=[symbol], reconcile_eod=True)
        except Exception as error:
            logger.warning(
                "Failed targeted market data update for %s: %s", symbol, error
            )

    def _load_trade_history(
        self,
        symbol: str,
        trade: dict[str, object],
        lookback_days: int = 60,
        *,
        start_date: str | None = None,
    ) -> pd.DataFrame:
        """Loads price history for a trade with pre-entry lookback buffer."""
        resolved_start_date = start_date
        if resolved_start_date is None:
            actual_lookback = _resolve_trade_lookback_days(
                str(trade.get("strategy", "")), lookback_days=lookback_days
            )
            resolved_start_date = _resolve_history_start_date(
                trade, lookback_days=actual_lookback
            )
        return self.market_repository.get_symbol_history_raw(
            symbol, start_date=resolved_start_date
        )

    def _get_wbs_qualifying_setups(
        self,
        eval_date: datetime.date,
        run_cache: dict[datetime.date, set[str]],
    ) -> set[str]:
        """Computes and caches full-universe WBS qualifying setups for eval_date."""
        return load_wbs_qualifying_setups(
            eval_date,
            self.market_data_provider,
            self.exchange_symbols.sp_100,
            self.holiday_checker,
            run_cache,
        )

    def _get_slot_policies(self) -> dict[Strategies, _StrategySlotPolicy]:
        """Returns declarative slot-capacity and sorting policies for capped strategies."""
        return {
            Strategies.WoundedBullSprint: _StrategySlotPolicy(
                max_positions=DEFAULT_MAX_POSITIONS,
                sort_trades=lambda trades: sorted(
                    trades, key=wbs_created_trade_sort_key
                ),
                check_related_symbols=True,
            ),
            Strategies.NDXMomentum: _StrategySlotPolicy(
                max_positions=self._get_ndx_max_positions(),
                sort_trades=lambda trades: sorted(
                    trades, key=ndx_created_trade_sort_key
                ),
                check_related_symbols=False,
            ),
            Strategies.AnchorRUI: _StrategySlotPolicy(
                max_positions=self._get_anchor_rui_max_positions(),
                sort_trades=lambda trades: sorted(
                    trades, key=anchor_rui_created_trade_sort_key
                ),
                check_related_symbols=True,
            ),
        }

    def _sort_created_trades(
        self, created_trades: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        """Orders policy-managed CREATED trades by strategy score while keeping others intact."""
        policies = self._get_slot_policies()
        buckets: dict[Strategies, list[dict[str, object]]] = {
            strategy: [] for strategy in policies
        }
        other_trades: list[dict[str, object]] = []
        for trade in created_trades:
            resolved = self._resolve_strategy_name(str(trade.get("strategy", "")))
            if resolved in buckets:
                buckets[resolved].append(trade)
            else:
                other_trades.append(trade)

        ordered_trades = list(other_trades)
        for strategy, policy in policies.items():
            ordered_trades.extend(policy.sort_trades(buckets[strategy]))
        return ordered_trades

    def _get_ndx_max_positions(self) -> int:
        """Returns the configured maximum simultaneous positions for NDX Momentum."""
        strategy = self.strategies.get(Strategies.NDXMomentum)
        if isinstance(strategy, NDXMomentumTradeStrategy):
            return strategy.configuration.maximum_ticker_count
        return NDXMomentumConfiguration().maximum_ticker_count

    def _get_anchor_rui_max_positions(self) -> int:
        """Returns the configured maximum simultaneous positions for Anchor RUI."""
        strategy = self.strategies.get(Strategies.AnchorRUI)
        if isinstance(strategy, AnchorRUITradeStrategy):
            return strategy.configuration.maximum_ticker_count
        return AnchorRUIConfiguration().maximum_ticker_count

    def _get_daily_updates_for_strategy(
        self,
        strategy: BaseTradeStrategy,
        trade: dict[str, object],
        history_dataframe: pd.DataFrame,
        wbs_setups_cache: dict[datetime.date, set[str]],
    ) -> dict[str, object]:
        """Dispatches daily updates with full-universe WBS setups only for WBS strategy."""
        if isinstance(strategy, WoundedBullSprintTradeStrategy):
            _, current_date = _resolve_wbs_eval_dates(history_dataframe)
            qualifying_setups = (
                self._get_wbs_qualifying_setups(current_date, wbs_setups_cache)
                if current_date is not None
                else set()
            )
            return strategy.get_daily_updates(
                cast(TradeData, trade),
                history_dataframe,
                qualifying_setups=qualifying_setups,
            )
        return strategy.get_daily_updates(cast(TradeData, trade), history_dataframe)

    def _get_monthly_strategy_leaders(self, strategy: Strategies) -> set[str]:
        """Loads current leader symbols for a monthly rebalancing strategy.

        Fails closed on database errors to prevent falsely closing active positions.
        """
        extractor = (
            AnchorRUITradeStrategy.extract_latest_leaders
            if strategy == Strategies.AnchorRUI
            else NDXMomentumTradeStrategy.extract_latest_leaders
        )
        try:
            strategy_trades: object = self.trade_repository.get_all_by_strategy(
                strategy
            )
            if isinstance(strategy_trades, list):
                return extractor(strategy_trades)
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            strategy_label = (
                "NDX momentum" if strategy == Strategies.NDXMomentum else "Anchor RUI"
            )
            raise RuntimeError(
                f"Database unavailable loading {strategy_label} leaders. Halting."
            ) from database_error
        return set()

    def _get_ndx_momentum_leaders(self) -> set[str]:
        """Loads current leader symbols for NDXMomentum strategy."""
        return self._get_monthly_strategy_leaders(Strategies.NDXMomentum)

    def _resolve_strategy_name(self, name: str) -> Strategies | None:
        """Resolves a string (legacy or canonical) to a strict Strategies Enum member.

        Args:
            name: Raw strategy name from the database record.

        Returns:
            Strategies | None: Resolved enum member, or None if unresolvable.
        """
        if not name:
            return None

        resolved = resolve_strategy_enum(name)
        if resolved is not None:
            return resolved

        clean_name = re.sub(r"[^a-z0-9]", "", name.lower())
        keyword_mappings: tuple[tuple[str, Strategies], ...] = (
            ("turnover", Strategies.TurnOverTiming),
            ("dip", Strategies.DipBuyer),
            ("hold", Strategies.HoldTarget),
            ("tp3", Strategies.HoldTarget),
            ("split", Strategies.SplitTarget),
            ("percent", Strategies.TwoPercent),
        )
        for keyword, strategy_enum in keyword_mappings:
            if keyword in clean_name:
                return strategy_enum

        return None

    def _get_strategy(self, strategy_name: str) -> BaseTradeStrategy | None:
        """Resolves a strategy name to its registered handler instance.

        Args:
            strategy_name: Raw strategy name string from the trade record.

        Returns:
            BaseTradeStrategy | None: The strategy instance, or None if not registered.
        """
        enum_key = self._resolve_strategy_name(strategy_name)

        if enum_key and enum_key in self.strategies:
            return self.strategies[enum_key]

        logger.warning(
            "Unknown strategy '%s' (resolved: %s). No handler registered.",
            strategy_name,
            enum_key,
        )
        return None

    def _group_trade_symbols_by_strategy(
        self,
        trades: list[dict[str, object]],
        *,
        normalize: bool = False,
    ) -> dict[Strategies, set[str]]:
        """Groups trade symbols by resolved strategy enum."""
        grouped: dict[Strategies, set[str]] = {}
        for trade in trades:
            resolved_strategy = self._resolve_strategy_name(
                str(trade.get("strategy", ""))
            )
            if resolved_strategy is None:
                continue
            symbol = str(trade.get("symbol", ""))
            if normalize:
                symbol = symbol.upper().strip()
            grouped.setdefault(resolved_strategy, set()).add(symbol)
        return grouped

    def _load_created_and_active_symbols(
        self,
    ) -> tuple[list[dict[str, object]], dict[Strategies, set[str]]]:
        """Loads sorted CREATED trades and currently ACTIVE symbols grouped by strategy."""
        try:
            created_trades = self._sort_created_trades(
                self.trade_repository.get_by_status(TradeStatus.CREATED)
            )
            current_active_trades = self.trade_repository.get_by_status(
                TradeStatus.ACTIVE
            )
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            raise RuntimeError(
                "Database unavailable during created trade load. Halting daily process."
            ) from database_error
        return created_trades, self._group_trade_symbols_by_strategy(
            current_active_trades
        )

    def run_daily_process(self, reference_date: str | None = None) -> None:
        """Orchestrates the full EOD batch: exit checks then entry checks.

        Fails closed on database errors — a locked or corrupt database raises
        RuntimeError to halt the pipeline rather than silently skipping trades.

        Args:
            reference_date: Optional reference date string (YYYY-MM-DD) for batch execution.
        """
        logger.info("TradeManager: Starting daily process.")

        try:
            active_trades = self.trade_repository.get_by_status(TradeStatus.ACTIVE)
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            raise RuntimeError(
                "Database unavailable during active trade load. Halting daily process."
            ) from database_error

        ndx_leaders = self._get_monthly_strategy_leaders(Strategies.NDXMomentum)
        anchor_rui_leaders = self._get_monthly_strategy_leaders(Strategies.AnchorRUI)
        wbs_run_cache: dict[datetime.date, set[str]] = {}
        try:
            logger.info("Checking %d active trades for exits.", len(active_trades))
            for trade in active_trades:
                resolved_active = self._resolve_strategy_name(
                    str(trade.get("strategy", ""))
                )
                trade_leaders = (
                    anchor_rui_leaders
                    if resolved_active == Strategies.AnchorRUI
                    else ndx_leaders
                )
                self._process_active_trade(
                    trade,
                    latest_leaders=trade_leaders,
                    reference_date=reference_date,
                    verify_recency=True,
                    wbs_setups_cache=wbs_run_cache,
                )

            created_trades, active_symbols_by_strategy = (
                self._load_created_and_active_symbols()
            )
            logger.info("Checking %d pending trades for entries.", len(created_trades))
            for trade in created_trades:
                resolved_strategy = self._resolve_strategy_name(
                    str(trade.get("strategy", ""))
                )
                strategy_active_symbols = (
                    active_symbols_by_strategy.get(resolved_strategy, set())
                    if resolved_strategy
                    else set()
                )
                new_status = self._process_created_trade(
                    trade,
                    active_symbols=strategy_active_symbols,
                    wbs_setups_cache=wbs_run_cache,
                )
                if new_status == TradeStatus.ACTIVE and resolved_strategy:
                    active_symbols_by_strategy.setdefault(resolved_strategy, set()).add(
                        str(trade["symbol"])
                    )
        finally:
            wbs_run_cache.clear()

        logger.info("TradeManager: Daily process complete.")

    def _verify_and_sync_recency(
        self,
        symbol: str,
        history_dataframe: pd.DataFrame,
        start_date: str,
        reference_date: str | pd.Timestamp | datetime.date | None,
    ) -> tuple[bool, pd.DataFrame]:
        """Checks if the history has the expected candle, attempting a targeted sync if missing."""
        if reference_date is not None:
            ref_date_obj = pd.Timestamp(reference_date).date()
        else:
            ref_date_obj = get_current_us_trading_date()

        expected_last_trading_day = get_last_completed_trading_day(
            ref_date_obj, self.holiday_checker
        )
        latest_candle_date = pd.Timestamp(history_dataframe.iloc[-1]["date"]).date()

        if latest_candle_date < expected_last_trading_day:
            logger.info(
                "Active trade [%s] missing expected candle for %s (latest in DB: %s). Attempting targeted update...",
                symbol,
                expected_last_trading_day,
                latest_candle_date,
            )
            self._attempt_targeted_market_update(symbol)
            history_dataframe = self.market_repository.get_symbol_history_raw(
                symbol, start_date=start_date
            )
            if not history_dataframe.empty:
                latest_candle_date = pd.Timestamp(
                    history_dataframe.iloc[-1]["date"]
                ).date()

        if latest_candle_date < expected_last_trading_day:
            logger.warning(
                "Active trade [%s] still missing candle for %s after sync (latest in DB: %s). Deferring exit check.",
                symbol,
                expected_last_trading_day,
                latest_candle_date,
            )
            return False, history_dataframe

        return True, history_dataframe

    def _persist_active_trade_updates(
        self,
        trade: dict[str, object],
        history_dataframe: pd.DataFrame,
        transition: TradeTransition | None,
        daily_updates: dict[str, object] | None,
    ) -> None:
        """Persists price, merged signal context, and transition updates for an active trade."""
        symbol = str(trade.get("symbol", ""))
        current_close = history_dataframe.iloc[-1]["close"]
        updates: dict[str, object] = {"current_price": current_close}

        if daily_updates:
            merged_context = _merge_signal_context(
                trade.get("signal_context"), daily_updates, trade_id=trade.get("id")
            )
            if merged_context is not None:
                updates["signal_context"] = merged_context

        trade_id = int(str(trade["id"]))
        if transition:
            updates.update(transition.updates)
            self.trade_repository.update_trade(
                trade_id, updates, reason=transition.reason
            )
            logger.info("Trade update [%s]: %s", symbol, transition.message)
        else:
            self.trade_repository.update_trade(trade_id, updates)

    def _apply_active_trade_updates(
        self,
        trade: dict[str, object],
        symbol: str,
        history_dataframe: pd.DataFrame,
        strategy: BaseTradeStrategy,
        transition: TradeTransition | None,
    ) -> None:
        """Applies price, dynamic context, and transition updates to the active trade record."""
        del symbol
        is_closing = _is_transition_status(transition, TradeStatus.CLOSED)
        daily_updates = (
            None
            if is_closing
            else self._get_daily_updates_for_strategy(
                strategy, trade, history_dataframe, {}
            )
        )
        self._persist_active_trade_updates(
            trade, history_dataframe, transition, daily_updates
        )

    def _resolve_active_trade_leaders(
        self,
        resolved_strategy: Strategies | None,
        history_dataframe: pd.DataFrame,
        monthly_leaders: set[str] | None,
        wbs_setups_cache: dict[datetime.date, set[str]],
    ) -> set[str] | None:
        """Resolves strategy-isolated leader or setup sets for active trade management."""
        if resolved_strategy in (Strategies.NDXMomentum, Strategies.AnchorRUI):
            return monthly_leaders
        if resolved_strategy == Strategies.WoundedBullSprint:
            prior_date, _ = _resolve_wbs_eval_dates(history_dataframe)
            if prior_date is None:
                return set()
            return self._get_wbs_qualifying_setups(prior_date, wbs_setups_cache)
        return None

    def _process_active_trade(
        self,
        trade: dict[str, object],
        latest_leaders: set[str] | None = None,
        reference_date: str | pd.Timestamp | datetime.date | None = None,
        verify_recency: bool = False,
        *,
        wbs_setups_cache: dict[datetime.date, set[str]] | None = None,
    ) -> None:
        """Processes a single active trade: loads history and evaluates exit conditions.

        Data-level errors (bad symbol, missing history) are logged as warnings.
        Database errors propagate upward as RuntimeError (fail-closed).
        """
        symbol = str(trade.get("symbol", ""))
        strategy_name = str(trade.get("strategy", ""))
        strategy = self._get_strategy(strategy_name)

        if not strategy:
            logger.warning(
                "No strategy handler for '%s' (%s). Skipping.",
                strategy_name,
                symbol,
            )
            return

        try:
            actual_lookback = _resolve_trade_lookback_days(
                strategy_name, lookback_days=60
            )
            start_date = _resolve_history_start_date(
                trade, lookback_days=actual_lookback
            )
            history_dataframe = self._load_trade_history(
                symbol, trade, start_date=start_date
            )
            if history_dataframe.empty:
                return

            if verify_recency:
                is_valid, history_dataframe = self._verify_and_sync_recency(
                    symbol, history_dataframe, start_date, reference_date
                )
                if not is_valid:
                    return

            cache = wbs_setups_cache if wbs_setups_cache is not None else {}
            resolved_strategy = self._resolve_strategy_name(strategy_name)
            strategy_leaders = self._resolve_active_trade_leaders(
                resolved_strategy, history_dataframe, latest_leaders, cache
            )

            transition = strategy.manage_active_trade(
                cast(TradeData, trade),
                history_dataframe,
                latest_leaders=strategy_leaders,
            )

            if not history_dataframe.empty:
                is_closing = _is_transition_status(transition, TradeStatus.CLOSED)
                daily_updates = (
                    None
                    if is_closing
                    else self._get_daily_updates_for_strategy(
                        strategy, trade, history_dataframe, cache
                    )
                )
                self._persist_active_trade_updates(
                    trade, history_dataframe, transition, daily_updates
                )

        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            raise RuntimeError(
                f"Database error processing active trade [{symbol}]."
            ) from database_error
        except (ValueError, KeyError, TypeError) as data_error:
            logger.warning(
                "Data error during exit check for [%s]: %s", symbol, data_error
            )

    def _process_created_trade(
        self,
        trade: dict[str, object],
        active_symbols: set[str] | None = None,
        *,
        wbs_setups_cache: dict[datetime.date, set[str]] | None = None,
    ) -> TradeStatus | None:
        """Processes a single pending trade: loads history and evaluates entry conditions.

        Args:
            trade: The trade record dictionary from the database.
            active_symbols: Set of active symbols to check duplicate positions.
            wbs_setups_cache: Optional per-run cache for WBS qualifying setups.

        Returns:
            TradeStatus | None: New trade status if a transition occurred, else None.
        """
        symbol = str(trade.get("symbol", ""))
        strategy_name = str(trade.get("strategy", ""))
        strategy = self._get_strategy(strategy_name)

        if not strategy:
            return None

        try:
            history_dataframe = self._load_trade_history(
                symbol, trade, lookback_days=60
            )
            if history_dataframe.empty:
                return None

            candle = history_dataframe.iloc[-1]
            transition = strategy.check_entry(
                cast(TradeData, trade),
                candle,
                history_dataframe,
                active_symbols=active_symbols,
            )
            if not transition:
                return None

            cache = wbs_setups_cache if wbs_setups_cache is not None else {}
            self._enrich_activation_context(
                trade,
                strategy,
                history_dataframe,
                transition,
                wbs_setups_cache=cache,
            )

            trade_id = int(str(trade["id"]))
            self.trade_repository.update_trade(
                trade_id, transition.updates, reason=transition.reason
            )
            logger.info("Entry check [%s]: %s", symbol, transition.message)
            return _extract_trade_status(transition.updates)

        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            raise RuntimeError(
                f"Database error processing created trade [{symbol}]."
            ) from database_error
        except (ValueError, KeyError, TypeError) as data_error:
            logger.warning(
                "Data error during entry check for [%s]: %s", symbol, data_error
            )
            return None

    def _enrich_activation_context(
        self,
        trade: dict[str, object],
        strategy: BaseTradeStrategy,
        history_dataframe: pd.DataFrame,
        transition: TradeTransition,
        *,
        wbs_setups_cache: dict[datetime.date, set[str]] | None = None,
    ) -> None:
        """Enriches transition updates with initial daily updates if status transitions to ACTIVE."""
        if not _is_transition_status(transition, TradeStatus.ACTIVE):
            return

        activated_trade = {**trade, **transition.updates}
        cache = wbs_setups_cache if wbs_setups_cache is not None else {}
        daily_updates = self._get_daily_updates_for_strategy(
            strategy, activated_trade, history_dataframe, cache
        )
        if daily_updates:
            raw_context = transition.updates.get("signal_context") or trade.get(
                "signal_context"
            )
            merged_context = _merge_signal_context(
                raw_context, daily_updates, trade_id=trade.get("id")
            )
            if merged_context is not None:
                transition.updates["signal_context"] = merged_context

    def generate_daily_orders(self, reference_date: str | None = None) -> str | None:
        """Generates daily order file in CSV format for CREATED and ACTIVE trades.

        Exports all strategies listed in `_CSV_SUPPORTED_STRATEGIES` to
        `data/orders/orders_YYYY_MM_DD.csv`.

        Args:
            reference_date: ISO date string (YYYY-MM-DD) for the output filename.
                Defaults to today's date when None. Injectable for testing.

        Returns:
            str | None: Path to the written CSV file, or None if no orders generated.
        """
        logger.info("Generating daily orders.")

        try:
            created_trades = self.trade_repository.get_by_status(TradeStatus.CREATED)
            active_trades = self.trade_repository.get_by_status(TradeStatus.ACTIVE)
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
            raise RuntimeError(
                "Database unavailable during order generation. Halting."
            ) from database_error

        created_symbols = {str(t["symbol"]) for t in created_trades}

        date_string = reference_date or get_current_us_trading_date().strftime(
            "%Y-%m-%d"
        )
        wbs_setups_cache: dict[datetime.date, set[str]] = {}

        active_exit_orders, active_symbols_by_strategy = (
            self._collect_exit_orders_for_active_trades(
                active_trades,
                created_symbols,
                reference_date=date_string,
                wbs_setups_cache=wbs_setups_cache,
            )
        )

        exiting_symbols_by_strategy = self._group_exiting_symbols_by_strategy(
            active_exit_orders
        )

        entry_orders = self._collect_entry_orders_for_created_trades(
            created_trades,
            created_symbols,
            active_symbols_by_strategy,
            reference_date=date_string,
            exiting_symbols_by_strategy=exiting_symbols_by_strategy,
        )

        orders_data = entry_orders + active_exit_orders

        if not orders_data:
            logger.info("No orders to generate.")
            return None

        csv_file_path = write_csv_orders_file(
            orders_data,
            date_string,
            self._ibkr_account_id,
            self._resolve_strategy_name,
        )

        if csv_file_path is None:
            return None

        return str(csv_file_path)

    def _collect_exit_orders_for_active_trades(
        self,
        active_trades: list[dict[str, object]],
        created_symbols: set[str],
        reference_date: str | None = None,
        *,
        wbs_setups_cache: dict[datetime.date, set[str]] | None = None,
    ) -> tuple[list[tuple[dict[str, object], Order]], dict[Strategies, set[str]]]:
        """Processes active trades to generate exit orders and track blocked symbols.

        Args:
            active_trades: List of active trade records from the database.
            created_symbols: Set of symbols with currently pending trades.
            reference_date: Target date for generating orders.
            wbs_setups_cache: Optional per-run cache for WBS qualifying setups.

        Returns:
            Tuple of (exit_orders, blocked_symbols_by_strategy).
        """
        active_symbols_by_strategy: dict[Strategies, set[str]] = {}
        active_exit_orders: list[tuple[dict[str, object], Order]] = []
        cache = wbs_setups_cache if wbs_setups_cache is not None else {}

        # Get latest leaders for monthly rebalancing strategies
        ndx_leaders = self._get_monthly_strategy_leaders(Strategies.NDXMomentum)
        anchor_rui_leaders = self._get_monthly_strategy_leaders(Strategies.AnchorRUI)

        for active_trade in active_trades:
            resolved_strategy = self._resolve_strategy_name(
                str(active_trade.get("strategy", ""))
            )
            if not resolved_strategy:
                continue

            symbol = str(active_trade.get("symbol", ""))

            if resolved_strategy in _SINGLE_POSITION_STRATEGIES:
                active_symbols_by_strategy.setdefault(resolved_strategy, set()).add(
                    symbol
                )

            try:
                trade_created_symbols = created_symbols
                if resolved_strategy == Strategies.NDXMomentum:
                    trade_created_symbols = ndx_leaders
                elif resolved_strategy == Strategies.AnchorRUI:
                    trade_created_symbols = anchor_rui_leaders

                order = self._generate_order_for_trade(
                    active_trade,
                    created_symbols=trade_created_symbols,
                    reference_date=reference_date,
                    wbs_setups_cache=cache,
                )
                if order:
                    active_exit_orders.append((active_trade, order))
                    logger.info("Exit order generated for [%s].", symbol)
            except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
                raise RuntimeError(
                    f"Database error generating exit order for [{symbol}]."
                ) from database_error
            except (ValueError, KeyError, TypeError) as data_error:
                logger.warning(
                    "Data error generating exit order for [%s]: %s",
                    symbol,
                    data_error,
                )

        return active_exit_orders, active_symbols_by_strategy

    def _group_exiting_symbols_by_strategy(
        self,
        active_exit_orders: list[tuple[dict[str, object], Order]],
    ) -> dict[Strategies, set[str]]:
        """Groups normalized symbols with generated exit orders by resolved strategy."""
        return self._group_trade_symbols_by_strategy(
            [trade for trade, _ in active_exit_orders], normalize=True
        )

    def _collect_entry_orders_for_created_trades(
        self,
        created_trades: list[dict[str, object]],
        created_symbols: set[str],
        active_symbols_by_strategy: dict[Strategies, set[str]],
        reference_date: str | None = None,
        *,
        exiting_symbols_by_strategy: dict[Strategies, set[str]] | None = None,
    ) -> list[tuple[dict[str, object], Order]]:
        """Processes created trades to generate entry orders.

        Skips trades whose symbol is already active in a single-position strategy
        and enforces score-prioritized portfolio slot capacity for policy-capped strategies.
        """
        orders_data: list[tuple[dict[str, object], Order]] = []
        sorted_trades = self._sort_created_trades(created_trades)
        exiting_map = exiting_symbols_by_strategy or {}
        policies = self._get_slot_policies()
        effective_active_by_strategy: dict[Strategies, set[str]] = {
            strategy: {
                s.upper().strip()
                for s in active_symbols_by_strategy.get(strategy, set())
            }
            - exiting_map.get(strategy, set())
            for strategy in policies
        }

        remaining_active_by_strategy: dict[Strategies, set[str]] = {
            strategy: (
                {item.upper().strip() for item in symbols}
                - exiting_map.get(strategy, set())
                if strategy in _SAME_DAY_REENTRY_STRATEGIES
                else {item.upper().strip() for item in symbols}
            )
            for strategy, symbols in active_symbols_by_strategy.items()
        }

        for trade in sorted_trades:
            symbol = str(trade.get("symbol", ""))
            resolved_strategy = self._resolve_strategy_name(
                str(trade.get("strategy", ""))
            )

            if self._is_entry_order_blocked(
                symbol,
                resolved_strategy,
                remaining_active_by_strategy,
                effective_active_by_strategy,
                policies=policies,
            ):
                continue

            try:
                order = self._generate_order_for_trade(
                    trade,
                    created_symbols=created_symbols,
                    reference_date=reference_date,
                )
                if order:
                    orders_data.append((trade, order))
                    if resolved_strategy in effective_active_by_strategy:
                        effective_active_by_strategy[resolved_strategy].add(
                            symbol.upper().strip()
                        )
                    logger.info("Order generated for [%s].", symbol)
            except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
                raise RuntimeError(
                    f"Database error generating order for [{symbol}]."
                ) from database_error
            except (ValueError, KeyError, TypeError) as data_error:
                logger.warning(
                    "Data error generating order for [%s]: %s", symbol, data_error
                )

        return orders_data

    def _is_entry_order_blocked(
        self,
        symbol: str,
        resolved_strategy: Strategies | None,
        active_symbols_by_strategy: dict[Strategies, set[str]],
        effective_active_by_strategy: dict[Strategies, set[str]],
        *,
        policies: dict[Strategies, _StrategySlotPolicy] | None = None,
    ) -> bool:
        """Checks whether a CREATED trade entry order is blocked by active position or capacity."""
        if not resolved_strategy:
            return False

        resolved_policies = (
            policies if policies is not None else self._get_slot_policies()
        )
        policy = resolved_policies.get(resolved_strategy)
        if policy is not None:
            return self._is_capacity_capped_entry_blocked(
                symbol,
                resolved_strategy,
                effective_active_by_strategy.get(resolved_strategy, set()),
                policy,
            )

        normalized_active = {
            item.upper().strip()
            for item in active_symbols_by_strategy.get(resolved_strategy, set())
        }
        if symbol.upper().strip() in normalized_active:
            logger.info(
                "Skipping entry order for [%s] (%s) - position already active.",
                symbol,
                resolved_strategy,
            )
            return True
        return False

    def _is_capacity_capped_entry_blocked(
        self,
        symbol: str,
        resolved_strategy: Strategies,
        effective_active: set[str],
        policy: _StrategySlotPolicy,
    ) -> bool:
        """Checks duplicate-symbol and portfolio slot-capacity limits for capped strategies."""
        normalized_symbol = symbol.upper().strip()
        is_duplicate = (
            bool(self.symbol_filter.get_related_symbols(symbol) & effective_active)
            if policy.check_related_symbols
            else normalized_symbol in effective_active
        )
        if is_duplicate:
            logger.info(
                "Skipping entry order for [%s] (%s) - position already active.",
                symbol,
                resolved_strategy,
            )
            return True
        if len(effective_active) >= policy.max_positions:
            logger.info(
                "Skipping entry order for [%s] (%s) - max portfolio slots (%d) reached.",
                symbol,
                resolved_strategy,
                policy.max_positions,
            )
            return True
        return False

    def _generate_order_for_trade(
        self,
        trade: dict[str, object],
        created_symbols: set[str] | None = None,
        reference_date: str | None = None,
        *,
        wbs_setups_cache: dict[datetime.date, set[str]] | None = None,
    ) -> Order | None:
        """Generates a single order object for a given trade proposal."""
        symbol = str(trade.get("symbol", ""))
        strategy_name = str(trade.get("strategy", ""))
        strategy = self._get_strategy(strategy_name)

        if not strategy:
            logger.warning(
                "No strategy handler for trade [%s] (%s).",
                symbol,
                strategy_name,
            )
            return None

        history_dataframe = self._load_trade_history(symbol, trade, lookback_days=60)
        resolved_strategy = self._resolve_strategy_name(strategy_name)

        effective_created_symbols = created_symbols
        trade_status = trade.get("status", "CREATED")
        status_str = (
            trade_status.value if hasattr(trade_status, "value") else str(trade_status)
        )
        if (
            resolved_strategy == Strategies.WoundedBullSprint
            and status_str == TradeStatus.ACTIVE.value
            and not history_dataframe.empty
        ):
            _, current_date = _resolve_wbs_eval_dates(history_dataframe)
            cache = wbs_setups_cache if wbs_setups_cache is not None else {}
            effective_created_symbols = (
                self._get_wbs_qualifying_setups(current_date, cache)
                if current_date is not None
                else set()
            )

        config_budget: float = (
            float(settings.app.portfolio.get_budget(resolved_strategy.value))
            if resolved_strategy
            else 0.0
        )

        budget_val = trade.get("budget")
        budget: float = (
            float(str(budget_val)) if budget_val is not None else config_budget
        )

        # Call strategy order generation
        return strategy.generate_orders(
            cast(TradeData, trade),
            history_dataframe,
            budget,
            created_symbols=effective_created_symbols,
            reference_date=reference_date,
        )


def _resolve_trade_lookback_days(strategy_name: str, lookback_days: int = 60) -> int:
    """Resolves strategy-specific historical lookback buffer in calendar days."""
    lowered = strategy_name.lower()
    if Strategies.WoundedBullSprint.lower() in lowered:
        return max(lookback_days, DEFAULT_HISTORY_FETCH_DAYS)
    if Strategies.IkarusFade.lower() in lowered:
        return max(lookback_days, IKARUS_HISTORY_FETCH_DAYS)
    if Strategies.BounceBandit.lower() in lowered:
        return max(lookback_days, 350)
    return lookback_days


def _resolve_wbs_eval_dates(
    history_dataframe: pd.DataFrame,
) -> tuple[datetime.date | None, datetime.date | None]:
    """Extracts (prior_candle_date, current_candle_date) from sorted price history."""
    if history_dataframe.empty or "date" not in history_dataframe.columns:
        return None, None
    current_date = normalize_trading_date(history_dataframe.iloc[-1]["date"])
    if current_date is None:
        return None, None
    history_dates = pd.to_datetime(history_dataframe["date"]).dt.date
    prior_rows = history_dataframe[history_dates < current_date]
    prior_date = (
        normalize_trading_date(prior_rows.iloc[-1]["date"])
        if not prior_rows.empty
        else None
    )
    return prior_date, current_date


def _normalize_trade_status(status_value: object) -> TradeStatus | None:
    """Normalizes a TradeStatus enum member or raw string into TradeStatus."""
    if isinstance(status_value, TradeStatus):
        return status_value
    if isinstance(status_value, str):
        try:
            return TradeStatus(status_value)
        except ValueError:
            return None
    return None


def _extract_trade_status(updates: dict[str, object]) -> TradeStatus | None:
    """Extracts a TradeStatus enum member from transition updates if present."""
    return _normalize_trade_status(updates.get("status"))


def _is_transition_status(
    transition: TradeTransition | None, target_status: TradeStatus
) -> bool:
    """Checks whether a TradeTransition sets the given target status."""
    if transition is None:
        return False
    return _normalize_trade_status(transition.updates.get("status")) == target_status


def _extract_anchor_date(trade: dict[str, object]) -> str | None:
    """Extracts the anchor date string from trade record or signal context."""
    entry_date = trade.get("entry_date")
    if entry_date:
        return format_iso_date(entry_date)

    signal_context = trade.get("signal_context")
    if signal_context:
        try:
            context_dict = parse_signal_context(signal_context, raise_on_error=True)
            if "date" in context_dict:
                return format_iso_date(context_dict["date"])
        except ValueError as parse_error:
            logger.warning("Failed to parse date from signal_context: %s", parse_error)

    for date_key in ("created_at", "signal_date"):
        date_value = trade.get(date_key)
        if date_value:
            return format_iso_date(date_value)

    return None


def _resolve_history_start_date(
    trade: dict[str, object],
    lookback_days: int = 0,
) -> str:
    """Derives the history start date from the trade's signal or entry date.

    Optionally subtracts a lookback_days buffer (e.g. 60 calendar days)
    to ensure technical indicators like SMA and RSI have sufficient pre-entry history.

    Args:
        trade: The trade record dictionary.
        lookback_days: Number of calendar days before the anchor date to load. Defaults to 0.

    Returns:
        str: ISO date string (YYYY-MM-DD) to use as the history query start.
    """
    anchor_date_str = _extract_anchor_date(trade)
    if not anchor_date_str:
        return _HARDCODED_HISTORY_FALLBACK_DATE

    if lookback_days <= 0:
        return anchor_date_str

    try:
        anchor_dt = pd.Timestamp(anchor_date_str)
        start_dt = anchor_dt - pd.Timedelta(days=lookback_days)
        return str(start_dt.strftime("%Y-%m-%d"))
    except (ValueError, TypeError):
        return anchor_date_str


def _merge_signal_context(
    raw_context: object,
    daily_updates: dict[str, object],
    trade_id: object = None,
) -> str | None:
    """Merges daily updates into the trade's signal_context JSON string.

    Args:
        raw_context: Current raw signal context (JSON string, dict, or None).
        daily_updates: Dictionary of new key-value updates to merge.
        trade_id: Optional trade identifier for diagnostic logging.

    Returns:
        str | None: Serialized updated JSON string, or None if parsing failed.
    """
    if not daily_updates:
        return None

    try:
        context_dict = parse_signal_context(raw_context, raise_on_error=True)
        context_dict.update(daily_updates)
        return json.dumps(context_dict, ensure_ascii=False)
    except ValueError as parse_error:
        logger.warning(
            "Failed to parse signal_context JSON for trade %s: %s",
            trade_id,
            parse_error,
        )

    return None
