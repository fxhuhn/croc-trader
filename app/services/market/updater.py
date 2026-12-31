import gc
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from app.const import CONTINUOUS_FUTURES_SYMBOLS
from app.database.repositories.market import MarketRepository
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession
from app.models import CandleIntegrityError, MarketPrice
from app.services.market.provider import (
    ProviderInfrastructureError,
    YahooDataProvider,
    require_lock,
)
from app.services.market.tv_provider import TradingViewDataProvider
from app.tools.market_holidays import MarketHolidayChecker
from app.tools.symbol_lists import ExchangeSymbol
from app.tools.trading_calendar import (
    get_current_us_trading_date,
    get_last_completed_us_trading_date,
)

logger = logging.getLogger(__name__)

BATCH_SIZE = 500
STALE_DELISTING_THRESHOLD_DAYS = 30


@dataclass(frozen=True)
class _YahooSubbatchContext:
    """Immutable context for processing a Yahoo sub-batch."""

    start_date: str
    provider_mode: str
    ignore_today: bool
    today_str: str
    target_trading_day: str


@dataclass(frozen=True)
class _TradingViewFallbackContext:
    """Immutable context for TradingView symbol price collection."""

    number_of_bars: int
    ignore_today: bool
    today_str: str
    max_completed_date: str | None
    allow_yahoo_discovery: bool = False


@dataclass
class _MarketUpdateMetrics:
    """Run-scoped counters for structured EOD update summary logging."""

    yahoo_saved: int = 0
    tv_fallback_saved: int = 0
    stale_blacklisted: list[str] = field(default_factory=list)
    unresolved_failures: int = 0


def is_stale_history(
    latest_bar_date: str,
    reference_trading_date: str,
    *,
    max_age_days: int = STALE_DELISTING_THRESHOLD_DAYS,
) -> bool:
    """Returns True when latest_bar_date is older than reference_trading_date by more than max_age_days."""
    try:
        latest = date.fromisoformat(latest_bar_date)
        reference = date.fromisoformat(reference_trading_date)
    except ValueError:
        return False
    return (reference - latest).days > max_age_days


def _is_protected_from_blacklist(symbol: str, traded_symbols: set[str]) -> bool:
    """Returns True when a symbol must never be auto-blacklisted in ignored_symbols."""
    normalized = symbol.strip().upper()
    return normalized in CONTINUOUS_FUTURES_SYMBOLS or normalized in traded_symbols


class MarketDataUpdater:
    """
    Orchestrates the market data update process (ETL).
    Extract: Fetch from Yahoo (via Provider).
    Transform: Convert to MarketPrice domain models.
    Load: Save to Database (via Repository).
    """

    def __init__(
        self,
        session_factory: DatabaseSession,
        signals_session: DatabaseSession | None = None,
    ):
        self.session = session_factory
        self.repo = MarketRepository(self.session)

        self.trade_repository: TradeRepository | None = (
            TradeRepository(signals_session) if signals_session else None
        )

        self.provider = YahooDataProvider()
        self.tv_provider = TradingViewDataProvider()
        self._reconcile_eod: bool = False
        self._metrics: _MarketUpdateMetrics = _MarketUpdateMetrics()

        # Ensure schema exists
        self.repo.init_schema()

    @require_lock
    def run_update(
        self,
        full_reload: bool = False,
        specific_symbols: list[str] | None = None,
        provider_mode: str = "auto",
        ignore_today: bool = False,
        *,
        reconcile_eod: bool = False,
    ) -> None:
        """
        Main entry point for updating market data.

        :param full_reload: If True, fetches full historical bars (since 2021).
        :param specific_symbols: Optional subset list of symbols to process.
        :param provider_mode: Data provider strategy ('auto', 'tradingview', 'yahoo').
        :param ignore_today: If True, filters out bars matching today's date.
        :param reconcile_eod: If True, reconciles latest daily close against regularMarketPrice.
        """
        start_time = time.monotonic()

        if full_reload and not specific_symbols:
            logger.info("Full reload requested: clearing ignored_symbols blacklist.")
            self.repo.clear_ignored_symbols()

        # 1. Determine Symbols
        symbols = self._get_symbols_to_process(specific_symbols)
        if not symbols:
            logger.warning("No symbols to process.")
            return

        self._reconcile_eod = reconcile_eod
        self._metrics = _MarketUpdateMetrics()

        logger.info(
            "Starting update for %d symbols (Full=%s, Provider=%s, IgnoreToday=%s, Reconcile=%s)...",
            len(symbols),
            full_reload,
            provider_mode,
            ignore_today,
            self._reconcile_eod,
        )

        # 2. Determine Date Range
        start_date = (
            "2021-01-01"
            if full_reload
            else (get_current_us_trading_date() - timedelta(days=10)).strftime(
                "%Y-%m-%d"
            )
        )

        total_records = 0

        # 3. Batch Processing
        try:
            for i in range(0, len(symbols), BATCH_SIZE):
                batch_symbols = symbols[i : i + BATCH_SIZE]
                try:
                    processed_count = self._process_batch(
                        batch_symbols,
                        start_date,
                        full_reload,
                        provider_mode=provider_mode,
                        ignore_today=ignore_today,
                    )
                    total_records += processed_count

                    # Rate Limiting / Politeness
                    time.sleep(0.5)

                except (
                    ProviderInfrastructureError,
                    sqlite3.OperationalError,
                    MemoryError,
                ) as critical_error:
                    logger.error(
                        "Aborting market data update at batch %d due to infrastructure error: %s",
                        i,
                        critical_error,
                        exc_info=True,
                    )
                    raise
                except Exception as e:
                    logger.error("Critical Error in Batch %d: %s", i, e, exc_info=True)
        finally:
            self._reconcile_eod = False
            gc.collect()

        duration = timedelta(seconds=int(time.monotonic() - start_time))
        stale_count = len(self._metrics.stale_blacklisted)
        stale_summary = (
            f"{stale_count} ({', '.join(sorted(self._metrics.stale_blacklisted))})"
            if stale_count > 0
            else "0"
        )
        logger.info("Update finished: %d records in %s.", total_records, duration)
        logger.info(
            "EOD Update Summary: yahoo_saved=%d | tv_fallback_saved=%d | stale_blacklisted=%s | unresolved=%d | duration=%s",
            self._metrics.yahoo_saved,
            self._metrics.tv_fallback_saved,
            stale_summary,
            self._metrics.unresolved_failures,
            duration,
        )

    def get_active_universe_symbols(self) -> set[str]:
        """Returns the active target symbol universe (index lists + active trades + continuous futures)."""
        return (
            set(ExchangeSymbol().all)
            .union(self._get_protected_traded_symbols())
            .union(set(CONTINUOUS_FUTURES_SYMBOLS))
        )

    def _get_symbols_to_process(self, specific: list[str] | None) -> list[str]:
        ignored = self.repo.get_ignored_symbols()
        candidates = set(specific) if specific else self.get_active_universe_symbols()

        # Filter Ignored
        final_list = list(candidates - ignored)
        return final_list

    def _extract_symbol_market_prices(
        self,
        df_sym: pd.DataFrame,
        symbol: str,
        ignore_today: bool,
        today_str: str,
        *,
        max_completed_date: str | None = None,
    ) -> tuple[list[MarketPrice], str, bool]:
        """Extracts and cleans market prices for a single symbol from DataFrame.

        Returns:
            Tuple of:
            - list of valid MarketPrice objects
            - symbol_max_date string
            - has_integrity_error boolean (True if any candle failed validation)
        """
        df_sym.columns = df_sym.columns.str.lower()
        df_sym = df_sym.dropna(subset=["close"])
        if df_sym.empty:
            return [], "", False

        if self._reconcile_eod:
            df_sym = self.provider.reconcile_eod_candle(symbol, df_sym)

        df_sym = df_sym.reset_index().rename(columns={"index": "date"})
        symbol_prices: list[MarketPrice] = []
        symbol_max_date = ""
        has_integrity_error = False

        for row_dict in df_sym.to_dict("records"):
            try:
                price_model = MarketPrice.from_yahoo(symbol, row_dict)
                if ignore_today and price_model.date == today_str:
                    logger.debug(
                        "Skipping current day record for %s due to ignore_today flag",
                        symbol,
                    )
                    continue

                if (
                    max_completed_date is not None
                    and symbol not in CONTINUOUS_FUTURES_SYMBOLS
                    and price_model.date > max_completed_date
                ):
                    logger.debug(
                        "Skipping unclosed US session record for %s on %s (cutoff=%s)",
                        symbol,
                        price_model.date,
                        max_completed_date,
                    )
                    continue

                if MarketPrice.is_anomalous_wick(
                    price_model.open,
                    price_model.high,
                    price_model.low,
                    price_model.close,
                ):
                    logger.warning(
                        "Anomalous wick spike detected for %s on %s (O=%.2f, H=%.2f, L=%.2f, C=%.2f). Flagging for fallback.",
                        symbol,
                        price_model.date,
                        price_model.open,
                        price_model.high,
                        price_model.low,
                        price_model.close,
                    )
                    has_integrity_error = True

                symbol_prices.append(price_model)
                symbol_max_date = max(symbol_max_date, price_model.date)
            except (CandleIntegrityError, ValueError) as value_error:
                logger.warning(
                    "Candle integrity violation for %s: %s",
                    symbol,
                    value_error,
                )
                has_integrity_error = True
                continue

        return symbol_prices, symbol_max_date, has_integrity_error

    def _get_protected_traded_symbols(self) -> set[str]:
        """Returns uppercase active/created trade symbols that must not be auto-blacklisted."""
        if self.trade_repository is None:
            return set()
        return {
            str(trade["symbol"]).strip().upper()
            for trade in self.trade_repository.get_active_trades()
            if trade.get("symbol")
        }

    def _ignore_unprotected_symbols(
        self,
        symbols: list[str],
        reason: str,
    ) -> None:
        """Blacklists symbols unless protected (continuous futures or traded symbols)."""
        protected_traded = self._get_protected_traded_symbols()
        for symbol in symbols:
            if _is_protected_from_blacklist(symbol, protected_traded):
                logger.warning(
                    "Skipping blacklist for protected symbol %s (%s)",
                    symbol,
                    reason,
                )
                continue
            self.repo.ignore_symbol(symbol, reason)
            logger.warning("Ignoring symbol %s (%s)", symbol, reason)

    def _handle_batch_failures(
        self,
        failures: list[str],
        provider_mode: str,
        full_reload: bool,
        ignore_today: bool,
    ) -> int:
        """Handles symbol failures according to the active provider mode."""
        if not failures:
            return 0
        if provider_mode == "auto":
            return self._fallback_to_tradingview(
                failures,
                full_reload,
                ignore_today=ignore_today,
                allow_yahoo_discovery=False,
            )
        if provider_mode == "yahoo":
            self._metrics.unresolved_failures += len(failures)
            if full_reload:
                self._ignore_unprotected_symbols(failures, "No Data (Full Reload)")
            return 0
        return 0

    def _should_skip_symbol_after_extraction(
        self,
        symbol: str,
        symbol_prices: list[MarketPrice],
        has_integrity_error: bool,
        provider_mode: str,
    ) -> bool:
        """Decides whether extracted Yahoo bars must be skipped and queued as failure."""
        if not symbol_prices:
            return True
        if not has_integrity_error:
            return False
        if provider_mode == "auto":
            logger.info(
                "Queuing %s for TradingView fallback due to candle integrity violation.",
                symbol,
            )
            return True
        logger.warning(
            "Persisting %d valid Yahoo bars for %s despite integrity/wick warning (provider=%s).",
            len(symbol_prices),
            symbol,
            provider_mode,
        )
        return False

    def _process_yahoo_subbatch(
        self,
        sub_batch: list[str],
        context: _YahooSubbatchContext,
        *,
        repair: bool,
    ) -> tuple[list[MarketPrice], list[str]]:
        """Downloads and validates a single Yahoo sub-batch with an explicit repair flag."""
        if not sub_batch:
            return [], []

        df_batch, raw_failures = self.provider.fetch_batch_raw(
            sub_batch,
            context.start_date,
            repair=repair,
        )
        failures = list(raw_failures)

        if df_batch.empty:
            empty_failures = (
                list(sub_batch) if context.provider_mode != "yahoo" else failures
            )
            return [], empty_failures

        bulk_data: list[MarketPrice] = []
        for symbol in sub_batch:
            if symbol in raw_failures:
                continue

            df_sym = self.provider.extract_symbol_data(df_batch, symbol)
            if df_sym.empty:
                failures.append(symbol)
                continue

            symbol_prices, symbol_max_date, has_integrity_error = (
                self._extract_symbol_market_prices(
                    df_sym,
                    symbol,
                    context.ignore_today,
                    context.today_str,
                    max_completed_date=context.target_trading_day,
                )
            )
            if self._should_skip_symbol_after_extraction(
                symbol, symbol_prices, has_integrity_error, context.provider_mode
            ):
                failures.append(symbol)
                continue

            bulk_data.extend(symbol_prices)

            if (
                context.provider_mode == "auto"
                and symbol_max_date
                and symbol_max_date < context.target_trading_day
                and symbol not in failures
            ):
                logger.debug(
                    "Yahoo recency gap for %s (latest=%s < target=%s), queuing for TradingView fallback.",
                    symbol,
                    symbol_max_date,
                    context.target_trading_day,
                )
                failures.append(symbol)

        return bulk_data, failures

    def _process_batch(
        self,
        batch: list[str],
        start_date: str,
        full_reload: bool,
        provider_mode: str = "auto",
        ignore_today: bool = False,
    ) -> int:
        """Fetches and saves a single batch. Returns count of saved records."""
        today_str = get_current_us_trading_date().strftime("%Y-%m-%d")

        if provider_mode == "tradingview":
            return self._fallback_to_tradingview(
                batch,
                full_reload,
                ignore_today=ignore_today,
                allow_yahoo_discovery=True,
            )

        target_trading_day = get_last_completed_us_trading_date(
            holiday_checker=MarketHolidayChecker()
        ).strftime("%Y-%m-%d")
        context = _YahooSubbatchContext(
            start_date=start_date,
            provider_mode=provider_mode,
            ignore_today=ignore_today,
            today_str=today_str,
            target_trading_day=target_trading_day,
        )

        equity_symbols = [
            symbol for symbol in batch if symbol not in CONTINUOUS_FUTURES_SYMBOLS
        ]
        futures_symbols = [
            symbol for symbol in batch if symbol in CONTINUOUS_FUTURES_SYMBOLS
        ]

        equity_prices, equity_failures = self._process_yahoo_subbatch(
            equity_symbols, context, repair=True
        )
        futures_prices, futures_failures = self._process_yahoo_subbatch(
            futures_symbols, context, repair=False
        )

        bulk_data = equity_prices + futures_prices
        failures = equity_failures + futures_failures

        if bulk_data:
            self.repo.save_bulk_prices(bulk_data)
            self._metrics.yahoo_saved += len(bulk_data)

        fallback_count = self._handle_batch_failures(
            failures, provider_mode, full_reload, ignore_today
        )
        return len(bulk_data) + fallback_count

    def _collect_tradingview_symbol_prices(
        self,
        symbol: str,
        context: _TradingViewFallbackContext,
    ) -> list[MarketPrice]:
        """Fetches and parses historical daily bars for a single symbol via TradingView."""
        records = self.tv_provider.fetch_symbol_history(
            symbol,
            number_of_bars=context.number_of_bars,
            allow_yahoo_discovery=context.allow_yahoo_discovery,
        )
        if not records:
            logger.warning(
                "TradingView fallback yielded no records for symbol %s", symbol
            )
            return []

        parsed_prices: list[MarketPrice] = []
        for row in records:
            try:
                price_model = MarketPrice.from_tradingview(symbol, row)
                if context.ignore_today and price_model.date == context.today_str:
                    logger.debug(
                        "Skipping current day TradingView record for %s due to ignore_today flag",
                        symbol,
                    )
                    continue
                if (
                    context.max_completed_date is not None
                    and symbol not in CONTINUOUS_FUTURES_SYMBOLS
                    and price_model.date > context.max_completed_date
                ):
                    logger.debug(
                        "Skipping unclosed US session TradingView record for %s on %s (cutoff=%s)",
                        symbol,
                        price_model.date,
                        context.max_completed_date,
                    )
                    continue
                parsed_prices.append(price_model)
            except ValueError as err:
                logger.debug("Skipping TradingView row for %s: %s", symbol, err)
                continue

        return parsed_prices

    def _persist_tradingview_batch(
        self,
        collected_prices: list[MarketPrice],
        symbols_without_data: list[str],
        *,
        full_reload: bool,
        stale_delisted_symbols: list[tuple[str, str]] | None = None,
    ) -> int:
        """Persists collected TradingView fallback prices and blacklist updates in batch."""
        if full_reload:
            self._ignore_unprotected_symbols(
                symbols_without_data, "No Data (Yahoo & TradingView)"
            )
        self._metrics.unresolved_failures += len(symbols_without_data)
        if stale_delisted_symbols:
            for symbol, latest_bar_date in stale_delisted_symbols:
                self._ignore_unprotected_symbols(
                    [symbol],
                    f"Delisted / Stale (last bar {latest_bar_date})",
                )
                self._metrics.stale_blacklisted.append(symbol)

        if not collected_prices:
            return 0

        self.repo.save_bulk_prices(collected_prices)
        self._metrics.tv_fallback_saved += len(collected_prices)
        superseded_pairs = [(price.symbol, price.date) for price in collected_prices]
        deleted_count = self.repo.delete_superseded_prices(
            superseded_pairs, provider="yahoo"
        )
        if isinstance(deleted_count, int | float) and deleted_count > 0:
            logger.debug(
                "Purged %d superseded Yahoo records upon TradingView fallback.",
                deleted_count,
            )
        return len(collected_prices)

    def _fallback_to_tradingview(
        self,
        failed_symbols: list[str],
        full_reload: bool,
        ignore_today: bool = False,
        *,
        allow_yahoo_discovery: bool = False,
    ) -> int:
        """Fetches failed symbols via TradingView with per-symbol isolation and batch persistence."""
        if not failed_symbols:
            return 0

        today_str = get_current_us_trading_date().strftime("%Y-%m-%d")
        max_completed_date = get_last_completed_us_trading_date(
            holiday_checker=MarketHolidayChecker()
        ).strftime("%Y-%m-%d")
        logger.info(
            "Triggering TradingView fetch/fallback for %d symbols...",
            len(failed_symbols),
        )
        number_of_bars = 1200 if full_reload else 15
        total_symbols = len(failed_symbols)
        collected_prices: list[MarketPrice] = []
        symbols_without_data: list[str] = []
        stale_delisted_symbols: list[tuple[str, str]] = []

        fallback_context = _TradingViewFallbackContext(
            number_of_bars=number_of_bars,
            ignore_today=ignore_today,
            today_str=today_str,
            max_completed_date=max_completed_date,
            allow_yahoo_discovery=allow_yahoo_discovery,
        )

        for index, symbol in enumerate(failed_symbols, start=1):
            if index % 25 == 1 or index == total_symbols:
                logger.info(
                    "TradingView progress: %d/%d symbols processed...",
                    index,
                    total_symbols,
                )
            try:
                symbol_prices = self._collect_tradingview_symbol_prices(
                    symbol,
                    fallback_context,
                )
            except (MemoryError, sqlite3.OperationalError):
                raise
            except Exception as symbol_error:
                logger.warning(
                    "TradingView fallback failed for symbol %s: %s",
                    symbol,
                    symbol_error,
                )
                continue

            if not symbol_prices:
                symbols_without_data.append(symbol)
                continue

            latest_bar_date = max(price.date for price in symbol_prices)
            if not allow_yahoo_discovery and is_stale_history(
                latest_bar_date, max_completed_date
            ):
                stale_delisted_symbols.append((symbol, latest_bar_date))
                continue

            collected_prices.extend(symbol_prices)

        return self._persist_tradingview_batch(
            collected_prices,
            symbols_without_data,
            full_reload=full_reload,
            stale_delisted_symbols=stale_delisted_symbols,
        )
