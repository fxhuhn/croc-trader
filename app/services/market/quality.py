import logging
from datetime import timedelta

from app.const import TradeStatus
from app.services.market.updater import MarketDataUpdater
from app.services.telegram import TelegramBot
from app.tools.market_holidays import MarketHolidayChecker
from app.tools.trading_calendar import (
    get_current_us_trading_date,
    get_last_completed_us_trading_date,
)

logger = logging.getLogger(__name__)


class MarketQualityService:
    """Responsible for checking data integrity and coverage.

    - Check Recency (Gap at the end)
    - Check History (Gap at the start)
    - Check Last Trading Day Completeness (Warning Alerts via Log & Telegram)
    """

    DEFAULT_CRITICAL_SYMBOLS: tuple[str, ...] = ("QQQ", "SPY")
    DEFAULT_SHALLOW_MAX_BARS: int = 30

    def __init__(
        self,
        updater: MarketDataUpdater,
        holiday_checker: MarketHolidayChecker | None = None,
        telegram_bot: TelegramBot | None = None,
    ) -> None:
        """Initializes MarketQualityService with required dependencies."""
        self.updater = updater
        self.repo = updater.repo
        self.holiday_checker = holiday_checker or MarketHolidayChecker()
        self.telegram_bot = telegram_bot

    def _get_active_universe_filter(self) -> set[str] | None:
        """Returns the active target symbol universe when exposed by the updater."""
        try:
            universe = self.updater.get_active_universe_symbols()
        except Exception as error:
            logger.debug("Active universe filter unavailable: %s", error)
            return None
        return universe if isinstance(universe, set) and universe else None

    def perform_gap_check(self) -> None:
        """Executes standard EOD gap checks and triggers repairs if needed."""
        logger.info("Performing gap check...")

        # 1. Check Recency (Data Gap at the end)
        # Dynamic calculation based on trading days and market holidays
        current_trading_date = get_current_us_trading_date()
        last_completed_trading_day = get_last_completed_us_trading_date(
            holiday_checker=self.holiday_checker
        )
        thresh_recency = last_completed_trading_day.strftime("%Y-%m-%d")

        # 2. Check History (Data Gap at the start / Shallow History)
        # Symbols starting AFTER this date (e.g. less than 300 days history)
        thresh_history = (current_trading_date - timedelta(days=300)).strftime(
            "%Y-%m-%d"
        )

        try:
            active_universe = self._get_active_universe_filter()
            outdated = self.repo.get_outdated_symbols(thresh_recency, provider=None)
            shallow = self.repo.get_symbols_with_missing_history(
                thresh_history, max_bar_count=self.DEFAULT_SHALLOW_MAX_BARS
            )
            if active_universe is not None:
                outdated = [symbol for symbol in outdated if symbol in active_universe]
                shallow = [symbol for symbol in shallow if symbol in active_universe]

            if not outdated and not shallow:
                logger.info(
                    "Gap Check: Everything up to date and history is sufficient."
                )
                return

            logger.warning(
                "Repair Check: %d outdated, %d shallow history (< %d bars).",
                len(outdated),
                len(shallow),
                self.DEFAULT_SHALLOW_MAX_BARS,
            )

            if outdated:
                logger.warning(
                    "Starting incremental repair for %d outdated symbols.",
                    len(outdated),
                )
                self.updater.run_update(
                    full_reload=False,
                    specific_symbols=list(outdated),
                    reconcile_eod=False,
                )

            if shallow:
                logger.warning(
                    "Starting full history backfill for %d shallow symbols.",
                    len(shallow),
                )
                self.updater.run_update(
                    full_reload=True,
                    specific_symbols=list(shallow),
                    reconcile_eod=False,
                )
                still_shallow = self.repo.get_symbols_with_missing_history(
                    thresh_history, max_bar_count=self.DEFAULT_SHALLOW_MAX_BARS
                )
                persistent = set(shallow) & set(still_shallow)
                if persistent:
                    sym_list = ", ".join(sorted(persistent))
                    logger.info(
                        "ℹ️ %d symbols remain incomplete (< %s) [IPO/Listing]: %s",
                        len(persistent),
                        thresh_history,
                        sym_list,
                    )

        except Exception as e:
            logger.error("Gap Check Error: %s", e, exc_info=True)

    def check_and_repair_corrupt_candles(self, lookback_days: int = 10) -> list[str]:
        """Audits database for candle integrity violations and repairs them via TradingView.

        Finds symbols with geometrically impossible bars (High < Open/Close, Low > Open/Close, etc.)
        within lookback_days, triggers an automated TradingView re-download, and sends
        a Telegram notification if repairs were required.

        Args:
            lookback_days: Number of calendar days to look back for corrupt candles (default 10).

        Returns:
            List of repaired ticker symbols.
        """
        start_date = (
            get_current_us_trading_date() - timedelta(days=lookback_days)
        ).strftime("%Y-%m-%d")
        logger.info("Performing candle integrity check (since %s)...", start_date)

        try:
            corrupt_symbols = self.repo.get_corrupt_candle_symbols(start_date)
            if not corrupt_symbols:
                logger.info(
                    "Candle Integrity Check: All candles are mathematically valid."
                )
                return []

            logger.warning(
                "Candle Integrity Check: Found %d symbols with invalid candles: %s",
                len(corrupt_symbols),
                ", ".join(corrupt_symbols),
            )
            logger.warning(
                "Initiating automated TradingView repair for corrupt symbols..."
            )

            # Run targeted update using TradingView
            self.updater.run_update(
                full_reload=False,
                specific_symbols=corrupt_symbols,
                provider_mode="tradingview",
            )

            # Purge corrupt Yahoo records that have been repaired by TradingView
            deleted_count = self.repo.delete_corrupt_candles(
                start_date=start_date,
                symbols=corrupt_symbols,
                provider="yahoo",
            )
            if isinstance(deleted_count, int | float) and deleted_count > 0:
                logger.info(
                    "Purged %d corrupt Yahoo candles superseded by TradingView repair.",
                    deleted_count,
                )

            # Re-verify whether any corrupt candles remain
            still_corrupt = self.repo.get_corrupt_candle_symbols(start_date)
            repaired = sorted(set(corrupt_symbols) - set(still_corrupt))

            if repaired:
                logger.info(
                    "✓ Successfully repaired %d symbols via TradingView: %s",
                    len(repaired),
                    ", ".join(repaired),
                )
                if self.telegram_bot:
                    msg = (
                        f"🛡️ **[Croc-Trader] Kerzen-Integritätsreparatur:**\n"
                        f"{len(repaired)} Symbole mit fehlerhaften Yahoo-Kerzen automatisch via TradingView geheilt:\n"
                        f"• {', '.join(repaired)}"
                    )
                    try:
                        self.telegram_bot.send_message(msg)
                    except Exception as tg_err:
                        logger.error(
                            "Failed to send Telegram repair notice: %s", tg_err
                        )

            if still_corrupt:
                logger.warning(
                    "⚠️ %d symbols still have corrupt candles after repair attempt: %s",
                    len(still_corrupt),
                    ", ".join(still_corrupt),
                )

            return repaired

        except Exception as error:
            logger.error("Candle Integrity Check Error: %s", error, exc_info=True)
            return []

    def _resolve_completeness_symbol_sets(
        self, target_date_string: str
    ) -> tuple[set[str], set[str]]:
        """Loads outdated and total symbol sets scoped to the active universe when available."""
        active_universe = self._get_active_universe_filter()
        outdated_symbols = set(
            self.repo.get_outdated_symbols(target_date_string, provider=None)
        )
        all_symbols = set(self.repo.get_all_known_symbols())
        if active_universe is not None:
            outdated_symbols &= active_universe
            all_symbols &= active_universe
        return outdated_symbols, all_symbols

    def check_last_trading_day_completeness(
        self, max_allowed_missing_ratio: float = 0.05
    ) -> bool:
        """Validates market data completeness for the latest completed trading day.

        Checks fixed index symbols (QQQ, SPY) and symbols of active/created
        strategy trades. Triggers log and Telegram warnings if incomplete.

        Args:
            max_allowed_missing_ratio: Maximum allowed fraction of missing
              symbols across the universe before triggering a warning (default:
              5%).

        Returns:
            bool: True if data is complete, False if warning was triggered.
        """
        last_completed_trading_day = get_last_completed_us_trading_date(
            holiday_checker=self.holiday_checker
        )
        target_date_string = last_completed_trading_day.strftime("%Y-%m-%d")

        outdated_symbols, all_symbols = self._resolve_completeness_symbol_sets(
            target_date_string
        )

        if not all_symbols:
            logger.info("No symbols registered in repository to check.")
            return True

        # Build critical symbols set (Fixed benchmarks + active strategy trades)
        critical_symbols = set(self.DEFAULT_CRITICAL_SYMBOLS)

        if self.updater.trade_repository is not None:
            try:
                active_and_created = self.updater.trade_repository.get_by_status(
                    [TradeStatus.CREATED, TradeStatus.ACTIVE]
                )
                for trade_record in active_and_created:
                    symbol = trade_record.get("symbol")
                    if symbol and isinstance(symbol, str):
                        critical_symbols.add(symbol)
            except Exception as repo_error:
                logger.warning(
                    "Could not load active trade symbols for completeness check: %s",
                    repo_error,
                )

        missing_critical = sorted(
            [symbol for symbol in critical_symbols if symbol in outdated_symbols]
        )
        missing_ratio = len(outdated_symbols) / len(all_symbols)

        if not missing_critical and missing_ratio <= max_allowed_missing_ratio:
            logger.info(
                "Market data for last trading day (%s) is complete (%d/%d symbols up to date).",
                target_date_string,
                len(all_symbols) - len(outdated_symbols),
                len(all_symbols),
            )
            return True

        # Construct diagnostic warning message
        warning_lines = [
            f"⚠️ **WARNUNG: Marktdaten für {target_date_string} unvollständig!**",
            f"• Fehlende Symbole gesamt: {len(outdated_symbols)} / {len(all_symbols)} ({missing_ratio:.1%})",
        ]

        if missing_critical:
            warning_lines.append(
                f"• Kritisches Strategie-Symbol fehlt: {', '.join(missing_critical)}"
            )

        warning_message = "\n".join(warning_lines)

        logger.warning(
            "Market Data Incomplete for %s: %d/%d missing (Critical Missing: %s)",
            target_date_string,
            len(outdated_symbols),
            len(all_symbols),
            missing_critical,
        )

        if self.telegram_bot:
            try:
                self.telegram_bot.send_message(warning_message)
            except Exception as telegram_error:
                logger.error("Failed to dispatch Telegram warning: %s", telegram_error)

        return False

    def restore_ignored_symbols(self, lookback_days: int = 10) -> list[str]:
        """Checks blacklisted ignored symbols against Yahoo Finance for restored price data.

        If valid market data is returned, the symbol is removed from the ignored_symbols
        table so that daily screening and price updates resume.

        Args:
            lookback_days: Number of calendar days of history to request for validation.

        Returns:
            List of successfully restored ticker symbols.
        """
        ignored_symbols = self.repo.get_ignored_symbols()
        if not ignored_symbols:
            logger.info("Ignored Symbols Check: No ignored symbols found in database.")
            return []

        logger.info(
            "Ignored Symbols Check: Testing %d blacklisted symbols...",
            len(ignored_symbols),
        )
        symbols_list = sorted(ignored_symbols)
        start_date = (
            get_current_us_trading_date() - timedelta(days=lookback_days)
        ).strftime("%Y-%m-%d")

        batch_dataframe, failed_symbols = self.updater.provider.fetch_batch_raw(
            symbols_list, start_date
        )

        restored_symbols: list[str] = []
        for symbol in symbols_list:
            if symbol in failed_symbols:
                logger.debug("Symbol %s is still failing download.", symbol)
                continue

            symbol_dataframe = self.updater.provider.extract_symbol_data(
                batch_dataframe, symbol
            )
            if symbol_dataframe.empty:
                continue

            symbol_dataframe.columns = symbol_dataframe.columns.str.lower()
            valid_prices = symbol_dataframe.dropna(subset=["close"])
            if valid_prices.empty:
                continue

            try:
                self.repo.remove_ignored_symbol(symbol)
                restored_symbols.append(symbol)
                logger.info(
                    "✓ Valid data found for %s (%d records). Restored from blacklist.",
                    symbol,
                    len(valid_prices),
                )
            except Exception as error:
                logger.error(
                    "Failed to remove symbol %s from ignored_symbols: %s",
                    symbol,
                    error,
                )

        if restored_symbols:
            restored_joined = ", ".join(sorted(restored_symbols))
            logger.info(
                "Ignored Symbols Check completed: %d symbols restored (%s).",
                len(restored_symbols),
                restored_joined,
            )
            if self.telegram_bot:
                message = (
                    f"ℹ️ **[Croc-Trader] Ignored Symbols Check:** "
                    f"{len(restored_symbols)} Symbole wieder aktiv und entsperrt: {restored_joined}"
                )
                try:
                    self.telegram_bot.send_message(message)
                except Exception as telegram_error:
                    logger.error(
                        "Failed to dispatch Telegram restore notification: %s",
                        telegram_error,
                    )
        else:
            logger.info(
                "Ignored Symbols Check completed: None of the %d symbols could be restored.",
                len(symbols_list),
            )

        return restored_symbols
