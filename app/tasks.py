import fcntl
import logging
import os
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, current_app, has_app_context

from .config import ConfigManager
from .database.repositories.market_data_provider import MarketDataLoadError
from .database.repositories.trade import TradeRepository
from .database.session import DatabaseSession
from .extensions import cache
from .services.market.quality import MarketQualityService
from .services.market.updater import MarketDataUpdater
from .services.telegram import TelegramBot
from .tools.market_holidays import MarketHolidayChecker
from .tools.symbol_lists import ExchangeSymbol, IndexDiff, SymbolRefreshResult
from .tools.trading_calendar import (
    get_current_us_trading_date,
    get_last_completed_us_trading_date,
    is_trading_day,
)

logger = logging.getLogger(__name__)

HTTP_OK: int = 200
_EOD_PIPELINE_THREAD_LOCK = threading.Lock()


@contextmanager
def eod_pipeline_lock(lock_path: Path | None = None) -> Generator[bool]:
    """Acquires an exclusive non-blocking process- and thread-safe EOD pipeline lock.

    Yields True when acquired, or False if another EOD pipeline run is already active.
    """
    if not _EOD_PIPELINE_THREAD_LOCK.acquire(blocking=False):
        yield False
        return

    resolved_lock_path = lock_path or Path("data") / ".eod_pipeline.lock"
    file_handle = None
    acquired_file_lock = False
    try:
        resolved_lock_path.parent.mkdir(parents=True, exist_ok=True)
        file_handle = resolved_lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired_file_lock = True
        except BlockingIOError:
            acquired_file_lock = False
        yield acquired_file_lock
    finally:
        if file_handle is not None:
            if acquired_file_lock:
                fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)
            file_handle.close()
        _EOD_PIPELINE_THREAD_LOCK.release()


def _resolve_pipeline_lock_path(app: Flask) -> Path:
    """Resolves the EOD pipeline lock file path within the configured data directory."""
    app_config = app.config.get("APP_CONFIG")
    if app_config is not None:
        try:
            signals_db = app_config.get_db_path("signals")
            if isinstance(signals_db, str | Path) and str(signals_db) != ":memory:":
                return Path(signals_db).parent / ".eod_pipeline.lock"
        except Exception as error:
            logger.debug("Falling back to default pipeline lock path: %s", error)
    return Path("data") / ".eod_pipeline.lock"


def _run_pipeline_trade_manager_step(
    app: Flask, trade_manager: Any, summary: dict[str, Any]
) -> bool:
    """Executes TradeManager step in fail-fast mode; returns False on failure."""
    try:
        logger.info("🚀 Pipeline Step 1/4: Running TradeManager...")
        trade_manager.run_daily_process()
        summary["trade_manager"] = "completed"
        return True
    except Exception as error:
        logger.error("TradeManager pipeline error: %s", error, exc_info=True)
        summary["trade_manager"] = f"error: {error}"
        summary["status"] = "error"
        _notify_telegram_failure(
            app.extensions.get("telegram"),
            f"🚨 **[Croc-Trader] EOD-Pipeline abgebrochen (TradeManager):**\n`{error}`",
        )
        return False


def _run_pipeline_screener_step(
    app: Flask, screener_engine: Any, summary: dict[str, Any]
) -> bool:
    """Executes market-data cutoff check and Screener in fail-fast mode."""
    try:
        logger.info("🚀 Pipeline Step 2/4: Running Screener Engine...")
        _verify_screener_market_cutoff(app)
        screener_stats = screener_engine.run_all(days=0)
        summary["screener"] = screener_stats
        return True
    except Exception as error:
        logger.error("Screener pipeline error: %s", error, exc_info=True)
        summary["screener"] = f"error: {error}"
        summary["status"] = "error"
        _notify_telegram_failure(
            app.extensions.get("telegram"),
            f"🚨 **[Croc-Trader] EOD-Pipeline abgebrochen (Screener):**\n`{error}`",
        )
        return False


def _run_pipeline_orders_step(
    app: Flask, trade_manager: Any, summary: dict[str, Any]
) -> bool:
    """Executes Order Generation step; alerts via Telegram on failure."""
    try:
        logger.info("🚀 Pipeline Step 3/4: Generating Orders...")
        order_path = trade_manager.generate_daily_orders()
        summary["orders"] = str(order_path) if order_path else "none"
        return True
    except Exception as error:
        logger.error("Order generation pipeline error: %s", error, exc_info=True)
        summary["orders"] = f"error: {error}"
        summary["status"] = "error"
        _notify_telegram_failure(
            app.extensions.get("telegram"),
            f"🚨 **[Croc-Trader] EOD-Pipeline abgebrochen (OrderGen):**\n`{error}`",
        )
        return False


def run_daily_eod_pipeline(
    app: Flask,
    *,
    run_screener_and_orders: bool = True,
    include_preflight: bool = False,
) -> dict[str, Any]:
    """Orchestrates the synchronous End-of-Day (EOD) processing pipeline.

    Fail-Fast Sequential Execution Order (guarded by process/thread lock):
    0. Optional Pre-Flight Market Data Sync (for scheduled morning runs)
    1. TradeManager (evaluates last EOD market candle against active/pending trades)
    2. Screener Engine (cutoff verification + scans for new setups; mon-fri)
    3. Order Generation (creates CSV order exports for entries and exits; mon-fri)
    4. Cache Pre-warming (refreshes UI caches)

    Args:
        app: The Flask application instance.
        run_screener_and_orders: When False (e.g. Saturday settlement), skips
            Screener and Order Generation while still running TradeManager.
        include_preflight: When True, runs active-positions market sync first.

    Returns:
        dict[str, Any]: Summary status of pipeline execution.
    """
    lock_path = _resolve_pipeline_lock_path(app)
    with eod_pipeline_lock(lock_path) as acquired:
        if not acquired:
            logger.warning("Pipeline skipped: another EOD pipeline run is active.")
            return {"status": "skipped", "reason": "pipeline_already_running"}

        with app.app_context():
            logger.info("🚀 Pipeline: Starting daily EOD execution pipeline...")
            summary: dict[str, Any] = {
                "status": "success",
                "trade_manager": None,
                "screener": None,
                "orders": None,
            }

            if include_preflight and not _run_pipeline_preflight_step(app, summary):
                return summary

            trade_manager = app.extensions.get("trade_manager")
            if trade_manager and not _run_pipeline_trade_manager_step(
                app, trade_manager, summary
            ):
                return summary

            if run_screener_and_orders:
                screener_engine = app.extensions.get("screener_engine")
                if screener_engine and not _run_pipeline_screener_step(
                    app, screener_engine, summary
                ):
                    return summary

                if trade_manager:
                    _run_pipeline_orders_step(app, trade_manager, summary)

            try:
                logger.info("🚀 Pipeline Step 4/4: Pre-warming Cache...")
                _clear_and_prewarm_cache(app)
            except Exception as error:
                logger.error("Cache pre-warming pipeline error: %s", error)

            logger.info("✅ Pipeline: Daily EOD execution completed.")
            return summary


def run_scheduled_morning_eod_pipeline(app: Flask) -> dict[str, Any]:
    """Scheduled morning EOD entrypoint (mon-sat 07:00 Europe/Berlin).

    Runs full pipeline on active US trading days; runs settlement-only
    (Pre-Flight + TradeManager + Cache) on weekends and US market holidays
    so prior session closes settle without premature screening or orders.
    """
    holiday_checker = app.extensions.get("holiday_checker") or MarketHolidayChecker()
    is_us_trading_day = is_trading_day(
        get_current_us_trading_date(),
        holiday_checker=holiday_checker,
    )
    return run_daily_eod_pipeline(
        app,
        run_screener_and_orders=is_us_trading_day,
        include_preflight=True,
    )


def _notify_telegram_failure(telegram_bot: TelegramBot | None, message: str) -> None:
    """Dispatches a critical job failure alert via Telegram when configured."""
    if not telegram_bot or not getattr(telegram_bot, "enabled", False):
        return
    try:
        telegram_bot.send_message(message)
    except Exception as telegram_error:
        logger.error("Failed to dispatch Telegram alert: %s", telegram_error)


def _verify_screener_market_cutoff(app: Flask) -> None:
    """Verifies that stocks.db has quotes up to the last completed trading day."""
    market_data_provider = app.extensions.get("market_data_provider")
    if market_data_provider is None:
        return

    holiday_checker = app.extensions.get("holiday_checker") or MarketHolidayChecker()
    expected_date = get_last_completed_us_trading_date(
        holiday_checker=holiday_checker
    ).strftime("%Y-%m-%d")
    latest_date = market_data_provider.get_latest_date()
    if not latest_date or str(latest_date) < expected_date:
        raise MarketDataLoadError(
            f"Stale or missing market data for screener: "
            f"latest={latest_date}, expected>={expected_date}"
        )


def run_daily_strategy_check(app: Flask) -> None:
    """Daily strategy check (screener). Triggered by the scheduler.

    Args:
        app: The Flask application instance.
    """
    with app.app_context():
        logger.info("⏰ Scheduler: Starting daily strategy check...")

        screener_engine = app.extensions.get("screener_engine")

        if not screener_engine:
            logger.error("Screener Engine not found!")
            return

        try:
            _verify_screener_market_cutoff(app)
            screener_engine.run_all(days=0)
        except Exception as error:
            logger.error("Screener job error: %s", error)
            _notify_telegram_failure(
                app.extensions.get("telegram"),
                f"🚨 **[Croc-Trader] Screener-Lauf fehlgeschlagen:**\n`{error}`",
            )


def run_cache_prewarm(app: Flask) -> None:
    """Triggered by the scheduler to pre-warm the cache for the day.

    Args:
        app: The Flask application instance.
    """
    logger.info("⏰ Scheduler: Starting Cache Pre-warming...")
    try:
        _clear_and_prewarm_cache(app)
    except Exception as error:
        logger.error("Cache pre-warming error: %s", error)


def run_market_data_update(
    db_path: Path,
    telegram_bot: TelegramBot | None = None,
    *,
    full_reload: bool = False,
    provider_mode: str | None = None,
) -> None:
    """Downloads market data (daily incremental or full provider resync).

    Args:
        db_path: Path to stocks database file.
        telegram_bot: Optional TelegramBot notification instance.
        full_reload: When True, reloads full history from 2021-01-01.
        provider_mode: Optional provider override ('auto', 'yahoo', 'tradingview').
    """
    logger.info(
        "⏰ Scheduler: Starting market data update (full=%s, provider=%s)...",
        full_reload,
        provider_mode or "auto",
    )
    try:
        if telegram_bot is None:
            try:
                if has_app_context():
                    telegram_bot = current_app.extensions.get("telegram")
            except Exception:
                telegram_bot = None

        if telegram_bot is None:
            try:
                config_manager = ConfigManager()
                telegram_config = config_manager.app.telegram
                telegram_bot = TelegramBot(
                    token=telegram_config.token,
                    chat_id=telegram_config.chat_id,
                    enabled=telegram_config.enabled,
                )
            except Exception as config_error:
                logger.debug(
                    "Could not initialize TelegramBot from ConfigManager: %s",
                    config_error,
                )

        session_factory = DatabaseSession(str(db_path))
        signals_path = db_path.parent / "signals.db"
        signals_session = DatabaseSession(str(signals_path))

        updater = MarketDataUpdater(session_factory, signals_session)
        try:
            if provider_mode is not None:
                updater.run_update(
                    full_reload=full_reload,
                    provider_mode=provider_mode,
                )
            else:
                updater.run_update(full_reload=full_reload)

            quality_service = MarketQualityService(updater, telegram_bot=telegram_bot)
            quality_service.perform_gap_check()
            quality_service.check_and_repair_corrupt_candles()
            quality_service.check_last_trading_day_completeness()
        except Exception as update_error:
            _notify_telegram_failure(
                telegram_bot,
                f"🚨 **[Croc-Trader] Kursdaten-Update fehlgeschlagen:**\n`{update_error}`",
            )
            raise

    except Exception as error:
        logger.error("Market data update error: %s", error, exc_info=True)


def _run_pipeline_preflight_step(app: Flask, summary: dict[str, Any]) -> bool:
    """Runs pre-flight active-position market sync; aborts pipeline on failure."""
    app_config = app.config.get("APP_CONFIG")
    stocks_db = (
        Path(app_config.get_db_path("stocks"))
        if app_config is not None
        else Path("data") / "stocks.db"
    )
    try:
        synced_symbols = run_active_positions_market_sync(
            stocks_db,
            telegram_bot=app.extensions.get("telegram"),
            raise_on_error=True,
        )
        summary["preflight_sync"] = synced_symbols
        return True
    except Exception as error:
        logger.error("Pipeline Pre-Flight Sync error: %s", error, exc_info=True)
        summary["preflight_sync"] = f"error: {error}"
        summary["status"] = "error"
        return False


def run_active_positions_market_sync(
    db_path: Path,
    telegram_bot: TelegramBot | None = None,
    *,
    raise_on_error: bool = False,
) -> list[str]:
    """Refreshes market data specifically for active and pending trade symbols.

    Runs pre-flight before TradeManager (e.g. at 07:00 Berlin) to reconcile
    any unfinalized post-market quotes with official regular market close prices.

    Args:
        db_path: Path to stocks database file.
        telegram_bot: Optional TelegramBot notification instance.

    Returns:
        List of refreshed ticker symbols.
    """
    logger.info("⏰ Scheduler: Starting pre-flight market sync for active positions...")
    try:
        signals_path = db_path.parent / "signals.db"
        signals_session = DatabaseSession(str(signals_path))
        trade_repo = TradeRepository(signals_session)
        active_trades = trade_repo.get_active_trades()

        symbols = sorted(
            {
                str(trade["symbol"]).strip().upper()
                for trade in active_trades
                if trade.get("symbol")
            }
        )

        if not symbols:
            logger.info("No active or created trades found. Pre-flight sync skipped.")
            return []

        logger.info(
            "Found %d active/created positions to refresh: %s",
            len(symbols),
            ", ".join(symbols),
        )

        session_factory = DatabaseSession(str(db_path))
        updater = MarketDataUpdater(session_factory, signals_session)
        updater.run_update(
            specific_symbols=symbols,
            provider_mode="auto",
            reconcile_eod=True,
        )

        logger.info("✅ Pre-flight market sync completed for: %s", ", ".join(symbols))
        return symbols

    except Exception as error:
        logger.error("Active positions market sync error: %s", error, exc_info=True)
        if raise_on_error:
            raise
        return []


def run_ignored_symbols_check(
    db_path: Path,
    app: Flask | None = None,
    telegram_bot: TelegramBot | None = None,
) -> list[str]:
    """Checks blacklisted ignored symbols and restores those with valid market data.

    Args:
        db_path: Path to stocks database file.
        app: Optional Flask application instance.
        telegram_bot: Optional TelegramBot notification instance.

    Returns:
        List of restored ticker symbols.
    """
    logger.info("⏰ Scheduler: Starting weekly ignored symbols check...")
    try:
        if telegram_bot is None and app is not None:
            telegram_bot = app.extensions.get("telegram")

        if telegram_bot is None:
            try:
                if has_app_context():
                    telegram_bot = current_app.extensions.get("telegram")
            except Exception:
                telegram_bot = None

        if telegram_bot is None:
            try:
                config_manager = ConfigManager()
                telegram_config = config_manager.app.telegram
                telegram_bot = TelegramBot(
                    token=telegram_config.token,
                    chat_id=telegram_config.chat_id,
                    enabled=telegram_config.enabled,
                )
            except Exception as config_error:
                logger.debug(
                    "Could not initialize TelegramBot from ConfigManager: %s",
                    config_error,
                )

        session_factory = DatabaseSession(str(db_path))
        signals_path = db_path.parent / "signals.db"
        signals_session = DatabaseSession(str(signals_path))

        updater = MarketDataUpdater(session_factory, signals_session)
        quality_service = MarketQualityService(updater, telegram_bot=telegram_bot)

        return quality_service.restore_ignored_symbols()
    except Exception as error:
        logger.error("Ignored symbols check error: %s", error, exc_info=True)
        return []


def run_db_maintenance(db_path: Path) -> None:
    """Database maintenance routine (VACUUM & ANALYZE).

    Args:
        db_path: Path to target database file.
    """
    logger.info("⏰ Scheduler: Starting DB Maintenance...")
    try:
        session_factory = DatabaseSession(str(db_path))
        with session_factory.connect() as database_connection:
            database_connection.execute("VACUUM")
            database_connection.execute("ANALYZE")

        logger.info("DB maintenance completed.")
    except Exception as error:
        logger.error("Maintenance error: %s", error)


def run_weekend_maintenance(
    db_path: Path, telegram_bot: TelegramBot | None = None
) -> None:
    """Runs weekly weekend maintenance: full Yahoo resync followed by DB VACUUM/ANALYZE.

    Closes transient Yahoo data gaps (e.g. from TradingView fallbacks) and refreshes
    split/dividend-adjusted histories before compacting stocks.db.
    """
    logger.info("⏰ Scheduler: Starting Weekend Maintenance (Yahoo Full-Sync + DB)...")
    run_market_data_update(
        db_path,
        telegram_bot=telegram_bot,
        full_reload=True,
        provider_mode="yahoo",
    )
    run_db_maintenance(db_path)
    logger.info("✅ Weekend Maintenance completed.")


def run_db_backup(db_path: Path) -> None:
    """Creates a daily backup of the database with a 5-file retention policy.

    Args:
        db_path: Path to database file to back up.
    """
    logger.info("⏰ Scheduler: Starting DB backup for %s...", db_path.name)

    try:
        backup_directory = db_path.parent / "backup"
        backup_directory.mkdir(parents=True, exist_ok=True)

        current_date_string = get_current_us_trading_date().strftime("%Y-%m-%d")
        backup_file_name = f"{db_path.name}.{current_date_string}"
        backup_file_path = backup_directory / backup_file_name

        if backup_file_path.exists():
            logger.warning("Backup %s already exists. Overwriting...", backup_file_name)
            backup_file_path.unlink()

        session_factory = DatabaseSession(str(db_path))
        backup_path_string = str(backup_file_path.resolve())

        with session_factory.connect() as database_connection:
            database_connection.execute("VACUUM INTO ?", (backup_path_string,))

        logger.info("Backup successfully created: %s", backup_file_path)
        _enforce_backup_retention(backup_directory, db_path.name, max_backups=5)

    except Exception as error:
        logger.error("DB backup error: %s", error, exc_info=True)


def run_order_generation(app: Flask) -> None:
    """Generates daily order CSV files for created trades.

    Args:
        app: The Flask application instance.
    """
    with app.app_context():
        logger.info("⏰ Scheduler: Starting daily order generation...")
        trade_manager = app.extensions.get("trade_manager")
        if not trade_manager:
            logger.error("TradeManager not found!")
            return

        try:
            order_file_path = trade_manager.generate_daily_orders()
            if order_file_path:
                logger.info("Order generation successful: %s", order_file_path)
            else:
                logger.info("ℹ️ No orders to generate.")
        except Exception as error:
            logger.error("Error during order generation: %s", error, exc_info=True)


def _clear_and_prewarm_cache(app: Flask) -> None:
    """Clears Flask-Caching and warms routes in production mode.

    Args:
        app: The Flask application instance.
    """
    if (
        app.debug
        or app.testing
        or "pytest" in sys.modules
        or os.environ.get("PYTEST_CURRENT_TEST")
    ):
        logger.info("Skipping cache pre-warming in debug/testing mode.")
        return

    with app.app_context():
        logger.info("🧹 Clearing cache for registered routes...")
        cache.clear()
        _prewarm_target_routes(app)


def format_index_diff_message(diffs: dict[str, IndexDiff]) -> str:
    """Formats detected symbol changes into a readable Telegram markdown message.

    Args:
        diffs: Mapping from index key to IndexDiff containing added and removed symbols.

    Returns:
        Formatted multi-line markdown message.
    """
    lines = ["📊 *Index-Zusammensetzung aktualisiert:*"]
    for index_key, diff in sorted(diffs.items()):
        added = diff.get("added", [])
        removed = diff.get("removed", [])
        if not added and not removed:
            continue
        parts: list[str] = []
        if added:
            parts.append(f"Neu: +{', '.join(added)}")
        if removed:
            parts.append(f"Entfernt: -{', '.join(removed)}")
        lines.append(f"• *{index_key}*: {' | '.join(parts)}")
    return "\n".join(lines)


def run_symbol_universe_update(
    app: Flask | None = None,
    *,
    force: bool = False,
    telegram_bot: TelegramBot | None = None,
) -> SymbolRefreshResult:
    """Refreshes market index constituents and notifies via Telegram on changes.

    Args:
        app: Optional Flask application instance.
        force: If True, bypasses Last-Modified check and forces full refresh.
        telegram_bot: Optional TelegramBot instance for sending diff notifications.

    Returns:
        SymbolRefreshResult: Detailed outcome including added and removed symbols.
    """
    logger.info(
        "⏰ Scheduler/Task: Starting index symbol universe check (force=%s)...", force
    )
    try:
        resolved_bot = telegram_bot
        if resolved_bot is None and app is not None:
            resolved_bot = app.extensions.get("telegram")
        if resolved_bot is None:
            try:
                if has_app_context():
                    resolved_bot = current_app.extensions.get("telegram")
            except Exception:
                resolved_bot = None

        exchange_symbols = ExchangeSymbol()
        result = exchange_symbols.refresh_if_modified(force=force)

        if result.get("changed") and result.get("diffs"):
            message = format_index_diff_message(result["diffs"])
            logger.info("Constituent changes detected:\n%s", message)
            if resolved_bot and getattr(resolved_bot, "enabled", False):
                try:
                    resolved_bot.send_message(message)
                except Exception as telegram_error:
                    logger.warning(
                        "Failed to dispatch Telegram index update: %s", telegram_error
                    )

        return result
    except Exception as error:
        logger.error("Symbol universe update failed: %s", error, exc_info=True)
        return {
            "status": "error",
            "changed": False,
            "diffs": {},
            "timestamp": datetime.now().isoformat(),
            "error": str(error),
        }


def _prewarm_target_routes(app: Flask) -> None:
    """Executes pre-warm GET requests for registered routes.

    Args:
        app: Active Flask instance.
    """
    target_routes: list[str] = [
        "/analytics",
        "/analytics/monthly-matrix",
        "/trades",
        "/trades/dip-buyer",
        "/trades/turnover",
        "/trades/ndx-momentum",
        "/trades/twopercent",
        "/trades/tgim",
        "/trades/bridge-scout",
        "/trades/bounce-bandit",
        "/trades/wounded-bull-sprint",
        "/trades/ikarus-fade",
        "/trades/anchor-rui",
        "/screener",
        "/screener/dip-buyer",
        "/screener/turnover",
        "/screener/twopercent",
        "/screener/ndx-momentum",
        "/screener/tgim",
        "/screener/bridge-scout",
        "/screener/bounce-bandit",
        "/screener/wounded-bull-sprint",
        "/screener/ikarus-fade",
        "/screener/anchor-rui",
    ]

    logger.info("🔥 Starting pre-warming of registered routes...")
    with app.test_client() as test_client:
        for route_path in target_routes:
            _warm_single_route(test_client, route_path)
    logger.info("✅ Cache pre-warming completed.")


def _warm_single_route(test_client: object, route_path: str) -> None:
    """Executes single pre-warm request.

    Args:
        test_client: Flask test client instance.
        route_path: Relative route path.
    """
    try:
        response = test_client.get(route_path)  # type: ignore[attr-defined]  # FlaskClient test_client passed as generic object
        if response.status_code == HTTP_OK:
            logger.info("  ✓ Pre-warmed: %s", route_path)
            return

        logger.warning(
            "  ✗ Pre-warm failed for %s: Status %s",
            route_path,
            response.status_code,
        )
    except Exception as error:
        logger.error("  ✗ Exception during pre-warm of %s: %s", route_path, error)


def _enforce_backup_retention(
    backup_directory: Path, database_name: str, max_backups: int
) -> None:
    """Deletes oldest backup files exceeding the max retention policy.

    Args:
        backup_directory: Directory path containing backups.
        database_name: Base name of database.
        max_backups: Maximum count of recent backups to keep.
    """
    all_backups = sorted(backup_directory.glob(f"{database_name}.*"))
    if len(all_backups) <= max_backups:
        return

    files_to_delete = all_backups[:-max_backups]
    for target_file in files_to_delete:
        try:
            target_file.unlink()
            logger.info("Old backup deleted: %s", target_file.name)
        except Exception as delete_error:
            logger.error("Error deleting %s: %s", target_file.name, delete_error)
