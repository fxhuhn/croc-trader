import logging
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import yaml
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from ..database.repositories.signal import SignalRepository
from ..database.repositories.trade import TradeRepository
from ..database.session import DatabaseSession

if TYPE_CHECKING:
    from flask import Flask

    from ..config import ConfigManager

from ..database.repositories.market_data_provider import MarketDataProvider
from ..services.screener import ScreenerEngine
from ..services.screener.engine import ScreenerConfiguration
from ..services.screener.protocols import StrategyProtocol
from ..services.telegram import TelegramBot
from ..services.trade_manager import TradeManager
from ..services.trade_manager.manager import TradeManagerDependencies

# Tasks importieren
from ..tasks import (
    run_cache_prewarm,
    run_db_backup,
    run_ignored_symbols_check,
    run_market_data_update,
    run_scheduled_morning_eod_pipeline,
    run_symbol_universe_update,
    run_weekend_maintenance,
)
from ..tools.market_holidays import MarketHolidayChecker
from ..tools.symbol_filter import SymbolFilter

# Strategies
from .screener.strategies.anchor_rui import (
    AnchorRUIConfiguration,
    AnchorRUIDependencies,
    AnchorRUIScreener,
)
from .screener.strategies.bounce_bandit import BounceBanditStrategy
from .screener.strategies.bridge_scout import BridgeScoutStrategy
from .screener.strategies.dip_buyer import DipBuyerStrategy
from .screener.strategies.ikarus_fade import IkarusFadeStrategy
from .screener.strategies.ndx_momentum import (
    NDXMomentumConfiguration,
    NDXMomentumScreener,
)
from .screener.strategies.tgim import TGIMStrategy
from .screener.strategies.turnover_timing import TurnoverTimingStrategy
from .screener.strategies.two_percent_strategy import TwoPercentStrategy
from .screener.strategies.wounded_bull_sprint import WoundedBullSprintStrategy

logger = logging.getLogger(__name__)


def register_services(app: "Flask", config: "ConfigManager") -> None:
    """Initializes all services and attaches them to app.extensions."""

    db_stocks = Path(config.get_db_path("stocks"))
    db_signals = Path(config.get_db_path("signals"))

    # 1. Telegram Service
    telegram_config = config.app.telegram
    telegram = TelegramBot(
        token=telegram_config.token,
        chat_id=telegram_config.chat_id,
        enabled=telegram_config.enabled,
    )
    app.extensions["telegram"] = telegram

    # 1.5 Holiday Checker
    holidays_path = config.get_path("holidays_yaml")
    holiday_checker = MarketHolidayChecker(holidays_path)
    app.extensions["holiday_checker"] = holiday_checker

    # 1.6 Symbol Filter (Background Init)
    # Initialize singletons to start background thread/cache loading
    symbol_filter = SymbolFilter()
    app.extensions["symbol_filter"] = symbol_filter

    # 2. Market Data Infrastructure (Read-Side)
    stocks_session = DatabaseSession(str(db_stocks))
    # market_repo unused here

    md_provider = MarketDataProvider(stocks_session)
    app.extensions["market_data_provider"] = md_provider

    # 3. Signal & Trade Infrastructure (Write-Side)
    signals_session = DatabaseSession(str(db_signals))

    # Create repositories
    trade_repository = TradeRepository(signals_session)
    signal_repository = SignalRepository(signals_session)

    # Initialize schemas (ensure tables exist)
    trade_repository.init_schema()
    signal_repository.init_schema()

    # 4. Load screener configuration
    yaml_path = config.get_strategy_path()
    loaded_config: ScreenerConfiguration = {}
    if yaml_path.exists():
        try:
            with open(yaml_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                loaded_config = {
                    "strategy_ranking": [
                        str(x) for x in data.get("strategy_ranking", [])
                    ]
                }
            elif isinstance(data, list):
                loaded_config = {"strategy_ranking": [str(x) for x in data]}
            logging.info("Strategy config loaded.")
        except Exception as e:
            logging.error("Failed to load strategy YAML: %s", e)

    # 5. Screener Engine (DI: Repos and Strategies)
    active_strategies: list[StrategyProtocol] = [
        DipBuyerStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
        ),
        TurnoverTimingStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
        ),
        TwoPercentStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
        ),
        NDXMomentumScreener(
            trade_repository=trade_repository,
            market_data_provider=md_provider,
            telegram_bot=telegram,
            configuration=NDXMomentumConfiguration(
                regime_mode=config.app.portfolio.ndx_momentum.regime_mode,
            ),
        ),
        TGIMStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
            holiday_checker=holiday_checker,
        ),
        BridgeScoutStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
            holiday_checker=holiday_checker,
        ),
        BounceBanditStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
        ),
        WoundedBullSprintStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
            holiday_checker=holiday_checker,
        ),
        IkarusFadeStrategy(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
            symbol_filter=symbol_filter,
        ),
        AnchorRUIScreener(
            trade_repository=trade_repository,
            data_provider=md_provider,
            telegram_bot=telegram,
            dependencies=AnchorRUIDependencies(
                configuration=AnchorRUIConfiguration(
                    market_filter_enabled=config.app.portfolio.anchor_rui.market_filter_enabled,
                ),
                holiday_checker=holiday_checker,
                symbol_filter=symbol_filter,
            ),
        ),
    ]

    screener = ScreenerEngine(
        trade_repository=trade_repository,
        signal_repository=signal_repository,
        data_provider=md_provider,
        strategies=active_strategies,
        configuration=loaded_config,
        telegram_bot=telegram,
    )
    app.extensions["screener_engine"] = screener

    # 6. Trade Manager (shares MarketDataProvider, TradeRepository, and calendar singletons)
    tm = TradeManager(
        db_path=db_signals,
        stocks_db_path=db_stocks,
        telegram_bot=telegram,
        dependencies=TradeManagerDependencies(
            market_data_provider=md_provider,
            trade_repository=trade_repository,
            holiday_checker=holiday_checker,
            symbol_filter=symbol_filter,
        ),
    )
    app.extensions["trade_manager"] = tm

    # 7. MCP Domain Server
    if getattr(config.app, "mcp", None) and config.app.mcp.enabled:
        try:
            # Lazy import to avoid hard dependency on optional mcp package in production
            from ..mcp import create_mcp_server  # noqa: PLC0415

            app.extensions["mcp_server"] = create_mcp_server()
            logger.info("MCP Domain Server registered in app extensions.")
        except ImportError as import_err:
            logger.warning(
                "MCP package not available, skipping MCP server: %s", import_err
            )


BERLIN_TIMEZONE = ZoneInfo("Europe/Berlin")
NEW_YORK_TIMEZONE = ZoneInfo("America/New_York")


def configure_scheduler(app: "Flask", config: "ConfigManager") -> None:
    """Configures the APScheduler background jobs."""
    scheduler = BackgroundScheduler()
    db_stocks = Path(config.get_db_path("stocks"))

    # --- JOB 0: Daily Index Universe Check (04:30 Berlin) ---
    # Runs BEFORE market data update (05:15 Berlin) to capture index rebalancings early
    scheduler.add_job(
        func=run_symbol_universe_update,
        args=[app],
        trigger=CronTrigger(
            day_of_week="mon-sat",
            hour=4,
            minute=30,
            timezone=BERLIN_TIMEZONE,
        ),
        id="symbol_universe_update",
        replace_existing=True,
    )

    # --- JOB 1: Market Data Update (Twice daily) ---
    # a) 18:05 NY Time (00:05 CET: after US equity close & CME futures maintenance break, Mon-Fri)
    scheduler.add_job(
        func=run_market_data_update,
        args=[db_stocks],
        trigger=CronTrigger(
            day_of_week="mon-fri",
            hour=18,
            minute=5,
            timezone=NEW_YORK_TIMEZONE,
        ),
        id="market_data_update_ny",
        max_instances=1,
        replace_existing=True,
    )

    # b) 05:15 Berlin Time (Sanitary Check / Early EU, Mon-Sat for Friday US Close)
    scheduler.add_job(
        func=run_market_data_update,
        args=[db_stocks],
        trigger=CronTrigger(
            day_of_week="mon-sat",
            hour=5,
            minute=15,
            timezone=BERLIN_TIMEZONE,
        ),
        id="market_data_update_berlin",
        max_instances=1,
        replace_existing=True,
    )

    # --- JOB 2: Weekend Maintenance (Sundays 02:00 Berlin: Yahoo Full-Sync + DB VACUUM/ANALYZE) ---
    scheduler.add_job(
        func=run_weekend_maintenance,
        args=[db_stocks],
        trigger=CronTrigger(
            day_of_week="sun", hour=2, minute=0, timezone=BERLIN_TIMEZONE
        ),
        id="weekend_maintenance",
        max_instances=1,
        replace_existing=True,
    )

    # --- JOB 3: Chained Morning EOD Pipeline (07:00 Berlin, Mon-Sat) ---
    # Mon-Fri: Pre-Flight Sync -> TradeManager -> Screener -> OrderGen -> Cache
    # Sat:     Pre-Flight Sync -> TradeManager -> Cache (US Friday Close settlement)
    scheduler.add_job(
        func=run_scheduled_morning_eod_pipeline,
        args=[app],
        trigger=CronTrigger(
            day_of_week="mon-sat",
            hour=7,
            minute=0,
            timezone=BERLIN_TIMEZONE,
        ),
        id="morning_eod_pipeline",
        max_instances=1,
        replace_existing=True,
    )

    # --- JOB 5: Daily Backup (Signals DB) ---
    db_signals = Path(config.get_db_path("signals"))
    scheduler.add_job(
        func=run_db_backup,
        args=[db_signals],
        trigger=CronTrigger(hour=1, minute=0, timezone=BERLIN_TIMEZONE),
        id="daily_backup_signals",
        replace_existing=True,
    )

    # --- JOB 6: Weekly Ignored Symbols Check (Saturdays 09:00 Berlin) ---
    scheduler.add_job(
        func=run_ignored_symbols_check,
        args=[db_stocks, app],
        trigger=CronTrigger(
            day_of_week="sat", hour=9, minute=0, timezone=BERLIN_TIMEZONE
        ),
        id="weekly_ignored_symbols_check",
        replace_existing=True,
    )

    scheduler.start()
    app.extensions["scheduler"] = scheduler
    logger.info("Scheduler started and jobs scheduled.")

    # --- Startup: Execute Cache Pre-warming ---
    run_cache_prewarm(app)
