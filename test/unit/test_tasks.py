"""Unit tests for app/tasks.py achieving 100% test coverage."""

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from app.database.session import DatabaseSession
from app.tasks import (
    _clear_and_prewarm_cache,
    _enforce_backup_retention,
    _prewarm_target_routes,
    _warm_single_route,
    format_index_diff_message,
    run_cache_prewarm,
    run_daily_eod_pipeline,
    run_daily_strategy_check,
    run_db_backup,
    run_db_maintenance,
    run_market_data_update,
    run_order_generation,
    run_scheduled_morning_eod_pipeline,
    run_symbol_universe_update,
    run_weekend_maintenance,
)


def test_run_market_data_update_outside_app_context(tmp_path: Path) -> None:
    """Verifies run_market_data_update executes safely outside of a Flask app context."""
    dummy_db = tmp_path / "stocks.db"

    with (
        patch("app.tasks.DatabaseSession", spec=DatabaseSession),
        patch("app.tasks.MarketDataUpdater") as mock_updater_class,
        patch("app.tasks.MarketQualityService") as mock_quality_class,
        patch("app.tasks.ConfigManager") as mock_config_class,
    ):
        mock_config_instance = mock_config_class.return_value
        mock_config_instance.app.telegram.token = "dummy_token"
        mock_config_instance.app.telegram.chat_id = "12345"
        mock_config_instance.app.telegram.enabled = False

        run_market_data_update(db_path=dummy_db)

        mock_updater_class.return_value.run_update.assert_called_once_with(
            full_reload=False
        )
        mock_quality_class.return_value.perform_gap_check.assert_called_once()
        mock_quality_class.return_value.check_last_trading_day_completeness.assert_called_once()


def test_run_market_data_update_in_app_context(tmp_path: Path) -> None:
    app = Flask(__name__)
    mock_bot = MagicMock()
    app.extensions["telegram"] = mock_bot
    dummy_db = tmp_path / "stocks.db"

    with (
        app.app_context(),
        patch("app.tasks.DatabaseSession", spec=DatabaseSession),
        patch("app.tasks.MarketDataUpdater"),
        patch("app.tasks.MarketQualityService"),
    ):
        run_market_data_update(db_path=dummy_db)


def test_run_market_data_update_config_error_fallback(tmp_path: Path) -> None:
    dummy_db = tmp_path / "stocks.db"
    with (
        patch("app.tasks.ConfigManager", side_effect=ValueError("Config fail")),
        patch("app.tasks.DatabaseSession", spec=DatabaseSession),
        patch("app.tasks.MarketDataUpdater"),
        patch("app.tasks.MarketQualityService"),
    ):
        run_market_data_update(db_path=dummy_db)


def test_run_market_data_update_exception(tmp_path: Path) -> None:
    dummy_db = tmp_path / "stocks.db"
    with patch("app.tasks.DatabaseSession", side_effect=RuntimeError("DB Error")):
        # Exception should be caught and logged
        run_market_data_update(db_path=dummy_db)


def test_run_daily_strategy_check() -> None:
    app = Flask(__name__)
    mock_engine = MagicMock()
    app.extensions["screener_engine"] = mock_engine

    run_daily_strategy_check(app)
    mock_engine.run_all.assert_called_once_with(days=0)


def test_run_daily_strategy_check_missing_engine() -> None:
    app = Flask(__name__)
    run_daily_strategy_check(app)


def test_run_daily_strategy_check_exception() -> None:
    app = Flask(__name__)
    mock_engine = MagicMock()
    mock_engine.run_all.side_effect = RuntimeError("Screener Error")
    app.extensions["screener_engine"] = mock_engine

    run_daily_strategy_check(app)


def test_run_cache_prewarm_success() -> None:
    app = Flask(__name__)
    with patch("app.tasks._clear_and_prewarm_cache") as mock_prewarm:
        run_cache_prewarm(app)
        mock_prewarm.assert_called_once_with(app)


def test_run_cache_prewarm_exception() -> None:
    app = Flask(__name__)
    with patch(
        "app.tasks._clear_and_prewarm_cache", side_effect=RuntimeError("Cache Error")
    ):
        run_cache_prewarm(app)


def test_run_order_generation_success() -> None:
    app = Flask(__name__)
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.return_value = "/path/to/orders.csv"
    app.extensions["trade_manager"] = mock_tm

    run_order_generation(app)
    mock_tm.generate_daily_orders.assert_called_once()


def test_run_order_generation_no_orders() -> None:
    app = Flask(__name__)
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.return_value = None
    app.extensions["trade_manager"] = mock_tm

    run_order_generation(app)


def test_run_order_generation_missing_tm() -> None:
    app = Flask(__name__)
    run_order_generation(app)


def test_run_order_generation_exception() -> None:
    app = Flask(__name__)
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.side_effect = RuntimeError("Order Error")
    app.extensions["trade_manager"] = mock_tm

    run_order_generation(app)


def test_run_db_maintenance_success(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    session = DatabaseSession(str(db_path))
    with session.connect() as conn:
        conn.execute("CREATE TABLE t (id INT)")

    run_db_maintenance(db_path)


def test_run_db_maintenance_exception(tmp_path: Path) -> None:
    db_path = tmp_path / "non_existent.db"
    with patch("app.tasks.DatabaseSession", side_effect=RuntimeError("Connect fail")):
        run_db_maintenance(db_path)


def test_run_weekend_maintenance_executes_yahoo_full_sync_then_db_maintenance(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "stocks.db"
    call_order: list[str] = []

    with (
        patch(
            "app.tasks.run_market_data_update",
            side_effect=lambda *args, **kwargs: call_order.append("sync"),
        ) as mock_sync,
        patch(
            "app.tasks.run_db_maintenance",
            side_effect=lambda *args, **kwargs: call_order.append("db_maintenance"),
        ) as mock_db_maint,
    ):
        run_weekend_maintenance(db_path)

    assert call_order == ["sync", "db_maintenance"]
    mock_sync.assert_called_once_with(
        db_path,
        telegram_bot=None,
        full_reload=True,
        provider_mode="yahoo",
    )
    mock_db_maint.assert_called_once_with(db_path)


def test_run_market_data_update_forwards_full_yahoo_parameters(tmp_path: Path) -> None:
    dummy_db = tmp_path / "stocks.db"

    with (
        patch("app.tasks.DatabaseSession", spec=DatabaseSession),
        patch("app.tasks.MarketDataUpdater") as mock_updater_class,
        patch("app.tasks.MarketQualityService"),
    ):
        run_market_data_update(
            dummy_db,
            telegram_bot=MagicMock(),
            full_reload=True,
            provider_mode="yahoo",
        )

    mock_updater_class.return_value.run_update.assert_called_once_with(
        full_reload=True,
        provider_mode="yahoo",
    )


def test_run_db_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    session = DatabaseSession(str(db_path))
    with session.connect() as conn:
        conn.execute("CREATE TABLE t (id INT)")

    # Run backup twice to test overwrite path (backup_file_path.exists())
    run_db_backup(db_path)
    run_db_backup(db_path)

    backup_dir = tmp_path / "backup"
    assert backup_dir.exists()
    backups = list(backup_dir.glob("test.db.*"))
    assert len(backups) == 1


def test_run_db_backup_exception(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    with patch("app.tasks.DatabaseSession", side_effect=RuntimeError("Backup error")):
        run_db_backup(db_path)


def test_clear_and_prewarm_cache_skips_in_pytest_mode() -> None:
    app = Flask(__name__)
    app.debug = False
    app.testing = False

    with patch("app.tasks.cache.clear") as mock_clear:
        _clear_and_prewarm_cache(app)
        mock_clear.assert_not_called()


def test_clear_and_prewarm_cache_prod_mode() -> None:
    import sys

    app = Flask(__name__)
    app.debug = False
    app.testing = False

    clean_modules = {k: v for k, v in sys.modules.items() if k != "pytest"}
    with (
        patch.dict("sys.modules", clean_modules, clear=True),
        patch.dict("os.environ", {"PYTEST_CURRENT_TEST": ""}),
        patch("app.tasks.cache.clear") as mock_clear,
        patch("app.tasks._prewarm_target_routes") as mock_prewarm,
    ):
        _clear_and_prewarm_cache(app)
        mock_clear.assert_called_once()
        mock_prewarm.assert_called_once_with(app)


def test_prewarm_target_routes_excludes_trades_croc() -> None:
    """Verifies that _prewarm_target_routes does not include /trades/croc."""
    app = Flask(__name__)
    with (
        patch.object(app, "test_client") as mock_test_client,
        patch("app.tasks._warm_single_route") as mock_warm,
    ):
        mock_client = MagicMock()
        mock_test_client.return_value.__enter__.return_value = mock_client
        _prewarm_target_routes(app)

        warmed_routes = [call.args[1] for call in mock_warm.call_args_list]
        assert "/trades/croc" not in warmed_routes
        assert "/trades" in warmed_routes
        assert "/trades/dip-buyer" in warmed_routes


def test_warm_single_route_branches() -> None:
    mock_client = MagicMock()

    # Success 200
    mock_client.get.return_value.status_code = 200
    _warm_single_route(mock_client, "/analytics")

    # Non-200 status code
    mock_client.get.return_value.status_code = 500
    _warm_single_route(mock_client, "/analytics")

    # Exception during request
    mock_client.get.side_effect = RuntimeError("Network error")
    _warm_single_route(mock_client, "/analytics")


def test_enforce_backup_retention(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    # Create 7 backup files
    for i in range(1, 8):
        (backup_dir / f"stocks.db.2026-08-0{i}").touch()

    _enforce_backup_retention(backup_dir, "stocks.db", max_backups=5)

    remaining = list(backup_dir.glob("stocks.db.*"))
    assert len(remaining) == 5


def test_enforce_backup_retention_unlink_error(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    for i in range(1, 7):
        (backup_dir / f"stocks.db.2026-08-0{i}").touch()

    with patch.object(Path, "unlink", side_effect=PermissionError("Permission denied")):
        _enforce_backup_retention(backup_dir, "stocks.db", max_backups=5)


def test_run_daily_eod_pipeline_success() -> None:
    """Verifies that run_daily_eod_pipeline executes all 4 steps sequentially."""
    app = Flask(__name__)
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.return_value = Path(
        "data/orders/orders_2026_08_27.csv"
    )
    mock_engine = MagicMock()
    mock_engine.run_all.return_value = {"bridge_scout": 1, "tgim": 0}

    app.extensions["trade_manager"] = mock_tm
    app.extensions["screener_engine"] = mock_engine

    with patch("app.tasks._clear_and_prewarm_cache") as mock_cache_prewarm:
        summary = run_daily_eod_pipeline(app)

    assert summary["status"] == "success"
    assert summary["trade_manager"] == "completed"
    assert summary["screener"] == {"bridge_scout": 1, "tgim": 0}
    assert "orders_2026_08_27.csv" in summary["orders"]

    mock_tm.run_daily_process.assert_called_once()
    mock_engine.run_all.assert_called_once_with(days=0)
    mock_tm.generate_daily_orders.assert_called_once()
    mock_cache_prewarm.assert_called_once_with(app)


def test_run_daily_eod_pipeline_handles_errors() -> None:
    """Verifies that run_daily_eod_pipeline fails fast when TradeManager fails."""
    app = Flask(__name__)
    mock_tm = MagicMock()
    mock_tm.run_daily_process.side_effect = RuntimeError("TM failed")
    mock_tm.generate_daily_orders.side_effect = RuntimeError("Order gen failed")
    mock_engine = MagicMock()
    mock_engine.run_all.side_effect = RuntimeError("Screener failed")

    app.extensions["trade_manager"] = mock_tm
    app.extensions["screener_engine"] = mock_engine

    with patch(
        "app.tasks._clear_and_prewarm_cache", side_effect=RuntimeError("Cache fail")
    ):
        summary = run_daily_eod_pipeline(app)

    assert summary["status"] == "error"
    assert "error: TM failed" in summary["trade_manager"]
    mock_engine.run_all.assert_not_called()
    mock_tm.generate_daily_orders.assert_not_called()


def test_run_daily_eod_pipeline_skips_when_locked(tmp_path: Path) -> None:
    """Verifies concurrent EOD pipeline execution is skipped when lock is held."""
    from app.tasks import eod_pipeline_lock

    app = Flask(__name__)
    mock_config = MagicMock()
    mock_config.get_db_path.return_value = str(tmp_path / "signals.db")
    app.config["APP_CONFIG"] = mock_config

    lock_file = tmp_path / ".eod_pipeline.lock"
    with eod_pipeline_lock(lock_file) as acquired:
        assert acquired is True
        summary = run_daily_eod_pipeline(app)

    assert summary["status"] == "skipped"
    assert summary["reason"] == "pipeline_already_running"


def test_format_index_diff_message() -> None:
    """Verifies that format_index_diff_message creates proper Telegram markdown."""
    diffs = {
        "sp_500": {"added": ["TWLO"], "removed": ["XYZ"], "total": 503},
        "dow_30": {"added": [], "removed": [], "total": 30},
    }
    message = format_index_diff_message(diffs)
    assert "Index-Zusammensetzung aktualisiert" in message
    assert "• *sp_500*: Neu: +TWLO | Entfernt: -XYZ" in message
    assert "dow_30" not in message


def test_run_symbol_universe_update_changes_sent_to_telegram() -> None:
    """Verifies that detected changes are sent to Telegram."""
    app = Flask(__name__)
    mock_bot = MagicMock()
    mock_bot.enabled = True
    app.extensions["telegram"] = mock_bot

    mock_result = {
        "status": "success",
        "changed": True,
        "diffs": {"sp_500": {"added": ["TWLO"], "removed": [], "total": 503}},
        "timestamp": "2026-10-08T00:00:00Z",
        "error": None,
    }

    with patch("app.tasks.ExchangeSymbol") as mock_es_class:
        mock_es_class.return_value.refresh_if_modified.return_value = mock_result
        res = run_symbol_universe_update(app, force=True)

    assert res["status"] == "success"
    assert res["changed"] is True
    mock_bot.send_message.assert_called_once()
    assert "+TWLO" in mock_bot.send_message.call_args[0][0]


def test_run_symbol_universe_update_no_change_skips_telegram() -> None:
    """Verifies that no Telegram message is sent when index is unchanged."""
    app = Flask(__name__)
    mock_bot = MagicMock()
    mock_bot.enabled = True
    app.extensions["telegram"] = mock_bot

    mock_result = {
        "status": "no_change",
        "changed": False,
        "diffs": {},
        "timestamp": "2026-10-08T00:00:00Z",
        "error": None,
    }

    with patch("app.tasks.ExchangeSymbol") as mock_es_class:
        mock_es_class.return_value.refresh_if_modified.return_value = mock_result
        res = run_symbol_universe_update(app, force=False)

    assert res["status"] == "no_change"
    assert res["changed"] is False
    mock_bot.send_message.assert_not_called()


def test_run_daily_strategy_check_rejects_stale_cutoff_and_alerts() -> None:
    """Regression: Stale market data blocks daily screener and sends Telegram alert."""
    app = Flask(__name__)
    mock_engine = MagicMock()
    mock_provider = MagicMock()
    mock_provider.get_latest_date.return_value = "2026-11-20"
    mock_holiday = MagicMock()
    mock_holiday.is_holiday.return_value = False
    mock_bot = MagicMock()
    mock_bot.enabled = True

    app.extensions["screener_engine"] = mock_engine
    app.extensions["market_data_provider"] = mock_provider
    app.extensions["holiday_checker"] = mock_holiday
    app.extensions["telegram"] = mock_bot

    with patch("app.tasks.get_last_completed_us_trading_date") as mock_last_trading_day:
        mock_last_trading_day.return_value.strftime.return_value = "2026-11-23"
        run_daily_strategy_check(app)

    mock_engine.run_all.assert_not_called()
    mock_bot.send_message.assert_called_once()
    assert "Stale or missing market data" in mock_bot.send_message.call_args[0][0]


def test_run_market_data_update_sends_telegram_on_updater_failure(
    tmp_path: Path,
) -> None:
    """Regression: Critical updater failure sends Telegram alert before logging."""
    dummy_db = tmp_path / "stocks.db"
    mock_bot = MagicMock()
    mock_bot.enabled = True

    with (
        patch("app.tasks.DatabaseSession", spec=DatabaseSession),
        patch("app.tasks.MarketDataUpdater") as mock_updater_class,
    ):
        mock_updater_class.return_value.run_update.side_effect = RuntimeError(
            "disk I/O error"
        )
        run_market_data_update(db_path=dummy_db, telegram_bot=mock_bot)

    mock_bot.send_message.assert_called_once()
    assert "disk I/O error" in mock_bot.send_message.call_args[0][0]


def test_run_daily_strategy_check_handles_telegram_dispatch_error() -> None:
    """Telegram notification transport error must not crash the scheduler task."""
    app = Flask(__name__)
    mock_engine = MagicMock()
    mock_engine.run_all.side_effect = RuntimeError("DB failure")
    mock_bot = MagicMock()
    mock_bot.enabled = True
    mock_bot.send_message.side_effect = RuntimeError("Telegram HTTP 500")
    app.extensions["screener_engine"] = mock_engine
    app.extensions["telegram"] = mock_bot

    run_daily_strategy_check(app)

    mock_bot.send_message.assert_called_once()


@pytest.mark.tier1
def test_run_daily_eod_pipeline_fails_closed_when_preflight_sync_errors(
    tmp_path: Path,
) -> None:
    """Regression W4_services_infra-01: Pre-flight sync failure must abort EOD pipeline before TradeManager."""
    app = Flask(__name__)
    mock_config = MagicMock()
    mock_config.get_db_path.side_effect = lambda key: str(tmp_path / f"{key}.db")
    app.config["APP_CONFIG"] = mock_config

    mock_tm = MagicMock()
    mock_engine = MagicMock()
    app.extensions["trade_manager"] = mock_tm
    app.extensions["screener_engine"] = mock_engine

    with patch(
        "app.tasks.run_active_positions_market_sync",
        side_effect=RuntimeError("stocks.db locked"),
    ):
        summary = run_daily_eod_pipeline(app, include_preflight=True)

    assert summary["status"] == "error"
    assert "stocks.db locked" in str(summary.get("preflight_sync", ""))
    mock_tm.run_daily_cycle.assert_not_called()
    mock_engine.run_all.assert_not_called()


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("us_date", "expected_run_screener_and_orders"),
    [
        (date(2026, 12, 24), True),  # Thursday trading day (early close)
        (date(2026, 12, 25), False),  # Friday US holiday (Christmas)
        (date(2026, 12, 26), False),  # Saturday weekend
        (date(2026, 12, 28), True),  # Monday trading day
        (date(2026, 1, 19), False),  # Monday US holiday (MLK Day)
    ],
)
def test_run_scheduled_morning_eod_pipeline_respects_us_trading_days(
    us_date: date,
    expected_run_screener_and_orders: bool,
) -> None:
    """Morning EOD pipeline runs settlement-only on weekends and US holidays."""
    app = Flask(__name__)
    holiday_checker = MagicMock()
    holiday_checker.is_holiday.side_effect = lambda d: (
        d
        in {
            date(2026, 1, 19),
            date(2026, 12, 25),
        }
    )
    app.extensions["holiday_checker"] = holiday_checker

    with (
        patch("app.tasks.get_current_us_trading_date", return_value=us_date),
        patch(
            "app.tasks.run_daily_eod_pipeline", return_value={"status": "success"}
        ) as mock_pipeline,
    ):
        result = run_scheduled_morning_eod_pipeline(app)

    assert result == {"status": "success"}
    mock_pipeline.assert_called_once_with(
        app,
        run_screener_and_orders=expected_run_screener_and_orders,
        include_preflight=True,
    )
