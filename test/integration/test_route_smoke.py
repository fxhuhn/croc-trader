"""Integration smoke test suite for application routes and cache pre-warming.

Verifies that all registered EOD UI dashboard and screener routes render
without 500 Internal Server Errors, template syntax anomalies, or unhandled
exceptions under realistic runtime conditions.
"""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from flask import Flask
from flask.testing import FlaskClient

from app import create_app
from app.const import Strategies, TradeStatus
from app.database.repositories.market import MarketRepository
from app.database.repositories.signal import SignalRepository
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession
from app.tasks import _prewarm_target_routes

TARGET_SMOKE_ROUTES: tuple[str, ...] = (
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
)


@pytest.fixture(name="smoke_app")
def fixture_smoke_app(tmp_path: Path) -> Generator[Flask]:
    """Provides an isolated Flask application instance configured for smoke testing."""
    signals_db = str(tmp_path / "signals.db")
    stocks_db = str(tmp_path / "stocks.db")
    trading_db = str(tmp_path / "trading.db")

    signals_session = DatabaseSession(signals_db)
    TradeRepository(signals_session).init_schema()
    SignalRepository(signals_session).init_schema()
    MarketRepository(DatabaseSession(stocks_db)).init_schema()

    application_instance = create_app()
    application_instance.config["TESTING"] = True
    application_instance.config["APP_CONFIG"] = MagicMock()
    application_instance.config["APP_CONFIG"].app.security.whitelist = ["127.0.0.1"]
    application_instance.config["APP_CONFIG"].app.security.mode = "block"
    application_instance.config["APP_CONFIG"].get_db_path.side_effect = lambda name: {
        "signals": signals_db,
        "stocks": stocks_db,
        "trading": trading_db,
    }.get(name, str(tmp_path / f"{name}.db"))

    yield application_instance


@pytest.fixture(name="smoke_client")
def fixture_smoke_client(smoke_app: Flask) -> FlaskClient:
    """Provides a test client bound to the smoke test application."""
    return smoke_app.test_client()


@pytest.mark.parametrize("route_path", TARGET_SMOKE_ROUTES)
def test_all_prewarm_target_routes_render_successfully(
    smoke_client: FlaskClient, route_path: str
) -> None:
    """Verifies that each registered pre-warm target route returns HTTP 200 without crashes."""
    response = smoke_client.get(route_path)

    assert response.status_code == 200, (
        f"Smoke test failed for route '{route_path}' with HTTP {response.status_code}. "
        f"Response body snippet: {response.data[:300]!r}"
    )
    assert b"500 Internal Server Error" not in response.data
    assert b"Interner Serverfehler" not in response.data


def test_prewarm_cache_task_executes_without_errors(smoke_app: Flask) -> None:
    """Verifies that the EOD cache pre-warming routine runs completely without unhandled errors."""
    with smoke_app.app_context():
        _prewarm_target_routes(smoke_app)


@pytest.fixture(name="seeded_smoke_client")
def fixture_seeded_smoke_client(tmp_path: Path) -> Generator[FlaskClient]:
    """Provides a Flask test client backed by real SQLite DBs seeded with ACTIVE and CLOSED trades."""
    signals_db = str(tmp_path / "signals_seeded.db")
    stocks_db = str(tmp_path / "stocks_seeded.db")
    trading_db = str(tmp_path / "trading_seeded.db")

    signals_session = DatabaseSession(signals_db)
    stocks_session = DatabaseSession(stocks_db)
    TradeRepository(signals_session).init_schema()
    SignalRepository(signals_session).init_schema()
    MarketRepository(stocks_session).init_schema()

    seeded_strategies = (
        (Strategies.DipBuyer.value, "AAPL"),
        (Strategies.TurnOverTiming_05.value, "MSFT"),
        (Strategies.TurnOverTiming_10.value, "NVDA"),
        (Strategies.NDXMomentum.value, "META"),
        (Strategies.TwoPercent.value, "QQQ"),
        (Strategies.TGIM.value, "SPY"),
        (Strategies.BridgeScout.value, "QQQ"),
        (Strategies.BounceBandit.value, "QQQ"),
        (Strategies.WoundedBullSprint.value, "AMZN"),
    )
    with signals_session.connect() as conn:
        for strategy_name, symbol in seeded_strategies:
            conn.execute(
                """
                INSERT INTO trades (
                    symbol, strategy, status, initial_size, current_size,
                    entry_price, entry_date, current_price, current_stop_loss,
                    current_target, realized_pnl, signal_context
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    strategy_name,
                    TradeStatus.ACTIVE.value,
                    10.0,
                    10.0,
                    100.0,
                    "2026-07-01",
                    105.0,
                    95.0,
                    115.0,
                    0.0,
                    '{"date": "2026-06-30", "setup_score": 80.0, "indices": "NASDAQ_100", '
                    '"momentum_score": 45.2, "roc_1": 5.1, "roc_3": 10.2, "roc_6": 14.3, '
                    '"roc_12": 15.6, "breadth_regime": "BULL", "qqq_regime": "BULL"}',
                ),
            )
            conn.execute(
                """
                INSERT INTO trades (
                    symbol, strategy, status, initial_size, current_size,
                    entry_price, entry_date, exit_price, exit_date,
                    exit_reason, realized_pnl, signal_context
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    strategy_name,
                    TradeStatus.CLOSED.value,
                    10.0,
                    0.0,
                    100.0,
                    "2026-06-10",
                    110.0,
                    "2026-06-20",
                    "TAKE_PROFIT",
                    100.0,
                    '{"date": "2026-06-09", "setup_score": 85.0, "indices": "NASDAQ_100"}',
                ),
            )

    with stocks_session.connect() as conn:
        for symbol in ("AAPL", "MSFT", "NVDA", "META", "QQQ", "SPY", "AMZN"):
            for bar_date, close_price in (
                ("2026-06-10", 100.0),
                ("2026-06-20", 110.0),
                ("2026-07-01", 100.0),
                ("2026-07-02", 105.0),
            ):
                conn.execute(
                    """
                    INSERT INTO market_prices (
                        symbol, date, open, high, low, close, volume, provider, timeframe
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        bar_date,
                        close_price,
                        close_price + 1.0,
                        close_price - 1.0,
                        close_price,
                        1_000_000,
                        "yahoo",
                        "1D",
                    ),
                )

    application_instance = create_app()
    application_instance.config["TESTING"] = True
    application_instance.config["APP_CONFIG"] = MagicMock()
    application_instance.config["APP_CONFIG"].app.security.whitelist = ["127.0.0.1"]
    application_instance.config["APP_CONFIG"].app.security.mode = "block"
    application_instance.config["APP_CONFIG"].get_db_path.side_effect = lambda name: {
        "signals": signals_db,
        "stocks": stocks_db,
        "trading": trading_db,
    }.get(name, str(tmp_path / f"{name}.db"))

    yield application_instance.test_client()


@pytest.mark.parametrize("route_path", TARGET_SMOKE_ROUTES)
def test_all_prewarm_target_routes_render_with_seeded_trades(
    seeded_smoke_client: FlaskClient, route_path: str
) -> None:
    """Exercises all dashboard routes with real ACTIVE and CLOSED DB trades and zero service mocks."""
    response = seeded_smoke_client.get(route_path)

    assert response.status_code == 200, (
        f"Seeded smoke test failed for route '{route_path}' with HTTP {response.status_code}. "
        f"Response body snippet: {response.data[:300]!r}"
    )
    assert b"500 Internal Server Error" not in response.data
    assert b"Interner Serverfehler" not in response.data
