"""Pinning and query-count regression tests for TradeViewService batch preloading."""

import datetime
import json
from pathlib import Path

from app.const import TradeStatus
from app.database.repositories.market import MarketRepository
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession
from app.services.trade_manager.view_service import TradeViewService


def _seed_view_service_databases(
    tmp_path: Path,
) -> tuple[TradeRepository, MarketRepository, DatabaseSession]:
    """Seeds real signals.db and stocks.db with active and closed multi-strategy trades."""
    signals_db = str(tmp_path / "signals.db")
    stocks_db = str(tmp_path / "stocks.db")

    trade_repo = TradeRepository(DatabaseSession(signals_db))
    trade_repo.init_schema()
    market_session = DatabaseSession(stocks_db)
    market_repo = MarketRepository(market_session)

    symbols = [f"SYM{idx:02d}" for idx in range(15)]
    start = datetime.date(2025, 1, 2)
    dates = [
        (start + datetime.timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in range(180)
        if (start + datetime.timedelta(days=offset)).weekday() < 5
    ]

    with market_session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE market_prices (
                symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL,
                volume INTEGER, provider TEXT, timeframe TEXT, updated_at TIMESTAMP,
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        rows = [
            (
                sym,
                day,
                100.0 + idx * 0.1,
                102.0 + idx * 0.1,
                99.0 + idx * 0.1,
                101.0 + idx * 0.1,
                1_000_000,
                "yahoo",
                "1D",
            )
            for sym in symbols
            for idx, day in enumerate(dates)
        ]
        conn.executemany(
            "INSERT INTO market_prices (symbol, date, open, high, low, close, volume, provider, timeframe) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )

    with trade_repo.session.connect() as conn:
        for idx in range(20):
            sym = symbols[idx % len(symbols)]
            strategy = "bounce_bandit" if idx < 5 else "dip_buyer"
            conn.execute(
                """
                INSERT INTO trades (
                    symbol, strategy, status, initial_size, current_size,
                    entry_price, entry_date, current_price, current_stop_loss,
                    current_target, realized_pnl, signal_context
                )
                VALUES (?, ?, 'ACTIVE', 10, 10, 100.0, ?, 0.0, 95.0, 110.0, 0.0, ?)
                """,
                (sym, strategy, dates[-25], json.dumps({"date": dates[-25]})),
            )
        for idx in range(30):
            sym = symbols[idx % len(symbols)]
            strategy = "bounce_bandit" if idx < 5 else "dip_buyer"
            entry_day = dates[20 + (idx % 40)]
            exit_day = dates[25 + (idx % 40)]
            conn.execute(
                """
                INSERT INTO trades (
                    symbol, strategy, status, initial_size, current_size,
                    entry_price, entry_date, current_price, current_stop_loss,
                    current_target, exit_price, exit_date, exit_reason,
                    realized_pnl, signal_context
                )
                VALUES (?, ?, 'CLOSED', 10, 0, 100.0, ?, 105.0, 95.0, 110.0, 105.0, ?, 'TARGET', 50.0, ?)
                """,
                (sym, strategy, entry_day, exit_day, json.dumps({"date": entry_day})),
            )

    return trade_repo, market_repo, market_session


def test_get_trades_batch_preload_eliminates_n_plus_one_and_matches_single_view(
    tmp_path: Path,
) -> None:
    """Verifies get_trades uses <= 3 market DB queries and matches single-trade output exactly."""
    trade_repo, market_repo, market_session = _seed_view_service_databases(tmp_path)
    service = TradeViewService(trade_repo, market_repo)

    # Pin exact output against uncached single-trade preparation
    expected_active = [
        service.prepare_trade_view(trade)
        for trade in trade_repo.get_by_status([TradeStatus.ACTIVE])
    ]
    expected_closed = [
        service.prepare_trade_view(trade)
        for trade in trade_repo.get_by_status([TradeStatus.CLOSED])
    ]

    # Count market_session connections during batch-preloaded get_trades()
    query_counter = {"count": 0}
    original_connect = market_session.connect

    def _counting_connect():  # type: ignore[no-untyped-def]
        query_counter["count"] += 1
        return original_connect()

    market_session.connect = _counting_connect  # type: ignore[method-assign]

    query_counter["count"] = 0
    actual_active = service.get_trades(status=TradeStatus.ACTIVE)
    active_queries = query_counter["count"]

    query_counter["count"] = 0
    actual_closed = service.get_trades(status=TradeStatus.CLOSED)
    closed_queries = query_counter["count"]

    assert actual_active == expected_active
    assert actual_closed == expected_closed
    assert active_queries <= 3
    assert closed_queries <= 2


def test_get_trading_dates_batch_handles_empty_and_matches_single_count(
    tmp_path: Path,
) -> None:
    """Verifies MarketRepository.get_trading_dates_batch handles edge cases accurately."""
    _, market_repo, _ = _seed_view_service_databases(tmp_path)

    assert market_repo.get_trading_dates_batch([]) == {}
    batch = market_repo.get_trading_dates_batch(
        ["SYM00", "MISSING"], start_date="2025-01-01", end_date="2025-03-01"
    )
    assert batch["MISSING"] == []
    assert len(batch["SYM00"]) == market_repo.get_trading_days_count(
        "SYM00", "2025-01-01", "2025-03-01"
    )


def test_get_trades_bounce_bandit_missing_symbol_does_not_raise_key_error(
    tmp_path: Path,
) -> None:
    """Regression: BounceBandit trade with no stocks.db rows must not raise KeyError('date')."""
    trade_repo, market_repo, _ = _seed_view_service_databases(tmp_path)
    with trade_repo.session.connect() as conn:
        conn.execute(
            """
            INSERT INTO trades (
                symbol, strategy, status, initial_size, current_size,
                entry_price, entry_date, current_price, current_stop_loss,
                current_target, realized_pnl, signal_context
            )
            VALUES ('UNKNOWN_SYM', 'bounce_bandit', 'ACTIVE', 5, 5, 100.0, '2025-05-01', 100.0, 95.0, 110.0, 0.0, '{"date": "2025-05-01"}')
            """
        )

    service = TradeViewService(trade_repo, market_repo)
    active_views = service.get_trades(status=TradeStatus.ACTIVE)
    unknown_view = next(
        view for view in active_views if view["symbol"] == "UNKNOWN_SYM"
    )
    assert unknown_view["symbol"] == "UNKNOWN_SYM"
