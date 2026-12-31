import sqlite3
from pathlib import Path
from unittest.mock import patch

import pandas as pd  # type: ignore[import-untyped]
import pytest

from app.database.repositories.market_data_provider import (
    MarketDataLoadError,
    MarketDataProvider,
)
from app.database.session import DatabaseSession


@pytest.fixture
def market_data_session(tmp_path: Path) -> DatabaseSession:
    db_file = tmp_path / "test_market_provider.db"
    session = DatabaseSession(str(db_file))

    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS market_prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                timeframe TEXT DEFAULT '1D',
                provider TEXT DEFAULT 'yahoo',
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        records = [
            ("AAPL", "2026-08-01", 150.0, 155.0, 149.0, 154.0, 1000, "1D", "yahoo"),
            ("AAPL", "2026-08-02", 154.0, 158.0, 153.0, 157.0, 1200, "1D", "yahoo"),
            ("MSFT", "2026-08-01", 300.0, 305.0, 299.0, 304.0, 2000, "1D", "yahoo"),
            ("MSFT", "2026-08-02", 304.0, 308.0, 303.0, 307.0, 2200, "1D", "yahoo"),
        ]
        conn.executemany(
            "INSERT INTO market_prices (symbol, date, open, high, low, close, volume, timeframe, provider) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )

    return session


def test_market_data_provider_init_and_clear_cache(
    market_data_session: DatabaseSession,
) -> None:
    provider = MarketDataProvider(market_data_session)
    assert provider.session == market_data_session
    assert provider._in_memory_cache is None
    assert provider._cache_lookback == 0
    assert provider._all_daily_data_cache == {}

    # Populate cache & clear
    provider._cache_lookback = 100
    provider._all_daily_data_cache[100] = {}
    provider.clear_cache()

    assert provider._in_memory_cache is None
    assert provider._cache_lookback == 0
    assert provider._all_daily_data_cache == {}


def test_preload_all_data_and_get_all_daily_data(
    market_data_session: DatabaseSession,
) -> None:
    provider = MarketDataProvider(market_data_session)
    provider.preload_all_data(days=365)

    assert provider._in_memory_cache is not None
    assert "close" in provider._in_memory_cache
    assert "AAPL" in provider._in_memory_cache["close"].columns

    # Test cache hit on get_all_daily_data
    cached = provider.get_all_daily_data(days=30)
    assert cached == provider._in_memory_cache


def test_get_all_daily_data_db_fetch_and_lru_cache(
    market_data_session: DatabaseSession,
) -> None:
    provider = MarketDataProvider(market_data_session)
    res = provider.get_all_daily_data(days=365)
    assert res is not None
    assert 365 in provider._all_daily_data_cache

    # Verify hit from _all_daily_data_cache
    res2 = provider.get_all_daily_data(days=365)
    assert res2 == res


def test_get_universe_daily_data(
    market_data_session: DatabaseSession,
) -> None:
    provider = MarketDataProvider(market_data_session)
    assert provider.get_universe_daily_data([], days=10) is None

    # Fetch without in-memory cache
    data = provider.get_universe_daily_data(["AAPL"], days=365)
    assert data is not None
    assert "AAPL" in data["close"].columns
    assert "MSFT" not in data["close"].columns

    # Preload and test filtered return from in-memory cache
    provider.preload_all_data(days=365)
    data_cached = provider.get_universe_daily_data(["MSFT"], days=10)
    assert data_cached is not None
    assert "MSFT" in data_cached["close"].columns


def test_get_symbol_history(market_data_session: DatabaseSession) -> None:
    provider = MarketDataProvider(market_data_session)

    # From DB
    df_db = provider.get_symbol_history("AAPL", days=365)
    assert not df_db.empty
    assert len(df_db) == 2

    # Preload and get from memory cache
    provider.preload_all_data(days=365)
    df_cache = provider.get_symbol_history("AAPL", days=10)
    assert not df_cache.empty
    assert "close" in df_cache.columns


def test_get_batch_history(market_data_session: DatabaseSession) -> None:
    provider = MarketDataProvider(market_data_session)

    assert provider.get_batch_history([]) == {}

    batch = provider.get_batch_history(
        ["AAPL", "MSFT"], days=365, end_date="2026-08-05"
    )
    assert "AAPL" in batch
    assert "MSFT" in batch
    assert len(batch["AAPL"]) == 2


def test_get_available_dates_and_latest_date(
    market_data_session: DatabaseSession,
) -> None:
    provider = MarketDataProvider(market_data_session)

    dates = provider.get_available_dates("2026-08-01", "2026-08-02")
    assert len(dates) == 2
    assert pd.Timestamp("2026-08-01") in dates

    latest = provider.get_latest_date()
    assert latest == "2026-08-02"


def test_get_latest_date_excludes_continuous_futures(
    market_data_session: DatabaseSession,
) -> None:
    # Insert Sunday candle for continuous futures symbol MNQ=F
    with market_data_session.connect() as conn:
        conn.execute(
            """
            INSERT INTO market_prices (symbol, date, open, high, low, close, volume, timeframe, provider)
            VALUES ('MNQ=F', '2026-08-03', 18000.0, 18100.0, 17950.0, 18050.0, 5000, '1D', 'yahoo')
            """
        )

    provider = MarketDataProvider(market_data_session)
    latest = provider.get_latest_date()
    # Must exclude MNQ=F and return the latest equity date 2026-08-02
    assert latest == "2026-08-02"


def test_get_latest_date_falls_back_when_only_continuous_futures_exist(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "test_futures_only.db"
    session = DatabaseSession(str(db_file))

    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE market_prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                timeframe TEXT DEFAULT '1D',
                provider TEXT DEFAULT 'yahoo',
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO market_prices (symbol, date, open, high, low, close, volume, timeframe, provider)
            VALUES ('MNQ=F', '2026-08-03', 18000.0, 18100.0, 17950.0, 18050.0, 5000, '1D', 'yahoo')
            """
        )

    provider = MarketDataProvider(session)
    latest = provider.get_latest_date()
    # Fallback returns the futures date when no equities exist
    assert latest == "2026-08-03"


def test_get_latest_date_ignores_isolated_outlier_bar_below_quorum(
    tmp_path: Path,
) -> None:
    """Regression: A single outlier symbol with a newer date must not shift latest date."""
    db_file = tmp_path / "test_quorum.db"
    session = DatabaseSession(str(db_file))

    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE market_prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                timeframe TEXT DEFAULT '1D',
                provider TEXT DEFAULT 'yahoo',
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        # 10 equity symbols have completed Thursday bars
        for idx in range(10):
            conn.execute(
                """
                INSERT INTO market_prices (symbol, date, open, high, low, close, volume, timeframe, provider)
                VALUES (?, '2026-12-17', 100.0, 105.0, 99.0, 102.0, 1000, '1D', 'yahoo')
                """,
                (f"SYM{idx}",),
            )
        # 1 isolated outlier has an unclosed Friday bar
        conn.execute(
            """
            INSERT INTO market_prices (symbol, date, open, high, low, close, volume, timeframe, provider)
            VALUES ('SYM0', '2026-12-18', 102.0, 103.0, 101.0, 102.5, 100, '1D', 'yahoo')
            """
        )

    provider = MarketDataProvider(session)
    assert provider.get_latest_date() == "2026-12-17"


@pytest.mark.parametrize(
    "injected_error",
    [
        MemoryError("Unable to allocate 3.13 MiB"),
        sqlite3.OperationalError("disk I/O error"),
    ],
)
def test_market_data_provider_propagates_load_errors(
    market_data_session: DatabaseSession,
    injected_error: Exception,
) -> None:
    """Regression: MemoryError and SQLite errors raise MarketDataLoadError instead of None."""
    provider = MarketDataProvider(market_data_session)

    with (
        patch("pandas.read_sql_query", side_effect=injected_error),
        pytest.raises(MarketDataLoadError),
    ):
        provider.get_universe_daily_data(["AAPL", "MSFT"], days=365)

    with (
        patch("pandas.read_sql_query", side_effect=injected_error),
        pytest.raises(MarketDataLoadError),
    ):
        provider.get_all_daily_data(days=365)


@pytest.mark.tier1
def test_get_batch_history_falls_back_to_db_when_request_predates_cache(
    tmp_path: Path,
) -> None:
    """Regression W2_database-04: Warm cache must never silently truncate or hide older DB bars."""
    session = DatabaseSession(str(tmp_path / "historical_cache.db"))
    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE market_prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume INTEGER,
                timeframe TEXT DEFAULT '1D',
                provider TEXT DEFAULT 'yahoo',
                PRIMARY KEY (symbol, date, timeframe, provider)
            )
            """
        )
        conn.executemany(
            "INSERT INTO market_prices VALUES (?, ?, ?, ?, ?, ?, ?, '1D', 'yahoo')",
            [
                ("AAPL", "2024-01-02", 100.0, 102.0, 99.0, 101.0, 1000),
                ("AAPL", "2024-01-03", 101.0, 103.0, 100.0, 102.0, 1100),
                ("AAPL", "2026-08-01", 150.0, 155.0, 149.0, 154.0, 1200),
                ("AAPL", "2026-08-02", 154.0, 158.0, 153.0, 157.0, 1300),
            ],
        )

    provider = MarketDataProvider(session)
    # Warm cache with only recent 100 days (covers 2026-08, excludes 2024-01)
    with patch("pandas.Timestamp.now", return_value=pd.Timestamp("2026-08-03")):
        provider.preload_all_data(days=100)

    # Case 1: Request completely before cache start -> must fall back to SQLite, not return {}
    old_batch = provider.get_batch_history(["AAPL"], days=10, end_date="2024-01-05")
    assert "AAPL" in old_batch
    assert len(old_batch["AAPL"]) == 2

    # Case 2: Request partially before cache start -> must fall back to SQLite, not truncate
    spanning_batch = provider.get_batch_history(
        ["AAPL"], days=1000, end_date="2026-08-02"
    )
    assert "AAPL" in spanning_batch
    assert len(spanning_batch["AAPL"]) == 4


def test_run_cache_scope_loads_slices_and_clears_cache(
    market_data_session: DatabaseSession,
) -> None:
    """Verifies run_cache_scope populates warm cache, serves slices, and clears on exit."""
    provider = MarketDataProvider(market_data_session)
    with patch(
        "app.database.repositories.market_data_provider.get_current_us_trading_timestamp",
        return_value=pd.Timestamp("2026-08-10"),
    ):
        with provider.run_cache_scope(days=30):
            assert provider._in_memory_cache is not None
            sliced = provider._slice_batch_from_cache(
                ["AAPL", "UNKNOWN_SYM"], "2026-08-01", "2026-08-10"
            )
            assert sliced is not None
            assert "AAPL" in sliced
            assert "UNKNOWN_SYM" not in sliced

            # Empty window after cache end returns {}
            empty_slice = provider._slice_batch_from_cache(
                ["AAPL"], "2026-08-20", "2026-08-25"
            )
            assert empty_slice == {}

        # Cache must be released on context exit
        assert provider._in_memory_cache is None


def test_run_cache_scope_fails_closed_on_db_error(
    market_data_session: DatabaseSession,
) -> None:
    """Verifies run_cache_scope raises MarketDataLoadError on SQLite failure."""
    provider = MarketDataProvider(market_data_session)
    with (
        patch(
            "pandas.read_sql_query",
            side_effect=sqlite3.OperationalError("database is locked"),
        ),
        pytest.raises(MarketDataLoadError, match="Failed to preload daily market data"),
    ):
        with provider.run_cache_scope(days=30):
            pass


def test_get_latest_date_returns_none_on_db_error(tmp_path: Path) -> None:
    """Verifies get_latest_date returns None cleanly when DB query raises OperationalError."""
    corrupt_db = tmp_path / "corrupt_latest.db"
    corrupt_db.write_bytes(b"corrupt")
    provider = MarketDataProvider(DatabaseSession(str(corrupt_db)))
    assert provider.get_latest_date() is None
