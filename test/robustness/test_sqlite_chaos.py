"""Chaos and resilience tests for SQLite DatabaseSession and transaction integrity.

Verifies WAL mode concurrency, busy timeout configuration, automatic rollbacks
on transaction failure, and read-only isolation.
"""

import sqlite3
import threading
from pathlib import Path

import pytest

from app.database.repositories.market import MarketRepository
from app.database.repositories.market_data_provider import MarketDataProvider
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession


@pytest.fixture
def temp_db_path(tmp_path: Path) -> str:
    """Provides a fresh temporary SQLite file path."""
    db_file = tmp_path / "chaos_test.db"
    session = DatabaseSession(str(db_file))
    with session.connect() as conn:
        conn.execute(
            "CREATE TABLE test_data (id INTEGER PRIMARY KEY, key TEXT, val REAL);"
        )
        conn.execute("INSERT INTO test_data (key, val) VALUES ('initial', 100.0);")
    return str(db_file)


@pytest.mark.tier2
def test_wal_mode_and_pragmas_enforced(temp_db_path: str) -> None:
    """Verifies that WAL mode, busy timeout, and row factory are properly configured."""
    session = DatabaseSession(temp_db_path)
    with session.connect() as conn:
        cursor = conn.execute("PRAGMA journal_mode;")
        journal_mode = cursor.fetchone()[0]
        assert journal_mode.upper() == "WAL"

        cursor = conn.execute("PRAGMA busy_timeout;")
        timeout = cursor.fetchone()[0]
        assert timeout >= 5000  # At least 5000ms


@pytest.mark.tier2
def test_transaction_rollback_on_exception(temp_db_path: str) -> None:
    """Invariant: An unhandled exception during a write session triggers a clean rollback."""
    session = DatabaseSession(temp_db_path)

    with pytest.raises(RuntimeError, match="Simulated crash during write"):
        with session.connect() as conn:
            conn.execute(
                "INSERT INTO test_data (key, val) VALUES ('corrupted', 999.0);"
            )
            raise RuntimeError("Simulated crash during write")

    # Verify that the corrupted insert was rolled back
    with session.connect() as conn:
        cursor = conn.execute("SELECT COUNT(*) FROM test_data WHERE key = 'corrupted';")
        count = cursor.fetchone()[0]
        assert count == 0


@pytest.mark.tier2
def test_concurrent_read_while_writing_in_wal(temp_db_path: str) -> None:
    """Invariant: In WAL mode, an open reader connection does not block a writer."""
    reader_session = DatabaseSession(temp_db_path, read_only=True)
    writer_session = DatabaseSession(temp_db_path)

    with reader_session.connect() as read_conn:
        # Reader is reading
        cursor = read_conn.execute("SELECT val FROM test_data WHERE key = 'initial';")
        val = cursor.fetchone()[0]
        assert val == 100.0

        # Writer can concurrently insert and commit
        with writer_session.connect() as write_conn:
            write_conn.execute(
                "INSERT INTO test_data (key, val) VALUES ('concurrent', 200.0);"
            )

    # After commit, new reader sees the update
    with reader_session.connect() as read_conn:
        cursor = read_conn.execute(
            "SELECT val FROM test_data WHERE key = 'concurrent';"
        )
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == 200.0


@pytest.mark.tier2
def test_read_only_mode_rejects_writes(temp_db_path: str) -> None:
    """Invariant: read_only session strictly rejects any write operation."""
    ro_session = DatabaseSession(temp_db_path, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        with ro_session.connect() as conn:
            conn.execute(
                "INSERT INTO test_data (key, val) VALUES ('forbidden', 500.0);"
            )


@pytest.mark.tier2
def test_concurrent_multithread_writers_respect_busy_timeout(temp_db_path: str) -> None:
    """Chaos: Concurrent writer threads on a WAL DB complete without lost writes."""
    thread_count = 8
    writes_per_thread = 15
    errors: list[BaseException] = []

    def _worker(worker_index: int) -> None:
        session = DatabaseSession(temp_db_path)
        try:
            for item_index in range(writes_per_thread):
                with session.connect() as conn:
                    conn.execute(
                        "INSERT INTO test_data (key, val) VALUES (?, ?);",
                        (f"w{worker_index}_{item_index}", float(item_index)),
                    )
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(idx,)) for idx in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    verify_session = DatabaseSession(temp_db_path, read_only=True)
    with verify_session.connect() as conn:
        inserted = conn.execute(
            "SELECT COUNT(*) FROM test_data WHERE key LIKE 'w%';"
        ).fetchone()[0]
    assert inserted == thread_count * writes_per_thread


@pytest.mark.tier2
def test_corrupt_sqlite_file_raises_database_error(tmp_path: Path) -> None:
    """Chaos: A corrupt SQLite file fails closed with sqlite3.DatabaseError."""
    corrupt_file = tmp_path / "corrupt.db"
    corrupt_file.write_bytes(b"not a valid sqlite3 database file header")

    session = DatabaseSession(str(corrupt_file))
    repo = TradeRepository(session)
    with pytest.raises(sqlite3.DatabaseError):
        repo.get_by_status("ACTIVE")


@pytest.mark.tier3
def test_large_universe_batch_query_stress(tmp_path: Path) -> None:
    """Stress: Full 500-symbol universe batch query returns deterministic, complete data."""
    stocks_db = tmp_path / "stress_stocks.db"
    session = DatabaseSession(str(stocks_db))
    market_repo = MarketRepository(session)
    market_repo.init_schema()

    symbol_count = 500
    dates = ["2026-08-24", "2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28"]
    symbols = [f"SYM{idx:04d}" for idx in range(symbol_count)]
    rows = [
        (
            sym,
            date_str,
            100.0 + idx * 0.1,
            101.0 + idx * 0.1,
            99.0 + idx * 0.1,
            100.5 + idx * 0.1,
            1_000_000 + idx,
            "yahoo",
            "1D",
        )
        for idx, sym in enumerate(symbols)
        for date_str in dates
    ]
    market_repo.save_bulk_prices(rows)

    provider = MarketDataProvider(session)
    batch_result = provider.get_batch_history(symbols, days=10, end_date="2026-08-28")

    assert len(batch_result) == symbol_count
    assert set(batch_result.keys()) == set(symbols)
    for sym in ("SYM0000", "SYM0250", "SYM0499"):
        assert len(batch_result[sym]) == len(dates)
