"""Unit tests for BaseRepository query helpers and SQL NULL handling."""

from pathlib import Path

import pytest

from app.database.repositories.base import BaseRepository
from app.database.session import DatabaseSession


@pytest.mark.tier1
def test_fetch_value_returns_none_for_sql_null(tmp_path: Path) -> None:
    """Regression W2_database-01: SQL NULL must return None, never the string 'None'."""
    session = DatabaseSession(str(tmp_path / "test.db"))
    repo = BaseRepository(session)
    repo.execute("CREATE TABLE prices (date TEXT, value REAL)")

    assert repo.fetch_value("SELECT MAX(date) FROM prices") is None
    assert repo.fetch_value("SELECT NULL") is None


@pytest.mark.tier1
def test_fetch_value_handles_empty_and_scalar_types(tmp_path: Path) -> None:
    """Verifies fetch_value across empty rows, int, float, str, bytes, and transactions."""
    session = DatabaseSession(str(tmp_path / "test.db"))
    repo = BaseRepository(session)
    repo.execute("CREATE TABLE items (id INTEGER, score REAL, label TEXT, raw BLOB)")

    assert repo.fetch_value("SELECT id FROM items WHERE id = ?", (999,)) is None

    with session.connect() as conn:
        repo.execute(
            "INSERT INTO items VALUES (?, ?, ?, ?)",
            (7, 3.5, "AAPL", b"raw"),
            connection=conn,
        )
        assert repo.fetch_value("SELECT id FROM items", connection=conn) == 7
        assert repo.fetch_value("SELECT score FROM items", connection=conn) == 3.5
        assert repo.fetch_value("SELECT label FROM items", connection=conn) == "AAPL"
        assert repo.fetch_value("SELECT raw FROM items", connection=conn) == "b'raw'"
        assert len(repo.fetch_all("SELECT * FROM items", connection=conn)) == 1

    assert len(repo.fetch_all("SELECT * FROM items")) == 1
