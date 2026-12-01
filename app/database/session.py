"""Database session management with SQLite WAL mode.

Provides a context-managed connection factory ensuring consistent
PRAGMA configuration, row_factory setup, and transaction handling.
"""

import logging
import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

# Pre-built PRAGMA statements from class constants to avoid f-strings in SQL
_PRAGMA_BUSY_TIMEOUT = "PRAGMA busy_timeout = 30000;"
_PRAGMA_JOURNAL_MODE = "PRAGMA journal_mode = WAL;"
_PRAGMA_SYNCHRONOUS = "PRAGMA synchronous = NORMAL;"

_WAL_INITIALIZED_PATHS: set[str] = set()
_WAL_LOCK = threading.Lock()


class DatabaseSession:
    """Context-managed SQLite connection factory with WAL mode.

    All connections share the same PRAGMA configuration for consistency.
    Uses WAL journal mode for improved read concurrency.
    """

    def __init__(self, db_path: str, read_only: bool = False) -> None:
        self.db_path = db_path
        self.read_only = read_only

    def _configure_connection(self, connection: sqlite3.Connection) -> None:
        """Applies busy timeout and mandatory WAL pragmas on writable connections."""
        connection.execute(_PRAGMA_BUSY_TIMEOUT)
        if self.read_only:
            return
        try:
            if self.db_path == ":memory:":
                connection.execute(_PRAGMA_JOURNAL_MODE)
            else:
                resolved_key = str(Path(self.db_path).resolve())
                if resolved_key not in _WAL_INITIALIZED_PATHS:
                    with _WAL_LOCK:
                        if resolved_key not in _WAL_INITIALIZED_PATHS:
                            connection.execute(_PRAGMA_JOURNAL_MODE)
                            _WAL_INITIALIZED_PATHS.add(resolved_key)
            connection.execute(_PRAGMA_SYNCHRONOUS)
        except sqlite3.OperationalError as operational_error:
            logger.error(
                "Could not configure WAL mode for %s: %s",
                self.db_path,
                operational_error,
            )
            raise

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        """Yields a configured SQLite connection with automatic commit/rollback."""
        if self.read_only:
            abs_path = Path(self.db_path).resolve().as_posix()
            connection = sqlite3.connect(f"file:{abs_path}?mode=ro", uri=True)
        else:
            connection = sqlite3.connect(self.db_path)

        try:
            self._configure_connection(connection)
            connection.row_factory = sqlite3.Row
            try:
                yield connection
                if not self.read_only:
                    connection.commit()
            except Exception:
                if not self.read_only:
                    connection.rollback()
                raise
        finally:
            connection.close()
