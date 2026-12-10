import math
import sqlite3
from decimal import Decimal, InvalidOperation
from typing import Any

from ..session import DatabaseSession

IN_PLACEHOLDERS_MARKER = "{in_placeholders}"


def to_boundary_decimal(
    value: object,
    *,
    default: Decimal | None = None,
) -> Decimal | None:
    """Converts a legacy SQLite REAL/numeric/string value to Decimal via str().

    Per references/architecture.md Numeric Storage Semantics, reading a legacy
    SQLite REAL monetary column must apply an explicit ``Decimal(str(value))``
    conversion policy to avoid additional binary floating-point artifacts.
    """
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, Decimal):
        return value if value.is_finite() else default
    try:
        parsed = Decimal(str(value).strip())
    except InvalidOperation:
        return default
    return parsed if parsed.is_finite() else default


def to_boundary_decimal_or_zero(value: object) -> Decimal:
    """Converts a boundary monetary value to Decimal, defaulting to Decimal('0')."""
    parsed = to_boundary_decimal(value, default=Decimal("0"))
    return parsed if parsed is not None else Decimal("0")


def decimal_to_sqlite_real(value: Decimal | float) -> float:
    """Converts a finite Decimal or float for binding to legacy SQLite REAL columns."""
    is_finite = (
        value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)
    )
    if not is_finite:
        raise ValueError(
            f"Cannot bind non-finite numeric value to SQLite REAL: {value}"
        )
    return float(value)


def build_in_clause_sql(sql_template: str, *placeholder_counts: int) -> str:
    """Safely expands ``{in_placeholders}`` markers into parameterized ``?`` lists.

    Only literal ``?`` SQLite parameter markers are generated, preventing SQL
    injection while avoiding repetitive f-string ``IN (...)`` assembly across
    repositories.
    """
    if not placeholder_counts:
        raise ValueError("At least one placeholder count is required.")

    query = sql_template
    for count in placeholder_counts:
        if count <= 0:
            raise ValueError(f"Placeholder count must be positive, got {count}.")
        if IN_PLACEHOLDERS_MARKER not in query:
            raise ValueError(
                "SQL template has fewer {in_placeholders} markers than counts."
            )
        placeholders = ",".join("?" for _ in range(count))
        query = query.replace(IN_PLACEHOLDERS_MARKER, placeholders, 1)

    if IN_PLACEHOLDERS_MARKER in query:
        raise ValueError(
            "SQL template still contains unexpanded {in_placeholders} markers."
        )
    return query


class BaseRepository:
    """Abstract base providing query execution and row fetching helpers."""

    def __init__(self, session: DatabaseSession) -> None:
        self.session = session

    def execute(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> sqlite3.Cursor:
        """Executes a SQL statement.

        Args:
            sql: The SQL query to execute.
            params: Query parameters for parameterized queries.
            connection: Optional existing connection for transactional use.
        """

        if connection:
            return connection.execute(sql, params)

        with self.session.connect() as new_connection:
            return new_connection.execute(sql, params)

    def fetch_one(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> sqlite3.Row | None:
        """Fetches a single row from the database, propagating database errors."""
        if connection:
            row: sqlite3.Row | None = connection.execute(sql, params).fetchone()
            return row

        with self.session.connect() as new_connection:
            row_new: sqlite3.Row | None = new_connection.execute(sql, params).fetchone()
            return row_new

    def fetch_all(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> list[sqlite3.Row]:
        """Fetches all matching rows from the database, propagating database errors."""
        if connection:
            rows: list[sqlite3.Row] = connection.execute(sql, params).fetchall()
            return rows

        with self.session.connect() as new_connection:
            rows_new: list[sqlite3.Row] = new_connection.execute(sql, params).fetchall()
            return rows_new

    def fetch_value(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> int | float | str | None:
        """Fetches a single scalar value (e.g., COUNT(*))."""

        row = self.fetch_one(sql, params, connection)
        if row is None:
            return None
        value = row[0]
        if value is None:
            return None
        if isinstance(value, int | float | str):
            return value
        return str(value)
