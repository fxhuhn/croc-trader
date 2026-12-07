import json
import logging
import math
import sqlite3
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any

from ...const import TradeStatus
from ...tools.formatting import parse_signal_context
from .base import (
    BaseRepository,
    build_in_clause_sql,
    decimal_to_sqlite_real,
    to_boundary_decimal,
)

logger = logging.getLogger(__name__)

MONETARY_TRADE_COLUMNS: frozenset[str] = frozenset(
    {
        "entry_price",
        "current_price",
        "current_stop_loss",
        "current_target",
        "avg_exit_price",
        "realized_pnl",
        "exit_price",
    }
)


def _normalize_trade_row(row: sqlite3.Row) -> dict[str, Any]:
    """Converts legacy SQLite REAL monetary columns to Decimal at the repo boundary."""
    record: dict[str, Any] = dict(row)
    for column in MONETARY_TRADE_COLUMNS:
        if column in record and record[column] is not None:
            record[column] = to_boundary_decimal(record[column])
    return record


@dataclass(frozen=True)
class TradeCreationParams:
    """Immutable parameter container for creating or resetting a trade setup."""

    symbol: str
    strategy: str
    size: float
    entry: Decimal | float
    stop_loss: Decimal | float
    target: Decimal | float
    context: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TradeLogEntry:
    """Audit log entry parameters for trade state transitions."""

    event_type: object
    old_value: object
    new_value: object
    reason: str | None = None


class TradeRepository(BaseRepository):
    VALID_COLUMNS = {
        "symbol",
        "strategy",
        "status",
        "initial_size",
        "current_size",
        "entry_price",
        "entry_date",
        "current_price",
        "current_stop_loss",
        "current_target",
        "avg_exit_price",
        "realized_pnl",
        "exit_price",
        "exit_date",
        "exit_reason",
        "signal_context",
        "created_at",
        "updated_at",
    }

    def init_schema(self) -> None:
        """Recreates the DB schema (Unified Table)."""
        with self.session.connect() as connection:
            self.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    status TEXT DEFAULT 'CREATED',

                    -- Size Management
                    initial_size REAL DEFAULT 0,
                    current_size REAL DEFAULT 0,

                    -- Preise & Limits
                    entry_price REAL,
                    entry_date TIMESTAMP,
                    current_price REAL,
                    current_stop_loss REAL,
                    current_target REAL,

                    -- Performance
                    avg_exit_price REAL,
                    realized_pnl REAL DEFAULT 0,

                    -- Exit Details
                    exit_price REAL,
                    exit_date TIMESTAMP,
                    exit_reason TEXT,

                    -- Meta Infos

                    -- Context (JSON)
                    signal_context TEXT,

                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """,
                connection=connection,
            )

            self.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)",
                connection=connection,
            )
            self.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)",
                connection=connection,
            )

            self.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id INTEGER,
                    event_type TEXT,
                    old_value TEXT,
                    new_value TEXT,
                    reason TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(trade_id) REFERENCES trades(id)
                )
            """,
                connection=connection,
            )

    def clear_trades(self) -> None:
        """Truncates the trades and trade_logs tables to restart a backtest run."""
        with self.session.connect() as connection:
            self.execute("DELETE FROM trade_logs", connection=connection)
            self.execute("DELETE FROM trades", connection=connection)
            connection.commit()
            logger.info("Trade history cleared for new backtest run.")

    def get_trade(
        self,
        trade_id: int | str,
        connection: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        row = self.fetch_one(
            "SELECT * FROM trades WHERE id = ?", (trade_id,), connection=connection
        )
        return _normalize_trade_row(row) if row else None

    def get_active_trades(self) -> list[dict[str, object]]:
        """Legacy Helper: Fetches CREATED and ACTIVE."""
        rows = self.fetch_all(
            "SELECT * FROM trades WHERE status IN ('CREATED', 'ACTIVE')"
        )
        return [_normalize_trade_row(row) for row in rows]

    def get_effective_active_trades(
        self, strategy: str | Enum | None = None
    ) -> list[dict[str, object]]:
        """Fetches active and created trades, excluding those with a pending exit signal for NextOpen.

        A trade with `signal_context['pending_exit']` will exit at the next market open
        and therefore does not consume effective forward portfolio capacity.
        """
        all_active = self.get_by_status([TradeStatus.ACTIVE, TradeStatus.CREATED])
        results: list[dict[str, object]] = []
        strategy_filter = (
            (strategy.value if isinstance(strategy, Enum) else strategy).lower()
            if strategy is not None
            else None
        )

        for trade in all_active:
            if (
                strategy_filter is not None
                and str(trade.get("strategy", "")).lower() != strategy_filter
            ):
                continue

            raw_context = trade.get("signal_context")
            context: dict[str, Any] = {}
            if isinstance(raw_context, dict):
                context = raw_context
            elif isinstance(raw_context, str) and raw_context.strip():
                try:
                    context = json.loads(raw_context)
                except (json.JSONDecodeError, TypeError):
                    context = {}

            if context.get("pending_exit"):
                continue

            results.append(trade)

        return results

    @staticmethod
    def _expand_status_filters(
        status: str | Enum | list[str | Enum],
    ) -> list[str]:
        """Normalizes status filters and expands INVALIDATED to include legacy INVALID."""
        raw_items = status if isinstance(status, list) else [status]
        expanded: list[str] = []
        for item in raw_items:
            value = str(item.value if isinstance(item, Enum) else item)
            if value not in expanded:
                expanded.append(value)
            if (
                value == TradeStatus.INVALIDATED.value
                and TradeStatus.INVALID.value not in expanded
            ):
                expanded.append(TradeStatus.INVALID.value)
        return expanded

    def get_by_status(
        self, status: str | Enum | list[str | Enum]
    ) -> list[dict[str, object]]:
        """Fetches trades based on status. Accepts enums or strings.

        Queries for ``TradeStatus.INVALIDATED`` transparently include legacy
        ``TradeStatus.INVALID`` records for backwards compatibility.
        """
        statuses = self._expand_status_filters(status)
        if len(statuses) == 1:
            rows = self.fetch_all(
                "SELECT * FROM trades WHERE status = ?", (statuses[0],)
            )
        else:
            sql = build_in_clause_sql(
                "SELECT * FROM trades WHERE status IN ({in_placeholders})",
                len(statuses),
            )
            rows = self.fetch_all(sql, tuple(statuses))

        return [_normalize_trade_row(row) for row in rows]

    def get_all_traded_symbols(self) -> list[str]:
        """Returns a list of all distinct symbols ever traded."""
        rows = self.fetch_all("SELECT DISTINCT symbol FROM trades")
        return [row["symbol"] for row in rows if row["symbol"]]

    def get_all_by_strategy(self, strategy: str | Enum) -> list[dict[str, object]]:
        """Fetches all trades for a specific strategy."""
        strategy_value = strategy.value if isinstance(strategy, Enum) else strategy
        rows = self.fetch_all(
            "SELECT * FROM trades WHERE strategy = ?", (strategy_value,)
        )
        results = []
        for row in rows:
            trade_dict = _normalize_trade_row(row)
            signal_context_raw = trade_dict.get("signal_context")
            if signal_context_raw:
                try:
                    trade_dict["signal_context"] = parse_signal_context(
                        signal_context_raw, raise_on_error=True
                    )
                except ValueError as parse_error:
                    trade_dict["signal_context"] = {}
                    logger.warning(
                        "Failed to decode signal_context for strategy trade: %s",
                        parse_error,
                    )
            results.append(trade_dict)
        return results

    def _validate_financial_inputs(
        self,
        symbol: str,
        entry: Decimal | float,
        stop_loss: Decimal | float,
        target: Decimal | float,
    ) -> None:
        """Security Hardening: Validate financial inputs."""
        for value, name in [
            (entry, "entry"),
            (stop_loss, "stop_loss"),
            (target, "target"),
        ]:
            is_valid = (
                value.is_finite() and value >= Decimal("0")
                if isinstance(value, Decimal)
                else math.isfinite(value) and value >= 0
            )
            if not is_valid:
                logger.error(
                    "❌ SECURITY: Invalid financial input for %s: %s=%s",
                    symbol,
                    name,
                    value,
                )
                raise ValueError(
                    f"Value for {name} must be a finite non-negative number"
                )

    def _fetch_existing_trade_info(
        self,
        connection: sqlite3.Connection,
        symbol: str,
        strategy: str,
        signal_date: str,
    ) -> tuple[int, str] | None:
        """Fetches existing trade ID and status based on context date."""
        check_sql = """
            SELECT id, status FROM trades
            WHERE symbol = ?
            AND strategy = ?
            AND json_extract(signal_context, '$.date') = ?
        """
        row = connection.execute(check_sql, (symbol, strategy, signal_date)).fetchone()
        return (row[0], row[1]) if row else None

    def _reset_existing_trade(
        self,
        connection: sqlite3.Connection,
        trade_id: int,
        params: TradeCreationParams,
        context_json: str,
        current_status: str,
    ) -> None:
        """Resets a non-active trade candidate's fields."""
        quantity = int(params.size)
        update_sql = """
            UPDATE trades SET
                status = 'CREATED',
                initial_size = ?, current_size = ?,
                entry_price = ?, current_stop_loss = ?, current_target = ?,
                signal_context = ?,
                exit_price = NULL, exit_date = NULL, exit_reason = NULL,
                entry_date = NULL, realized_pnl = 0,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """
        connection.execute(
            update_sql,
            (
                quantity,
                quantity,
                decimal_to_sqlite_real(params.entry),
                decimal_to_sqlite_real(params.stop_loss),
                decimal_to_sqlite_real(params.target),
                context_json,
                trade_id,
            ),
        )

        connection.execute(
            "INSERT INTO trade_logs (trade_id, event_type, old_value, new_value, reason) VALUES (?, ?, ?, ?, ?)",
            (
                trade_id,
                "RESET",
                current_status,
                "CREATED",
                "Strategy Re-Sync",
            ),
        )

    def _insert_new_trade(
        self,
        connection: sqlite3.Connection,
        params: TradeCreationParams,
        context_json: str,
    ) -> int:
        """Inserts a new trade candidate into the trades table."""
        quantity = int(params.size)
        sql = """
            INSERT INTO trades (
                symbol, strategy, status,
                initial_size, current_size,
                entry_price, current_stop_loss, current_target,
                signal_context
            ) VALUES (?, ?, 'CREATED', ?, ?, ?, ?, ?, ?)
        """
        cursor = connection.execute(
            sql,
            (
                params.symbol,
                params.strategy,
                quantity,
                quantity,
                decimal_to_sqlite_real(params.entry),
                decimal_to_sqlite_real(params.stop_loss),
                decimal_to_sqlite_real(params.target),
                context_json,
            ),
        )
        trade_id = int(cursor.lastrowid or 0)

        connection.execute(
            "INSERT INTO trade_logs (trade_id, event_type, old_value, new_value, reason) VALUES (?, ?, ?, ?, ?)",
            (
                trade_id,
                "ENTRY",
                None,
                f"Quantity: {quantity} @ {params.entry}",
                "Setup Found",
            ),
        )
        return trade_id

    def create_trade(
        self,
        symbol: str,
        strategy: str,
        size: float,
        entry: Decimal | float,
        stop_loss: Decimal | float,
        target: Decimal | float,
        context: dict[str, object],
    ) -> int:
        """Creates a new trade setup or resets an existing non-active candidate."""
        self._validate_financial_inputs(symbol, entry, stop_loss, target)

        context_json = json.dumps(context, default=str, ensure_ascii=False)
        signal_date = context.get("date")

        with self.session.connect() as connection:
            if signal_date:
                existing_trade = self._fetch_existing_trade_info(
                    connection, symbol, strategy, str(signal_date)
                )

                if existing_trade:
                    trade_id, current_status = existing_trade

                    # Do not reset ACTIVE or terminal (CLOSED/INVALIDATED) trades on re-run
                    protected_statuses = frozenset(
                        {
                            TradeStatus.ACTIVE.value,
                            TradeStatus.CLOSED.value,
                            TradeStatus.INVALIDATED.value,
                            TradeStatus.INVALID.value,
                        }
                    )
                    if current_status in protected_statuses:
                        logger.debug(
                            "Trade %d for %s has protected status %s. Skipping reset.",
                            trade_id,
                            symbol,
                            current_status,
                        )
                        return trade_id

                    # UPDATE existing trade (reset to starting conditions)
                    self._reset_existing_trade(
                        connection,
                        trade_id,
                        TradeCreationParams(
                            symbol=symbol,
                            strategy=strategy,
                            size=size,
                            entry=entry,
                            stop_loss=stop_loss,
                            target=target,
                            context=context,
                        ),
                        context_json,
                        current_status,
                    )
                    return trade_id

            return self._insert_new_trade(
                connection,
                TradeCreationParams(
                    symbol=symbol,
                    strategy=strategy,
                    size=size,
                    entry=entry,
                    stop_loss=stop_loss,
                    target=target,
                    context=context,
                ),
                context_json,
            )

    def _sanitize_updates(self, updates: dict[str, object]) -> dict[str, object]:
        """Validates columns and normalizes enum and date values for updates."""
        safe_updates: dict[str, object] = {}
        for key, value in updates.items():
            if key not in self.VALID_COLUMNS:
                logger.error("❌ SECURITY: Attempted update to invalid column: %s", key)
                raise ValueError(f"Invalid column: {key}")

            # Enum conversion
            safe_value = value.value if isinstance(value, Enum) else value

            # Convert Decimal to float at the legacy SQLite REAL write boundary
            if isinstance(safe_value, Decimal):
                safe_value = decimal_to_sqlite_real(safe_value)

            # Robust Date Normalization for entry_date and exit_date
            if key in ("entry_date", "exit_date"):
                if isinstance(safe_value, str) and " " in safe_value:
                    safe_value = safe_value.split(" ")[0]
                elif hasattr(safe_value, "strftime"):
                    safe_value = safe_value.strftime("%Y-%m-%d")

            safe_updates[key] = safe_value
        return safe_updates

    def _collect_trade_changes(
        self, safe_updates: dict[str, object], trade: dict[str, Any]
    ) -> tuple[list[str], list[object], list[tuple[str, object, object]]]:
        """Compares new vs old values and builds SQL set clauses and change logs."""
        set_clauses: list[str] = []
        values: list[object] = []
        changes: list[tuple[str, object, object]] = []

        for key, new_value in safe_updates.items():
            old_value = trade.get(key)
            if str(old_value) != str(new_value):
                set_clauses.append(f"{key} = ?")
                values.append(new_value)
                changes.append((key, old_value, new_value))

        return set_clauses, values, changes

    def update_trade(
        self,
        trade_id: int | str,
        updates: dict[str, object],
        reason: str | None = None,
    ) -> None:
        """Generic update."""
        if not updates:
            return

        safe_updates = self._sanitize_updates(updates)

        with self.session.connect() as connection:
            trade = self.get_trade(trade_id, connection=connection)
            if not trade:
                return

            set_clauses, values, changes = self._collect_trade_changes(
                safe_updates, trade
            )
            if not set_clauses:
                return

            values.append(trade_id)
            sql = f"UPDATE trades SET {', '.join(set_clauses)}, updated_at = CURRENT_TIMESTAMP WHERE id = ?"  # nosec B608
            self.execute(sql, tuple(values), connection=connection)

            for key, old_value, new_value in changes:
                self._log_event_conn(
                    connection,
                    trade_id,
                    TradeLogEntry(
                        event_type=f"UPDATE_{key.upper()}",
                        old_value=old_value,
                        new_value=new_value,
                        reason=reason,
                    ),
                )

    def _log_event_conn(
        self,
        connection: sqlite3.Connection,
        trade_id: int | str,
        entry: TradeLogEntry,
    ) -> None:
        self.execute(
            "INSERT INTO trade_logs (trade_id, event_type, old_value, new_value, reason) VALUES (?, ?, ?, ?, ?)",
            (
                trade_id,
                str(entry.event_type),
                str(entry.old_value),
                str(entry.new_value),
                entry.reason,
            ),
            connection=connection,
        )

    # --- missing method for TurnoverTimingStrategy ---
    def exists(self, symbol: str, strategy: str, date: str) -> bool:
        """
        Checks if a trade exists by looking up the date in signal_context.
        """
        # Find the date cleanly as a JSON extract.
        wildcard_strat = f"{strategy}%"

        sql = """
            SELECT 1 FROM trades
            WHERE symbol = ?
            AND strategy LIKE ?
            AND (json_extract(signal_context, '$.date') = ? OR json_extract(signal_context, '$.setup_date') = ?)
            LIMIT 1
        """
        row = self.fetch_one(sql, (symbol, wildcard_strat, date, date))
        return row is not None

    def get_latest_updated_at(self) -> str | None:
        """Fetches the latest updated_at timestamp from trades in signals.db."""
        row = self.fetch_one(
            "SELECT updated_at FROM trades WHERE updated_at IS NOT NULL AND updated_at != '' ORDER BY updated_at DESC LIMIT 1"
        )
        if row and row[0]:
            return str(row[0]).strip()
        return None

    def clear_created_trades(self, strategy: str) -> int:
        """Deletes pending trades in CREATED status for a given strategy.

        Args:
            strategy: Strategy identifier (e.g. 'ndx_momentum').

        Returns:
            int: Number of deleted trade records.
        """
        with self.session.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM trades WHERE strategy = ? AND status = 'CREATED'",
                (strategy,),
            )
            return cursor.rowcount if cursor.rowcount is not None else 0
