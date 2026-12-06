import json
import logging
import sqlite3
import warnings
from typing import Any

import pandas

from ...const import Strategies, TradeStatus
from ...tools.formatting import format_iso_date, parse_signal_context
from ...tools.trading_calendar import get_current_us_trading_timestamp
from .base import BaseRepository, build_in_clause_sql

logger = logging.getLogger(__name__)


class SignalRepository(BaseRepository):
    """Repository for managing incoming webhook signals and mappings in signals.db.

    .. deprecated::
        SignalRepository and the underlying 'croc' table are deprecated
        and scheduled for future removal.
    """

    def init_schema(self) -> None:
        """Creates tables for signals (croc), mappings and migrates old data (without deleting)."""
        with self.session.connect() as connection:
            # 1. Create new main table 'croc'
            # IMPORTANT: Add UNIQUE constraint to prevent duplicate signals
            # when running migrations multiple times.
            self.execute(
                """
                CREATE TABLE IF NOT EXISTS croc (
                    symbol TEXT NOT NULL,
                    timeframe TEXT,
                    signal TEXT,
                    timestamp TEXT,
                    exchange TEXT,
                    data TEXT, -- JSON Payload
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    -- Prevent duplicates: this combination must be unique
                    UNIQUE(symbol, timeframe, signal, timestamp)
                )
            """,
                connection=connection,
            )

            # 3. Exchange mapping table
            self.execute(
                """
                CREATE TABLE IF NOT EXISTS exchange_mappings (
                    symbol TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL
                )
            """,
                connection=connection,
            )

            self.execute(
                "CREATE INDEX IF NOT EXISTS idx_map_sym ON exchange_mappings(symbol)",
                connection=connection,
            )

            # 4. Update view (now references 'croc')
            self.execute(
                "DROP VIEW IF EXISTS view_signals_enriched", connection=connection
            )

            self.execute(
                """
                CREATE VIEW view_signals_enriched AS
                SELECT
                    s.rowid as id,
                    s.symbol, s.timeframe, s.signal, s.timestamp, s.data,
                    CASE
                        WHEN s.exchange IS NULL OR s.exchange = '' OR s.exchange = 'BATS'
                        THEN COALESCE(m.exchange, 'UNKNOWN')
                        ELSE s.exchange
                    END as exchange
                FROM croc s
                LEFT JOIN exchange_mappings m ON s.symbol = m.symbol
            """,
                connection=connection,
            )

    def save_signal(self, data: dict[str, Any]) -> int:
        """Saves raw webhook data in 'croc'.

        .. deprecated::
            Persisting raw webhook signals to the 'croc' table is deprecated
            and scheduled for future removal.
        """
        warnings.warn(
            "Persisting signals to 'croc' table via SignalRepository is deprecated.",
            DeprecationWarning,
            stacklevel=2,
        )
        symbol = data.get("symbol") or data.get("ticker", "UNKNOWN")
        timeframe = data.get("timeframe")
        signal_name = data.get("signal") or data.get("strategy")
        exchange = data.get("exchange")
        timestamp = data.get("timestamp") or data.get("date")

        # Use INSERT OR REPLACE to allow updating signals (e.g. monthly rebalance updates)
        sql = """
            INSERT OR REPLACE INTO croc (symbol, timeframe, signal, timestamp, exchange, data)
            VALUES (?, ?, ?, ?, ?, ?)
        """

        cursor = self.execute(
            sql,
            (
                symbol,
                timeframe,
                signal_name,
                timestamp,
                exchange,
                json.dumps(data, ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid or 0)

    def get_unprocessed_signals(self, limit: int = 100) -> list[sqlite3.Row]:
        """Fetches unprocessed signals from the croc table."""
        # Note: 'processed' column is not in original schema, assuming it might be added
        # or we just get the latest signals. Given current schema, we'll just get latest.
        sql = "SELECT symbol, signal, timestamp, data FROM croc ORDER BY timestamp DESC LIMIT ?"
        return self.fetch_all(sql, (limit,))

    def get_unique_signal_attributes(self) -> dict[str, set[str]]:
        """Fetches all historically available signal values and other attributes from the DB."""
        sql = """
            SELECT
                signal,
                data
            FROM croc
            WHERE data IS NOT NULL
        """
        rows = self.fetch_all(sql)

        attributes: dict[str, set[str]] = {
            "Signal": set(),
            "Status": set(),
            "Kerze": set(),
            "Wolke": set(),
            "Trend": set(),
            "Setter": set(),
            "Welle": set(),
        }

        for row in rows:
            signal_value = row["signal"]
            if signal_value is not None:
                attributes["Signal"].add(str(signal_value))

            _parse_and_extract_signal_data(row["data"], attributes)

        return attributes

    def get_by_timestamp(
        self, signal_name: str, timestamp: str
    ) -> list[dict[str, object]]:
        """Fetches signals for a specific timestamp and strategy."""
        sql = "SELECT * FROM croc WHERE signal = ? AND timestamp = ?"
        rows = self.fetch_all(sql, (signal_name, timestamp))

        results = []
        for row in rows:
            row_dict = dict(row)
            # Parse signal context from data payload
            data_payload = row_dict.get("data")
            if data_payload:
                try:
                    # In our SignalRepository, 'data' is the full JSON encoded dict
                    payload = json.loads(str(data_payload))
                    row_dict["context"] = payload.get("context", {})
                except (json.JSONDecodeError, TypeError) as decode_error:
                    row_dict["context"] = {}
                    logger.warning(
                        "Failed to decode signal data context: %s",
                        decode_error,
                    )
            results.append(row_dict)
        return results

    def get_signal_by_id(self, signal_id: int) -> dict[str, object] | None:
        sql = "SELECT * FROM view_signals_enriched WHERE id = ?"
        row = self.fetch_one(sql, (signal_id,))
        return dict(row) if row else None

    def get_signals_by_date(
        self, analysis_date: str | None = None, days_lookback: int = 0
    ) -> list[dict[str, object]]:
        """Reads signals from the view, filtered by date."""
        # Base query on the view
        sql = "SELECT * FROM view_signals_enriched WHERE 1=1"
        params = []

        if analysis_date:
            # Exact date
            sql += " AND date(timestamp) = ?"
            params.append(analysis_date)
        elif days_lookback > 0:
            # Time range (Lookback)
            start_date = (
                get_current_us_trading_timestamp()
                - pandas.Timedelta(days=days_lookback)
            ).strftime("%Y-%m-%d")
            sql += " AND date(timestamp) >= ?"
            params.append(start_date)

        sql += " ORDER BY timestamp DESC"

        rows = self.fetch_all(sql, tuple(params))
        return [dict(row) for row in rows]

    def get_latest_signal_date(self) -> str | None:
        """Returns the iso-date (YYYY-MM-DD) of the latest signal."""
        sql = "SELECT date(timestamp) as d FROM view_signals_enriched ORDER BY timestamp DESC LIMIT 1"
        row = self.fetch_one(sql)
        return row["d"] if row else None

    def get_trade_candidates(
        self,
        strategy_prefix: str | Strategies | list[str | Strategies],
        limit: int = 100,
        statuses: list[TradeStatus | str] | None = None,
    ) -> list[dict[str, object]]:
        """Fetches potential trades from the 'trades' table.

        Automatically parses the 'signal_context' JSON field.

        Args:
            strategy_prefix: e.g. 'Croc' or Strategies.DipBuyer or a list ['split_target', 'hold_target']
            limit: Number of results
            statuses: List of status enums/strings (default: [TradeStatus.CREATED])
        """
        if statuses is None:
            statuses = [TradeStatus.CREATED]

        # Use string conversion as StrEnum handles this correctly
        status_list = [str(s) for s in statuses]

        if isinstance(strategy_prefix, list | tuple):
            strategy_list = [str(s).lower() for s in strategy_prefix]
            sql = build_in_clause_sql(
                "SELECT * FROM trades "
                "WHERE status IN ({in_placeholders}) "
                "AND LOWER(strategy) IN ({in_placeholders}) "
                "ORDER BY created_at DESC "
                "LIMIT ?",
                len(status_list),
                len(strategy_list),
            )
            params = tuple(status_list) + tuple(strategy_list) + (limit,)
        else:
            sql = build_in_clause_sql(
                "SELECT * FROM trades "
                "WHERE status IN ({in_placeholders}) "
                "AND LOWER(strategy) LIKE LOWER(?) "
                "ORDER BY created_at DESC "
                "LIMIT ?",
                len(status_list),
            )
            params = tuple(status_list) + (f"{strategy_prefix}%", limit)
        rows = self.fetch_all(sql, params)

        results = []
        for row in rows:
            row_dict = dict(row)

            # 1. Parse context (JSON)
            try:
                context = parse_signal_context(
                    row_dict.get("signal_context"), raise_on_error=True
                )
            except ValueError as parse_error:
                context = {}
                logger.warning("Failed to parse signal context: %s", parse_error)

            row_dict["context"] = context

            # 2. Helper fields for the template
            row_dict["setup_score"] = context.get("setup_score", 0)
            row_dict["market_phase"] = context.get("market_phase", "-")

            # 3. Format date for display (CORRECTED)
            # Prio 1: If entry has already occurred (should not happen for CREATED, but just in case)
            display_ts = row_dict.get("entry_date")

            # Prio 2: Signal date from the context (the real date!)
            if not display_ts:
                display_ts = context.get("date") or context.get("setup_date")

            # Prio 3: No fallback to created_at (STRICT RULE)
            if not display_ts:
                display_ts = None

            # String cleaning (remove separator from ISO format)
            row_dict["display_date"] = format_iso_date(display_ts, default="-")

            results.append(row_dict)

        return results


def _parse_and_extract_signal_data(
    raw_data: str | None, attributes: dict[str, set[str]]
) -> None:
    """Safely extracts attributes and active flags from a raw JSON payload string."""
    if not raw_data:
        return

    try:
        payload = json.loads(raw_data)
    except (json.JSONDecodeError, TypeError) as parse_error:
        logger.debug("Failed to parse signal JSON: %s", parse_error)
        return

    if not isinstance(payload, dict):
        return

    attribute_mappings = (
        ("Status", "status"),
        ("Kerze", "kerze"),
        ("Wolke", "wolke"),
        ("Trend", "trend"),
        ("Setter", "setter"),
        ("Welle", "welle"),
    )
    for yaml_key, dict_key in attribute_mappings:
        value = payload.get(dict_key)
        if value is not None:
            attributes[yaml_key].add(str(value))

    active_values = {"1", "true", "yes", "on", "1.0"}
    reserved_keys = {"symbol", "timestamp", "timeframe", "exchange", "price"}
    for key, val in payload.items():
        if str(val).lower().strip() in active_values and key not in reserved_keys:
            attributes["Signal"].add(key)
