"""Repository for accessing Trader Workstation (TWS) execution and settlement data.

Provides read-only access to the tables of `trading.db` including orders,
executions, and settlements, mapping rows to structured TypedDict records.
"""

import logging
import sqlite3
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, NotRequired, TypedDict, cast, override

from ...const import Strategies
from .base import (
    BaseRepository,
    build_in_clause_sql,
    to_boundary_decimal,
    to_boundary_decimal_or_zero,
)

logger = logging.getLogger(__name__)

EXCLUDED_STRATEGIES: tuple[str, ...] = (
    Strategies.SplitTarget.value,
    Strategies.HoldTarget.value,
    "SplitTarget",
    "HoldTarget",
)

_OPEN_POSITION_LEGS_CTE = """
    WITH position_legs AS (
        SELECT
            o.account_id,
            o.trade_group_id,
            o.symbol,
            o.strategy_name,
            CASE WHEN o.action = 'BUY' THEN e.qty ELSE -e.qty END AS signed_qty
        FROM executions e
        JOIN orders o ON e.order_id = o.order_id
        LEFT JOIN trades_settlement ts
            ON o.account_id = ts.account_id
           AND o.trade_group_id = ts.trade_group_id
        WHERE ts.trade_group_id IS NULL
          AND o.strategy_name NOT IN ({in_placeholders})
          AND NOT EXISTS (
              SELECT 1
              FROM orders o_entry
              WHERE o_entry.account_id = o.account_id
                AND o_entry.trade_group_id = o.trade_group_id
                AND o_entry.bracket_role = 'ENTRY'
                AND o_entry.status = 'Cancelled'
          )

        UNION ALL

        SELECT
            o.account_id,
            o.trade_group_id,
            o.symbol,
            o.strategy_name,
            CASE WHEN o.action = 'BUY' THEN o.quantity ELSE -o.quantity END AS signed_qty
        FROM orders o
        LEFT JOIN trades_settlement ts
            ON o.account_id = ts.account_id
           AND o.trade_group_id = ts.trade_group_id
        WHERE ts.trade_group_id IS NULL
          AND (o.strategy_name IS NULL OR o.strategy_name NOT IN ({in_placeholders}))
          AND o.bracket_role = 'EXIT'
          AND o.status = 'Filled'
          AND o.target_price IS NULL
          AND NOT EXISTS (
              SELECT 1
              FROM executions e
              WHERE e.order_id = o.order_id
          )
          AND EXISTS (
              SELECT 1
              FROM executions e_group
              JOIN orders o_group ON e_group.order_id = o_group.order_id
              WHERE o_group.account_id = o.account_id
                AND o_group.trade_group_id = o.trade_group_id
                AND o_group.strategy_name NOT IN ({in_placeholders})
          )
          AND NOT EXISTS (
              SELECT 1
              FROM orders o_entry
              WHERE o_entry.account_id = o.account_id
                AND o_entry.trade_group_id = o.trade_group_id
                AND o_entry.bracket_role = 'ENTRY'
                AND o_entry.status = 'Cancelled'
          )
    ),
    open_groups AS (
        SELECT
            account_id,
            trade_group_id,
            MAX(symbol) AS symbol,
            MAX(strategy_name) AS strategy_name,
            SUM(signed_qty) AS net_quantity
        FROM position_legs
        GROUP BY account_id, trade_group_id
        HAVING ABS(SUM(signed_qty)) >= 1e-6
    )
"""


def _build_open_positions_sql(final_select_sql: str) -> tuple[str, tuple[str, ...]]:
    """Combines the open-position CTE with a final SELECT projection."""
    query = build_in_clause_sql(
        _OPEN_POSITION_LEGS_CTE + final_select_sql,
        len(EXCLUDED_STRATEGIES),
        len(EXCLUDED_STRATEGIES),
        len(EXCLUDED_STRATEGIES),
    )
    return query, (*EXCLUDED_STRATEGIES, *EXCLUDED_STRATEGIES, *EXCLUDED_STRATEGIES)


class OrderRecord(TypedDict):
    """Structured dictionary representation of an order row."""

    order_id: int
    perm_id: NotRequired[int | None]
    parent_id: NotRequired[int | None]
    trade_group_id: str
    account_id: str
    bracket_role: NotRequired[str | None]
    symbol: str
    sec_type: NotRequired[str | None]
    exchange: NotRequired[str | None]
    action: str
    quantity: float
    order_type: str
    target_price: Decimal
    tif: NotRequired[str | None]
    strategy_name: str
    status: str
    retry_count: NotRequired[int]
    transmitted_at: NotRequired[str | None]
    display_price: NotRequired[Decimal | None]
    display_date: NotRequired[str | None]
    commission: NotRequired[Decimal | None]


class ExecutionRecord(TypedDict):
    """Structured dictionary representation of an execution row."""

    exec_id: str
    order_id: int
    price: Decimal
    qty: float
    commission: Decimal | None
    currency: NotRequired[str | None]
    executed_at: NotRequired[str | None]
    action: NotRequired[str]
    symbol: NotRequired[str]
    bracket_role: NotRequired[str]
    order_type: NotRequired[str]
    target_price: NotRequired[Decimal | None]
    strategy_name: NotRequired[str]


class SettlementRecord(TypedDict):
    """Structured dictionary representation of a settlement row."""

    account_id: str
    trade_group_id: str
    avg_entry_price: Decimal
    avg_exit_price: Decimal
    price_diff_slippage: Decimal
    total_commissions: Decimal
    net_pnl: Decimal
    settled_at: str
    executions: NotRequired[list[ExecutionRecord]]
    local_trade_id: NotRequired[str]
    symbol: NotRequired[str]
    strategy_name: NotRequired[str]
    entry_date: NotRequired[str]
    days_held: NotRequired[int]
    quantity: NotRequired[float]
    pnl_percentage: NotRequired[float]
    strategy_filter: NotRequired[str]


class ActivePositionRecord(TypedDict):
    """Structured dictionary representation of an active open position."""

    id: int
    symbol: str
    strategy: str
    entry_date: str
    days_held: int
    current_size: float
    entry_price: Decimal
    current_price: Decimal
    tws_status: str
    tws_orders: list[OrderRecord]
    unrealized_pnl: Decimal
    pnl_percentage: float
    trade_group_id: str
    strategy_filter: NotRequired[str]
    side: NotRequired[str]


class CashLedgerAggregateRow(TypedDict):
    """Structured dictionary for aggregated cash ledger transactions."""

    category: str
    is_trade_level: int
    item_count: int
    total_amount: Decimal


class AccountMetricsRecord(TypedDict):
    """Structured dictionary representation of an account_metrics row."""

    account_id: str
    net_liquidation: Decimal
    total_cash_value: Decimal
    available_funds: Decimal
    maint_margin_req: Decimal
    cushion_pct: float
    buying_power: Decimal
    updated_at: NotRequired[str | None]


def _normalize_order_row(row: sqlite3.Row) -> OrderRecord:
    """Normalizes a raw orders row converting monetary fields to Decimal."""
    record = dict(row)
    record["target_price"] = to_boundary_decimal_or_zero(record.get("target_price"))
    if "display_price" in record:
        record["display_price"] = to_boundary_decimal(record.get("display_price"))
    if "commission" in record:
        record["commission"] = to_boundary_decimal(record.get("commission"))
    return cast(OrderRecord, record)


def _normalize_execution_row(row: sqlite3.Row) -> ExecutionRecord:
    """Normalizes a raw executions row converting monetary fields to Decimal."""
    record = dict(row)
    record["price"] = to_boundary_decimal_or_zero(record.get("price"))
    record["commission"] = to_boundary_decimal(record.get("commission"))
    if "target_price" in record:
        record["target_price"] = to_boundary_decimal(record.get("target_price"))
    return cast(ExecutionRecord, record)


def _normalize_settlement_row(row: sqlite3.Row) -> SettlementRecord:
    """Normalizes a raw trades_settlement row converting monetary fields to Decimal."""
    record = dict(row)
    for field_name in (
        "avg_entry_price",
        "avg_exit_price",
        "price_diff_slippage",
        "total_commissions",
        "net_pnl",
    ):
        record[field_name] = to_boundary_decimal_or_zero(record.get(field_name))
    return cast(SettlementRecord, record)


def _normalize_account_metrics_row(row: sqlite3.Row) -> AccountMetricsRecord:
    """Normalizes a raw account_metrics row converting monetary fields to Decimal."""
    record = dict(row)
    for field_name in (
        "net_liquidation",
        "total_cash_value",
        "available_funds",
        "maint_margin_req",
        "buying_power",
    ):
        record[field_name] = to_boundary_decimal_or_zero(record.get(field_name))
    raw_cushion = record.get("cushion_pct")
    record["cushion_pct"] = float(raw_cushion) if raw_cushion is not None else 0.0
    return cast(AccountMetricsRecord, record)


class BrokerRepository(BaseRepository):
    """Handles read-only queries against the TWS trading.db database.

    All methods use synchronous SQL execution via DatabaseSession.
    Missing database files or uninitialized TWS tables degrade gracefully
    at this read-only boundary so UI views remain available without TWS.
    """

    @override
    def fetch_one(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> sqlite3.Row | None:
        """Fetches a single row, degrading gracefully if trading.db is unavailable."""
        try:
            return super().fetch_one(sql, params, connection)
        except sqlite3.OperationalError as error:
            logger.warning("Broker DB fetch_one unavailable: %s", error)
            return None

    @override
    def fetch_all(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        connection: sqlite3.Connection | None = None,
    ) -> list[sqlite3.Row]:
        """Fetches all matching rows, degrading gracefully if trading.db is unavailable."""
        try:
            return super().fetch_all(sql, params, connection)
        except sqlite3.OperationalError as error:
            logger.warning("Broker DB fetch_all unavailable: %s", error)
            return []

    def get_orders_by_status(self, status: str) -> list[OrderRecord]:
        """Retrieves orders filtered by their current lifecycle status.

        Args:
            status: The order status to filter by (e.g. 'Submitted', 'Error').

        Returns:
            list[OrderRecord]: A list of order records.
        """
        query_string = (
            "SELECT * FROM orders WHERE status = ? ORDER BY transmitted_at DESC"
        )
        rows = self.fetch_all(query_string, (status,))
        return [_normalize_order_row(row) for row in rows]

    def get_all_orders(self) -> list[OrderRecord]:
        """Retrieves all orders from the database.

        Returns:
            list[OrderRecord]: A list of all order records.
        """
        query_string = "SELECT * FROM orders ORDER BY transmitted_at DESC"
        rows = self.fetch_all(query_string)
        return [_normalize_order_row(row) for row in rows]

    def get_executions_for_order(self, order_id: int) -> list[ExecutionRecord]:
        """Retrieves TWS executions (fills/partial fills) associated with an order.

        Args:
            order_id: The TWS order identifier.

        Returns:
            list[ExecutionRecord]: A list of execution records.
        """
        query_string = (
            "SELECT * FROM executions WHERE order_id = ? ORDER BY executed_at ASC"
        )
        rows = self.fetch_all(query_string, (order_id,))
        return [_normalize_execution_row(row) for row in rows]

    def get_executions_for_trade_group(
        self, trade_group_identifier: str
    ) -> list[ExecutionRecord]:
        """Retrieves executions associated with a trade group.

        Args:
            trade_group_identifier: The trade group identifier (e.g., '768_TurnoverTiming_0.5_TSLA').

        Returns:
            list[ExecutionRecord]: A list of execution records with order details.
        """
        where_filter, query_params = _build_trade_group_filter(trade_group_identifier)
        query_string = f"""
            SELECT e.*, o.strategy_name, o.action, o.symbol, o.bracket_role, o.order_type, o.target_price
            FROM executions e
            JOIN orders o ON e.order_id = o.order_id
            WHERE {where_filter}
            ORDER BY e.executed_at ASC
        """  # nosec B608
        rows = self.fetch_all(query_string, query_params)
        return [_normalize_execution_row(row) for row in rows]

    def get_executions_for_trade_groups(
        self, trade_group_identifiers: Sequence[str]
    ) -> dict[str, list[ExecutionRecord]]:
        """Batch-retrieves executions grouped by trade_group_id in a single query.

        Args:
            trade_group_identifiers: Sequence of trade group identifiers.

        Returns:
            dict[str, list[ExecutionRecord]]: Mapping from trade_group_id to executions.
        """
        unique_identifiers = [
            identifier
            for identifier in dict.fromkeys(trade_group_identifiers)
            if identifier
        ]
        if not unique_identifiers:
            return {}

        query_string = build_in_clause_sql(
            """
            SELECT e.*, o.trade_group_id, o.strategy_name, o.action, o.symbol,
                   o.bracket_role, o.order_type, o.target_price
            FROM executions e
            JOIN orders o ON e.order_id = o.order_id
            WHERE o.trade_group_id IN ({in_placeholders})
            ORDER BY e.executed_at ASC
            """,
            len(unique_identifiers),
        )
        rows = self.fetch_all(query_string, tuple(unique_identifiers))
        grouped: dict[str, list[ExecutionRecord]] = {
            identifier: [] for identifier in unique_identifiers
        }
        for row in rows:
            normalized = _normalize_execution_row(row)
            group_key = str(row["trade_group_id"] or "")
            if group_key in grouped:
                grouped[group_key].append(normalized)
        return grouped

    def get_latest_strategy_for_symbols(self, symbols: Sequence[str]) -> dict[str, str]:
        """Batch-resolves the most recent non-excluded strategy_name per symbol.

        Args:
            symbols: Sequence of equity/futures symbols.

        Returns:
            dict[str, str]: Mapping from symbol to latest strategy_name.
        """
        unique_symbols = [symbol for symbol in dict.fromkeys(symbols) if symbol]
        if not unique_symbols:
            return {}

        query_string = build_in_clause_sql(
            """
            SELECT o.symbol, o.strategy_name
            FROM executions e
            JOIN orders o ON e.order_id = o.order_id
            WHERE o.symbol IN ({in_placeholders})
              AND o.strategy_name NOT IN ({in_placeholders})
            ORDER BY e.executed_at DESC
            """,
            len(unique_symbols),
            len(EXCLUDED_STRATEGIES),
        )
        params = (*unique_symbols, *EXCLUDED_STRATEGIES)
        rows = self.fetch_all(query_string, params)
        latest_by_symbol: dict[str, str] = {}
        for row in rows:
            symbol_key = str(row["symbol"])
            if symbol_key not in latest_by_symbol and row["strategy_name"]:
                latest_by_symbol[symbol_key] = str(row["strategy_name"])
        return latest_by_symbol

    def get_settlements(self) -> list[SettlementRecord]:
        """Retrieves closed trade settlements.

        Returns:
            list[SettlementRecord]: A list of settlement records.
        """
        query_string = "SELECT * FROM trades_settlement ORDER BY settled_at DESC"
        rows = self.fetch_all(query_string)
        return [_normalize_settlement_row(row) for row in rows]

    def get_net_positions_by_symbol(self) -> dict[str, float]:
        """Calculates current net open execution quantities grouped by symbol.

        Aggregates unsettled, non-cancelled trade groups (including pending
        Flex-sync exits) per ``(account_id, trade_group_id)`` first, then sums
        open group quantities per symbol. Ignores manual strategies
        ``SplitTarget`` and ``HoldTarget``.

        Returns:
            dict[str, float]: Mapping of symbol to net open position quantity.
        """
        query_string, params = _build_open_positions_sql(
            """
            SELECT
                symbol,
                SUM(net_quantity) AS net_quantity
            FROM open_groups
            GROUP BY symbol
            HAVING ABS(SUM(net_quantity)) >= 1e-6
            """
        )
        rows = self.fetch_all(query_string, params)
        return {
            str(row["symbol"]): float(row["net_quantity"])
            for row in rows
            if row["symbol"]
        }

    def get_orders_by_local_trade_id(self, local_trade_id: int) -> list[OrderRecord]:
        """Retrieves orders from trading.db matching a local trade ID prefix.

        Args:
            local_trade_id: The local trade database ID.

        Returns:
            list[OrderRecord]: List of matching order records.
        """
        prefix = f"{local_trade_id}_"
        query_string = "SELECT * FROM orders WHERE substr(trade_group_id, 1, ?) = ?"
        rows = self.fetch_all(query_string, (len(prefix), prefix))
        return [_normalize_order_row(row) for row in rows]

    def get_active_positions(self) -> list[ActivePositionRecord]:
        """Retrieves active open positions from trading.db per trade group.

        Excludes settled trade groups (``trades_settlement``), orphaned exits
        whose ``ENTRY`` order was cancelled, and accounts for pending Flex-sync
        exits (``EXIT``, ``Filled``, ``target_price IS NULL`` without executions).

        Returns:
            list[ActivePositionRecord]: Active positions list.
        """
        active_groups_query, params = _build_open_positions_sql(
            """
            SELECT
                account_id,
                trade_group_id,
                symbol,
                strategy_name,
                net_quantity
            FROM open_groups
            """
        )
        active_group_rows = [
            dict(row) for row in self.fetch_all(active_groups_query, params)
        ]
        active_positions: list[ActivePositionRecord] = []

        for group_row in active_group_rows:
            trade_group_id = str(group_row["trade_group_id"])
            symbol = str(group_row["symbol"])
            net_quantity = float(group_row["net_quantity"])
            strategy_name = str(group_row["strategy_name"])

            trade_group_executions = self.get_executions_for_trade_group(trade_group_id)
            entry_action = "SELL" if net_quantity < 0.0 else "BUY"
            avg_entry_price = self._calculate_average_entry_price(
                trade_group_executions, entry_action=entry_action
            )
            latest_entry = self._resolve_latest_entry_execution(
                trade_group_executions, entry_action=entry_action
            )
            current_price = self._resolve_latest_price_fallback(
                symbol, trade_group_executions
            )

            tws_status, tws_orders = self._determine_tws_status(trade_group_id)

            parts = trade_group_id.split("_")
            local_id = int(parts[0]) if parts and parts[0].isdigit() else 0

            executed_at = latest_entry.get("executed_at") if latest_entry else None
            latest_execution_date = executed_at[:10] if executed_at is not None else "-"

            position_record: ActivePositionRecord = {
                "id": local_id,
                "symbol": symbol,
                "strategy": strategy_name,
                "entry_date": latest_execution_date,
                "days_held": 0,
                "current_size": net_quantity,
                "entry_price": avg_entry_price,
                "current_price": current_price,
                "tws_status": tws_status,
                "tws_orders": tws_orders,
                "unrealized_pnl": Decimal("0"),
                "pnl_percentage": 0.0,
                "trade_group_id": trade_group_id,
                "side": "SHORT" if net_quantity < 0.0 else "LONG",
            }
            active_positions.append(position_record)

        return active_positions

    def _calculate_average_entry_price(
        self,
        executions: list[ExecutionRecord],
        *,
        entry_action: str = "BUY",
    ) -> Decimal:
        """Calculates volumetric average entry price (VWAP) for long or short entries."""
        entry_executions = [
            execution
            for execution in executions
            if str(execution.get("bracket_role") or "").upper() == "ENTRY"
        ]
        if not entry_executions:
            entry_executions = [
                execution
                for execution in executions
                if execution.get("action") == entry_action
            ]
        total_entry_quantity = sum(
            (Decimal(str(execution["qty"])) for execution in entry_executions),
            Decimal("0"),
        )
        if total_entry_quantity <= Decimal("0"):
            return Decimal("0")
        total_entry_cost = sum(
            (
                Decimal(str(execution["qty"]))
                * to_boundary_decimal_or_zero(execution["price"])
                for execution in entry_executions
            ),
            Decimal("0"),
        )
        return total_entry_cost / total_entry_quantity

    def _resolve_latest_entry_execution(
        self,
        executions: list[ExecutionRecord],
        *,
        entry_action: str = "BUY",
    ) -> ExecutionRecord | None:
        """Determines the latest entry execution (BUY for long, SELL for short) or fallback."""
        entry_executions = [
            execution
            for execution in executions
            if str(execution.get("bracket_role") or "").upper() == "ENTRY"
        ]
        if not entry_executions:
            entry_executions = [
                execution
                for execution in executions
                if execution.get("action") == entry_action
            ]
        if entry_executions:
            return entry_executions[-1]
        return executions[-1] if executions else None

    def _resolve_latest_price_fallback(
        self, symbol: str, executions: list[ExecutionRecord]
    ) -> Decimal:
        """Queries the absolute latest execution price for the symbol safely."""
        fallback_price_query = """
            SELECT e.price FROM executions e
            JOIN orders o ON e.order_id = o.order_id
            WHERE o.symbol = ? AND e.price IS NOT NULL
            ORDER BY e.executed_at DESC LIMIT 1
        """
        fallback_price_row = self.fetch_one(fallback_price_query, (symbol,))
        if fallback_price_row and fallback_price_row["price"] is not None:
            return to_boundary_decimal_or_zero(fallback_price_row["price"])

        if executions:
            latest_price = executions[-1].get("price")
            if latest_price is not None:
                return to_boundary_decimal_or_zero(latest_price)

        return Decimal("0")

    def _determine_tws_status(
        self, trade_group_id: str
    ) -> tuple[str, list[OrderRecord]]:
        """Resolves TWS state and loads associated orders strictly for a trade group."""
        where_filter, query_params = _build_trade_group_filter(trade_group_id)
        orders_query = f"""
            SELECT o.*,
                   COALESCE(MAX(e.price), NULLIF(o.target_price, 0)) AS display_price,
                   COALESCE(MAX(e.executed_at), o.transmitted_at) AS display_date,
                   SUM(e.commission) AS commission
            FROM orders o
            LEFT JOIN executions e ON e.order_id = o.order_id
            WHERE {where_filter}
            GROUP BY o.order_id
            ORDER BY COALESCE(MAX(e.executed_at), o.transmitted_at) ASC
        """  # nosec B608
        tws_orders = [
            _normalize_order_row(row)
            for row in self.fetch_all(orders_query, query_params)
        ]
        tws_status = "Filled"

        if tws_orders:
            order_statuses = [order.get("status") for order in tws_orders]
            if "Error" in order_statuses:
                tws_status = "Error"
            elif "Submitted" in order_statuses:
                tws_status = "Submitted"
            elif "PreSubmitted" in order_statuses:
                tws_status = "PreSubmitted"

        return tws_status, tws_orders

    def get_cash_ledger_aggregates(self) -> list[CashLedgerAggregateRow]:
        """Aggregates settled cash ledger transactions by category and trade attribution.

        Filters out external capital flows (deposits/transfers) to ensure only actual
        trading and operating costs/yields are aggregated. Summation is performed in
        exact Python Decimal arithmetic rather than SQLite REAL to prevent binary
        floating-point drift.

        Returns:
            list[CashLedgerAggregateRow]: Aggregated ledger transaction summaries.
        """
        query_string = """
            SELECT
                category,
                CASE
                    WHEN (trade_group_id IS NOT NULL AND trade_group_id != '')
                         OR (symbol IS NOT NULL AND symbol != '') THEN 1
                    ELSE 0
                END AS is_trade_level,
                amount_in_base
            FROM cash_ledger
            WHERE status = 'SETTLED'
              AND description NOT LIKE '%CASH RECEIPTS%'
              AND description NOT LIKE '%FUND TRANSFER%'
              AND description NOT LIKE '%DEPOSIT%'
              AND description NOT LIKE '%WITHDRAWAL%'
        """
        rows = self.fetch_all(query_string)
        grouped: dict[tuple[int, str], tuple[int, Decimal]] = {}
        for row in rows:
            category = str(row["category"])
            is_trade_level = int(row["is_trade_level"])
            amount = to_boundary_decimal_or_zero(row["amount_in_base"])
            key = (is_trade_level, category)
            prev_count, prev_total = grouped.get(key, (0, Decimal("0")))
            grouped[key] = (prev_count + 1, prev_total + amount)

        return [
            CashLedgerAggregateRow(
                category=category,
                is_trade_level=is_trade_level,
                item_count=item_count,
                total_amount=total_amount,
            )
            for (is_trade_level, category), (item_count, total_amount) in sorted(
                grouped.items()
            )
        ]

    def get_account_metrics(self) -> AccountMetricsRecord | None:
        """Retrieves the latest IBKR account metrics from the account_metrics table.

        Returns:
            AccountMetricsRecord | None: The latest metrics record, or None if unavailable.
        """
        query_string = (
            "SELECT account_id, net_liquidation, total_cash_value, available_funds, "
            "maint_margin_req, cushion_pct, buying_power, updated_at "
            "FROM account_metrics ORDER BY updated_at DESC LIMIT 1"
        )
        try:
            row = self.fetch_one(query_string)
            if row is None:
                return None
            return _normalize_account_metrics_row(row)
        except Exception:
            logger.warning(
                "Failed to fetch account metrics from trading.db", exc_info=True
            )
            return None


def _build_trade_group_filter(
    trade_group_identifier: str,
) -> tuple[str, tuple[object, ...]]:
    """Builds a parameterized SQL WHERE fragment and params for trade group matching.

    Matches exact trade_group_id or prefix '{trade_id}_' if identifier starts with digits.
    """
    parts = trade_group_identifier.split("_")
    if parts and parts[0].isdigit():
        prefix = f"{parts[0]}_"
        return (
            "(o.trade_group_id = ? OR substr(o.trade_group_id, 1, ?) = ?)",
            (trade_group_identifier, len(prefix), prefix),
        )
    return ("o.trade_group_id = ?", (trade_group_identifier,))
