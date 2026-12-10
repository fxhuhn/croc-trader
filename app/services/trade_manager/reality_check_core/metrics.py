"""Pure Functional Core aggregation logic for Reality Check KPIs, cost breakdowns, and equity curves."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from .models import (
    BrokerCostBreakdown,
    CashLedgerCategorySummary,
    EquityPoint,
    HistoryRealityCheck,
    PositionRealityCheck,
    RealityCheckSummary,
    RecordMapping,
    to_decimal,
)

TRADE_COMMISSION_CATEGORIES: frozenset[str] = frozenset(
    {"COMMISSION", "EXCHANGE_FEE", "CLEARING_FEE", "REGULATORY_FEE"}
)
TRADE_DIVIDEND_CATEGORIES: frozenset[str] = frozenset(
    {"DIVIDEND", "WITHHOLDING_TAX", "PAYMENT_IN_LIEU"}
)
TRADE_BORROW_CATEGORIES: frozenset[str] = frozenset({"BORROW_FEE"})

ACCOUNT_MARGIN_CATEGORIES: frozenset[str] = frozenset({"INTEREST_DEBIT"})
ACCOUNT_MARKET_DATA_CATEGORIES: frozenset[str] = frozenset({"MARKET_DATA"})
ACCOUNT_CREDIT_INTEREST_CATEGORIES: frozenset[str] = frozenset(
    {"INTEREST_CREDIT", "SYEP_INCOME", "WITHHOLDING_TAX"}
)


def _coerce_int(value: object, default: int = 0) -> int:
    """Safely converts an arbitrary scalar object to int."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(float(str(value)))
    except (ValueError, TypeError):
        return default


def compute_reality_check_summary(
    positions: Sequence[PositionRealityCheck],
    history: Sequence[HistoryRealityCheck],
    total_secondary_pnl: Decimal = Decimal("0.00"),
) -> RealityCheckSummary:
    """Computes aggregate reality check KPIs over matched positions and history."""
    open_count = len(positions)
    closed_count = len(history)
    matched_count = open_count + closed_count

    net_pnl_backtest = Decimal("0.00")
    net_pnl_broker = Decimal("0.00")
    total_commissions = Decimal("0.00")
    entry_slippage_sum = Decimal("0.00")
    exit_slippage_sum = Decimal("0.00")

    for record in history:
        net_pnl_backtest += record.net_pnl_bt
        net_pnl_broker += record.net_pnl_broker
        total_commissions += record.commissions
        entry_slippage_sum += record.entry_slippage
        exit_slippage_sum += record.exit_slippage

    if closed_count > 0:
        closed_count_decimal = Decimal(str(closed_count))
        average_entry = entry_slippage_sum / closed_count_decimal
        average_exit = exit_slippage_sum / closed_count_decimal
    else:
        average_entry = Decimal("0.00")
        average_exit = Decimal("0.00")

    pnl_delta = net_pnl_broker - net_pnl_backtest

    return RealityCheckSummary(
        matched_count=matched_count,
        open_matched_count=open_count,
        closed_matched_count=closed_count,
        net_pnl_bt=net_pnl_backtest.quantize(Decimal("0.01")),
        net_pnl_broker=net_pnl_broker.quantize(Decimal("0.01")),
        total_commissions=total_commissions.quantize(Decimal("0.01")),
        avg_entry_slippage=average_entry.quantize(Decimal("0.01")),
        avg_exit_slippage=average_exit.quantize(Decimal("0.01")),
        pnl_delta=pnl_delta.quantize(Decimal("0.01")),
        total_secondary_pnl=total_secondary_pnl.quantize(Decimal("0.01")),
    )


@dataclass
class _LedgerCategoryTotals:
    """Internal accumulator for cash ledger category aggregates."""

    trade_comm_count: int = 0
    trade_comm_amount: Decimal = Decimal("0.00")
    trade_div_count: int = 0
    trade_div_amount: Decimal = Decimal("0.00")
    trade_borrow_count: int = 0
    trade_borrow_amount: Decimal = Decimal("0.00")
    account_margin_count: int = 0
    account_margin_amount: Decimal = Decimal("0.00")
    account_market_data_count: int = 0
    account_market_data_amount: Decimal = Decimal("0.00")
    account_credit_count: int = 0
    account_credit_amount: Decimal = Decimal("0.00")


def _aggregate_ledger_rows(
    rows: Sequence[RecordMapping],
) -> _LedgerCategoryTotals:
    """Aggregates raw cash ledger mapping rows into categorized totals."""
    totals = _LedgerCategoryTotals()
    for row in rows:
        category = str(row.get("category", "")).upper()
        is_trade_level = bool(row.get("is_trade_level", 0))
        count = _coerce_int(row.get("item_count", 0))
        amount = to_decimal(row.get("total_amount", 0.0))

        if is_trade_level:
            if category in TRADE_COMMISSION_CATEGORIES:
                totals.trade_comm_count += count
                totals.trade_comm_amount += amount
            elif category in TRADE_DIVIDEND_CATEGORIES:
                totals.trade_div_count += count
                totals.trade_div_amount += amount
            elif category in TRADE_BORROW_CATEGORIES:
                totals.trade_borrow_count += count
                totals.trade_borrow_amount += amount
        elif category in ACCOUNT_MARGIN_CATEGORIES:
            totals.account_margin_count += count
            totals.account_margin_amount += amount
        elif category in ACCOUNT_MARKET_DATA_CATEGORIES:
            totals.account_market_data_count += count
            totals.account_market_data_amount += amount
        elif category in ACCOUNT_CREDIT_INTEREST_CATEGORIES:
            totals.account_credit_count += count
            totals.account_credit_amount += amount
    return totals


def _build_trade_cost_items(
    totals: _LedgerCategoryTotals,
    commissions_count: int,
    commissions_amount: Decimal,
    commissions_currency: str,
) -> list[CashLedgerCategorySummary]:
    """Builds categorized trade-level cost summary rows."""
    items: list[CashLedgerCategorySummary] = []
    if commissions_count > 0 or commissions_amount != Decimal("0.00"):
        items.append(
            CashLedgerCategorySummary(
                category="COMMISSIONS",
                label="Kommissionen & Fees",
                count=commissions_count,
                amount=commissions_amount.quantize(Decimal("0.01")),
                currency=commissions_currency,
            )
        )
    items.extend(
        [
            CashLedgerCategorySummary(
                category="DIVIDENDS",
                label="Netto-Dividenden",
                count=totals.trade_div_count,
                amount=totals.trade_div_amount.quantize(Decimal("0.01")),
                currency="€",
            ),
            CashLedgerCategorySummary(
                category="BORROW_FEES",
                label="Leihgebühren (Short)",
                count=totals.trade_borrow_count,
                amount=totals.trade_borrow_amount.quantize(Decimal("0.01")),
                currency="€",
            ),
        ]
    )
    return items


def _build_account_cost_items(
    totals: _LedgerCategoryTotals,
) -> list[CashLedgerCategorySummary]:
    """Builds categorized account-level cost/yield summary rows."""
    return [
        CashLedgerCategorySummary(
            category="MARGIN_INTEREST",
            label="Margin-Sollzinsen",
            count=totals.account_margin_count,
            amount=totals.account_margin_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="MARKET_DATA",
            label="Marktdaten & Abos",
            count=totals.account_market_data_count,
            amount=totals.account_market_data_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="CREDIT_INTEREST",
            label="Guthabenzins & SYEP",
            count=totals.account_credit_count,
            amount=totals.account_credit_amount.quantize(Decimal("0.01")),
            currency="€",
        ),
    ]


def compute_broker_cost_breakdown(
    rows: Sequence[RecordMapping],
    commissions_amount: Decimal = Decimal("0.00"),
    commissions_count: int = 0,
    commissions_currency: str = "$",
) -> BrokerCostBreakdown:
    """Computes structured cost/yield breakdowns from aggregated cash ledger records."""
    totals = _aggregate_ledger_rows(rows)
    resolved_comm_count = totals.trade_comm_count
    resolved_comm_amount = totals.trade_comm_amount
    resolved_comm_currency = "€"

    if resolved_comm_count == 0 and (
        commissions_count > 0 or commissions_amount != Decimal("0.00")
    ):
        resolved_comm_count = commissions_count
        resolved_comm_amount = -abs(commissions_amount)
        resolved_comm_currency = commissions_currency

    trade_items = _build_trade_cost_items(
        totals, resolved_comm_count, resolved_comm_amount, resolved_comm_currency
    )
    account_items = _build_account_cost_items(totals)

    trade_secondary = totals.trade_div_amount + totals.trade_borrow_amount
    total_trade_amount = (
        (resolved_comm_amount + trade_secondary).quantize(Decimal("0.01"))
        if resolved_comm_currency == "€"
        else trade_secondary.quantize(Decimal("0.01"))
    )
    total_account_amount = (
        totals.account_margin_amount
        + totals.account_market_data_amount
        + totals.account_credit_amount
    ).quantize(Decimal("0.01"))
    total_secondary = (trade_secondary + total_account_amount).quantize(Decimal("0.01"))
    total_all_in = (
        (total_secondary + resolved_comm_amount).quantize(Decimal("0.01"))
        if resolved_comm_currency == "€"
        else total_secondary
    )

    return BrokerCostBreakdown(
        trade_items=trade_items,
        account_items=account_items,
        total_trade_amount=total_trade_amount,
        total_trade_count=resolved_comm_count
        + totals.trade_div_count
        + totals.trade_borrow_count,
        total_account_amount=total_account_amount,
        total_account_count=totals.account_margin_count
        + totals.account_market_data_count
        + totals.account_credit_count,
        total_secondary_pnl=total_secondary,
        total_all_in_costs=total_all_in,
    )


def compute_dual_equity_curve(
    history: Sequence[HistoryRealityCheck],
) -> list[EquityPoint]:
    """Generates chronological data points for the cumulative dual-equity curve."""
    if not history:
        return []

    chronological = sorted(history, key=lambda record: record.date)

    cumulative_backtest = Decimal("0.00")
    cumulative_broker = Decimal("0.00")
    points: list[EquityPoint] = []

    for record in chronological:
        cumulative_backtest += record.net_pnl_bt
        cumulative_broker += record.net_pnl_broker
        delta = (cumulative_broker - cumulative_backtest).quantize(Decimal("0.01"))

        points.append(
            EquityPoint(
                date=record.date,
                trade_id=record.trade_id,
                symbol=record.symbol,
                cumulative_pnl_bt=float(cumulative_backtest.quantize(Decimal("0.01"))),
                cumulative_pnl_broker=float(
                    cumulative_broker.quantize(Decimal("0.01"))
                ),
                pnl_delta=float(delta),
            )
        )

    return points
