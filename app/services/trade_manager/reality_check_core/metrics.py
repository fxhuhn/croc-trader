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
    coerce_int,
    quantize_money,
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
        net_pnl_bt=quantize_money(net_pnl_backtest),
        net_pnl_broker=quantize_money(net_pnl_broker),
        total_commissions=quantize_money(total_commissions),
        avg_entry_slippage=quantize_money(average_entry),
        avg_exit_slippage=quantize_money(average_exit),
        pnl_delta=quantize_money(pnl_delta),
        total_secondary_pnl=quantize_money(total_secondary_pnl),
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
        count = coerce_int(row.get("item_count", 0))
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
                amount=quantize_money(commissions_amount),
                currency=commissions_currency,
            )
        )
    items.extend(
        [
            CashLedgerCategorySummary(
                category="DIVIDENDS",
                label="Netto-Dividenden",
                count=totals.trade_div_count,
                amount=quantize_money(totals.trade_div_amount),
                currency="€",
            ),
            CashLedgerCategorySummary(
                category="BORROW_FEES",
                label="Leihgebühren (Short)",
                count=totals.trade_borrow_count,
                amount=quantize_money(totals.trade_borrow_amount),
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
            amount=quantize_money(totals.account_margin_amount),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="MARKET_DATA",
            label="Marktdaten & Abos",
            count=totals.account_market_data_count,
            amount=quantize_money(totals.account_market_data_amount),
            currency="€",
        ),
        CashLedgerCategorySummary(
            category="CREDIT_INTEREST",
            label="Guthabenzins & SYEP",
            count=totals.account_credit_count,
            amount=quantize_money(totals.account_credit_amount),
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
        quantize_money(resolved_comm_amount + trade_secondary)
        if resolved_comm_currency == "€"
        else quantize_money(trade_secondary)
    )
    total_account_amount = quantize_money(
        totals.account_margin_amount
        + totals.account_market_data_amount
        + totals.account_credit_amount
    )
    total_secondary = quantize_money(trade_secondary + total_account_amount)
    total_all_in = (
        quantize_money(total_secondary + resolved_comm_amount)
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
        delta = quantize_money(cumulative_broker - cumulative_backtest)

        points.append(
            EquityPoint(
                date=record.date,
                trade_id=record.trade_id,
                symbol=record.symbol,
                cumulative_pnl_bt=float(quantize_money(cumulative_backtest)),
                cumulative_pnl_broker=float(quantize_money(cumulative_broker)),
                pnl_delta=float(delta),
            )
        )

    return points
