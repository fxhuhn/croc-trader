"""Tier-2 Hypothesis property-based hardening suite for TradeManager core modules.

Covers mathematical and financial invariants outside strategy-specific playbooks:
1. reality_check.py: currency isolation, adverse slippage monotonicity, equity conservation.
2. broker_view.py: long/short valuation symmetry and futures margin invariants.
3. order_export.py: Decimal price formatting bounds, unpriced order rules, idempotent CSV export.
4. strategies/abstract.py: exact Decimal floor position-sizing conservation.
"""

import csv
import hashlib
import tempfile
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.const import Strategies
from app.models import Order, OrderLeg
from app.services.trade_manager.broker_view import _compute_position_valuation
from app.services.trade_manager.order_export import (
    _format_order_price,
    write_csv_orders_file,
)
from app.services.trade_manager.reality_check import (
    HistoryRealityCheck,
    compute_broker_cost_breakdown,
    compute_dual_equity_curve,
    match_closed_history,
)
from app.services.trade_manager.strategies.abstract import (
    calculate_budget_position_quantity,
)
from app.services.trade_manager.view_models import FUTURES_INSTRUMENT_SPECS

_MONEY_DECIMALS = st.decimals(
    min_value=Decimal("0.01"),
    max_value=Decimal("100000.00"),
    places=2,
    allow_nan=False,
    allow_infinity=False,
)

_PRICE_DECIMALS = st.decimals(
    min_value=Decimal("1.00"),
    max_value=Decimal("5000.00"),
    places=2,
    allow_nan=False,
    allow_infinity=False,
)


@pytest.mark.tier2
@given(
    dividend=st.decimals(
        min_value=Decimal("-5000.00"),
        max_value=Decimal("5000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    borrow=st.decimals(
        min_value=Decimal("-1000.00"),
        max_value=Decimal("0.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    commission=_MONEY_DECIMALS,
    currency=st.sampled_from(["$", "€", "GBP"]),
)
@settings(max_examples=80, deadline=None)
def test_hypothesis_cost_breakdown_currency_isolation(
    dividend: Decimal,
    borrow: Decimal,
    commission: Decimal,
    currency: str,
) -> None:
    """Non-EUR commissions must never be mixed into EUR total_all_in_costs or total_trade_amount."""
    rows = [
        {
            "category": "DIVIDEND",
            "is_trade_level": 1,
            "item_count": 1,
            "total_amount": float(dividend),
        },
        {
            "category": "BORROW_FEE",
            "is_trade_level": 1,
            "item_count": 1,
            "total_amount": float(borrow),
        },
    ]

    breakdown = compute_broker_cost_breakdown(
        rows,
        commissions_amount=commission,
        commissions_count=1,
        commissions_currency=currency,
    )

    if currency != "€":
        assert breakdown.total_all_in_costs == breakdown.total_secondary_pnl
        assert breakdown.total_trade_amount == breakdown.total_secondary_pnl
    else:
        expected_all_in = (breakdown.total_secondary_pnl - abs(commission)).quantize(
            Decimal("0.01")
        )
        assert breakdown.total_all_in_costs == expected_all_in


@pytest.mark.tier2
@given(
    entry_bt=_PRICE_DECIMALS,
    exit_bt=_PRICE_DECIMALS,
    entry_worsening=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("50.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    exit_worsening=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("50.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    quantity=st.integers(min_value=1, max_value=500),
)
@settings(max_examples=80, deadline=None)
def test_hypothesis_history_slippage_monotonicity(
    entry_bt: Decimal,
    exit_bt: Decimal,
    entry_worsening: Decimal,
    exit_worsening: Decimal,
    quantity: int,
) -> None:
    """Worsening entry (+delta) or exit (-delta) must strictly increase adverse total_slippage."""
    signals_closed = [
        {
            "id": 10,
            "symbol": "AAPL",
            "strategy": Strategies.DipBuyer.value,
            "initial_size": quantity,
            "entry_price": float(entry_bt),
            "exit_price": float(exit_bt),
            "realized_pnl": 0.0,
            "exit_date": "2026-09-10",
        }
    ]
    base_settlement = [
        {
            "trade_group_id": "10_DipBuyer_AAPL",
            "symbol": "AAPL",
            "quantity": quantity,
            "avg_entry_price": float(entry_bt),
            "avg_exit_price": float(exit_bt),
            "net_pnl": 0.0,
            "total_commissions": 0.0,
            "settled_at": "2026-09-10",
            "executions": [],
        }
    ]
    worse_settlement = [
        {
            **base_settlement[0],
            "avg_entry_price": float(entry_bt + entry_worsening),
            "avg_exit_price": float(exit_bt - exit_worsening),
        }
    ]

    base_result = match_closed_history(signals_closed, base_settlement)
    worse_result = match_closed_history(signals_closed, worse_settlement)

    assert base_result[0].total_slippage == Decimal("0.00")
    assert worse_result[0].total_slippage > Decimal("0.00")
    expected_slippage = (
        (entry_worsening + exit_worsening) * Decimal(str(quantity))
    ).quantize(Decimal("0.01"))
    assert worse_result[0].total_slippage == expected_slippage


@pytest.mark.tier2
@given(
    trade_pnls=st.lists(
        st.tuples(
            st.decimals(
                min_value=Decimal("-5000.00"),
                max_value=Decimal("5000.00"),
                places=2,
                allow_nan=False,
                allow_infinity=False,
            ),
            st.decimals(
                min_value=Decimal("-5000.00"),
                max_value=Decimal("5000.00"),
                places=2,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        min_size=1,
        max_size=20,
    )
)
@settings(max_examples=60, deadline=None)
def test_hypothesis_dual_equity_curve_conservation(
    trade_pnls: list[tuple[Decimal, Decimal]],
) -> None:
    """Every point in the dual equity curve must preserve broker - backtest == delta exactly."""
    history = [
        HistoryRealityCheck(
            trade_id=index + 1,
            symbol="SPY",
            strategy=Strategies.DipBuyer.value,
            date=f"2026-09-{(index % 28) + 1:02d}",
            quantity_bt=10.0,
            quantity_broker=10.0,
            unit_label_bt="Stk",
            unit_label_broker="Stk",
            entry_price_bt=Decimal("100.00"),
            entry_price_broker=Decimal("100.00"),
            exit_price_bt=Decimal("105.00"),
            exit_price_broker=Decimal("105.00"),
            entry_slippage=Decimal("0.00"),
            exit_slippage=Decimal("0.00"),
            total_slippage=Decimal("0.00"),
            net_pnl_bt=pnl_bt,
            net_pnl_broker=pnl_broker,
            commissions=Decimal("1.00"),
            endpreis_delta=pnl_broker - pnl_bt,
            trade_group_id=f"{index + 1}_DipBuyer_SPY",
            strategy_filter="DipBuyer",
        )
        for index, (pnl_bt, pnl_broker) in enumerate(trade_pnls)
    ]

    points = compute_dual_equity_curve(history)
    assert len(points) == len(history)
    assert [point.date for point in points] == sorted(point.date for point in points)

    for point in points:
        expected_delta = round(point.cumulative_pnl_broker - point.cumulative_pnl_bt, 2)
        assert point.pnl_delta == pytest.approx(expected_delta, abs=1e-9)


@pytest.mark.tier2
@given(
    entry_price=_PRICE_DECIMALS,
    current_price=_PRICE_DECIMALS,
    size=st.integers(min_value=1, max_value=1000),
)
@settings(max_examples=80, deadline=None)
def test_hypothesis_equity_valuation_long_short_symmetry(
    entry_price: Decimal,
    current_price: Decimal,
    size: int,
) -> None:
    """Short equity valuation must mirror long equity PnL and percentage with inverted sign."""
    long_val = _compute_position_valuation(
        "AAPL", "DipBuyer", Decimal(size), entry_price, current_price
    )
    short_val = _compute_position_valuation(
        "AAPL", "DipBuyer", Decimal(-size), entry_price, current_price
    )

    assert not long_val.is_derivative
    assert not short_val.is_derivative
    assert short_val.unrealized_pnl == -long_val.unrealized_pnl
    assert short_val.pnl_percentage == pytest.approx(-long_val.pnl_percentage, abs=1e-9)
    if current_price < entry_price:
        assert short_val.pnl_percentage > 0.0


@pytest.mark.tier2
@given(
    symbol=st.sampled_from(list(FUTURES_INSTRUMENT_SPECS.keys())),
    contracts=st.integers(min_value=1, max_value=20),
    is_short=st.booleans(),
    entry_price=_PRICE_DECIMALS,
    current_price=_PRICE_DECIMALS,
)
@settings(max_examples=60, deadline=None)
def test_hypothesis_futures_valuation_margin_invariants(
    symbol: str,
    contracts: int,
    is_short: bool,
    entry_price: Decimal,
    current_price: Decimal,
) -> None:
    """Futures valuation must always report positive margin invested and use short margin when short."""
    signed_size = Decimal(-contracts if is_short else contracts)
    spec = FUTURES_INSTRUMENT_SPECS[symbol]
    valuation = _compute_position_valuation(
        symbol, "TGIM", signed_size, entry_price, current_price
    )

    expected_margin = spec.initial_margin_short if is_short else spec.initial_margin
    assert valuation.is_derivative is True
    assert valuation.invested == Decimal(contracts) * expected_margin
    assert valuation.invested > Decimal("0.00")


@pytest.mark.tier2
@given(
    price=st.decimals(
        min_value=Decimal("0.0001"),
        max_value=Decimal("99999.9999"),
        allow_nan=False,
        allow_infinity=False,
    )
)
@settings(max_examples=100, deadline=None)
def test_hypothesis_format_order_price_bounds(price: Decimal) -> None:
    """Formatted CSV order prices must be canonical decimals with 2..4 fractional digits."""
    formatted = _format_order_price(price)
    assert "e" not in formatted.lower()
    integer_part, separator, fractional_part = formatted.partition(".")
    assert separator == "."
    assert integer_part.isdigit()
    assert 2 <= len(fractional_part) <= 4


@pytest.mark.tier2
@given(
    order_type=st.sampled_from(["MKT", "MOC", "LMT", "STP", "LOC"]),
    price=_PRICE_DECIMALS,
    quantity=st.integers(min_value=1, max_value=500),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_csv_export_unpriced_and_idempotent(
    order_type: str,
    price: Decimal,
    quantity: int,
) -> None:
    """CSV export must leave target_price blank for MKT/MOC and remain byte-identical on rerun."""
    order = Order(
        id="AAPL_dip_buyer_Entry",
        symbol="AAPL",
        quantity=quantity,
        mode="Entry",
        entry=OrderLeg(
            action="BUY",
            type=order_type,  # type: ignore[arg-type]
            price=price,
            quantity=quantity,
            time_in_force="OPG" if order_type == "MKT" else "DAY",
        ),
        exits=[],
    )
    trade: dict[str, object] = {"id": 99, "strategy": Strategies.DipBuyer.value}

    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir)
        first_path = write_csv_orders_file(
            [(trade, order)],
            "2026-09-10",
            "DU123456",
            lambda _: Strategies.DipBuyer,
            output_directory=output_dir,
        )
        assert first_path is not None
        first_hash = hashlib.sha256(first_path.read_bytes()).hexdigest()

        with first_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        if order_type in {"MKT", "MOC"}:
            assert rows[0]["target_price"] == ""
        else:
            assert rows[0]["target_price"] == _format_order_price(price)

        second_path = write_csv_orders_file(
            [(trade, order)],
            "2026-09-10",
            "DU123456",
            lambda _: Strategies.DipBuyer,
            output_directory=output_dir,
        )
        assert second_path == first_path
        assert hashlib.sha256(second_path.read_bytes()).hexdigest() == first_hash


@pytest.mark.tier2
@given(
    budget=_MONEY_DECIMALS,
    entry_price=_PRICE_DECIMALS,
)
@settings(max_examples=100, deadline=None)
def test_hypothesis_budget_position_quantity_conservation(
    budget: Decimal,
    entry_price: Decimal,
) -> None:
    """Decimal floor sizing must never overspend budget and must maximize integer shares."""
    quantity = calculate_budget_position_quantity(budget, entry_price)
    assert quantity >= 0
    assert Decimal(quantity) * entry_price <= budget
    assert Decimal(quantity + 1) * entry_price > budget
