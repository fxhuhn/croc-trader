"""Boundary, property-based, and precision tests for AP-09a Decimal repository boundaries."""

from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.database.repositories.base import (
    decimal_to_sqlite_real,
    to_boundary_decimal,
    to_boundary_decimal_or_zero,
)
from app.database.repositories.broker import BrokerRepository
from app.database.repositories.trade import TradeRepository
from app.database.session import DatabaseSession


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, None),
        (True, None),
        (False, None),
        ("", None),
        ("not-a-number", None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (Decimal("NaN"), None),
        (Decimal("Infinity"), None),
        (0, Decimal("0")),
        (0.0, Decimal("0.0")),
        ("123.4500", Decimal("123.4500")),
        (Decimal("42.50"), Decimal("42.50")),
        (19.99, Decimal("19.99")),
    ],
)
def test_to_boundary_decimal_degenerate_and_valid_inputs(
    raw_value: object,
    expected: Decimal | None,
) -> None:
    """Verifies BVA and degenerate inputs for to_boundary_decimal."""
    assert to_boundary_decimal(raw_value) == expected


def test_to_boundary_decimal_or_zero_defaults_on_invalid_input() -> None:
    """Verifies non-optional boundary helper falls back to Decimal('0')."""
    assert to_boundary_decimal_or_zero(None) == Decimal("0")
    assert to_boundary_decimal_or_zero("invalid") == Decimal("0")
    assert to_boundary_decimal_or_zero(float("nan")) == Decimal("0")
    assert to_boundary_decimal_or_zero("12.34") == Decimal("12.34")


@given(
    value=st.decimals(
        min_value=Decimal("-1000000"),
        max_value=Decimal("1000000"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    )
)
def test_to_boundary_decimal_preserves_decimal_values(value: Decimal) -> None:
    """Property: finite Decimal values survive boundary conversion losslessly."""
    assert to_boundary_decimal(value) == value
    assert to_boundary_decimal(str(value)) == value
    assert isinstance(decimal_to_sqlite_real(value), float)


def test_cash_ledger_aggregates_uses_exact_decimal_summation(tmp_path: Path) -> None:
    """Verifies get_cash_ledger_aggregates avoids SQLite REAL binary float drift."""
    session = DatabaseSession(str(tmp_path / "trading.db"))
    with session.connect() as conn:
        conn.execute(
            """
            CREATE TABLE cash_ledger (
                category TEXT NOT NULL,
                trade_group_id TEXT,
                symbol TEXT,
                amount_in_base TEXT NOT NULL,
                status TEXT NOT NULL,
                description TEXT NOT NULL
            )
            """
        )
        # 0.1 + 0.2 in IEEE-754 float is 0.30000000000000004; Decimal must yield exact 0.3
        conn.executemany(
            """
            INSERT INTO cash_ledger (category, trade_group_id, symbol, amount_in_base, status, description)
            VALUES (?, ?, ?, ?, 'SETTLED', ?)
            """,
            [
                ("DIVIDEND", "1_DipBuyer_AAPL", "AAPL", "0.1", "Cash Dividend"),
                ("DIVIDEND", "1_DipBuyer_AAPL", "AAPL", "0.2", "Cash Dividend"),
                ("INTEREST", None, None, "-1.15", "Margin Interest"),
                ("DEPOSIT", None, None, "5000.00", "CASH RECEIPTS"),
            ],
        )

    repo = BrokerRepository(session)
    rows = repo.get_cash_ledger_aggregates()
    by_category = {row["category"]: row for row in rows}

    assert set(by_category) == {"DIVIDEND", "INTEREST"}
    assert by_category["DIVIDEND"]["item_count"] == 2
    assert by_category["DIVIDEND"]["is_trade_level"] == 1
    assert by_category["DIVIDEND"]["total_amount"] == Decimal("0.3")
    assert isinstance(by_category["DIVIDEND"]["total_amount"], Decimal)

    assert by_category["INTEREST"]["item_count"] == 1
    assert by_category["INTEREST"]["is_trade_level"] == 0
    assert by_category["INTEREST"]["total_amount"] == Decimal("-1.15")


def test_trade_repository_decimal_roundtrip_and_validation(tmp_path: Path) -> None:
    """Verifies TradeRepository accepts Decimal writes and returns Decimal monetary fields."""
    session = DatabaseSession(str(tmp_path / "signals.db"))
    repo = TradeRepository(session)
    repo.init_schema()

    trade_id = repo.create_trade(
        symbol="AAPL",
        strategy="dip_buyer",
        size=10.0,
        entry=Decimal("150.25"),
        stop_loss=Decimal("145.50"),
        target=Decimal("160.75"),
        context={"date": "2026-08-28"},
    )

    trade = repo.get_trade(trade_id)
    assert trade is not None
    assert trade["entry_price"] == Decimal("150.25")
    assert trade["current_stop_loss"] == Decimal("145.5")
    assert trade["current_target"] == Decimal("160.75")
    assert trade["realized_pnl"] == Decimal("0.0")
    assert isinstance(trade["entry_price"], Decimal)
    assert isinstance(trade["realized_pnl"], Decimal)

    repo.update_trade(
        trade_id,
        {
            "current_price": Decimal("155.40"),
            "realized_pnl": Decimal("51.50"),
        },
        reason="Decimal update test",
    )
    updated = repo.get_trade(trade_id)
    assert updated is not None
    assert updated["current_price"] == Decimal("155.4")
    assert updated["realized_pnl"] == Decimal("51.5")

    with pytest.raises(ValueError, match="finite non-negative"):
        repo.create_trade(
            symbol="AAPL",
            strategy="dip_buyer",
            size=10.0,
            entry=Decimal("-1.00"),
            stop_loss=Decimal("0"),
            target=Decimal("0"),
            context={"date": "2026-08-29"},
        )

    with pytest.raises(ValueError, match="finite non-negative"):
        repo.create_trade(
            symbol="AAPL",
            strategy="dip_buyer",
            size=10.0,
            entry=Decimal("NaN"),
            stop_loss=Decimal("0"),
            target=Decimal("0"),
            context={"date": "2026-08-29"},
        )


@pytest.mark.parametrize(
    "bad_value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
    ],
)
def test_decimal_to_sqlite_real_rejects_non_finite_values(
    bad_value: Decimal | float,
) -> None:
    """Regression: write boundary must fail closed on NaN/Inf instead of storing SQL NULL."""
    with pytest.raises(ValueError, match="non-finite"):
        decimal_to_sqlite_real(bad_value)
