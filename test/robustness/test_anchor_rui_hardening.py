"""Anchor RUI Hardening Suite (Tier 2).

Provides Hypothesis Property-Based Fuzzing for volatility ranking, zero
lookahead-bias, Decimal floor order sizing, and SQLite fail-closed fault
injection for the Anchor RUI Screener and Trade Manager.
"""

import json
import math
import sqlite3
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.const import Strategies
from app.services.screener.strategies.anchor_rui import (
    AnchorRUICandidate,
    AnchorRUIConfiguration,
    AnchorRUIScreener,
    MarketFilterStatus,
    calculate_anchor_rui_rankings,
    evaluate_spy_market_filter,
)
from app.services.trade_manager.manager import TradeManager, TradeManagerDependencies
from app.services.trade_manager.strategies.anchor_rui import AnchorRUITradeStrategy
from app.types import TradeData


@pytest.mark.tier2
@given(
    returns_a=st.lists(
        st.floats(
            min_value=-0.25,
            max_value=0.25,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=12,
        max_size=12,
    ),
    returns_b=st.lists(
        st.floats(
            min_value=-0.25,
            max_value=0.25,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=12,
        max_size=12,
    ),
    vol_a=st.floats(
        min_value=1.0, max_value=1e9, allow_nan=False, allow_infinity=False
    ),
    vol_b=st.floats(
        min_value=1.0, max_value=1e9, allow_nan=False, allow_infinity=False
    ),
)
@settings(max_examples=75, deadline=None)
def test_hypothesis_anchor_rui_ranking_invariants(
    returns_a: list[float],
    returns_b: list[float],
    vol_a: float,
    vol_b: float,
) -> None:
    """Invariant: Volatility is finite/non-negative and ranking order is deterministic."""
    dates = pd.bdate_range("2025-01-02", periods=13)
    prices_a = [100.0]
    prices_b = [100.0]
    for ret_a, ret_b in zip(returns_a, returns_b, strict=True):
        prices_a.append(max(0.01, prices_a[-1] * math.exp(ret_a)))
        prices_b.append(max(0.01, prices_b[-1] * math.exp(ret_b)))

    close_matrix = pd.DataFrame({"AAA": prices_a, "BBB": prices_b}, index=dates)
    volume_matrix = pd.DataFrame(
        {"AAA": [vol_a] * len(dates), "BBB": [vol_b] * len(dates)}, index=dates
    )

    config = AnchorRUIConfiguration(
        volatility_return_window=12,
        annualization_trading_days=252,
    )
    ranked = calculate_anchor_rui_rankings(
        close_matrix,
        volume_matrix,
        dates,
        dates[-1],
        configuration=config,
    )

    assert len(ranked) == 2
    for candidate in ranked:
        assert math.isfinite(candidate.daily_volatility)
        assert candidate.daily_volatility >= 0.0
        assert math.isclose(
            candidate.annualized_volatility,
            candidate.daily_volatility * math.sqrt(252),
            rel_tol=1e-12,
        )

    sort_keys = [
        (item.daily_volatility, -item.dollar_volume, item.symbol) for item in ranked
    ]
    assert sort_keys == sorted(sort_keys)


@pytest.mark.tier2
@given(
    future_multiplier=st.floats(
        min_value=0.05, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    future_volume=st.floats(
        min_value=1.0, max_value=1e10, allow_nan=False, allow_infinity=False
    ),
)
@settings(max_examples=50, deadline=None)
def test_hypothesis_anchor_rui_zero_lookahead_bias(
    future_multiplier: float,
    future_volume: float,
) -> None:
    """Invariant: Future bars T+1..T+3 never alter filter or volatility rankings at T."""
    dates = pd.bdate_range("2025-01-02", periods=25)
    signal_date = dates[21]
    base_dates = dates[:22]

    spy_base = pd.Series(
        [400.0 + float(step) for step in range(len(base_dates))], index=base_dates
    )
    spy_extended = pd.concat(
        [
            spy_base,
            pd.Series(
                [spy_base.iloc[-1] * future_multiplier] * 3,
                index=dates[22:],
            ),
        ]
    )

    filter_base = evaluate_spy_market_filter(
        spy_base, signal_date, enabled=True, sma_window=10
    )
    filter_extended = evaluate_spy_market_filter(
        spy_extended, signal_date, enabled=True, sma_window=10
    )
    assert filter_base == filter_extended

    close_base = pd.DataFrame(
        {
            "KO": [60.0 + (step % 2) * 0.5 for step in range(len(base_dates))],
            "PG": [150.0 + (step % 3) * 1.2 for step in range(len(base_dates))],
        },
        index=base_dates,
    )
    volume_base = pd.DataFrame(
        {"KO": [2_000_000.0] * len(base_dates), "PG": [1_500_000.0] * len(base_dates)},
        index=base_dates,
    )

    close_extended = pd.concat(
        [
            close_base,
            pd.DataFrame(
                {
                    "KO": [60.0 * future_multiplier] * 3,
                    "PG": [150.0 * future_multiplier] * 3,
                },
                index=dates[22:],
            ),
        ]
    )
    volume_extended = pd.concat(
        [
            volume_base,
            pd.DataFrame(
                {"KO": [future_volume] * 3, "PG": [future_volume] * 3},
                index=dates[22:],
            ),
        ]
    )

    config = AnchorRUIConfiguration(volatility_return_window=10)
    ranked_base = calculate_anchor_rui_rankings(
        close_base, volume_base, base_dates, signal_date, configuration=config
    )
    ranked_extended = calculate_anchor_rui_rankings(
        close_extended, volume_extended, dates, signal_date, configuration=config
    )
    assert ranked_base == ranked_extended


@pytest.mark.tier2
@given(
    budget=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("250000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    close_price=st.decimals(
        min_value=Decimal("1.00"),
        max_value=Decimal("5000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=100, deadline=None)
def test_hypothesis_anchor_rui_order_sizing_conservation(
    budget: Decimal,
    close_price: Decimal,
) -> None:
    """Invariant: Entry quantity uses exact Decimal floor rounding and never exceeds budget."""
    strategy = AnchorRUITradeStrategy()
    trade: TradeData = {
        "id": 1,
        "symbol": "KO",
        "strategy": Strategies.AnchorRUI.value,
        "status": "CREATED",
        "signal_context": json.dumps(
            {"date": "2026-01-30", "rank": 1, "market_regime": "INVEST"}
        ),
    }
    history = pd.DataFrame(
        {
            "date": ["2026-01-30"],
            "open": [float(close_price)],
            "high": [float(close_price)],
            "low": [float(close_price)],
            "close": [float(close_price)],
            "volume": [1_000_000],
        }
    )

    order = strategy.generate_orders(trade, history, budget=float(budget))
    expected_quantity = int(
        (Decimal(str(float(budget))) / Decimal(str(float(close_price)))).quantize(
            Decimal("1"), rounding=ROUND_FLOOR
        )
    )

    if expected_quantity <= 0:
        assert order is None
    else:
        assert order is not None
        assert order.quantity == expected_quantity
        assert Decimal(order.quantity) * Decimal(str(float(close_price))) <= Decimal(
            str(float(budget))
        )
        assert order.entry is not None
        assert order.entry.type == "MKT"
        assert order.entry.time_in_force == "OPG"


@pytest.mark.tier2
def test_sqlite_chaos_anchor_rui_leaders_and_persistence_fail_closed(
    tmp_path: Path,
) -> None:
    """Fault injection: SQLite locks fail closed instead of liquidating active positions."""
    mock_trade_repo = MagicMock()
    mock_trade_repo.session = MagicMock()
    mock_trade_repo.get_all_by_strategy.side_effect = sqlite3.OperationalError(
        "database is locked"
    )
    mock_trade_repo.create_trade.side_effect = sqlite3.OperationalError(
        "database is locked"
    )
    mock_provider = MagicMock()
    mock_provider.session = MagicMock()

    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        dependencies=TradeManagerDependencies(
            market_data_provider=mock_provider,
            trade_repository=mock_trade_repo,
        ),
    )

    with pytest.raises(RuntimeError, match="Anchor RUI leaders"):
        manager._get_monthly_strategy_leaders(Strategies.AnchorRUI)

    screener = AnchorRUIScreener(
        trade_repository=mock_trade_repo,
        data_provider=mock_provider,
    )
    candidate = AnchorRUICandidate(
        symbol="KO",
        daily_volatility=0.01,
        annualized_volatility=0.16,
        close_price=60.0,
        volume=1_000_000.0,
        dollar_volume=60_000_000.0,
        rank=1,
    )
    market_filter = MarketFilterStatus(
        regime="INVEST",
        spy_close=580.0,
        spy_sma_200=540.0,
        filter_enabled=True,
    )

    with pytest.raises(RuntimeError, match="Database unavailable saving trade"):
        screener._persist_created_trades([candidate], market_filter, "2026-01-30")
