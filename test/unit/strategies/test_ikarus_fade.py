"""Unit and integration tests for Ikarus Fade (first Short strategy)."""

from __future__ import annotations

import datetime
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

from app.const import ExitReason, Strategies, TradeStatus
from app.services.screener.strategies.ikarus_fade import (
    IkarusFadeCandidate,
    IkarusFadeConfiguration,
    IkarusFadeStrategy,
    IkarusSelectionContext,
    evaluate_ikarus_symbol,
    is_ikarus_exit_due,
    select_ikarus_candidates,
)
from app.services.trade_manager.chart_view import build_trade_chart_context
from app.services.trade_manager.manager import TradeManager
from app.services.trade_manager.order_export import write_csv_orders_file
from app.services.trade_manager.strategies.ikarus_fade import IkarusFadeTradeStrategy
from app.services.trade_manager.view_models import TradeViewData
from app.tools.indicators import (
    calculate_rolling_lowest,
    calculate_rolling_percent_rank,
)
from app.tools.symbol_filter import SymbolFilter
from app.tools.symbol_lists import extract_symbol_sectors_from_tables


def _build_ohlcv_history(
    total_bars: int = 270,
    *,
    base_price: float = 100.0,
    spike_last_bars: int = 0,
    start_date: str = "2025-01-02",
) -> pd.DataFrame:
    """Builds deterministic synthetic OHLCV history for unit tests."""
    dates = pd.bdate_range(start=start_date, periods=total_bars)
    closes = np.full(total_bars, base_price, dtype=float)
    highs = closes + 0.5
    lows = closes - 0.5
    opens = closes.copy()

    if spike_last_bars > 0:
        for offset in range(spike_last_bars):
            pos = total_bars - spike_last_bars + offset
            closes[pos] = base_price + (offset + 1) * 5.0
            opens[pos] = closes[pos] - 1.0
            highs[pos] = closes[pos] + 4.0
            lows[pos] = closes[pos] - 4.0

    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(total_bars, 1_000_000, dtype=int),
        }
    )


# ---------------------------------------------------------------------------
# 1. Indicator & Sector Extraction Tests (Pure Functional Core)
# ---------------------------------------------------------------------------


def test_calculate_rolling_lowest_matches_expected_window() -> None:
    series = pd.Series([10.0, 8.0, 12.0, 7.0, 9.0, 11.0])
    result = calculate_rolling_lowest(series, window=3)
    assert pd.isna(result.iloc[0])
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == pytest.approx(8.0)
    assert result.iloc[3] == pytest.approx(7.0)
    assert result.iloc[4] == pytest.approx(7.0)
    assert result.iloc[5] == pytest.approx(7.0)


def test_calculate_rolling_lowest_validates_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        calculate_rolling_lowest(pd.Series(dtype=float), window=5)
    with pytest.raises(ValueError, match=">= 1"):
        calculate_rolling_lowest(pd.Series([1.0, 2.0]), window=0)


def test_calculate_rolling_percent_rank_realtest_formula() -> None:
    # Window of 5: [10, 20, 30, 40, 50] -> 4 strictly less / 4 * 100 = 100.0
    # Next window: [20, 30, 40, 50, 30] -> 1 strictly less (20) / 4 * 100 = 25.0
    series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 30.0])
    result = calculate_rolling_percent_rank(series, window=5)
    assert pd.isna(result.iloc[3])
    assert result.iloc[4] == pytest.approx(100.0)
    assert result.iloc[5] == pytest.approx(25.0)


def test_calculate_rolling_percent_rank_handles_short_and_nan_windows() -> None:
    short_series = pd.Series([1.0, 2.0, 3.0])
    result = calculate_rolling_percent_rank(short_series, window=5)
    assert result.isna().all()

    nan_series = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0])
    nan_result = calculate_rolling_percent_rank(nan_series, window=3)
    assert pd.isna(nan_result.iloc[2])
    assert pd.isna(nan_result.iloc[3])
    assert nan_result.iloc[4] == pytest.approx(100.0)


def test_extract_symbol_sectors_from_tables_parses_gics_sector() -> None:
    table = pd.DataFrame(
        {
            "Symbol": ["AAPL", "BRK.B", "XOM"],
            "GICS Sector": ["Information Technology", "Financials", "Energy"],
        }
    )
    sectors = extract_symbol_sectors_from_tables([table], search_columns=("Symbol",))
    assert sectors == {
        "AAPL": "Information Technology",
        "BRK-B": "Financials",
        "XOM": "Energy",
    }


# ---------------------------------------------------------------------------
# 2. Screener Core: Setup Evaluation, Zero-Lookahead, Ranking & Sector Caps
# ---------------------------------------------------------------------------


def test_evaluate_ikarus_symbol_triggers_and_preserves_zero_lookahead() -> None:
    history = _build_ohlcv_history(total_bars=270, spike_last_bars=4)
    target_date = datetime.date.fromisoformat(str(history.iloc[-1]["date"]))

    candidate = evaluate_ikarus_symbol(
        "TEST", history, target_date, sector="Information Technology"
    )
    assert candidate is not None
    assert candidate.symbol == "TEST"
    assert candidate.setup_date == target_date.strftime("%Y-%m-%d")
    assert candidate.close == pytest.approx(float(history.iloc[-1]["close"]))
    assert candidate.low_5 == pytest.approx(float(history["close"].iloc[-5:].min()))
    assert candidate.atr_63 > 0.0
    assert candidate.atr_3 > 0.0
    assert candidate.vola == pytest.approx(candidate.atr_3 / candidate.close)
    assert candidate.vola_pctrank > 85.0
    assert candidate.close > candidate.band_5
    assert candidate.entry_limit == pytest.approx(candidate.close + candidate.atr_3)
    assert candidate.sector == "Information Technology"

    # Zero-Lookahead: appending future extreme bars must not alter evaluation at target_date
    future_row = pd.DataFrame(
        [
            {
                "date": (target_date + datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
                "open": 500.0,
                "high": 600.0,
                "low": 10.0,
                "close": 50.0,
                "volume": 5_000_000,
            }
        ]
    )
    extended_history = pd.concat([history, future_row], ignore_index=True)
    candidate_with_future = evaluate_ikarus_symbol(
        "TEST", extended_history, target_date, sector="Information Technology"
    )
    assert candidate_with_future == candidate


def test_evaluate_ikarus_symbol_rejects_flat_and_insufficient_history() -> None:
    short_history = _build_ohlcv_history(total_bars=100, spike_last_bars=4)
    short_date = datetime.date.fromisoformat(str(short_history.iloc[-1]["date"]))
    assert evaluate_ikarus_symbol("SHORT", short_history, short_date) is None

    flat_history = _build_ohlcv_history(total_bars=270, spike_last_bars=0)
    flat_date = datetime.date.fromisoformat(str(flat_history.iloc[-1]["date"]))
    assert evaluate_ikarus_symbol("FLAT", flat_history, flat_date) is None


def test_select_ikarus_candidates_enforces_ranking_share_class_and_sector_cap() -> None:
    def make_candidate(symbol: str, vola: float, sector: str) -> IkarusFadeCandidate:
        return IkarusFadeCandidate(
            symbol=symbol,
            setup_date="2026-05-01",
            close=100.0,
            low_5=90.0,
            atr_63=3.0,
            band_5=96.0,
            atr_3=vola * 100.0,
            vola=vola,
            vola_pctrank=95.0,
            entry_limit=100.0 + vola * 100.0,
            sector=sector,
        )

    candidates = [
        make_candidate("GOOG", 0.12, "Communication Services"),
        make_candidate("GOOGL", 0.11, "Communication Services"),  # share-class dup
        make_candidate("T1", 0.10, "Information Technology"),
        make_candidate("T2", 0.09, "Information Technology"),
        make_candidate("T3", 0.08, "Information Technology"),
        make_candidate("T4", 0.07, "Information Technology"),  # blocked by MaxSameCat=5
        make_candidate("E1", 0.06, "Energy"),
        make_candidate("E2", 0.05, "Energy"),
        make_candidate("H1", 0.04, "Health Care"),
        make_candidate("H2", 0.03, "Health Care"),
        make_candidate("H3", 0.02, "Health Care"),  # exceeds max_setups=8
    ]

    stub_filter = MagicMock(spec=SymbolFilter)
    stub_filter.get_related_symbols.side_effect = lambda symbol: (
        {"GOOG", "GOOGL"} if symbol in {"GOOG", "GOOGL"} else {symbol}
    )

    selected = select_ikarus_candidates(
        candidates,
        IkarusSelectionContext(
            active_non_exiting_symbols={"ACTIVE_SYM"},
            existing_created_symbols=set(),
            active_sector_counts={"Information Technology": 2},
        ),
        configuration=IkarusFadeConfiguration(max_setups=8, max_same_sector=5),
        symbol_filter=stub_filter,
    )

    selected_symbols = [item.symbol for item in selected]
    assert selected_symbols == ["GOOG", "T1", "T2", "T3", "E1", "E2", "H1", "H2"]
    assert "GOOGL" not in selected_symbols
    assert "T4" not in selected_symbols
    assert "H3" not in selected_symbols


# ---------------------------------------------------------------------------
# 3. TradeManager Strategy: Short Entry, Day-1 Exit, Idempotency & Orders
# ---------------------------------------------------------------------------


def test_ikarus_trade_strategy_short_entry_fill_gap_up_and_expiration() -> None:
    strategy = IkarusFadeTradeStrategy()
    trade = {
        "id": 1,
        "symbol": "PSX",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.CREATED,
        "entry_price": 143.65,
        "signal_context": json.dumps(
            {"direction": "short", "setup_date": "2026-01-07"}
        ),
    }

    # Same day as setup -> None
    same_day = pd.Series(
        {"date": "2026-01-07", "open": 138.0, "high": 145.0, "close": 137.88}
    )
    assert strategy.check_entry(trade, same_day, pd.DataFrame()) is None

    # Next day limit reached without gap -> fill at limit
    hit_candle = pd.Series(
        {"date": "2026-01-08", "open": 138.59, "high": 144.85, "close": 144.22}
    )
    transition = strategy.check_entry(trade, hit_candle, pd.DataFrame())
    assert transition is not None
    assert transition.updates["status"] == TradeStatus.ACTIVE
    assert transition.updates["entry_price"] == pytest.approx(143.65)
    assert transition.updates["initial_size"] == int(
        Decimal("10000") // Decimal("143.65")
    )

    # Gap-up above limit -> price improvement at Open
    gap_candle = pd.Series(
        {"date": "2026-01-08", "open": 146.00, "high": 147.00, "close": 145.00}
    )
    gap_transition = strategy.check_entry(trade, gap_candle, pd.DataFrame())
    assert gap_transition is not None
    assert gap_transition.updates["entry_price"] == pytest.approx(146.00)

    # Missed limit -> terminal INVALIDATED
    miss_candle = pd.Series(
        {"date": "2026-01-08", "open": 138.00, "high": 143.00, "close": 142.00}
    )
    miss_transition = strategy.check_entry(trade, miss_candle, pd.DataFrame())
    assert miss_transition is not None
    assert miss_transition.updates["status"] == TradeStatus.INVALIDATED


def test_ikarus_trade_strategy_day1_exit_and_idempotent_close() -> None:
    strategy = IkarusFadeTradeStrategy()
    history_day1 = pd.DataFrame(
        [
            {
                "date": "2026-05-18",
                "open": 100.0,
                "high": 106.0,
                "low": 99.0,
                "close": 105.0,
            },
            {
                "date": "2026-05-19",
                "open": 107.0,
                "high": 111.0,
                "low": 103.0,
                "close": 104.0,
            },
        ]
    )
    active_trade = {
        "id": 42,
        "symbol": "NOW",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.ACTIVE,
        "entry_date": "2026-05-19",
        "entry_price": 110.0,
        "initial_size": 90,
        "current_size": 90,
        "signal_context": json.dumps({"direction": "short"}),
    }

    # Activation day Close (104) < Prev Close (105) -> exit_signal_date recorded immediately
    updates = strategy.get_daily_updates(active_trade, history_day1)
    assert updates["exit_signal_date"] == "2026-05-19"
    assert updates["exit_trigger_reason"] == ExitReason.CLOSE_BELOW_PREV_CLOSE.value
    assert updates["bars_held"] == 1

    active_trade["signal_context"] = json.dumps({"direction": "short", **updates})

    # Re-running on SAME day 2026-05-19 must be a no-op (idempotency guard!)
    assert strategy.manage_active_trade(active_trade, history_day1) is None

    # Next trading day 2026-05-20 -> close at Open (100.0), Short profit = (110 - 100) * 90 = +900
    history_day2 = pd.concat(
        [
            history_day1,
            pd.DataFrame(
                [
                    {
                        "date": "2026-05-20",
                        "open": 100.0,
                        "high": 102.0,
                        "low": 98.0,
                        "close": 99.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    close_transition = strategy.manage_active_trade(active_trade, history_day2)
    assert close_transition is not None
    assert close_transition.updates["status"] == TradeStatus.CLOSED
    assert close_transition.updates["exit_price"] == pytest.approx(100.0)
    assert close_transition.updates["realized_pnl"] == Decimal("900.0")
    assert (
        close_transition.updates["exit_reason"]
        == ExitReason.CLOSE_BELOW_PREV_CLOSE.value
    )


def test_ikarus_exit_due_triggers_time_stop_after_4_bars() -> None:
    history = pd.DataFrame(
        [
            {
                "date": "2026-02-05",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
            },
            {
                "date": "2026-02-06",
                "open": 101.0,
                "high": 103.0,
                "low": 100.0,
                "close": 102.0,
            },
            {
                "date": "2026-02-09",
                "open": 102.0,
                "high": 104.0,
                "low": 101.0,
                "close": 103.0,
            },
            {
                "date": "2026-02-10",
                "open": 103.0,
                "high": 105.0,
                "low": 102.0,
                "close": 104.0,
            },
            {
                "date": "2026-02-11",
                "open": 104.0,
                "high": 106.0,
                "low": 103.0,
                "close": 105.0,
            },
        ]
    )
    trade = {"entry_date": "2026-02-06"}

    is_due_bar3, reason_bar3, bars_bar3 = is_ikarus_exit_due(trade, history.iloc[:4])
    assert (is_due_bar3, reason_bar3, bars_bar3) == (False, None, 3)

    is_due_bar4, reason_bar4, bars_bar4 = is_ikarus_exit_due(trade, history)
    assert (is_due_bar4, reason_bar4, bars_bar4) == (True, ExitReason.TIME_STOP, 4)


def test_ikarus_order_actions_and_phase2_csv_export(
    tmp_path: Path,
) -> None:
    strategy = IkarusFadeTradeStrategy()
    created_trade = {
        "id": 10,
        "symbol": "TER",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.CREATED,
        "entry_price": 324.85,
        "signal_context": json.dumps({"direction": "short"}),
    }
    entry_order = strategy.generate_orders(
        created_trade, pd.DataFrame(), budget=10000.0
    )
    assert entry_order is not None
    assert entry_order.entry is not None
    assert entry_order.entry.action == "SELL"
    assert entry_order.entry.type == "LMT"
    assert entry_order.entry.time_in_force == "DAY"

    active_trade = {
        "id": 11,
        "symbol": "TER",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.ACTIVE,
        "entry_date": "2026-02-06",
        "entry_price": 294.40,
        "current_size": 33,
        "signal_context": json.dumps(
            {"direction": "short", "exit_signal_date": "2026-02-10"}
        ),
    }
    history = pd.DataFrame(
        [
            {
                "date": "2026-02-10",
                "open": 310.0,
                "high": 315.0,
                "low": 308.0,
                "close": 312.0,
            }
        ]
    )
    exit_order = strategy.generate_orders(active_trade, history, budget=10000.0)
    assert exit_order is not None
    assert len(exit_order.exits) == 1
    assert exit_order.exits[0].action == "BUY"
    assert exit_order.exits[0].type == "MKT"
    assert exit_order.exits[0].time_in_force == "OPG"

    # Phase 2: IkarusFade exports both Same-Day-Re-Entry (SELL LMT DAY) and Cover (BUY MKT OPG)
    csv_path = write_csv_orders_file(
        [(created_trade, entry_order), (active_trade, exit_order)],
        date_string="2026-02-11",
        ibkr_account_id="DU12345",
        resolve_strategy_fn=Strategies,
        output_directory=tmp_path,
    )
    assert csv_path is not None
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].endswith(",strategy_name,currency")
    assert (
        lines[1]
        == "10_IkarusFade_TER,ENTRY,TER,STK,SMART,DU12345,SELL,30,LMT,324.85,DAY,IkarusFade,"
    )
    assert (
        lines[2]
        == "11_IkarusFade_TER,EXIT,TER,STK,SMART,DU12345,BUY,33,MKT,,OPG,IkarusFade,"
    )


def test_manager_allows_same_day_reentry_order_when_exiting_at_open(
    tmp_path: Path,
) -> None:
    manager = TradeManager(
        db_path=tmp_path / "signals.db",
        stocks_db_path=tmp_path / "stocks.db",
        ibkr_account_id="DU12345",
    )
    manager.market_repository.get_symbol_history_raw = MagicMock(  # type: ignore[method-assign]  # isolate SQLite boundary in unit test
        return_value=pd.DataFrame()
    )
    created_trade: dict[str, object] = {
        "id": 20,
        "symbol": "TER",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.CREATED,
        "entry_price": 324.85,
        "signal_context": json.dumps({"direction": "short"}),
    }

    orders_blocked = manager._collect_entry_orders_for_created_trades(
        [created_trade],
        {"TER"},
        {Strategies.IkarusFade: {"TER"}},
        exiting_symbols_by_strategy={},
    )
    assert orders_blocked == []

    orders_allowed = manager._collect_entry_orders_for_created_trades(
        [created_trade],
        {"TER"},
        {Strategies.IkarusFade: {"TER"}},
        exiting_symbols_by_strategy={Strategies.IkarusFade: {"TER"}},
    )
    assert len(orders_allowed) == 1
    assert orders_allowed[0][1].entry is not None
    assert orders_allowed[0][1].entry.action == "SELL"


def test_screener_run_excludes_exiting_position_and_sends_telegram() -> None:
    history = _build_ohlcv_history(total_bars=270, spike_last_bars=4)
    target_date_str = str(history.iloc[-1]["date"])

    mock_repo = MagicMock()
    mock_repo.get_by_status.side_effect = lambda status: (
        [
            {
                "symbol": "TER",
                "strategy": Strategies.IkarusFade,
                "entry_date": str(history.iloc[-3]["date"]),
                "signal_context": json.dumps(
                    {
                        "direction": "short",
                        "sector": "Information Technology",
                        "exit_signal_date": target_date_str,
                    }
                ),
            }
        ]
        if status == TradeStatus.ACTIVE
        else []
    )
    mock_provider = MagicMock()
    mock_provider.get_batch_history.return_value = {"TER": history}
    mock_telegram = MagicMock()

    screener = IkarusFadeStrategy(
        trade_repository=mock_repo,
        data_provider=mock_provider,
        telegram_bot=mock_telegram,
    )
    screener.exchange_symbols = MagicMock()
    screener.exchange_symbols.sp_500 = ["TER"]
    screener.exchange_symbols.sp_500_sectors = {"TER": "Information Technology"}

    created_count = screener.run(analysis_date=target_date_str)
    assert created_count == 1
    mock_repo.create_trade.assert_called_once()
    call_kwargs = mock_repo.create_trade.call_args.kwargs
    assert call_kwargs["symbol"] == "TER"
    assert call_kwargs["strategy"] == Strategies.IkarusFade
    assert call_kwargs["size"] == 0.0
    assert call_kwargs["stop_loss"] == 0.0
    assert call_kwargs["target"] == 0.0
    assert call_kwargs["entry"] > 0.0
    ctx = call_kwargs["context"]
    assert ctx["direction"] == "short"
    assert ctx["date"] == target_date_str
    assert ctx["setup_date"] == target_date_str
    assert ctx["sector"] == "Information Technology"
    assert ctx["source"] == "ScreenerEngine"
    assert ctx["entry_limit"] == call_kwargs["entry"]
    assert ctx["setup_close"] > ctx["band_5"]
    assert ctx["vola_pctrank"] > 85.0
    assert ctx["setup_score"] > 0.0
    assert ctx["atr_3"] > 0.0
    assert ctx["atr_63"] > 0.0
    assert ctx["low_5"] > 0.0
    mock_telegram.send_dataframe.assert_called_once()
    sent_df = mock_telegram.send_dataframe.call_args.args[0]
    assert list(sent_df.columns) == ["SYM", "ENTRY", "Rank"]
    assert sent_df.iloc[0]["SYM"] == "TER"
    assert sent_df.iloc[0]["ENTRY"] == f"{call_kwargs['entry']:.2f}"
    assert sent_df.iloc[0]["Rank"].endswith("%")
    assert (
        mock_telegram.send_dataframe.call_args.kwargs["title"]
        == "Ikarus Fade (SHORT) (1 signal)"
    )


def test_chart_context_exposes_short_direction() -> None:
    history = pd.DataFrame(
        [
            {
                "date": "2026-05-19",
                "open": 110.0,
                "high": 112.0,
                "low": 103.0,
                "close": 104.0,
                "volume": 1000,
            },
            {
                "date": "2026-05-20",
                "open": 100.0,
                "high": 102.0,
                "low": 98.0,
                "close": 99.0,
                "volume": 1000,
            },
        ]
    )
    raw_trade: dict[str, object] = {
        "id": 99,
        "symbol": "NOW",
        "entry_date": "2026-05-19",
        "exit_date": "2026-05-20",
        "current_target": None,
    }
    trade_view: TradeViewData = {  # type: ignore[typeddict-item]  # minimal test fixture for chart_view
        "id": 99,
        "symbol": "NOW",
        "entry_price": 110.0,
        "exit_price": 100.0,
        "realized_pnl": 900.0,
        "exit_reason": ExitReason.CLOSE_BELOW_PREV_CLOSE.value,
        "context": {"direction": "short"},
    }
    chart_context = build_trade_chart_context(
        raw_trade, trade_view, history, "2026-05-01", "2026-05-30"
    )
    assert chart_context["chart_payload"]["direction"] == "short"
    assert chart_context["chart_payload"]["is_profitable"] is True


# ---------------------------------------------------------------------------
# 4. BVA Edge Cases, Defensive Guards & Tier-2 Property Tests
# ---------------------------------------------------------------------------


def test_ikarus_bva_guards_in_screener_and_trade_strategy() -> None:
    # Empty / invalid inputs in pure core
    assert is_ikarus_exit_due({"entry_date": None}, pd.DataFrame()) == (False, None, 0)
    assert (
        evaluate_ikarus_symbol("EMPTY", pd.DataFrame(), datetime.date(2026, 5, 1))
        is None
    )

    zero_close_history = _build_ohlcv_history(total_bars=270, spike_last_bars=4)
    zero_close_history.loc[zero_close_history.index[-1], "close"] = 0.0
    last_date = datetime.date.fromisoformat(str(zero_close_history.iloc[-1]["date"]))
    assert evaluate_ikarus_symbol("ZERO", zero_close_history, last_date) is None

    # TradeStrategy guards: share-class duplicate, invalid entry_limit, stale exit_signal_date
    stub_filter = MagicMock(spec=SymbolFilter)
    stub_filter.get_related_symbols.side_effect = lambda sym: (
        {"GOOG", "GOOGL"} if sym in {"GOOG", "GOOGL"} else {sym}
    )
    strategy = IkarusFadeTradeStrategy(symbol_filter=stub_filter)

    candle = pd.Series(
        {"date": "2026-05-02", "open": 100.0, "high": 110.0, "close": 105.0}
    )
    dup_trade = {
        "id": 1,
        "symbol": "GOOGL",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.CREATED,
        "entry_price": 105.0,
        "signal_context": json.dumps(
            {"direction": "short", "setup_date": "2026-05-01"}
        ),
    }
    dup_transition = strategy.check_entry(
        dup_trade, candle, pd.DataFrame(), active_symbols={"GOOG"}
    )
    assert dup_transition is not None
    assert dup_transition.updates["status"] == TradeStatus.INVALIDATED

    bad_limit_trade = {**dup_trade, "symbol": "AAPL", "entry_price": 0.0}
    bad_transition = strategy.check_entry(bad_limit_trade, candle, pd.DataFrame())
    assert bad_transition is not None
    assert bad_transition.updates["status"] == TradeStatus.INVALIDATED

    # get_daily_updates: empty history, non-due bar, and preserving existing exit_signal_date
    assert strategy.get_daily_updates(dup_trade, pd.DataFrame()) == {}
    rising_history = pd.DataFrame(
        [
            {
                "date": "2026-05-01",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
            },
            {
                "date": "2026-05-02",
                "open": 101.0,
                "high": 103.0,
                "low": 100.0,
                "close": 102.0,
            },
        ]
    )
    active_non_due = {
        "id": 2,
        "symbol": "AAPL",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.ACTIVE,
        "entry_date": "2026-05-02",
        "current_size": 50,
        "signal_context": json.dumps({"direction": "short"}),
    }
    non_due_updates = strategy.get_daily_updates(active_non_due, rising_history)
    assert non_due_updates["exit_signal_date"] is None
    assert (
        strategy.generate_orders(active_non_due, rising_history, budget=10000.0) is None
    )

    # Stale exit_signal_date (< latest_date) must NOT emit a duplicate exit order when not due
    stale_trade = {
        **active_non_due,
        "signal_context": json.dumps(
            {
                "direction": "short",
                "exit_signal_date": "2026-05-01",
                "exit_trigger_reason": ExitReason.CLOSE_BELOW_PREV_CLOSE.value,
            }
        ),
    }
    preserved = strategy.get_daily_updates(stale_trade, rising_history)
    assert preserved["exit_signal_date"] == "2026-05-01"
    assert strategy.generate_orders(stale_trade, rising_history, budget=10000.0) is None

    # Zero quantity must not generate an exit order
    zero_qty_trade = {**active_non_due, "current_size": 0}
    assert (
        strategy.generate_orders(zero_qty_trade, rising_history, budget=10000.0) is None
    )


def test_screener_run_blocks_non_exiting_active_and_handles_empty_universe() -> None:
    history = _build_ohlcv_history(total_bars=270, spike_last_bars=4)
    target_date_str = str(history.iloc[-1]["date"])

    mock_repo = MagicMock()
    mock_repo.get_by_status.side_effect = lambda status: (
        [
            {
                "symbol": "TER",
                "strategy": Strategies.IkarusFade,
                "entry_date": target_date_str,
                "signal_context": json.dumps(
                    {"direction": "short", "sector": "Information Technology"}
                ),
            }
        ]
        if status == TradeStatus.ACTIVE
        else []
    )
    mock_provider = MagicMock()
    mock_provider.get_batch_history.return_value = {"TER": history}

    screener = IkarusFadeStrategy(
        trade_repository=mock_repo,
        data_provider=mock_provider,
    )
    screener.exchange_symbols = MagicMock()

    # Empty universe -> returns 0 cleanly
    screener.exchange_symbols.sp_500 = []
    screener.exchange_symbols.sp_500_sectors = {}
    assert screener.run(analysis_date=target_date_str) == 0

    # Non-exiting active TER (close rising, bars_held=1) blocks duplicate TER setup
    screener.exchange_symbols.sp_500 = ["TER"]
    screener.exchange_symbols.sp_500_sectors = {}
    assert screener.run(analysis_date=target_date_str) == 0
    mock_repo.create_trade.assert_not_called()


@pytest.mark.tier2
@given(
    values=st.lists(
        st.floats(
            min_value=0.01, max_value=1000.0, allow_nan=False, allow_infinity=False
        ),
        min_size=10,
        max_size=40,
    ),
    window=st.integers(min_value=2, max_value=10),
)
@hypothesis_settings(max_examples=50, deadline=None)
def test_hypothesis_percent_rank_bounds(values: list[float], window: int) -> None:
    """Invariant: Non-NaN rolling PercentRank values always lie strictly within [0.0, 100.0]."""
    result = calculate_rolling_percent_rank(pd.Series(values), window=window)
    valid = result.dropna()
    assert ((valid >= 0.0) & (valid <= 100.0)).all()


@pytest.mark.tier2
@given(
    entry=st.decimals(
        min_value=Decimal("1.00"), max_value=Decimal("2000.00"), places=2
    ),
    exit_price=st.decimals(
        min_value=Decimal("1.00"), max_value=Decimal("2000.00"), places=2
    ),
    quantity=st.integers(min_value=1, max_value=5000),
)
@hypothesis_settings(max_examples=50, deadline=None)
def test_hypothesis_short_pnl_antisymmetry(
    entry: Decimal, exit_price: Decimal, quantity: int
) -> None:
    """Invariant: Short realized PnL is exact Decimal negation of Long realized PnL."""
    strategy = IkarusFadeTradeStrategy()
    short_trade = {"signal_context": json.dumps({"direction": "short"})}
    long_trade = {"signal_context": json.dumps({"direction": "long"})}

    short_pnl = strategy._calculate_directional_pnl(
        short_trade, float(entry), float(exit_price), quantity
    )
    long_pnl = strategy._calculate_directional_pnl(
        long_trade, float(entry), float(exit_price), quantity
    )
    assert short_pnl == -long_pnl


def test_ikarus_boundary_operator_mutation_guards() -> None:
    """Pins exact boundary operators (> vs >= and < vs <=) against mutations."""
    # 1. High == entry_limit MUST fill (>= vs >)
    strategy = IkarusFadeTradeStrategy()
    created_trade = {
        "id": 100,
        "symbol": "PSX",
        "strategy": Strategies.IkarusFade,
        "status": TradeStatus.CREATED,
        "entry_price": 150.0,
        "signal_context": json.dumps(
            {"direction": "short", "setup_date": "2026-05-01"}
        ),
    }
    exact_touch_candle = pd.Series(
        {"date": "2026-05-02", "open": 145.0, "high": 150.0, "close": 149.0}
    )
    exact_touch = strategy.check_entry(
        created_trade, exact_touch_candle, pd.DataFrame()
    )
    assert exact_touch is not None
    assert exact_touch.updates["status"] == TradeStatus.ACTIVE
    assert exact_touch.updates["entry_price"] == pytest.approx(150.0)

    # 2. Close == PrevClose MUST NOT trigger CLOSE_BELOW_PREV_CLOSE (< vs <=)
    flat_close_history = pd.DataFrame(
        [
            {
                "date": "2026-05-01",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 100.0,
            },
            {
                "date": "2026-05-02",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
            },
        ]
    )
    is_due, reason, bars_held = is_ikarus_exit_due(
        {"entry_date": "2026-05-02"}, flat_close_history
    )
    assert (is_due, reason, bars_held) == (False, None, 1)

    # 3. vola_pctrank == min_percent_rank MUST NOT trigger (> vs >=)
    # Build candidate history, measure exact pct_rank and band_5, then pin thresholds at exact equality
    history = _build_ohlcv_history(total_bars=270, spike_last_bars=4)
    target_date = datetime.date.fromisoformat(str(history.iloc[-1]["date"]))
    baseline = evaluate_ikarus_symbol("EDGE", history, target_date)
    assert baseline is not None
    assert baseline.band_5 == pytest.approx(baseline.low_5 + 2.0 * baseline.atr_63)

    # Setting min_percent_rank == baseline.vola_pctrank must reject (> vs >=)
    at_rank_boundary = evaluate_ikarus_symbol(
        "EDGE",
        history,
        target_date,
        configuration=IkarusFadeConfiguration(min_percent_rank=baseline.vola_pctrank),
    )
    assert at_rank_boundary is None

    # Setting band_atr_multiplier so band_5 == close must reject (> vs >=)
    exact_multiplier = (baseline.close - baseline.low_5) / baseline.atr_63
    at_band_boundary = evaluate_ikarus_symbol(
        "EDGE",
        history,
        target_date,
        configuration=IkarusFadeConfiguration(band_atr_multiplier=exact_multiplier),
    )
    assert at_band_boundary is None
