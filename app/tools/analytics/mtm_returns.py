"""Shared Functional Core engine for slot-normalized daily Mark-to-Market returns.

Provides pure, deterministic MTM return reconstruction from closed trades and
daily close prices in ``stocks.db``, reused by both Active-Vol sizing (Net MTM)
and Analytics KPIs / Monthly Matrix (Gross MTM).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...const import Strategies, resolve_strategy_enum
from .models import StrategyGroups, resolve_strategy_name

DEFAULT_COMMISSION_ROUND_TRIP_USD: float = 4.00
DEFAULT_SLIPPAGE_ROUND_TRIP_BPS: float = 5.0
SPLIT_MISMATCH_TOLERANCE: float = 0.25
SPLIT_CONSISTENCY_TOLERANCE: float = 0.15
MIN_POSITIVE_NAV: float = 1e-6

STRATEGY_MAX_SLOTS: dict[Strategies, int] = {
    Strategies.AnchorRUI: 15,
    Strategies.BounceBandit: 1,
    Strategies.BridgeScout: 1,
    Strategies.DipBuyer: 8,
    Strategies.IkarusFade: 8,
    Strategies.NDXMomentum: 5,
    Strategies.TGIM: 1,
    Strategies.TurnOverTiming_05: 5,
    Strategies.TurnOverTiming_10: 4,
    Strategies.TwoPercent: 2,
    Strategies.WoundedBullSprint: 5,
}

SLOT_CAPS_BY_KEY: dict[str, float] = {
    **{strategy.value: float(slots) for strategy, slots in STRATEGY_MAX_SLOTS.items()},
    Strategies.TurnOverTiming.value: 5.0,
}

SHORT_STRATEGIES: frozenset[Strategies] = frozenset({Strategies.IkarusFade})
SHORT_STRATEGY_KEYS: frozenset[str] = frozenset(
    {strategy.value for strategy in SHORT_STRATEGIES}
)


@dataclass(frozen=True)
class _MtmAccumulationContext:
    """Immutable lookup context for simulating daily MTM NAV returns."""

    calendar_positions: dict[pd.Timestamp, int]
    price_pivot: pd.DataFrame
    available_symbols: frozenset[str]


@dataclass
class _OpenMtmPosition:
    """Mutable per-trade state tracked during a single strategy's NAV simulation."""

    exit_idx: int
    symbol_col: int
    price_scale: float | None
    entry_price: float
    notional: float
    net_return: float
    direction_sign: float
    last_value: float


@dataclass(frozen=True)
class _TradeMtmRecord:
    """Typed per-trade record extracted from a normalized closed-trades frame."""

    entry_dt: pd.Timestamp
    exit_dt: pd.Timestamp
    symbol: str
    entry_price: float
    exit_price: float
    cost_return: float
    net_return: float
    direction_sign: float = 1.0


def to_naive_date(series: pd.Series) -> pd.Series:
    """Parses date/timestamp series to timezone-naive midnight Timestamps."""
    parsed = pd.to_datetime(series, format="mixed", errors="coerce")
    if hasattr(parsed.dt, "tz") and parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize()


def pivot_raw_price_history(price_history: pd.DataFrame | None) -> pd.DataFrame:
    """Pivots raw daily close prices once for reuse across walk-forward slices."""
    if price_history is None or price_history.empty:
        return pd.DataFrame()
    required = {"symbol", "date", "close"}
    if not required.issubset(price_history.columns):
        return pd.DataFrame()

    frame = price_history[["symbol", "date", "close"]].copy()
    frame["date"] = to_naive_date(frame["date"])
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "date", "close"])
    if frame.empty:
        return pd.DataFrame()

    return (
        frame.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="last"
        )
        .sort_index()
        .ffill()
    )


def align_price_pivot(
    price_history: pd.DataFrame | None,
    calendar: pd.DatetimeIndex,
    *,
    precomputed_price_pivot: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aligns a raw or pre-pivoted close-price matrix onto the target trading calendar."""
    if precomputed_price_pivot is not None and not precomputed_price_pivot.empty:
        return precomputed_price_pivot.reindex(calendar).ffill()
    if price_history is None or price_history.empty:
        return pd.DataFrame()
    if isinstance(price_history.index, pd.DatetimeIndex) and not {
        "symbol",
        "date",
        "close",
    }.issubset(price_history.columns):
        return price_history.reindex(calendar).ffill()
    pivoted = pivot_raw_price_history(price_history)
    if pivoted.empty:
        return pivoted
    return pivoted.reindex(calendar).ffill()


def build_trading_calendar(records: pd.DataFrame) -> pd.DatetimeIndex:
    """Builds a synchronous business-day calendar covering all normalized trade dates."""
    start_date = records["entry_dt"].min()
    end_date = records["exit_dt"].max()
    business_days = pd.bdate_range(start_date, end_date)
    trade_dates = pd.DatetimeIndex(
        sorted(set(records["entry_dt"]).union(set(records["exit_dt"])))
    )
    return business_days.union(trade_dates.difference(business_days)).sort_values()


def _normalize_mtm_dates_and_strategy(
    records: pd.DataFrame,
    *,
    require_known_strategy: bool,
) -> pd.DataFrame:
    """Normalizes strategy identifiers, entry/exit timestamps, and symbol columns."""
    if "strategy" in records.columns:
        records["strategy_key"] = records["strategy"].map(
            lambda raw: resolve_strategy_name(raw) if pd.notna(raw) else ""
        )
        records["strategy_enum"] = records["strategy"].map(
            lambda raw: resolve_strategy_enum(str(raw)) if pd.notna(raw) else None
        )
    else:
        records["strategy_key"] = "__portfolio__"
        records["strategy_enum"] = None

    if require_known_strategy:
        records = records[records["strategy_enum"].notna()].copy()
        if records.empty:
            return pd.DataFrame()

    if "exit_date" in records.columns:
        records["exit_dt"] = to_naive_date(records["exit_date"])
    elif "exit_date_dt" in records.columns:
        records["exit_dt"] = to_naive_date(records["exit_date_dt"])
    else:
        return pd.DataFrame()

    if "entry_date" in records.columns:
        records["entry_dt"] = to_naive_date(records["entry_date"]).fillna(
            records["exit_dt"]
        )
    else:
        records["entry_dt"] = records["exit_dt"]

    if "symbol" not in records.columns:
        records["symbol"] = ""
    return records


def prepare_mtm_trade_records(
    dataframe: pd.DataFrame,
    *,
    include_costs: bool = False,
    require_known_strategy: bool = False,
) -> pd.DataFrame:
    """Normalizes closed trades into MTM-ready records with gross or net returns."""
    if dataframe.empty:
        return pd.DataFrame()

    records = _normalize_mtm_dates_and_strategy(
        dataframe.copy(), require_known_strategy=require_known_strategy
    )
    if records.empty:
        return pd.DataFrame()

    records["entry_price_num"] = pd.to_numeric(
        records.get("entry_price", pd.Series(np.nan, index=records.index)),
        errors="coerce",
    )
    records["exit_price_num"] = pd.to_numeric(
        records.get("exit_price", pd.Series(np.nan, index=records.index)),
        errors="coerce",
    )
    records["initial_size_num"] = pd.to_numeric(
        records.get("initial_size", pd.Series(np.nan, index=records.index)),
        errors="coerce",
    )
    records["realized_pnl_num"] = pd.to_numeric(
        records.get("realized_pnl", pd.Series(0.0, index=records.index)),
        errors="coerce",
    ).fillna(0.0)

    valid_mask = (
        records["entry_dt"].notna()
        & records["exit_dt"].notna()
        & (records["entry_price_num"] > 0.0)
        & (records["initial_size_num"] > 0.0)
    )
    records = records[valid_mask].copy()
    if records.empty:
        return pd.DataFrame()

    records["notional"] = records["entry_price_num"] * records["initial_size_num"]
    if include_costs:
        records["cost_usd"] = (
            DEFAULT_COMMISSION_ROUND_TRIP_USD
            + (DEFAULT_SLIPPAGE_ROUND_TRIP_BPS / 10_000.0) * records["notional"]
        )
    else:
        records["cost_usd"] = 0.0

    records["net_return"] = (
        records["realized_pnl_num"] - records["cost_usd"]
    ) / records["notional"]
    records["cost_return"] = records["cost_usd"] / records["notional"]
    records["direction_sign"] = records["strategy_key"].map(
        lambda key: -1.0 if key in SHORT_STRATEGY_KEYS else 1.0
    )
    records["exit_price_resolved"] = records["exit_price_num"].fillna(
        records["entry_price_num"]
        + records["direction_sign"]
        * (records["realized_pnl_num"] / records["initial_size_num"])
    )
    return records


def build_daily_mtm_and_exposure(
    records: pd.DataFrame,
    strategy_keys: Sequence[str],
    calendar: pd.DatetimeIndex,
    price_pivot: pd.DataFrame,
    *,
    slot_caps: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes synchronized daily MTM NAV returns and overnight exposure matrices."""
    columns = list(strategy_keys)
    daily_returns = pd.DataFrame(0.0, index=calendar, columns=columns)
    overnight_exposure = pd.DataFrame(0.0, index=calendar, columns=columns)
    context = _MtmAccumulationContext(
        calendar_positions={day: idx for idx, day in enumerate(calendar)},
        price_pivot=price_pivot,
        available_symbols=(
            frozenset(price_pivot.columns) if not price_pivot.empty else frozenset()
        ),
    )
    calendar_values = calendar.values[:, None]
    caps_lookup = slot_caps if slot_caps is not None else SLOT_CAPS_BY_KEY

    for strategy_key in columns:
        group = records[records["strategy_key"] == strategy_key]
        if group.empty:
            continue
        slot_cap = float(caps_lookup.get(strategy_key, 1.0))

        active_overnight = (group["entry_dt"].values <= calendar_values) & (
            group["exit_dt"].values > calendar_values
        )
        overnight_exposure[strategy_key] = active_overnight.sum(axis=1) / slot_cap
        daily_returns[strategy_key] = _simulate_strategy_nav_returns(
            group, slot_cap, len(calendar), context
        )

    return daily_returns, overnight_exposure


def _resolve_trade_price_scale(
    trade_record: _TradeMtmRecord,
    entry_idx: int,
    exit_idx: int,
    context: _MtmAccumulationContext,
) -> tuple[int, float | None]:
    """Resolves a split-normalized price scale or returns None for closed-trade fallback."""
    if entry_idx >= exit_idx or trade_record.symbol not in context.available_symbols:
        return -1, None

    symbol_col = int(context.price_pivot.columns.get_loc(trade_record.symbol))
    close_at_entry = float(context.price_pivot.iat[entry_idx, symbol_col])
    close_at_exit = float(context.price_pivot.iat[exit_idx, symbol_col])
    if (
        not np.isfinite(close_at_entry)
        or close_at_entry <= 0.0
        or not np.isfinite(close_at_exit)
        or close_at_exit <= 0.0
        or trade_record.exit_price <= 0.0
    ):
        return -1, None

    entry_ratio = close_at_entry / trade_record.entry_price
    exit_ratio = close_at_exit / trade_record.exit_price
    if (
        abs(entry_ratio - 1.0) <= SPLIT_MISMATCH_TOLERANCE
        and abs(exit_ratio - 1.0) <= SPLIT_MISMATCH_TOLERANCE
    ):
        return symbol_col, 1.0

    if (
        exit_ratio > 0.0
        and abs((entry_ratio / exit_ratio) - 1.0) <= SPLIT_CONSISTENCY_TOLERANCE
    ):
        return symbol_col, trade_record.exit_price / close_at_exit

    return -1, None


def _group_trade_entries_by_day(
    group: pd.DataFrame,
    context: _MtmAccumulationContext,
) -> dict[int, list[tuple[int, int, int, float | None, _TradeMtmRecord]]]:
    """Indexes trade records by entry calendar index with pre-resolved split scales."""
    entries_by_day: dict[
        int, list[tuple[int, int, int, float | None, _TradeMtmRecord]]
    ] = {}
    trade_slice = group[
        [
            "entry_dt",
            "exit_dt",
            "symbol",
            "entry_price_num",
            "exit_price_resolved",
            "cost_return",
            "net_return",
            "direction_sign",
        ]
    ]
    for (
        entry_dt,
        exit_dt,
        symbol,
        entry_price,
        exit_price,
        cost_return,
        net_return,
        direction_sign,
    ) in trade_slice.itertuples(index=False, name=None):
        record = _TradeMtmRecord(
            entry_dt=entry_dt,
            exit_dt=exit_dt,
            symbol=str(symbol),
            entry_price=float(entry_price),
            exit_price=float(exit_price),
            cost_return=float(cost_return),
            net_return=float(net_return),
            direction_sign=float(direction_sign),
        )
        entry_idx = context.calendar_positions[record.entry_dt]
        exit_idx = context.calendar_positions[record.exit_dt]
        symbol_col, price_scale = _resolve_trade_price_scale(
            record, entry_idx, exit_idx, context
        )
        entries_by_day.setdefault(entry_idx, []).append(
            (entry_idx, exit_idx, symbol_col, price_scale, record)
        )
    return entries_by_day


def _mark_and_close_positions(
    open_positions: list[_OpenMtmPosition],
    day_idx: int,
    price_pivot: pd.DataFrame,
) -> tuple[list[_OpenMtmPosition], float, float]:
    """Marks surviving positions to market and settles positions exiting on day_idx."""
    surviving: list[_OpenMtmPosition] = []
    open_value = 0.0
    settled_cash = 0.0
    for position in open_positions:
        if day_idx >= position.exit_idx:
            settled_cash += position.notional * (1.0 + position.net_return)
            continue
        if position.price_scale is not None:
            raw_close = float(price_pivot.iat[day_idx, position.symbol_col])
            if np.isfinite(raw_close) and raw_close > 0.0:
                scaled_price = raw_close * position.price_scale
                price_return = (
                    position.direction_sign
                    * (scaled_price - position.entry_price)
                    / position.entry_price
                )
                position.last_value = position.notional * (1.0 + price_return)
        open_value += position.last_value
        surviving.append(position)
    return surviving, open_value, settled_cash


def _simulate_strategy_nav_returns(
    group: pd.DataFrame,
    slot_cap: float,
    calendar_length: int,
    context: _MtmAccumulationContext,
) -> np.ndarray:
    """Simulates daily Cash + Open-Positions NAV returns for a single strategy."""
    entries_by_day = _group_trade_entries_by_day(group, context)
    cash = 1.0
    previous_nav = 1.0
    open_positions: list[_OpenMtmPosition] = []
    daily_returns = np.zeros(calendar_length, dtype=float)

    for day_idx in range(calendar_length):
        for entry_idx, exit_idx, symbol_col, price_scale, record in entries_by_day.get(
            day_idx, ()
        ):
            notional = max(previous_nav, 0.0) / slot_cap
            if entry_idx == exit_idx:
                cash += notional * record.net_return
            else:
                cash -= notional
                open_positions.append(
                    _OpenMtmPosition(
                        exit_idx=exit_idx,
                        symbol_col=symbol_col,
                        price_scale=price_scale,
                        entry_price=record.entry_price,
                        notional=notional,
                        net_return=record.net_return,
                        direction_sign=record.direction_sign,
                        last_value=notional,
                    )
                )

        open_positions, open_value, settled_cash = _mark_and_close_positions(
            open_positions, day_idx, context.price_pivot
        )
        cash += settled_cash
        current_nav = cash + open_value
        daily_returns[day_idx] = (
            (current_nav - previous_nav) / previous_nav
            if previous_nav > MIN_POSITIVE_NAV
            else 0.0
        )
        previous_nav = current_nav

    return daily_returns


def build_group_daily_mtm_returns(
    dataframe: pd.DataFrame,
    strategy_groups: StrategyGroups,
    *,
    precomputed_price_pivot: pd.DataFrame | None = None,
    include_costs: bool = False,
    slot_caps: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Builds daily slot-normalized MTM returns aggregated by UI strategy group."""
    group_names = list(strategy_groups.keys())
    records = prepare_mtm_trade_records(dataframe, include_costs=include_costs)
    if records.empty:
        return pd.DataFrame(columns=group_names)

    strategy_keys = sorted(
        {str(key) for key in records["strategy_key"].unique() if key}
    )
    if not strategy_keys:
        return pd.DataFrame(columns=group_names)

    calendar = build_trading_calendar(records)
    price_pivot = align_price_pivot(
        None, calendar, precomputed_price_pivot=precomputed_price_pivot
    )
    daily_by_key, _ = build_daily_mtm_and_exposure(
        records, strategy_keys, calendar, price_pivot, slot_caps=slot_caps
    )

    group_columns: dict[str, pd.Series] = {}
    for group_name, filters in strategy_groups.items():
        normalized_filters = {resolve_strategy_name(item) for item in filters}
        matching_keys = [key for key in strategy_keys if key in normalized_filters]
        if not matching_keys:
            group_columns[group_name] = pd.Series(0.0, index=calendar)
        elif len(matching_keys) == 1:
            group_columns[group_name] = daily_by_key[matching_keys[0]]
        else:
            group_columns[group_name] = daily_by_key[matching_keys].mean(axis=1)

    return pd.DataFrame(group_columns, index=calendar)


def compound_daily_returns_pct(daily_returns: pd.Series) -> float:
    """Compounds a sequence of daily decimal returns into a percentage return."""
    if daily_returns.empty:
        return 0.0
    factors = np.maximum(0.0, 1.0 + daily_returns.to_numpy(dtype=float))
    return float((np.prod(factors) - 1.0) * 100.0)
