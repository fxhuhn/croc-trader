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
    """Immutable lookup context for booking trade MTM returns into a matrix."""

    calendar_positions: dict[pd.Timestamp, int]
    price_pivot: pd.DataFrame
    available_symbols: frozenset[str]
    daily_returns: pd.DataFrame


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
    """Computes synchronized daily MTM returns and overnight exposure matrices."""
    columns = list(strategy_keys)
    daily_returns = pd.DataFrame(0.0, index=calendar, columns=columns)
    overnight_exposure = pd.DataFrame(0.0, index=calendar, columns=columns)
    context = _MtmAccumulationContext(
        calendar_positions={day: idx for idx, day in enumerate(calendar)},
        price_pivot=price_pivot,
        available_symbols=(
            frozenset(price_pivot.columns) if not price_pivot.empty else frozenset()
        ),
        daily_returns=daily_returns,
    )
    calendar_values = calendar.values[:, None]
    caps_lookup = slot_caps if slot_caps is not None else SLOT_CAPS_BY_KEY

    for col_index, strategy_key in enumerate(columns):
        group = records[records["strategy_key"] == strategy_key]
        if group.empty:
            continue
        slot_cap = float(caps_lookup.get(strategy_key, 1.0))

        active_overnight = (group["entry_dt"].values <= calendar_values) & (
            group["exit_dt"].values > calendar_values
        )
        overnight_exposure[strategy_key] = active_overnight.sum(axis=1) / slot_cap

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
            _accumulate_trade_daily_returns(record, col_index, slot_cap, context)

    return daily_returns, overnight_exposure


def _accumulate_trade_daily_returns(
    trade_record: _TradeMtmRecord,
    col_index: int,
    slot_cap: float,
    context: _MtmAccumulationContext,
) -> None:
    """Books a single trade's daily MTM path (or closed-trade fallback) into the matrix."""
    entry_idx = context.calendar_positions[trade_record.entry_dt]
    exit_idx = context.calendar_positions[trade_record.exit_dt]

    if entry_idx == exit_idx or trade_record.symbol not in context.available_symbols:
        context.daily_returns.iat[exit_idx, col_index] += (
            trade_record.net_return / slot_cap
        )
        return

    symbol_col = int(context.price_pivot.columns.get_loc(trade_record.symbol))
    previous_price = trade_record.entry_price
    sign = trade_record.direction_sign
    for day_idx in range(entry_idx, exit_idx):
        close_price = float(context.price_pivot.iat[day_idx, symbol_col])
        if np.isfinite(close_price) and close_price > 0.0:
            context.daily_returns.iat[day_idx, col_index] += (
                sign * ((close_price - previous_price) / trade_record.entry_price)
            ) / slot_cap
            previous_price = close_price

    context.daily_returns.iat[exit_idx, col_index] += (
        sign * ((trade_record.exit_price - previous_price) / trade_record.entry_price)
        - trade_record.cost_return
    ) / slot_cap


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
