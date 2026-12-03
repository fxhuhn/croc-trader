"""Portfolio metrics, 5-day PnL deltas, trade grouping, and index/weekday stats."""

import logging
from typing import cast

import pandas as pd

from ...const import IndexAliases, TargetColumn
from ...tools import metrics
from .view_models import HistoryTradeGroup, SymbolTradeGroup, TradeViewData

logger = logging.getLogger(__name__)

CRITICAL_STOP_LOSS_THRESHOLD: float = 0.01
MIN_SERIES_LENGTH_FOR_SQN: int = 2
MIN_ROWS_FOR_PREVIOUS_CANDLE: int = 2


def _calculate_trade_risk(trade: TradeViewData) -> float:
    """Calculates trade risk denominator for R-multiple calculations."""
    entry = float(trade.get("entry_price") or 0.0)
    size = float(trade.get("initial_size") or 0.0)
    stop_val = trade.get("current_stop_loss") or trade.get("stop_loss") or 0.0
    stop = float(str(stop_val))
    if entry > 0 and stop > 0 and entry != stop:
        return abs(entry - stop) * size
    if entry > 0 and size > 0:
        return entry * size * 0.05
    return 1.0


def calculate_closed_trades_portfolio_metrics(
    closed_trades: list[TradeViewData],
) -> tuple[float, float, float]:
    """Computes win_rate, profit_factor, and SQN from closed trades.

    Returns:
        tuple[float, float, float]: (win_rate, profit_factor, sqn)
    """
    try:
        pnl_series = pd.Series(
            [float(t.get("realized_pnl") or 0.0) for t in closed_trades]
        )
        win_rate = (
            metrics.calculate_win_rate(pnl_series) if not pnl_series.empty else 0.0
        )
        profit_factor = (
            metrics.calculate_profit_factor(pnl_series) if not pnl_series.empty else 0.0
        )

        r_list: list[float] = []
        for trade in closed_trades:
            pnl = float(trade.get("realized_pnl") or 0.0)
            risk = _calculate_trade_risk(trade)
            r_list.append(pnl / risk if risk > 0 else 0.0)

        sqn = (
            metrics.calculate_sqn(pd.Series(r_list))
            if len(r_list) >= MIN_SERIES_LENGTH_FOR_SQN
            else 0.0
        )
        return win_rate, profit_factor, sqn
    except Exception as err:
        logger.debug(
            "Failed to calculate closed trade metrics for portfolio summary: %s",
            err,
        )
        return 0.0, 0.0, 0.0


def _extract_past_price_and_date(rows: pd.DataFrame) -> tuple[float, str]:
    """Extracts reference past price and ISO date string from historical rows."""
    past_row = (
        rows.iloc[-2] if len(rows) >= MIN_ROWS_FOR_PREVIOUS_CANDLE else rows.iloc[0]
    )
    past_date_str = str(past_row["date"]).split("T")[0].split(" ")[0]
    return float(past_row["close"]), past_date_str


def _calculate_directional_price_diff(
    past_price: float, current_price: float, direction: str
) -> float:
    """Calculates price difference based on long or short trade direction."""
    if direction == "short":
        return past_price - current_price
    return current_price - past_price


def calculate_single_trade_5d_change(trade: TradeViewData, rows: pd.DataFrame) -> float:
    """Calculates the 5-day Open PnL delta for a single trade given historical price rows."""
    if rows.empty:
        return float(trade.get("unrealized_pnl") or 0.0)

    past_price, past_date_str = _extract_past_price_and_date(rows)

    entry_date_str = str(trade.get("entry_date") or "").split("T")[0].split(" ")[0]
    if entry_date_str and entry_date_str > past_date_str:
        return float(trade.get("unrealized_pnl") or 0.0)

    initial_size = float(trade.get("initial_size") or 0.0)
    current_price_val = trade.get("current_price")
    current_price = (
        float(str(current_price_val)) if current_price_val is not None else past_price
    )
    direction = str(trade.get("context", {}).get("direction", "long")).lower()
    return (
        _calculate_directional_price_diff(past_price, current_price, direction)
        * initial_size
    )


def _resolve_target_price_from_context(context_dict: dict[str, object]) -> float:
    """Extracts target price using hierarchy of target columns."""
    for key in (
        TargetColumn.TARGET_PRICE,
        TargetColumn.TP3,
        TargetColumn.TAKE_PROFIT_3,
        TargetColumn.TP1,
        TargetColumn.TAKE_PROFIT_1,
    ):
        if value := context_dict.get(key):
            try:
                return float(str(value))
            except (ValueError, TypeError):
                continue
    return 0.0


def _calculate_target_progress(
    current_price: float, stop_loss: float, target_price: float
) -> float:
    """Calculates trade progress from stop loss to target price (0-100%)."""
    if stop_loss > 0.0 and target_price > 0.0 and stop_loss != target_price:
        total_range = target_price - stop_loss
        current_distance = current_price - stop_loss
        percentage_value = (current_distance / total_range) * 100
        return max(0.0, min(100.0, percentage_value))
    return 0.0


def _is_stop_loss_critical(current_price: float, stop_loss: float) -> bool:
    """Determines whether current price is critically close to stop loss (< 1%)."""
    if stop_loss > 0.0 and current_price > 0.0:
        distance = abs(current_price - stop_loss)
        return (distance / current_price) < CRITICAL_STOP_LOSS_THRESHOLD
    return False


def _resolve_lookback_start_date(anchor: object | None, lookback_days: int = 60) -> str:
    """Computes lookback start date ISO string from anchor date or current time."""
    now_dt = pd.Timestamp.now()
    if not anchor:
        return str((now_dt - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d"))
    try:
        return str(
            (pd.Timestamp(anchor) - pd.Timedelta(days=lookback_days)).strftime(
                "%Y-%m-%d"
            )
        )
    except (ValueError, TypeError):
        return str((now_dt - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d"))


def _update_statistics(statistics_dict: dict[str, object], pnl: float) -> None:
    """Updates an aggregated statistics bucket with a single trade's PnL."""
    count_val = int(cast(int | float, statistics_dict.get("count", 0))) + 1
    pnl_val = float(cast(int | float, statistics_dict.get("pnl", 0.0))) + pnl
    statistics_dict["count"] = count_val
    statistics_dict["pnl"] = pnl_val
    if pnl > 0:
        win_val = int(cast(int | float, statistics_dict.get("win", 0))) + 1
        statistics_dict["win"] = win_val
    else:
        loss_val = int(cast(int | float, statistics_dict.get("loss", 0))) + 1
        statistics_dict["loss"] = loss_val


def group_trades_by_symbol(
    trades: list[TradeViewData],
) -> list[dict[str, object]]:
    """Groups active trades by symbol."""
    grouped: dict[str, SymbolTradeGroup] = {}
    for trade in trades:
        symbol = str(trade.get("symbol", ""))
        if symbol not in grouped:
            grouped[symbol] = {
                "symbol": symbol,
                "total_pnl": 0.0,
                "total_invested": 0.0,
                "total_pnl_percentage": 0.0,
                "variants": [],
                "variant_05": None,
                "variant_10": None,
                "total_quantity": 0,
                "max_days": 0,
                "green_candle_count": 0,
            }
        grouped[symbol]["variants"].append(trade)

        strategy_name = str(trade.get("strategy") or "")
        if "0.5" in strategy_name:
            grouped[symbol]["variant_05"] = trade
        elif "1.0" in strategy_name:
            grouped[symbol]["variant_10"] = trade

        current_size = int(float(str(trade.get("current_size") or 0)))
        grouped[symbol]["total_quantity"] += current_size

        days_held = int(float(str(trade.get("days_held") or 0)))
        grouped[symbol]["max_days"] = max(grouped[symbol]["max_days"], days_held)

        candle_count = int(float(str(trade.get("green_candle_count") or 0)))
        grouped[symbol]["green_candle_count"] = max(
            grouped[symbol]["green_candle_count"], candle_count
        )

        unrealized_pnl = float(trade.get("unrealized_pnl") or 0.0)
        entry_price = float(trade.get("entry_price") or 0.0)
        initial_size = float(trade.get("initial_size") or 0.0)
        grouped[symbol]["total_pnl"] += unrealized_pnl
        grouped[symbol]["total_invested"] += entry_price * initial_size

    for group in grouped.values():
        if group["total_invested"] > 0:
            group["total_pnl_percentage"] = (
                group["total_pnl"] / group["total_invested"]
            ) * 100

    sorted_groups = sorted(grouped.values(), key=lambda x: str(x["symbol"]))
    return [cast(dict[str, object], g) for g in sorted_groups]


def group_trades_history(
    trades: list[TradeViewData],
) -> list[dict[str, object]]:
    """Groups closed trades by Symbol + Entry Date."""
    grouped: dict[tuple[str, str], HistoryTradeGroup] = {}

    for trade in trades:
        entry_date_key = str(trade.get("display_entry", "-"))
        if entry_date_key == "-" and trade.get("context", {}).get("setup_date"):
            entry_date_key = str(trade["context"]["setup_date"]).split(" ")[0]

        symbol = str(trade.get("symbol", ""))
        key = (symbol, entry_date_key)
        display_index = str(trade.get("context", {}).get("indices", ""))
        exit_date_str = str(trade.get("exit_date") or "")

        if key not in grouped:
            grouped[key] = {
                "symbol": symbol,
                "entry_date": entry_date_key,
                "max_exit": exit_date_str,
                "display_index": display_index,
                "trades": [],
            }

        grouped[key]["trades"].append(trade)
        grouped[key]["max_exit"] = max(grouped[key]["max_exit"], exit_date_str)

    sorted_history = sorted(
        grouped.values(), key=lambda x: str(x["max_exit"]), reverse=True
    )
    return [cast(dict[str, object], h) for h in sorted_history]


def compute_index_stats(
    trades: list[TradeViewData],
) -> dict[str, dict[str, object]]:
    """Aggregates PnL statistics by Index (SPX, NDX, etc.)."""
    statistics: dict[str, dict[str, object]] = {
        IndexAliases.SPX.value: {
            "name": IndexAliases.SPX.value,
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
        },
        IndexAliases.NDX.value: {
            "name": IndexAliases.NDX.value,
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
        },
        IndexAliases.DOW.value: {
            "name": IndexAliases.DOW.value,
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
        },
        IndexAliases.RUS.value: {
            "name": IndexAliases.RUS.value,
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
        },
        IndexAliases.NO_INDEX.value: {
            "name": IndexAliases.NO_INDEX.value,
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
        },
    }

    for trade in trades:
        pnl = float(trade.get("realized_pnl") or 0.0)
        raw_indices = str(trade.get("context", {}).get("indices", ""))
        matched = False

        if IndexAliases.SPX in raw_indices:
            _update_statistics(statistics[IndexAliases.SPX.value], pnl)
            matched = True
        if IndexAliases.NDX in raw_indices:
            _update_statistics(statistics[IndexAliases.NDX.value], pnl)
            matched = True
        if IndexAliases.DOW in raw_indices:
            _update_statistics(statistics[IndexAliases.DOW.value], pnl)
            matched = True
        if IndexAliases.RUS in raw_indices:
            _update_statistics(statistics[IndexAliases.RUS.value], pnl)
            matched = True

        if not matched:
            _update_statistics(statistics[IndexAliases.NO_INDEX.value], pnl)

    for item in statistics.values():
        cnt = int(cast(int | float, item["count"]))
        total_pnl = float(cast(int | float, item["pnl"]))
        item["average_pnl"] = total_pnl / cnt if cnt > 0 else 0.0

    return statistics


def compute_weekday_stats(
    trades: list[TradeViewData],
) -> dict[int, dict[str, object]]:
    """Aggregates PnL statistics by entry weekday."""
    weekdays = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday",
    }

    statistics: dict[int, dict[str, object]] = {
        i: {
            "name": weekdays[i],
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        }
        for i in range(7)
    }

    for trade in trades:
        raw_pnl = trade.get("realized_pnl")
        try:
            pnl = float(raw_pnl) if raw_pnl is not None else 0.0
        except (ValueError, TypeError):
            pnl = 0.0

        entry_date_str = trade.get("entry_date")
        if not entry_date_str:
            continue

        try:
            weekday_idx = pd.Timestamp(entry_date_str).weekday()
            if weekday_idx in statistics:
                _update_statistics(statistics[weekday_idx], pnl)
        except Exception as err:
            logger.warning(
                "Could not parse entry date '%s' for weekday analysis: %s",
                entry_date_str,
                err,
            )

    for item in statistics.values():
        cnt = int(cast(int | float, item["count"]))
        total_pnl = float(cast(int | float, item["pnl"]))
        item["average_pnl"] = total_pnl / cnt if cnt > 0 else 0.0

    return statistics
