"""Pure trade chart candle builder and date-snapping helpers."""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go

from ...tools.trading_calendar import get_current_us_trading_date
from .view_models import (
    TradeCandleRecord,
    TradeChartContext,
    TradeChartPayload,
    TradeViewData,
)


def _snap_to_trading_day(
    target_date: str, available_dates: Sequence[str]
) -> str | None:
    """Snaps an ISO date string to the nearest trading day in the candle series."""
    if not available_dates:
        return None
    clean_target = target_date[:10]
    if clean_target in available_dates:
        return clean_target
    future_dates = [
        date_str for date_str in available_dates if date_str >= clean_target
    ]
    if future_dates:
        return future_dates[0]
    return available_dates[-1]


def _calculate_chart_date_range(
    entry_str: str | None, exit_str: str | None
) -> tuple[str, str]:
    """Calculates lookback start and lookahead end dates for historical chart retrieval."""
    if entry_str:
        try:
            entry_datetime = datetime.strptime(entry_str, "%Y-%m-%d")
            start_date = (entry_datetime - timedelta(days=35)).strftime("%Y-%m-%d")
        except ValueError:
            start_date = "2020-01-01"
    else:
        start_date = "2020-01-01"

    if exit_str:
        try:
            exit_datetime = datetime.strptime(exit_str, "%Y-%m-%d")
            end_date = (exit_datetime + timedelta(days=15)).strftime("%Y-%m-%d")
        except ValueError:
            end_date = "2099-12-31"
    else:
        end_date = (get_current_us_trading_date() + timedelta(days=2)).strftime(
            "%Y-%m-%d"
        )

    return start_date, end_date


def _format_iso_date(value: object) -> str:
    """Formats a date-like object into an ISO YYYY-MM-DD string."""
    if hasattr(value, "strftime"):
        return str(value.strftime("%Y-%m-%d"))
    return str(value)[:10]


def _figure_to_html(figure: go.Figure) -> str:
    """Serializes a Plotly Figure into an embeddable HTML fragment."""
    return str(
        figure.to_html(
            full_html=False,
            include_plotlyjs="cdn",
            config={"displayModeBar": False},
        )
    )


def _build_chart_candles(dataframe: pd.DataFrame) -> list[TradeCandleRecord]:
    """Builds clean typed candle dictionaries from a price DataFrame."""
    candles: list[TradeCandleRecord] = []
    for row in dataframe.itertuples():
        candles.append(
            TradeCandleRecord(
                time=_format_iso_date(row.date),
                open=round(float(row.open), 2),
                high=round(float(row.high), 2),
                low=round(float(row.low), 2),
                close=round(float(row.close), 2),
                volume=int(getattr(row, "volume", 0) or 0),
            )
        )
    return candles


def _resolve_trade_direction(trade_view: TradeViewData) -> str:
    """Extracts normalized trade direction ('long' or 'short') from TradeViewData."""
    context = trade_view.get("context")
    if isinstance(context, dict):
        raw_direction = str(context.get("direction") or "long").lower().strip()
        if raw_direction == "short":
            return "short"
    return "long"


def _build_empty_chart_context(
    trade_view: TradeViewData, target_price: float | None
) -> TradeChartContext:
    """Builds an empty TradeChartContext when no market candles are available."""
    empty_payload = TradeChartPayload(
        candles=[],
        entry_date=None,
        exit_date=None,
        entry_price=None,
        exit_price=None,
        target_price=target_price,
        exit_reason="",
        is_profitable=True,
        direction=_resolve_trade_direction(trade_view),
    )
    return TradeChartContext(
        trade=trade_view,
        chart_payload=empty_payload,
        candles_json="[]",
        entry_date=None,
        exit_date=None,
        target_price=target_price,
        is_empty=True,
    )


def build_trade_chart_context(
    raw_trade: dict[str, object],
    trade_view: TradeViewData,
    market_dataframe: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> TradeChartContext:
    """Constructs the complete TradeChartContext from trade view and market candles."""
    raw_target = raw_trade.get("current_target")
    target_price = (
        float(str(raw_target)) if raw_target and float(str(raw_target)) > 0 else None
    )

    if market_dataframe.empty:
        return _build_empty_chart_context(trade_view, target_price)

    filtered = market_dataframe[
        (market_dataframe["date"] >= start_date)
        & (market_dataframe["date"] <= end_date)
    ]
    if filtered.empty:
        return _build_empty_chart_context(trade_view, target_price)

    entry_raw = raw_trade.get("entry_date")
    entry_str = str(entry_raw)[:10] if entry_raw else None
    exit_raw = raw_trade.get("exit_date")
    exit_str = str(exit_raw)[:10] if exit_raw else None

    available_dates: list[str] = [
        _format_iso_date(row_date) for row_date in filtered["date"]
    ]
    snapped_entry = (
        _snap_to_trading_day(entry_str, available_dates) if entry_str else None
    )
    snapped_exit = _snap_to_trading_day(exit_str, available_dates) if exit_str else None
    candles = _build_chart_candles(filtered)

    raw_entry = trade_view.get("entry_price")
    entry_price_val = float(raw_entry) if raw_entry is not None else None
    raw_exit = trade_view.get("exit_price")
    exit_price_val = float(raw_exit) if raw_exit is not None else None
    realized_pnl_val = float(trade_view.get("realized_pnl") or 0.0)
    chart_payload = TradeChartPayload(
        candles=candles,
        entry_date=snapped_entry,
        exit_date=snapped_exit,
        entry_price=entry_price_val,
        exit_price=exit_price_val,
        target_price=target_price,
        exit_reason=str(trade_view.get("exit_reason") or ""),
        is_profitable=realized_pnl_val >= 0.0,
        direction=_resolve_trade_direction(trade_view),
    )

    return TradeChartContext(
        trade=trade_view,
        chart_payload=chart_payload,
        candles_json=json.dumps(candles),
        entry_date=snapped_entry,
        exit_date=snapped_exit,
        target_price=target_price,
        is_empty=False,
    )


def render_sparkline(dates: list[str], prices: list[float], is_positive: bool) -> str:
    """Generates a minimalistic Plotly sparkline HTML fragment."""
    color = "#10b981" if is_positive else "#ef4444"
    fill_color = "rgba(16, 185, 129, 0.1)" if is_positive else "rgba(239, 68, 68, 0.1)"

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=prices,
            mode="lines",
            line={"color": color, "width": 2, "shape": "spline", "smoothing": 1.3},
            fill="tozeroy",
            fillcolor=fill_color,
            hoverinfo="skip",
        )
    )

    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False},
        yaxis={"visible": False},
        showlegend=False,
        height=50,
        width=120,
    )
    return _figure_to_html(figure)


def render_donut_chart(
    labels: list[str], values: list[float], colors: list[str]
) -> str:
    """Generates a Plotly donut chart HTML fragment."""
    figure = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.8,
                textinfo="none",
                hoverinfo="label+percent+value",
                marker={"colors": colors},
                sort=False,
            )
        ]
    )

    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=200,
    )
    return _figure_to_html(figure)
