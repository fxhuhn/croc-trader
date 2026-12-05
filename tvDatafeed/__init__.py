# ruff: noqa: N999
"""Vendored TradingView historical data client.

Based on tvdatafeed 2.1.0 (MIT License, see tvDatafeed/LICENSE).
Vendored into this repository after the upstream GitHub repository
(rongardF/tvdatafeed) became unavailable.
"""

from .main import Interval, TvDatafeed

__all__ = ["Interval", "TvDatafeed"]
