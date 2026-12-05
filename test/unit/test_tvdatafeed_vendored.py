"""Unit tests for the vendored tvDatafeed TradingView client."""

from unittest.mock import MagicMock, patch

import pytest

from tvDatafeed import Interval, TvDatafeed


@pytest.mark.tier1
def test_format_symbol_variants() -> None:
    """Symbol formatting preserves explicit exchange, adds exchange, or appends futures suffix."""
    assert TvDatafeed._format_symbol("NASDAQ:AAPL", "NYSE") == "NASDAQ:AAPL"
    assert TvDatafeed._format_symbol("AAPL", "NASDAQ") == "NASDAQ:AAPL"
    assert TvDatafeed._format_symbol("MNQ", "CME_MINI", contract=1) == "CME_MINI:MNQ1!"


@pytest.mark.tier1
def test_create_dataframe_parses_ohlcv_and_handles_missing_volume() -> None:
    """Raw TradingView series payload parses into indexed OHLCV DataFrame."""
    raw_payload = (
        '"s":[{"i":0,"v":[1700000000.0,100.0,105.0,99.0,104.5,12345.0]},'
        '{"i":1,"v":[1700086400.0,104.5,106.0,103.0,105.5,]}]}'
    )
    dataframe = TvDatafeed._create_dataframe(raw_payload, "NASDAQ:AAPL")

    assert dataframe is not None
    assert list(dataframe.columns) == [
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert len(dataframe) == 2
    assert dataframe.iloc[0]["symbol"] == "NASDAQ:AAPL"
    assert dataframe.iloc[0]["close"] == pytest.approx(104.5)
    assert dataframe.iloc[0]["volume"] == pytest.approx(12345.0)
    assert dataframe.iloc[1]["volume"] == pytest.approx(0.0)


@pytest.mark.tier1
def test_create_dataframe_returns_none_on_missing_series() -> None:
    """Missing series payload returns None instead of raising."""
    assert TvDatafeed._create_dataframe("no series here", "NASDAQ:AAPL") is None


@pytest.mark.tier1
def test_get_hist_fetches_bars_and_closes_websocket() -> None:
    """get_hist subscribes, parses bars, and always closes the websocket."""
    fake_ws = MagicMock()
    fake_ws.recv.side_effect = [
        '"s":[{"i":0,"v":[1700000000.0,10.0,12.0,9.5,11.0,500.0]}]}',
        '{"m":"series_completed","p":[]}',
    ]

    with patch("tvDatafeed.main.create_connection", return_value=fake_ws):
        client = TvDatafeed()
        result = client.get_hist(
            symbol="AAPL",
            exchange="NASDAQ",
            interval=Interval.in_daily,
            n_bars=1,
        )

    assert result is not None
    assert len(result) == 1
    assert result.iloc[0]["close"] == pytest.approx(11.0)
    fake_ws.close.assert_called_once()
    assert client.ws is None
