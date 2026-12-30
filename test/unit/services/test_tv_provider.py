from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.models import MarketPrice
from app.services.market.tv_provider import TradingViewDataProvider


def test_market_price_from_tradingview() -> None:
    row = {
        "date": "2026-07-29",
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 5000,
    }
    price = MarketPrice.from_tradingview("BRK-B", row)

    assert price.symbol == "BRK-B"
    assert price.date == "2026-07-29"
    assert price.close == 104.0
    assert price.provider == "tradingview"
    assert price.timeframe == "1D"


def test_market_price_from_tradingview_invalid_close() -> None:
    row = {"date": "2026-07-29", "close": -1.0}
    with pytest.raises(ValueError, match="Negative close price"):
        MarketPrice.from_tradingview("AAPL", row)


@patch("app.services.market.tv_provider.time.sleep")
@patch("app.services.market.tv_provider.TvDatafeed")
def test_tv_provider_missing_exchange_warning(
    mock_tv_cls: MagicMock,
    mock_sleep: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_instance = MagicMock()
    mock_instance.get_hist.return_value = None
    mock_tv_cls.return_value = mock_instance

    provider = TradingViewDataProvider(retry_delay_seconds=0.0)

    with caplog.at_level("WARNING"):
        records = provider.fetch_symbol_history("NONEXISTENT_SYMBOL_XYZ_123")

    assert records == []
    assert (
        "TradingView returned empty data for NONEXISTENT_SYMBOL_XYZ_123" in caplog.text
    )


@patch("app.services.market.tv_provider.mapper")
def test_tv_provider_fetch_symbol_history_success(
    mock_mapper: MagicMock,
) -> None:
    mock_mapper.get_exchange.return_value = "NYSE"

    dummy_df = pd.DataFrame(
        {
            "open": [100.0],
            "high": [105.0],
            "low": [99.0],
            "close": [104.0],
            "volume": [5000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv_instance = MagicMock()
    mock_tv_instance.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider()
    provider._tv = mock_tv_instance

    records = provider.fetch_symbol_history("BRK-B", number_of_bars=10)

    # Check that tv_symbol was passed as BRK.B
    mock_tv_instance.get_hist.assert_called_once()
    _, kwargs = mock_tv_instance.get_hist.call_args
    assert kwargs["symbol"] == "BRK.B"
    assert kwargs["exchange"] == "NYSE"

    assert len(records) == 1
    assert records[0]["symbol"] == "BRK-B"  # Mapped back to standard Yahoo format
    assert records[0]["close"] == 104.0


@patch("app.services.market.tv_provider.mapper")
def test_tv_provider_fetch_symbol_history_caret_stripped(
    mock_mapper: MagicMock,
) -> None:
    mock_mapper.get_exchange.return_value = "CBOE"

    dummy_df = pd.DataFrame(
        {
            "open": [15.0],
            "high": [16.0],
            "low": [14.5],
            "close": [15.5],
            "volume": [0],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv_instance = MagicMock()
    mock_tv_instance.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider()
    provider._tv = mock_tv_instance

    records = provider.fetch_symbol_history("^VIX", number_of_bars=10)

    # Check that tv_symbol was stripped of caret (VIX) and sent to CBOE
    mock_tv_instance.get_hist.assert_called_once()
    _, kwargs = mock_tv_instance.get_hist.call_args
    assert kwargs["symbol"] == "VIX"
    assert kwargs["exchange"] == "CBOE"

    assert len(records) == 1
    assert records[0]["symbol"] == "^VIX"  # Preserved as standard symbol in records
    assert records[0]["close"] == 15.5


def test_market_price_from_tradingview_datetime_key() -> None:
    """Verifies that MarketPrice parses 'datetime' key when 'date' is absent in TradingView records."""
    row = {
        "datetime": pd.Timestamp("2026-07-20 15:30:00"),
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 5000,
    }
    price = MarketPrice.from_tradingview("BRK-B", row)
    assert price.date == "2026-07-20"


@patch("app.services.market.tv_provider.mapper")
def test_tv_provider_multi_bar_date_preservation(mock_mapper: MagicMock) -> None:
    """Verifies that multi-bar fetches preserve distinct dates across all bars."""
    mock_mapper.get_exchange.return_value = "NASDAQ"

    dates = ["2026-07-20", "2026-07-21", "2026-07-22"]
    dummy_df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [99.0, 100.0, 101.0],
            "close": [104.0, 105.0, 106.0],
            "volume": [5000, 6000, 7000],
        },
        index=pd.DatetimeIndex(dates, name="datetime"),
    )

    mock_tv_instance = MagicMock()
    mock_tv_instance.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider()
    provider._tv = mock_tv_instance

    records = provider.fetch_symbol_history("AAPL", number_of_bars=3)
    prices = [MarketPrice.from_tradingview("AAPL", r) for r in records]

    parsed_dates = [p.date for p in prices]
    assert parsed_dates == ["2026-07-20", "2026-07-21", "2026-07-22"]
    assert len(set(parsed_dates)) == 3


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_retry_recovers_from_transient_error(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests that a transient exception on the first attempt is recovered by a retry."""
    mock_mapper.get_exchange.return_value = "NASDAQ"

    dummy_df = pd.DataFrame(
        {
            "open": [150.0],
            "high": [155.0],
            "low": [149.0],
            "close": [154.0],
            "volume": [10000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv_1 = MagicMock()
    mock_tv_1.get_hist.side_effect = RuntimeError("Connection timed out")

    mock_tv_2 = MagicMock()
    mock_tv_2.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider(max_retries=2, retry_delay_seconds=0.0)

    with patch.object(provider, "_get_instance", side_effect=[mock_tv_1, mock_tv_2]):
        records = provider.fetch_symbol_history("AAPL", number_of_bars=5)

    assert len(records) == 1
    assert records[0]["symbol"] == "AAPL"
    assert records[0]["close"] == 154.0
    mock_sleep.assert_called_with(0.5)  # Rate limiting delay at end of fetch


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_retry_recovers_from_empty_response(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests that an empty None response on the first attempt is recovered by a retry."""
    mock_mapper.get_exchange.return_value = "NYSE"

    dummy_df = pd.DataFrame(
        {
            "open": [200.0],
            "high": [205.0],
            "low": [198.0],
            "close": [204.0],
            "volume": [8000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv_1 = MagicMock()
    mock_tv_1.get_hist.return_value = None

    mock_tv_2 = MagicMock()
    mock_tv_2.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider(max_retries=2, retry_delay_seconds=0.0)

    with patch.object(provider, "_get_instance", side_effect=[mock_tv_1, mock_tv_2]):
        records = provider.fetch_symbol_history("IBM", number_of_bars=5)

    assert len(records) == 1
    assert records[0]["symbol"] == "IBM"
    assert records[0]["close"] == 204.0


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_retry_exhausted_returns_empty(
    mock_sleep: MagicMock, mock_mapper: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """Tests that if all retries fail, empty list is returned and warnings are logged."""
    mock_mapper.get_exchange.return_value = "NASDAQ"

    mock_tv_1 = MagicMock()
    mock_tv_1.get_hist.side_effect = RuntimeError("Remote host lost")

    mock_tv_2 = MagicMock()
    mock_tv_2.get_hist.side_effect = RuntimeError("Remote host lost")

    provider = TradingViewDataProvider(max_retries=2, retry_delay_seconds=0.0)

    with caplog.at_level("WARNING"):
        with patch.object(
            provider, "_get_instance", side_effect=[mock_tv_1, mock_tv_2]
        ):
            records = provider.fetch_symbol_history("FAIL_TICKER", number_of_bars=5)

    assert records == []
    assert "TradingView download error for symbol FAIL_TICKER" in caplog.text
    assert "after 2 attempts" in caplog.text


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_custom_retry_configuration(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests custom max_retries parameter configuration."""
    mock_mapper.get_exchange.return_value = "NASDAQ"

    dummy_df = pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv_1 = MagicMock()
    mock_tv_1.get_hist.return_value = None

    mock_tv_2 = MagicMock()
    mock_tv_2.get_hist.side_effect = RuntimeError("Socket timeout")

    mock_tv_3 = MagicMock()
    mock_tv_3.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider(max_retries=3, retry_delay_seconds=0.01)

    with patch.object(
        provider, "_get_instance", side_effect=[mock_tv_1, mock_tv_2, mock_tv_3]
    ):
        records = provider.fetch_symbol_history("PENNY", number_of_bars=5)

    assert len(records) == 1
    assert records[0]["symbol"] == "PENNY"
    assert records[0]["close"] == 10.5


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_multi_exchange_skips_retries_on_empty(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests that probing candidate exchanges skips retries when an exchange returns empty."""
    # Unknown exchange triggers candidate exchanges: ["NASDAQ", "NYSE", "AMEX"]
    mock_mapper.get_exchange.return_value = None
    mock_mapper.auto_discover_exchange.return_value = None

    dummy_df = pd.DataFrame(
        {
            "open": [50.0],
            "high": [52.0],
            "low": [49.0],
            "close": [51.5],
            "volume": [3000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv = MagicMock()
    # First call (NASDAQ) returns None; second call (NYSE) returns data
    mock_tv.get_hist.side_effect = [None, dummy_df]

    provider = TradingViewDataProvider(max_retries=2, retry_delay_seconds=0.0)

    with patch.object(provider, "_get_instance", return_value=mock_tv):
        records = provider.fetch_symbol_history("PSTG", number_of_bars=5)

    assert len(records) == 1
    assert records[0]["symbol"] == "PSTG"
    assert records[0]["close"] == 51.5
    # Crucial: get_hist should be called exactly twice (1x NASDAQ, 1x NYSE), not 2x on NASDAQ!
    assert mock_tv.get_hist.call_count == 2
    call_args_list = mock_tv.get_hist.call_args_list
    assert call_args_list[0].kwargs["exchange"] == "NASDAQ"
    assert call_args_list[1].kwargs["exchange"] == "NYSE"


def test_tv_provider_silences_tvdatafeed_logger() -> None:
    """Verifies that the noisy external tvDatafeed logger is clamped to CRITICAL."""
    import logging

    TradingViewDataProvider()
    assert logging.getLogger("tvDatafeed").level == logging.CRITICAL


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_uses_auto_discovered_exchange(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests that auto_discover_exchange is used if get_exchange returned None."""
    mock_mapper.get_exchange.return_value = None
    mock_mapper.auto_discover_exchange.return_value = "NYSE"

    dummy_df = pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv = MagicMock()
    mock_tv.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider()
    with patch.object(provider, "_get_instance", return_value=mock_tv):
        records = provider.fetch_symbol_history("NEW_STOCK", number_of_bars=5)

    assert len(records) == 1
    mock_mapper.auto_discover_exchange.assert_called_once_with("NEW_STOCK")
    mock_tv.get_hist.assert_called_once()
    assert mock_tv.get_hist.call_args.kwargs["exchange"] == "NYSE"


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_auto_learns_unmapped_exchange_on_success(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    """Tests that a successfully probed candidate exchange is registered with the mapper."""
    mock_mapper.get_exchange.return_value = None
    mock_mapper.auto_discover_exchange.return_value = None

    dummy_df = pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000],
        },
        index=pd.DatetimeIndex(["2026-07-29"]),
    )

    mock_tv = MagicMock()
    # Fails NASDAQ, succeeds NYSE
    mock_tv.get_hist.side_effect = [None, dummy_df]

    provider = TradingViewDataProvider()
    with patch.object(provider, "_get_instance", return_value=mock_tv):
        provider.fetch_symbol_history("UNMAPPED", number_of_bars=5)

    mock_mapper.register_exchange.assert_called_once_with("UNMAPPED", "NYSE")


@pytest.mark.parametrize(
    ("yahoo_symbol", "expected_tv_symbol"),
    [("MNQ=F", "MNQ1!"), ("MES=F", "MES1!")],
)
@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_continuous_futures_maps_to_cme_mini_without_mapper(
    mock_sleep: MagicMock,
    mock_mapper: MagicMock,
    yahoo_symbol: str,
    expected_tv_symbol: str,
) -> None:
    dummy_df = pd.DataFrame(
        {
            "open": [28000.0],
            "high": [28200.0],
            "low": [27900.0],
            "close": [28150.0],
            "volume": [1000],
        },
        index=pd.DatetimeIndex(["2026-12-30"]),
    )
    mock_tv = MagicMock()
    mock_tv.get_hist.return_value = dummy_df

    provider = TradingViewDataProvider()
    with patch.object(provider, "_get_instance", return_value=mock_tv):
        records = provider.fetch_symbol_history(yahoo_symbol, number_of_bars=5)

    assert len(records) == 1
    assert records[0]["symbol"] == yahoo_symbol
    mock_mapper.get_exchange.assert_not_called()
    mock_mapper.auto_discover_exchange.assert_not_called()
    mock_tv.get_hist.assert_called_once()
    call_kwargs = mock_tv.get_hist.call_args.kwargs
    assert call_kwargs["symbol"] == expected_tv_symbol
    assert call_kwargs["exchange"] == "CME_MINI"


@patch("app.services.market.tv_provider.mapper")
@patch("app.services.market.tv_provider.time.sleep")
def test_tv_provider_skips_yahoo_discovery_when_disabled(
    mock_sleep: MagicMock, mock_mapper: MagicMock
) -> None:
    mock_mapper.get_exchange.return_value = None
    mock_tv = MagicMock()
    mock_tv.get_hist.return_value = None

    provider = TradingViewDataProvider()
    with patch.object(provider, "_get_instance", return_value=mock_tv):
        records = provider.fetch_symbol_history(
            "EA", number_of_bars=5, allow_yahoo_discovery=False
        )

    assert records == []
    mock_mapper.auto_discover_exchange.assert_not_called()
    assert mock_tv.get_hist.call_count == 3
