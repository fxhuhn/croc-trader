import sqlite3
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.database.repositories.market import MarketRepository
from app.database.session import DatabaseSession
from app.services.market.provider import ProviderInfrastructureError, YahooDataProvider
from app.services.market.tv_provider import TradingViewDataProvider
from app.services.market.updater import (
    MarketDataUpdater,
    _TradingViewFallbackContext,
    is_stale_history,
)
from app.tools.trading_calendar import get_last_completed_us_trading_date


def test_yahoo_data_provider_fetch_batch_raw_finds_failures() -> None:
    """Tests that fetch_batch_raw identifies missing symbols from download columns."""
    provider = YahooDataProvider()

    # Create a MultiIndex DataFrame mock with AAPL and MSFT only (PSTG is missing)
    columns = pd.MultiIndex.from_tuples(
        [
            ("AAPL", "Open"),
            ("AAPL", "Close"),
            ("MSFT", "Open"),
            ("MSFT", "Close"),
        ]
    )
    mock_df = pd.DataFrame([[100, 101, 200, 201]], columns=columns)

    with patch("yfinance.download", return_value=mock_df) as mock_download:
        df, failed = provider.fetch_batch_raw(["AAPL", "PSTG", "MSFT"], "2026-06-01")

        assert mock_download.called
        assert not df.empty
        assert failed == ["PSTG"]


def test_market_updater_process_batch_blacklists_failed_symbols_on_full_reload() -> (
    None
):
    """Tests that failures from fetch_batch_raw are blacklisted if full_reload is True."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)

    # Mock the provider, tv_provider, and repository
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []
    updater.repo = MagicMock(spec=MarketRepository)

    # fetch_batch_raw returns raw_failures = ["PSTG"]
    mock_df = pd.DataFrame()  # Empty, meaning the batch is empty
    updater.provider.fetch_batch_raw.return_value = (mock_df, ["PSTG"])

    updater._process_batch(["PSTG"], "2026-06-01", full_reload=True)

    # Verify that PSTG was blacklisted
    updater.repo.ignore_symbol.assert_called_once_with(
        "PSTG", "No Data (Yahoo & TradingView)"
    )


def test_market_updater_process_batch_does_not_blacklist_on_incremental() -> None:
    """Tests that failures from fetch_batch_raw are NOT blacklisted if full_reload is False."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)

    # Mock the provider, tv_provider, and repository
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []
    updater.repo = MagicMock(spec=MarketRepository)

    # fetch_batch_raw returns raw_failures = ["PSTG"]
    mock_df = pd.DataFrame()
    updater.provider.fetch_batch_raw.return_value = (mock_df, ["PSTG"])

    updater._process_batch(["PSTG"], "2026-06-01", full_reload=False)

    # Verify that no symbols were blacklisted
    updater.repo.ignore_symbol.assert_not_called()


def test_market_updater_process_batch_identifies_empty_data_as_failure() -> None:
    """Tests that symbols yielding empty DataFrames after cleaning are identified as failures."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)

    # Mock the provider, tv_provider, and repository
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []
    updater.repo = MagicMock(spec=MarketRepository)

    # We download AAPL and PSTG. yfinance returns a MultiIndex df.
    # AAPL has data. PSTG is present in columns but its Close column is all NaNs.
    columns = pd.MultiIndex.from_tuples(
        [
            ("AAPL", "Close"),
            ("PSTG", "Close"),
        ]
    )
    mock_batch_df = pd.DataFrame([[100.0, None]], columns=columns)

    updater.provider.fetch_batch_raw.return_value = (mock_batch_df, [])

    # Mock extract_symbol_data behavior
    def mock_extract(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if symbol == "AAPL":
            return pd.DataFrame(
                {"close": [100.0]},
                index=pd.DatetimeIndex([get_last_completed_us_trading_date()]),
            )
        elif symbol == "PSTG":
            return pd.DataFrame({"close": [None]})
        return pd.DataFrame()

    updater.provider.extract_symbol_data.side_effect = mock_extract

    # Run the batch process with full_reload = True
    updater._process_batch(["AAPL", "PSTG"], "2026-06-01", full_reload=True)

    # Verify that PSTG was blacklisted because its close column was all NaN
    updater.repo.ignore_symbol.assert_called_once_with(
        "PSTG", "No Data (Yahoo & TradingView)"
    )


def test_market_updater_run_update_full_reload_clears_ignored_symbols() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.repo.get_all_known_symbols.return_value = ["AAPL"]
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_all_traded_symbols.return_value = []
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.provider.fetch_batch_raw.return_value = (pd.DataFrame(), [])
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []

    with patch("app.services.market.updater.ExchangeSymbol") as mock_exchange:
        mock_exchange.return_value.all = ["AAPL"]
        updater.run_update(full_reload=True, specific_symbols=None)

    updater.repo.clear_ignored_symbols.assert_called_once()


def test_market_updater_provider_mode_tradingview() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": "2026-08-01",
            "open": 100,
            "high": 105,
            "low": 99,
            "close": 102,
            "volume": 1000,
        }
    ]

    count = updater._process_batch(
        ["AAPL"], "2026-08-01", full_reload=False, provider_mode="tradingview"
    )

    assert count == 1
    updater.repo.save_bulk_prices.assert_called_once()


def test_market_updater_ignore_today_skips_today_bars() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []

    today_str = datetime.now().strftime("%Y-%m-%d")

    columns = pd.MultiIndex.from_tuples([("AAPL", "Close")])
    mock_batch_df = pd.DataFrame(
        [[150.0]], index=[pd.Timestamp(today_str)], columns=columns
    )

    updater.provider.fetch_batch_raw.return_value = (mock_batch_df, [])

    mock_sym_df = pd.DataFrame({"close": [150.0]}, index=[pd.Timestamp(today_str)])
    updater.provider.extract_symbol_data.return_value = mock_sym_df

    count = updater._process_batch(
        ["AAPL"],
        "2026-08-01",
        full_reload=False,
        provider_mode="yahoo",
        ignore_today=True,
    )

    assert count == 0


def test_market_updater_aborts_without_tv_fallback_on_infrastructure_error() -> None:
    """Regression: Thread/OS exhaustion aborts update without triggering TV storm."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.provider.fetch_batch_raw.side_effect = ProviderInfrastructureError(
        "can't start new thread"
    )
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    with (
        patch("app.services.market.updater.BATCH_SIZE", 1),
        pytest.raises(ProviderInfrastructureError, match="can't start new thread"),
    ):
        updater.run_update(specific_symbols=["AAPL", "MSFT"])

    updater.tv_provider.fetch_symbol_history.assert_not_called()
    assert updater.provider.fetch_batch_raw.call_count == 1


def test_fallback_to_tradingview_batches_persistence_and_isolates_symbol_error() -> (
    None
):
    """Regression: TV fallback isolates single-symbol errors and writes in one batch."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.delete_superseded_prices.return_value = 2
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    recent_date = get_last_completed_us_trading_date().strftime("%Y-%m-%d")

    def fake_tv_history(
        symbol: str,
        number_of_bars: int = 15,
        *,
        allow_yahoo_discovery: bool = True,
    ) -> list[dict[str, object]]:
        if symbol == "BROKEN":
            raise RuntimeError("Malformed websocket frame")
        if symbol == "NODATA":
            return []
        return [
            {
                "date": recent_date,
                "open": 100.0,
                "high": 105.0,
                "low": 99.0,
                "close": 102.0,
                "volume": 1000,
            }
        ]

    updater.tv_provider.fetch_symbol_history.side_effect = fake_tv_history

    saved = updater._fallback_to_tradingview(
        ["AAPL", "BROKEN", "MSFT", "NODATA"],
        full_reload=True,
        ignore_today=False,
    )

    assert saved == 2
    updater.repo.save_bulk_prices.assert_called_once()
    persisted_records = updater.repo.save_bulk_prices.call_args[0][0]
    assert [item.symbol for item in persisted_records] == ["AAPL", "MSFT"]
    updater.repo.delete_superseded_prices.assert_called_once_with(
        [("AAPL", recent_date), ("MSFT", recent_date)],
        provider="yahoo",
    )
    updater.repo.ignore_symbol.assert_called_once_with(
        "NODATA", "No Data (Yahoo & TradingView)"
    )


def test_fallback_to_tradingview_propagates_sqlite_operational_error() -> None:
    """Regression: SQLite disk I/O error during batch persistence propagates immediately."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.save_bulk_prices.side_effect = sqlite3.OperationalError(
        "disk I/O error"
    )
    recent_date = get_last_completed_us_trading_date().strftime("%Y-%m-%d")
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": recent_date,
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 102.0,
            "volume": 1000,
        }
    ]

    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        updater._fallback_to_tradingview(["AAPL"], full_reload=False)


def test_fallback_to_tradingview_filters_today_invalid_rows_and_propagates_memory_error() -> (
    None
):
    """Covers ignore_today filtering, malformed row skipping, and MemoryError propagation."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    today_str = datetime.now().strftime("%Y-%m-%d")

    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": today_str,
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 102.0,
            "volume": 1000,
        },
        {
            "date": "2026-08-01",
            "open": -5.0,
            "high": 105.0,
            "low": 99.0,
            "close": 102.0,
            "volume": 1000,
        },
    ]

    saved = updater._fallback_to_tradingview(
        ["AAPL"], full_reload=True, ignore_today=True
    )
    assert saved == 0
    updater.repo.ignore_symbol.assert_called_once_with(
        "AAPL", "No Data (Yahoo & TradingView)"
    )

    updater.tv_provider.fetch_symbol_history.side_effect = MemoryError("OOM")
    with pytest.raises(MemoryError, match="OOM"):
        updater._fallback_to_tradingview(["AAPL"], full_reload=False)


@pytest.mark.tier1
def test_market_updater_drops_unclosed_us_bars_for_equities_and_keeps_futures() -> None:
    """Regression: Unclosed US-session bars must be skipped for equities (Yahoo & TV) but kept for futures."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    # Yahoo path: AAPL has Thu + unclosed Fri; MNQ=F has unclosed Fri
    aapl_df = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1000, 2000],
        },
        index=pd.DatetimeIndex(["2026-12-17", "2026-12-18"]),
    )
    aapl_prices, aapl_max, _ = updater._extract_symbol_market_prices(
        aapl_df,
        "AAPL",
        ignore_today=False,
        today_str="2026-12-18",
        max_completed_date="2026-12-17",
    )
    assert [p.date for p in aapl_prices] == ["2026-12-17"]
    assert aapl_max == "2026-12-17"

    futures_df = aapl_df.copy()
    futures_prices, futures_max, _ = updater._extract_symbol_market_prices(
        futures_df,
        "MNQ=F",
        ignore_today=False,
        today_str="2026-12-18",
        max_completed_date="2026-12-17",
    )
    assert [p.date for p in futures_prices] == ["2026-12-17", "2026-12-18"]
    assert futures_max == "2026-12-18"

    # TradingView path: unclosed Fri bar dropped for AAPL
    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": "2026-12-17",
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 1000,
        },
        {
            "date": "2026-12-18",
            "open": 101.0,
            "high": 103.0,
            "low": 100.0,
            "close": 102.0,
            "volume": 2000,
        },
    ]
    tv_prices = updater._collect_tradingview_symbol_prices(
        "AAPL",
        _TradingViewFallbackContext(
            number_of_bars=5,
            ignore_today=False,
            today_str="2026-12-18",
            max_completed_date="2026-12-17",
        ),
    )
    assert [p.date for p in tv_prices] == ["2026-12-17"]


@pytest.mark.tier1
def test_market_updater_without_signals_session_leaves_trade_repo_none() -> None:
    """Regression W4_services_infra-18: Missing signals_session must not bind TradeRepository to stocks.db."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    assert updater.trade_repository is None

    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.repo.get_all_known_symbols.return_value = ["RETIRED_EQR"]
    with patch("app.services.market.updater.ExchangeSymbol") as mock_exchange:
        mock_exchange.return_value.all = ["MSFT", "SPY", "QQQ", "^VIX"]
        symbols = updater._get_symbols_to_process(None)
    assert "MSFT" in symbols
    assert "SPY" in symbols
    assert "^VIX" in symbols
    assert "MNQ=F" in symbols
    assert "MES=F" in symbols
    assert "RETIRED_EQR" not in symbols


@pytest.mark.tier1
def test_market_updater_resets_reconcile_eod_after_run_update() -> None:
    """Regression W4_services_infra-18: _reconcile_eod must not leak across run_update calls."""
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.provider.fetch_batch_raw.return_value = (pd.DataFrame(), [])
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []

    updater.run_update(specific_symbols=["AAPL"], reconcile_eod=True)
    assert updater._reconcile_eod is False


@pytest.mark.tier1
def test_process_batch_splits_equities_and_futures_with_repair_flags() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []

    updater.provider.fetch_batch_raw.return_value = (pd.DataFrame(), [])

    updater._process_batch(
        ["AAPL", "MNQ=F", "MSFT", "MES=F"],
        "2026-12-20",
        full_reload=False,
        provider_mode="auto",
    )

    assert updater.provider.fetch_batch_raw.call_count == 2
    first_call = updater.provider.fetch_batch_raw.call_args_list[0]
    second_call = updater.provider.fetch_batch_raw.call_args_list[1]
    assert first_call.args == (["AAPL", "MSFT"], "2026-12-20")
    assert first_call.kwargs == {"repair": True}
    assert second_call.args == (["MNQ=F", "MES=F"], "2026-12-20")
    assert second_call.kwargs == {"repair": False}
    for tv_call in updater.tv_provider.fetch_symbol_history.call_args_list:
        assert tv_call.kwargs.get("allow_yahoo_discovery") is False


@pytest.mark.tier1
def test_run_update_specific_symbols_does_not_enable_reconcile_eod_implicitly() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    sample_df = pd.DataFrame(
        {
            "open": [100.0],
            "high": [105.0],
            "low": [99.0],
            "close": [104.0],
            "volume": [1000],
        },
        index=pd.to_datetime(["2026-12-29"]),
    )
    updater.provider.fetch_batch_raw.return_value = (sample_df, [])
    updater.provider.extract_symbol_data.return_value = sample_df

    updater.run_update(specific_symbols=["AAPL"])

    updater.provider.reconcile_eod_candle.assert_not_called()
    assert updater._reconcile_eod is False


@pytest.mark.tier1
@pytest.mark.parametrize("provider_mode", ["auto", "yahoo"])
def test_blacklist_protects_futures_and_traded_symbols_in_full_reload(
    provider_mode: str,
) -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_active_trades.return_value = [{"symbol": "ACTIVE_POS"}]
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = []

    updater._handle_batch_failures(
        ["MNQ=F", "MES=F", "ACTIVE_POS", "DEAD_STOCK"],
        provider_mode=provider_mode,
        full_reload=True,
        ignore_today=False,
    )

    ignored_symbols = [
        call.args[0] for call in updater.repo.ignore_symbol.call_args_list
    ]
    assert ignored_symbols == ["DEAD_STOCK"]


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("latest_bar_date", "reference_date", "expected"),
    [
        ("2026-12-30", "2026-12-30", False),
        ("2026-11-30", "2026-12-30", False),
        ("2026-11-29", "2026-12-30", True),
        ("2026-08-04", "2026-12-30", True),
        ("invalid-date", "2026-12-30", False),
    ],
)
def test_is_stale_history_boundaries(
    latest_bar_date: str, reference_date: str, expected: bool
) -> None:
    assert is_stale_history(latest_bar_date, reference_date) is expected


@pytest.mark.tier1
def test_fallback_blacklists_stale_delisted_symbol_and_persists_fresh_symbol() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_active_trades.return_value = []
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    recent_date = get_last_completed_us_trading_date().strftime("%Y-%m-%d")

    def fake_tv_history(
        symbol: str,
        number_of_bars: int = 15,
        *,
        allow_yahoo_discovery: bool = True,
    ) -> list[dict[str, object]]:
        bar_date = "2026-08-04" if symbol == "EA" else recent_date
        return [
            {
                "date": bar_date,
                "open": 100.0,
                "high": 105.0,
                "low": 99.0,
                "close": 102.0,
                "volume": 1000,
            }
        ]

    updater.tv_provider.fetch_symbol_history.side_effect = fake_tv_history

    saved = updater._fallback_to_tradingview(
        ["EA", "EQR"],
        full_reload=False,
        ignore_today=False,
        allow_yahoo_discovery=False,
    )

    assert saved == 1
    updater.repo.save_bulk_prices.assert_called_once()
    persisted_symbols = [
        item.symbol for item in updater.repo.save_bulk_prices.call_args[0][0]
    ]
    assert persisted_symbols == ["EQR"]
    updater.repo.ignore_symbol.assert_called_once_with(
        "EA", "Delisted / Stale (last bar 2026-08-04)"
    )


@pytest.mark.tier1
def test_fallback_stale_delisting_protects_futures_and_active_trades_only() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_active_trades.return_value = [{"symbol": "OPEN_POS"}]
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": "2026-08-04",
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 102.0,
            "volume": 1000,
        }
    ]

    saved = updater._fallback_to_tradingview(
        ["MNQ=F", "OPEN_POS", "OLD_CLOSED_EA"],
        full_reload=False,
        ignore_today=False,
        allow_yahoo_discovery=False,
    )

    assert saved == 0
    updater.repo.save_bulk_prices.assert_not_called()
    ignored_symbols = [
        call.args[0] for call in updater.repo.ignore_symbol.call_args_list
    ]
    assert ignored_symbols == ["OLD_CLOSED_EA"]


@pytest.mark.tier1
def test_direct_tradingview_mode_does_not_auto_blacklist_stale_bars() -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)
    updater.tv_provider.fetch_symbol_history.return_value = [
        {
            "date": "2026-08-04",
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 102.0,
            "volume": 1000,
        }
    ]

    saved = updater._fallback_to_tradingview(
        ["EA"],
        full_reload=False,
        ignore_today=False,
        allow_yahoo_discovery=True,
    )

    assert saved == 1
    updater.repo.ignore_symbol.assert_not_called()


@pytest.mark.tier1
def test_get_active_universe_symbols_includes_benchmarks_futures_and_active_trades() -> (
    None
):
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_active_trades.return_value = [{"symbol": "OPEN_TRADE"}]

    with patch("app.services.market.updater.ExchangeSymbol") as mock_exchange:
        mock_exchange.return_value.all = ["SPY", "QQQ", "^VIX", "VMRK"]
        universe = updater.get_active_universe_symbols()

    assert {"SPY", "QQQ", "^VIX", "VMRK", "OPEN_TRADE", "MNQ=F", "MES=F"} <= universe
    assert "EQR" not in universe
    assert "EA" not in universe


@pytest.mark.tier1
def test_run_update_logs_structured_eod_update_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = MagicMock(spec=DatabaseSession)
    updater = MarketDataUpdater(session)
    updater.repo = MagicMock(spec=MarketRepository)
    updater.repo.get_ignored_symbols.return_value = set()
    updater.trade_repository = MagicMock()
    updater.trade_repository.get_active_trades.return_value = []
    updater.provider = MagicMock(spec=YahooDataProvider)
    updater.tv_provider = MagicMock(spec=TradingViewDataProvider)

    recent_date = get_last_completed_us_trading_date().strftime("%Y-%m-%d")
    aapl_df = pd.DataFrame(
        {
            "open": [150.0],
            "high": [155.0],
            "low": [149.0],
            "close": [154.0],
            "volume": [1000],
        },
        index=pd.to_datetime([recent_date]),
    )
    updater.provider.fetch_batch_raw.return_value = (aapl_df, ["EA", "EQR", "MISSING"])
    updater.provider.extract_symbol_data.return_value = aapl_df

    def fake_tv_history(
        symbol: str,
        number_of_bars: int = 15,
        *,
        allow_yahoo_discovery: bool = True,
    ) -> list[dict[str, object]]:
        if symbol == "EA":
            return [
                {
                    "date": "2026-08-04",
                    "open": 209.0,
                    "high": 210.0,
                    "low": 208.0,
                    "close": 209.7,
                    "volume": 1000,
                }
            ]
        if symbol == "EQR":
            return [
                {
                    "date": recent_date,
                    "open": 67.0,
                    "high": 68.0,
                    "low": 66.5,
                    "close": 67.5,
                    "volume": 1000,
                }
            ]
        return []

    updater.tv_provider.fetch_symbol_history.side_effect = fake_tv_history

    with caplog.at_level("INFO", logger="app.services.market.updater"):
        updater.run_update(specific_symbols=["AAPL", "EA", "EQR", "MISSING"])

    summary_lines = [
        record.message
        for record in caplog.records
        if "EOD Update Summary:" in record.message
    ]
    assert len(summary_lines) == 1
    assert "yahoo_saved=1" in summary_lines[0]
    assert "tv_fallback_saved=1" in summary_lines[0]
    assert "stale_blacklisted=1 (EA)" in summary_lines[0]
    assert "unresolved=1" in summary_lines[0]
