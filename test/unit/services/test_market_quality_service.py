import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.const import TradeStatus
from app.services.market.quality import MarketQualityService
from app.services.market.updater import MarketDataUpdater
from app.tools.trading_calendar import get_current_us_trading_date


def _build_service(
    telegram_bot: MagicMock | None = None,
) -> tuple[MarketQualityService, MagicMock, MagicMock]:
    mock_updater = MagicMock(spec=MarketDataUpdater)
    mock_repo = MagicMock()
    mock_updater.repo = mock_repo
    mock_updater.trade_repository = MagicMock()
    mock_updater.provider = MagicMock()

    mock_holiday_checker = MagicMock()
    mock_holiday_checker.is_holiday.return_value = False

    service = MarketQualityService(
        updater=mock_updater,
        holiday_checker=mock_holiday_checker,
        telegram_bot=telegram_bot,
    )
    return service, mock_updater, mock_repo


def test_market_quality_service_perform_gap_check() -> None:
    """Tests that MarketQualityService calculates recency threshold based on trading calendar."""
    service, mock_updater, mock_repo = _build_service()
    mock_repo.get_outdated_symbols.return_value = []
    mock_repo.get_symbols_with_missing_history.return_value = []

    service.perform_gap_check()

    mock_repo.get_outdated_symbols.assert_called_once()
    actual_thresh = mock_repo.get_outdated_symbols.call_args[0][0]
    assert mock_repo.get_outdated_symbols.call_args.kwargs == {"provider": None}
    datetime.datetime.strptime(actual_thresh, "%Y-%m-%d")
    mock_updater.run_update.assert_not_called()


def test_perform_gap_check_repairs_outdated_and_shallow_and_rechecks_persistent() -> (
    None
):
    service, mock_updater, mock_repo = _build_service()
    mock_repo.get_outdated_symbols.return_value = ["AAPL"]
    mock_repo.get_symbols_with_missing_history.side_effect = [
        ["IPO1", "MSFT"],
        ["IPO1"],
    ]

    service.perform_gap_check()

    assert mock_updater.run_update.call_count == 2
    first_call_kwargs = mock_updater.run_update.call_args_list[0].kwargs
    second_call_kwargs = mock_updater.run_update.call_args_list[1].kwargs
    assert first_call_kwargs == {
        "full_reload": False,
        "specific_symbols": ["AAPL"],
        "reconcile_eod": False,
    }
    assert second_call_kwargs["full_reload"] is True
    assert second_call_kwargs["reconcile_eod"] is False
    assert set(second_call_kwargs["specific_symbols"]) == {"IPO1", "MSFT"}
    assert mock_repo.get_symbols_with_missing_history.call_count == 2
    first_call = mock_repo.get_symbols_with_missing_history.call_args_list[0]
    second_call = mock_repo.get_symbols_with_missing_history.call_args_list[1]
    assert first_call.args[0] == second_call.args[0]
    assert first_call.kwargs == {"max_bar_count": service.DEFAULT_SHALLOW_MAX_BARS}
    assert second_call.kwargs == {"max_bar_count": service.DEFAULT_SHALLOW_MAX_BARS}
    expected_history_date = (
        get_current_us_trading_date() - datetime.timedelta(days=300)
    ).strftime("%Y-%m-%d")
    assert first_call.args[0] == expected_history_date


def test_perform_gap_check_outdated_only_skips_post_repair_shallow_check() -> None:
    service, mock_updater, mock_repo = _build_service()
    mock_repo.get_outdated_symbols.return_value = ["NVDA"]
    mock_repo.get_symbols_with_missing_history.return_value = []

    service.perform_gap_check()

    mock_updater.run_update.assert_called_once_with(
        full_reload=False, specific_symbols=["NVDA"], reconcile_eod=False
    )
    assert mock_repo.get_symbols_with_missing_history.call_count == 1


def test_perform_gap_check_handles_repository_error() -> None:
    service, mock_updater, mock_repo = _build_service()
    mock_repo.get_outdated_symbols.side_effect = RuntimeError("db error")

    service.perform_gap_check()

    mock_updater.run_update.assert_not_called()


def test_check_and_repair_corrupt_candles_no_corrupt_symbols() -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_corrupt_candle_symbols.return_value = []

    result = service.check_and_repair_corrupt_candles(lookback_days=7)

    assert result == []
    expected_start = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime(
        "%Y-%m-%d"
    )
    mock_repo.get_corrupt_candle_symbols.assert_called_once_with(expected_start)
    mock_updater.run_update.assert_not_called()
    mock_repo.delete_corrupt_candles.assert_not_called()
    telegram.send_message.assert_not_called()


def test_check_and_repair_corrupt_candles_repairs_purges_and_notifies() -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_corrupt_candle_symbols.side_effect = [
        ["ZZZ", "AAA", "BAD"],
        ["BAD"],
    ]
    mock_repo.delete_corrupt_candles.return_value = 3

    repaired = service.check_and_repair_corrupt_candles(lookback_days=10)

    assert repaired == ["AAA", "ZZZ"]
    expected_start = (datetime.datetime.now() - datetime.timedelta(days=10)).strftime(
        "%Y-%m-%d"
    )
    mock_updater.run_update.assert_called_once_with(
        full_reload=False,
        specific_symbols=["ZZZ", "AAA", "BAD"],
        provider_mode="tradingview",
    )
    mock_repo.delete_corrupt_candles.assert_called_once_with(
        start_date=expected_start,
        symbols=["ZZZ", "AAA", "BAD"],
        provider="yahoo",
    )
    telegram.send_message.assert_called_once()
    sent_message = telegram.send_message.call_args[0][0]
    assert "AAA, ZZZ" in sent_message
    assert "2 Symbole" in sent_message


def test_check_and_repair_corrupt_candles_handles_telegram_and_repo_errors() -> None:
    telegram = MagicMock()
    telegram.send_message.side_effect = RuntimeError("tg down")
    service, _updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_corrupt_candle_symbols.side_effect = [["AAPL"], []]
    mock_repo.delete_corrupt_candles.return_value = 0

    assert service.check_and_repair_corrupt_candles() == ["AAPL"]

    mock_repo.get_corrupt_candle_symbols.side_effect = RuntimeError("sqlite locked")
    assert service.check_and_repair_corrupt_candles() == []


def test_check_last_trading_day_completeness_empty_and_boundary_ratio() -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_all_known_symbols.return_value = []
    mock_repo.get_outdated_symbols.return_value = []

    assert service.check_last_trading_day_completeness() is True

    # Exactly 5% missing (1 / 20 == 0.05) with no critical symbols missing -> complete
    mock_repo.get_all_known_symbols.return_value = [f"S{i}" for i in range(20)]
    mock_repo.get_outdated_symbols.return_value = ["S0"]
    mock_updater.trade_repository.get_by_status.return_value = [
        {"symbol": "S1"},
        {"symbol": None},
    ]

    assert service.check_last_trading_day_completeness(0.05) is True
    mock_updater.trade_repository.get_by_status.assert_called_with(
        [TradeStatus.CREATED, TradeStatus.ACTIVE]
    )
    telegram.send_message.assert_not_called()


@pytest.mark.parametrize(
    ("outdated", "active_trades", "expected_in_msg"),
    [
        (["S0", "S1"], [], "2 / 20 (10.0%)"),
        (["QQQ"], [], "QQQ"),
        (["ACTIVE_SYM"], [{"symbol": "ACTIVE_SYM"}], "ACTIVE_SYM"),
    ],
)
def test_check_last_trading_day_completeness_triggers_warning(
    outdated: list[str],
    active_trades: list[dict[str, str]],
    expected_in_msg: str,
) -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_all_known_symbols.return_value = [f"S{i}" for i in range(18)] + [
        "QQQ",
        "ACTIVE_SYM",
    ]
    mock_repo.get_outdated_symbols.return_value = outdated
    mock_updater.trade_repository.get_by_status.return_value = active_trades

    assert service.check_last_trading_day_completeness(0.05) is False
    telegram.send_message.assert_called_once()
    assert expected_in_msg in telegram.send_message.call_args[0][0]


def test_check_last_trading_day_completeness_handles_trade_repo_and_telegram_errors() -> (
    None
):
    telegram = MagicMock()
    telegram.send_message.side_effect = RuntimeError("tg fail")
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_all_known_symbols.return_value = ["SPY", "AAPL"]
    mock_repo.get_outdated_symbols.return_value = ["SPY"]
    mock_updater.trade_repository.get_by_status.side_effect = RuntimeError("trade db")

    assert service.check_last_trading_day_completeness(0.5) is False
    telegram.send_message.assert_called_once()


def test_restore_ignored_symbols_empty_blacklist() -> None:
    service, mock_updater, mock_repo = _build_service()
    mock_repo.get_ignored_symbols.return_value = []

    assert service.restore_ignored_symbols() == []
    mock_updater.provider.fetch_batch_raw.assert_not_called()


def test_restore_ignored_symbols_filters_restores_and_notifies() -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_ignored_symbols.return_value = [
        "VALID",
        "FAILED",
        "EMPTY",
        "ALL_NAN",
        "REMOVE_ERR",
    ]
    batch_df = pd.DataFrame({"placeholder": [1]})
    mock_updater.provider.fetch_batch_raw.return_value = (batch_df, {"FAILED"})

    def _extract(_batch: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if symbol == "EMPTY":
            return pd.DataFrame()
        if symbol == "ALL_NAN":
            return pd.DataFrame({"Close": [float("nan")]})
        return pd.DataFrame({"Close": [101.5]})

    mock_updater.provider.extract_symbol_data.side_effect = _extract

    def _remove(symbol: str) -> None:
        if symbol == "REMOVE_ERR":
            raise RuntimeError("cannot remove")

    mock_repo.remove_ignored_symbol.side_effect = _remove

    restored = service.restore_ignored_symbols(lookback_days=14)

    assert restored == ["VALID"]
    expected_start = (datetime.datetime.now() - datetime.timedelta(days=14)).strftime(
        "%Y-%m-%d"
    )
    mock_updater.provider.fetch_batch_raw.assert_called_once_with(
        ["ALL_NAN", "EMPTY", "FAILED", "REMOVE_ERR", "VALID"], expected_start
    )
    telegram.send_message.assert_called_once()
    assert "VALID" in telegram.send_message.call_args[0][0]


def test_restore_ignored_symbols_none_restored_and_telegram_error() -> None:
    telegram = MagicMock()
    service, mock_updater, mock_repo = _build_service(telegram_bot=telegram)
    mock_repo.get_ignored_symbols.return_value = ["DEAD"]
    mock_updater.provider.fetch_batch_raw.return_value = (pd.DataFrame(), {"DEAD"})

    assert service.restore_ignored_symbols() == []
    telegram.send_message.assert_not_called()

    # Telegram error must not prevent returning restored symbols
    telegram.send_message.side_effect = RuntimeError("tg fail")
    mock_repo.get_ignored_symbols.return_value = ["ALIVE"]
    mock_updater.provider.fetch_batch_raw.return_value = (pd.DataFrame(), set())
    mock_updater.provider.extract_symbol_data.return_value = pd.DataFrame(
        {"CLOSE": [42.0]}
    )

    assert service.restore_ignored_symbols() == ["ALIVE"]


def test_quality_service_filters_gap_and_completeness_to_active_universe() -> None:
    """Verifies retired DB-only symbols (e.g. EA, EQR) are ignored by gap and completeness checks."""
    service, mock_updater, mock_repo = _build_service()
    mock_updater.get_active_universe_symbols.return_value = {"SPY", "QQQ", "VMRK"}
    mock_updater.trade_repository.get_by_status.return_value = []

    mock_repo.get_outdated_symbols.return_value = ["EA", "EQR"]
    mock_repo.get_symbols_with_missing_history.return_value = ["EA"]
    mock_repo.get_all_known_symbols.return_value = ["SPY", "QQQ", "VMRK", "EA", "EQR"]

    service.perform_gap_check()
    mock_updater.run_update.assert_not_called()

    assert service.check_last_trading_day_completeness() is True
