"""Unit tests for the TGIM screener strategy."""

import datetime
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.const import Strategies
from app.database.repositories.market_data_provider import MarketDataProvider
from app.database.repositories.trade import TradeRepository
from app.services.screener.strategies.tgim import TGIMStrategy, evaluate_tgim_setup
from app.tools.market_holidays import MarketHolidayChecker

# =====================================================================
# Functional Core Unit Tests
# =====================================================================


def test_evaluate_tgim_setup_valid_signal() -> None:
    """Tests evaluate_tgim_setup returns is_signal=True when current < min(friday, thursday)."""
    result = evaluate_tgim_setup(
        current_close=Decimal("490.0"),
        friday_close=Decimal("495.0"),
        thursday_close=Decimal("500.0"),
    )
    assert result.is_signal is True
    assert result.setup_close == Decimal("490.0")
    assert result.threshold_price == Decimal("495.0")
    assert result.friday_close == Decimal("495.0")
    assert result.thursday_close == Decimal("500.0")


def test_evaluate_tgim_setup_equal_threshold_does_not_trigger_signal() -> None:
    """Tests evaluate_tgim_setup returns is_signal=False when current == threshold (strict RealTest <)."""
    result = evaluate_tgim_setup(
        current_close=Decimal("495.0"),
        friday_close=Decimal("495.0"),
        thursday_close=Decimal("500.0"),
    )
    assert result.is_signal is False
    assert result.threshold_price == Decimal("495.0")


def test_evaluate_tgim_setup_higher_close_no_signal() -> None:
    """Tests evaluate_tgim_setup returns is_signal=False when current > threshold."""
    result = evaluate_tgim_setup(
        current_close=Decimal("498.0"),
        friday_close=Decimal("495.0"),
        thursday_close=Decimal("500.0"),
    )
    assert result.is_signal is False


def test_evaluate_tgim_setup_thursday_lower_than_friday() -> None:
    """Tests setup correctly uses Thursday as threshold when Thursday < Friday."""
    result = evaluate_tgim_setup(
        current_close=Decimal("485.0"),
        friday_close=Decimal("500.0"),
        thursday_close=Decimal("490.0"),
    )
    assert result.is_signal is True
    assert result.threshold_price == Decimal("490.0")


def test_evaluate_tgim_setup_equal_friday_and_thursday() -> None:
    """Tests setup threshold calculation when Friday close equals Thursday close."""
    result = evaluate_tgim_setup(
        current_close=Decimal("490.0"),
        friday_close=Decimal("495.0"),
        thursday_close=Decimal("495.0"),
    )
    assert result.is_signal is True
    assert result.threshold_price == Decimal("495.0")


# =====================================================================
# Imperative Shell Integration Tests
# =====================================================================


@pytest.fixture
def mock_trade_repo() -> MagicMock:
    """Fixture providing a mock TradeRepository."""
    repo = MagicMock(spec=TradeRepository)
    repo.exists.return_value = False
    repo.create_trade.return_value = 1
    return repo


@pytest.fixture
def mock_data_provider() -> MagicMock:
    """Fixture providing a mock MarketDataProvider."""
    return MagicMock(spec=MarketDataProvider)


@pytest.fixture
def tgim_strategy(
    mock_trade_repo: MagicMock, mock_data_provider: MagicMock
) -> TGIMStrategy:
    """Fixture providing a TGIMStrategy instance."""
    return TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
    )


def test_tgim_skips_non_monday(
    tgim_strategy: TGIMStrategy, mock_data_provider: MagicMock
) -> None:
    """Tests that TGIM skips screening if analysis date is not a Monday (e.g. Tuesday)."""
    hits = tgim_strategy.run(days=0, analysis_date="2026-07-21")
    assert hits == 0
    mock_data_provider.get_batch_history.assert_not_called()


def test_tgim_generates_signal_on_valid_monday_setup(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests signal generation when Monday close is lower than Friday and Thursday close."""
    monday = pd.Timestamp("2026-07-20")
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")

    df_history = pd.DataFrame(
        [
            {
                "date": thursday,
                "open": 500,
                "high": 502,
                "low": 498,
                "close": 500.0,
                "volume": 1000,
            },
            {
                "date": friday,
                "open": 499,
                "high": 501,
                "low": 494,
                "close": 495.0,
                "volume": 1000,
            },
            {
                "date": monday,
                "open": 494,
                "high": 496,
                "low": 489,
                "close": 490.0,
                "volume": 1000,
            },
        ]
    )

    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 1
    mock_trade_repo.create_trade.assert_called_once()
    call_kwargs = mock_trade_repo.create_trade.call_args.kwargs
    assert call_kwargs["symbol"] == "SPY"
    assert call_kwargs["strategy"] == Strategies.TGIM.value
    assert call_kwargs["entry"] == 495.0  # threshold_price = min(495.0, 500.0)
    context = call_kwargs["context"]
    assert context["setup_close"] == 490.0  # Monday close
    assert context["threshold_price"] == 495.0
    assert context["setup_date"] == "2026-07-20"
    assert context["max_holding_bars"] == 2


def test_tgim_fails_if_monday_close_is_not_lowest(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests setup failure if Monday close is higher than Friday close."""
    monday = pd.Timestamp("2026-07-20")
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")

    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 485.0},
            {"date": monday, "close": 490.0},
        ]
    )

    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 0
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_skips_if_active_trade_already_exists(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that signal is skipped if an active/created trade already exists for SPY."""
    monday = pd.Timestamp("2026-07-20")
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")

    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 495.0},
            {"date": monday, "close": 490.0},
        ]
    )

    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}
    mock_trade_repo.exists.return_value = True

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 0
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_rolls_friday_analysis_date_to_upcoming_monday(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that passing a Friday analysis_date automatically rolls to upcoming Monday for pre-market screening."""
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")

    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 495.0},
        ]
    )

    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    # Pass Friday 2026-07-17 -> Target Monday becomes 2026-07-20
    hits = tgim_strategy.run(days=0, analysis_date="2026-07-17")

    assert hits == 1
    mock_trade_repo.create_trade.assert_called_once()
    call_kwargs = mock_trade_repo.create_trade.call_args.kwargs
    assert call_kwargs["symbol"] == "SPY"
    assert call_kwargs["strategy"] == Strategies.TGIM.value
    assert call_kwargs["entry"] == 495.0
    context = call_kwargs["context"]
    assert context["setup_date"] == "2026-07-20"


def test_tgim_skips_monday_holiday(
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that TGIM skips screening if target Monday is a market holiday."""
    mock_holiday_checker = MagicMock(spec=MarketHolidayChecker)
    mock_holiday_checker.is_holiday.return_value = True
    mock_holiday_checker.get_holiday_name.return_value = "Labor Day"

    strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        holiday_checker=mock_holiday_checker,
    )

    hits = strategy.run(days=0, analysis_date="2026-09-07")

    assert hits == 0
    mock_holiday_checker.is_holiday.assert_called_once_with(datetime.date(2026, 9, 7))
    mock_data_provider.get_batch_history.assert_not_called()
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_skips_real_labor_day_holiday(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that TGIM skips real Labor Day Monday (2026-09-07) with default holiday checker."""
    hits = tgim_strategy.run(days=0, analysis_date="2026-09-07")

    assert hits == 0
    mock_data_provider.get_batch_history.assert_not_called()
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_skips_friday_rolling_to_monday_holiday(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that Friday before Labor Day rolls to Monday and is skipped as holiday."""
    hits = tgim_strategy.run(days=0, analysis_date="2026-09-04")

    assert hits == 0
    mock_data_provider.get_batch_history.assert_not_called()
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_rolls_saturday_analysis_date_to_upcoming_monday(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that Saturday rolls to Monday for pre-market screening."""
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")
    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 495.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-18")  # Saturday
    assert hits == 1
    mock_trade_repo.create_trade.assert_called_once()
    context = mock_trade_repo.create_trade.call_args.kwargs["context"]
    assert context["setup_date"] == "2026-07-20"


def test_tgim_rolls_sunday_analysis_date_to_upcoming_monday(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that Sunday rolls to Monday for pre-market screening."""
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")
    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 495.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-19")  # Sunday
    assert hits == 1
    mock_trade_repo.create_trade.assert_called_once()
    context = mock_trade_repo.create_trade.call_args.kwargs["context"]
    assert context["setup_date"] == "2026-07-20"


def test_tgim_insufficient_history_returns_zero(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that empty history or less than 2 bars returns 0."""
    mock_data_provider.get_batch_history.return_value = {"SPY": pd.DataFrame()}
    assert tgim_strategy.run(days=0, analysis_date="2026-07-20") == 0

    single_bar = pd.DataFrame([{"date": pd.Timestamp("2026-07-20"), "close": 500.0}])
    mock_data_provider.get_batch_history.return_value = {"SPY": single_bar}
    assert tgim_strategy.run(days=0, analysis_date="2026-07-20") == 0


def test_tgim_postmarket_insufficient_bars_returns_zero(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that post-market condition with only 2 bars (needs 3) returns 0."""
    two_bars = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-17"), "close": 500.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 490.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": two_bars}
    assert tgim_strategy.run(days=0, analysis_date="2026-07-20") == 0


def test_tgim_sends_telegram_report_when_bot_present(
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Tests that Telegram report is dispatched when bot is injected."""
    mock_bot = MagicMock()
    strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        telegram_bot=mock_bot,
    )
    monday = pd.Timestamp("2026-07-20")
    friday = pd.Timestamp("2026-07-17")
    thursday = pd.Timestamp("2026-07-16")
    df_history = pd.DataFrame(
        [
            {"date": thursday, "close": 500.0},
            {"date": friday, "close": 495.0},
            {"date": monday, "close": 490.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}

    hits = strategy.run(days=0, analysis_date="2026-07-20")
    assert hits == 1
    mock_bot.send_dataframe.assert_called_once()


def test_tgim_days_relative_date_resolution(
    tgim_strategy: TGIMStrategy,
    mock_data_provider: MagicMock,
) -> None:
    """Tests date resolution using relative days parameter when analysis_date is None."""
    mock_data_provider.get_batch_history.return_value = {"SPY": pd.DataFrame()}
    # Executes _resolve_target_date with analysis_date=None
    result = tgim_strategy.run(days=10)
    assert isinstance(result, int)


def test_tgim_friday_run_caps_history_end_date_to_friday_no_lookahead(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Regression (TGIM-REV-001): Friday analysis_date must query end_date=Friday, never Monday."""
    full_history = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-16"), "close": 500.0},
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 510.0},  # Future Monday bar
        ]
    )
    mock_data_provider.get_batch_history.side_effect = lambda symbols, days, end_date: {
        "SPY": full_history[full_history["date"] <= pd.Timestamp(end_date)]
    }

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-17")

    assert hits == 1
    assert (
        mock_data_provider.get_batch_history.call_args.kwargs["end_date"]
        == "2026-07-17"
    )
    context = mock_trade_repo.create_trade.call_args.kwargs["context"]
    assert context["setup_date"] == "2026-07-20"
    assert context["setup_close"] == 0.0
    assert context["threshold_price"] == 495.0


def test_tgim_premarket_stale_history_aborts_with_zero(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Regression (TGIM-REV-002): Missing Friday candle in pre-market must abort without signal."""
    stale_history = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-15"), "close": 505.0},
            {"date": pd.Timestamp("2026-07-16"), "close": 500.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": stale_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 0
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_postmarket_gapped_prior_candle_aborts_with_zero(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Regression (CONCEPT-REV-003): Missing Friday bar between Thursday and Monday aborts."""
    gapped_history = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-15"), "close": 505.0},
            {"date": pd.Timestamp("2026-07-16"), "close": 500.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 490.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": gapped_history}

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 0
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_skips_when_prior_week_position_still_active(
    tgim_strategy: TGIMStrategy,
    mock_trade_repo: MagicMock,
    mock_data_provider: MagicMock,
) -> None:
    """Regression (CONCEPT-REV-005): Active prior-week SPY position blocks new Monday signal."""
    df_history = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-16"), "close": 500.0},
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 490.0},
        ]
    )
    mock_data_provider.get_batch_history.return_value = {"SPY": df_history}
    mock_trade_repo.exists.return_value = False
    mock_trade_repo.get_by_status.return_value = [
        {
            "id": 99,
            "symbol": "SPY",
            "strategy": Strategies.TGIM.value,
            "status": "ACTIVE",
        }
    ]

    hits = tgim_strategy.run(days=0, analysis_date="2026-07-20")

    assert hits == 0
    mock_trade_repo.create_trade.assert_not_called()


def test_tgim_resolve_setup_prices_and_postmarket_boundaries(
    tgim_strategy: TGIMStrategy,
) -> None:
    """Verifies exact Decimal tuples and length/freshness/strict-inequality boundaries."""
    from decimal import Decimal

    target_monday = datetime.date(2026, 7, 20)
    target_str = "2026-07-20"
    expected_friday = datetime.date(2026, 7, 17)

    # Empty & 1-bar history -> None
    assert (
        tgim_strategy._resolve_setup_prices(pd.DataFrame(), target_monday, target_str)
        is None
    )
    one_bar = pd.DataFrame([{"date": pd.Timestamp("2026-07-17"), "close": 495.0}])
    assert (
        tgim_strategy._resolve_setup_prices(one_bar, target_monday, target_str) is None
    )

    # Stale pre-market history (latest is Wednesday) -> None
    stale_pre = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-14"), "close": 500.0},
            {"date": pd.Timestamp("2026-07-15"), "close": 495.0},
        ]
    )
    assert (
        tgim_strategy._resolve_setup_prices(stale_pre, target_monday, target_str)
        is None
    )

    # Valid 2-bar pre-market where Thursday < Friday -> threshold is Thursday close
    valid_pre = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-16"), "close": 492.5},
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
        ]
    )
    assert tgim_strategy._resolve_setup_prices(
        valid_pre, target_monday, target_str
    ) == (
        Decimal("492.5"),
        0.0,
        Decimal("495.0"),
        Decimal("492.5"),
    )

    # Post-market with only 2 bars (< 3) -> None
    short_post = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 490.0},
        ]
    )
    assert (
        tgim_strategy._resolve_postmarket_setup_prices(
            short_post, target_str, expected_friday
        )
        is None
    )

    # Post-market strict equality boundary: Monday close == min(Fri, Thu) -> None
    equal_post = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-16"), "close": 492.0},
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 492.0},
        ]
    )
    assert (
        tgim_strategy._resolve_postmarket_setup_prices(
            equal_post, target_str, expected_friday
        )
        is None
    )

    # Post-market valid signal where Thursday < Friday -> exact tuple
    valid_post = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-16"), "close": 492.0},
            {"date": pd.Timestamp("2026-07-17"), "close": 495.0},
            {"date": pd.Timestamp("2026-07-20"), "close": 491.5},
        ]
    )
    assert tgim_strategy._resolve_postmarket_setup_prices(
        valid_post, target_str, expected_friday
    ) == (Decimal("492.0"), 491.5, Decimal("495.0"), Decimal("492.0"))


def test_tgim_date_helpers_and_eligible_monday(
    mock_trade_repo: MagicMock, mock_data_provider: MagicMock
) -> None:
    """Verifies _extract_candle_date, _resolve_target_date, and _is_eligible_monday."""
    holiday_checker = MagicMock(spec=MarketHolidayChecker)
    holiday_checker.is_holiday.side_effect = lambda d: d == datetime.date(2026, 9, 7)
    holiday_checker.get_holiday_name.return_value = None
    strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        holiday_checker=holiday_checker,
    )

    expected = datetime.date(2026, 7, 20)
    assert strategy._extract_candle_date(datetime.date(2026, 7, 20)) == expected
    assert (
        strategy._extract_candle_date(datetime.datetime(2026, 7, 20, 16, 0)) == expected
    )
    assert strategy._extract_candle_date("2026-07-20T16:00:00") == expected

    # Saturday rolls forward to Monday
    assert strategy._resolve_target_date(days=0, analysis_date="2026-07-18") == expected

    assert strategy._is_eligible_monday(datetime.date(2026, 7, 21)) is False
    assert strategy._is_eligible_monday(datetime.date(2026, 7, 20)) is True
    assert strategy._is_eligible_monday(datetime.date(2026, 9, 7)) is False

    # _resolve_setup_prices passes injected holiday_checker to get_last_completed_trading_day
    from decimal import Decimal

    good_friday_checker = MagicMock(spec=MarketHolidayChecker)
    good_friday_checker.is_holiday.side_effect = lambda d: (
        d == datetime.date(2026, 7, 17)
    )
    holiday_strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        holiday_checker=good_friday_checker,
    )
    thursday_latest = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-07-15"), "close": 499.0},
            {"date": pd.Timestamp("2026-07-16"), "close": 496.0},
        ]
    )
    assert holiday_strategy._resolve_setup_prices(
        thursday_latest, datetime.date(2026, 7, 20), "2026-07-20"
    ) == (Decimal("496.0"), 0.0, Decimal("496.0"), Decimal("499.0"))


@pytest.mark.tier1
def test_tgim_rolls_holiday_thursday_to_monday_and_creates_signal(
    mock_trade_repo: MagicMock, mock_data_provider: MagicMock
) -> None:
    """When Friday is a US holiday (e.g. Christmas 2026-12-25), Thursday EOD rolls to Monday."""
    holiday_checker = MagicMock(spec=MarketHolidayChecker)
    holiday_checker.is_holiday.side_effect = lambda d: d == datetime.date(2026, 12, 25)
    holiday_checker.get_holiday_name.side_effect = lambda d: (
        "Christmas" if d == datetime.date(2026, 12, 25) else None
    )

    mock_data_provider.get_batch_history.return_value = {
        "SPY": pd.DataFrame(
            [
                {"date": pd.Timestamp("2026-12-23"), "close": 598.50},
                {"date": pd.Timestamp("2026-12-24"), "close": 595.00},
            ]
        )
    }

    strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        holiday_checker=holiday_checker,
    )

    assert strategy._resolve_target_date(0, "2026-12-24") == datetime.date(2026, 12, 28)
    assert strategy._resolve_target_date(0, "2026-12-25") == datetime.date(2026, 12, 28)
    assert strategy._resolve_target_date(0, "2026-12-17") == datetime.date(2026, 12, 17)

    hits = strategy.run(days=0, analysis_date="2026-12-24")

    assert hits == 1
    mock_data_provider.get_batch_history.assert_called_once_with(
        symbols=["SPY"],
        days=30,
        end_date="2026-12-24",
    )
    mock_trade_repo.create_trade.assert_called_once()
    call_kwargs = mock_trade_repo.create_trade.call_args.kwargs
    assert call_kwargs["symbol"] == "SPY"
    assert call_kwargs["entry"] == 595.0
    assert call_kwargs["context"]["setup_date"] == "2026-12-28"
    assert call_kwargs["context"]["date"] == "2026-12-28"


@pytest.mark.tier1
def test_tgim_skips_when_holiday_thursday_is_followed_by_monday_holiday(
    mock_trade_repo: MagicMock, mock_data_provider: MagicMock
) -> None:
    """When both Friday and Monday are holidays, rolling lands on Tuesday and TGIM skips."""
    holiday_checker = MagicMock(spec=MarketHolidayChecker)
    holiday_checker.is_holiday.side_effect = lambda d: (
        d
        in {
            datetime.date(2026, 12, 25),
            datetime.date(2026, 12, 28),
        }
    )
    holiday_checker.get_holiday_name.return_value = "Holiday"

    strategy = TGIMStrategy(
        trade_repository=mock_trade_repo,
        data_provider=mock_data_provider,
        holiday_checker=holiday_checker,
    )

    assert strategy._resolve_target_date(0, "2026-12-24") == datetime.date(2026, 12, 29)
    assert strategy.run(days=0, analysis_date="2026-12-24") == 0
    mock_trade_repo.create_trade.assert_not_called()
