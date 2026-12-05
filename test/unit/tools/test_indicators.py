import datetime

import pandas as pd
import pytest

from app.tools.indicators import (
    calculate_max_close_for_rsi,
    calculate_mtd_return,
    calculate_rsi,
    calculate_rsi_exit_target,
    calculate_up_days_count,
    extract_safe_float,
)


def test_calculate_max_close_for_rsi_falling_case():
    """Tests calculate_max_close_for_rsi when price must fall to meet RSI target."""
    prices = pd.Series([350.0, 345.0, 360.0, 365.0, 370.0])
    max_c = calculate_max_close_for_rsi(prices, window=2, rsi_target=40.0)

    # Validate that appending max_c results in exact target RSI
    extended_prices = pd.concat([prices, pd.Series([max_c])], ignore_index=True)
    resulting_rsi = calculate_rsi(extended_prices, window=2).iloc[-1]

    assert resulting_rsi == pytest.approx(40.0, abs=1e-4)


def test_calculate_max_close_for_rsi_rising_case():
    """Tests calculate_max_close_for_rsi when price can rise to meet RSI target."""
    prices = pd.Series([350.0, 355.0, 340.0, 330.0, 320.0])
    max_c = calculate_max_close_for_rsi(prices, window=2, rsi_target=40.0)

    # Validate that appending max_c results in exact target RSI
    extended_prices = pd.concat([prices, pd.Series([max_c])], ignore_index=True)
    resulting_rsi = calculate_rsi(extended_prices, window=2).iloc[-1]

    assert resulting_rsi == pytest.approx(40.0, abs=1e-4)


def test_calculate_max_close_for_rsi_insufficient_data():
    """Tests calculate_max_close_for_rsi with insufficient price history."""
    prices = pd.Series([100.0, 105.0])
    max_c = calculate_max_close_for_rsi(prices, window=2, rsi_target=40.0)
    assert pd.isna(max_c)


def test_calculate_rsi_exit_target():
    """Tests calculate_rsi_exit_target returns expected minimum exit target."""
    prices = pd.Series([100.0, 95.0, 90.0, 85.0])
    target = calculate_rsi_exit_target(prices, window=2, rsi_target=75.0)
    assert target > 85.0
    # Extending series with target price should achieve RSI >= 75
    extended = pd.concat([prices, pd.Series([target])], ignore_index=True)
    assert calculate_rsi(extended, window=2).iloc[-1] >= 74.99


def test_extract_safe_float():
    """Tests extract_safe_float handles normal, string, NaN, and None values."""
    assert extract_safe_float(42.5) == 42.5
    assert extract_safe_float("123.45") == 123.45
    assert extract_safe_float(None, default=0.0) == 0.0
    assert extract_safe_float(float("nan"), default=-1.0) == -1.0
    assert extract_safe_float("invalid", default=99.0) == 99.0


def test_calculate_roc_series():
    """Tests calculate_roc on a price series."""
    from app.tools.indicators import calculate_roc

    prices = pd.Series([100.0, 110.0, 105.0])
    roc = calculate_roc(prices, window=1)
    assert pd.isna(roc.iloc[0])
    assert roc.iloc[1] == pytest.approx(10.0)
    assert roc.iloc[2] == pytest.approx(-4.54545, rel=1e-3)


def test_calculate_roc_dataframe():
    """Tests calculate_roc on a multi-symbol price DataFrame."""
    from app.tools.indicators import calculate_roc

    data = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 121.0],
            "MSFT": [200.0, 220.0, 242.0],
        }
    )
    roc = calculate_roc(data, window=1)
    assert pd.isna(roc["AAPL"].iloc[0])
    assert roc["AAPL"].iloc[1] == pytest.approx(10.0)
    assert roc["AAPL"].iloc[2] == pytest.approx(10.0)
    assert roc["MSFT"].iloc[1] == pytest.approx(10.0)
    assert roc["MSFT"].iloc[2] == pytest.approx(10.0)


def test_calculate_sma_dataframe():
    """Tests calculate_sma on a multi-symbol price DataFrame."""
    from app.tools.indicators import calculate_sma

    data = pd.DataFrame(
        {
            "AAPL": [10.0, 20.0, 30.0],
            "MSFT": [100.0, 200.0, 300.0],
        }
    )
    sma = calculate_sma(data, window=2)
    assert pd.isna(sma["AAPL"].iloc[0])
    assert sma["AAPL"].iloc[1] == pytest.approx(15.0)
    assert sma["AAPL"].iloc[2] == pytest.approx(25.0)
    assert sma["MSFT"].iloc[1] == pytest.approx(150.0)
    assert sma["MSFT"].iloc[2] == pytest.approx(250.0)


def test_calculate_up_days_count_insufficient_data() -> None:
    """Tests calculate_up_days_count returns None when history < lookback + 1."""
    assert calculate_up_days_count(pd.Series([], dtype=float), lookback=225) is None
    # 225 items with lookback 225 -> not enough to compute 225 changes (needs 226)
    short_series = pd.Series([100.0 + i for i in range(225)])
    assert calculate_up_days_count(short_series, lookback=225) is None


def test_calculate_up_days_count_normal() -> None:
    """Tests calculate_up_days_count accurately counts positive daily changes."""
    # Lookback = 5, requires 6 prices
    prices = pd.Series([10.0, 12.0, 11.0, 13.0, 14.0, 12.0])
    # 10->12 (up), 12->11 (down), 11->13 (up), 13->14 (up), 14->12 (down) => 3 up-days
    assert calculate_up_days_count(prices, lookback=5) == 3

    # Default lookback = 225, exactly 226 bars: all strictly increasing
    full_up = pd.Series([100.0 + i for i in range(226)])
    assert calculate_up_days_count(full_up, lookback=225) == 225

    # Exactly 226 bars: all strictly decreasing
    full_down = pd.Series([500.0 - i for i in range(226)])
    assert calculate_up_days_count(full_down, lookback=225) == 0


def test_calculate_mtd_return_normal() -> None:
    """Tests calculate_mtd_return with standard prior month and current month bars."""
    dates = pd.Series(
        [
            datetime.date(2026, 6, 29),
            datetime.date(2026, 6, 30),
            datetime.date(2026, 7, 1),
            datetime.date(2026, 7, 2),
        ]
    )
    prices = pd.Series([100.0, 102.0, 105.0, 104.04])
    ref_date = datetime.date(2026, 7, 2)

    # Base close is 102.0 (2026-06-30), current close is 104.04 (2026-07-02)
    # Return = 104.04 / 102.0 - 1.0 = 0.02 (2.0%)
    result = calculate_mtd_return(prices, dates, ref_date)
    assert result == pytest.approx(0.02, abs=1e-5)


def test_calculate_mtd_return_with_datetime_index() -> None:
    """Tests calculate_mtd_return when dates are provided via DatetimeIndex."""
    datetime_index = pd.to_datetime(["2026-06-30", "2026-07-01", "2026-07-02"])
    prices = pd.Series([100.0, 105.0, 110.0], index=datetime_index)
    ref_date = datetime.date(2026, 7, 2)

    result = calculate_mtd_return(prices, datetime_index, ref_date)
    assert result == pytest.approx(0.10, abs=1e-5)


def test_calculate_mtd_return_missing_prior_month() -> None:
    """Tests calculate_mtd_return returns 0.0 when no prior month data exists."""
    dates = pd.Series([datetime.date(2026, 7, 1), datetime.date(2026, 7, 2)])
    prices = pd.Series([100.0, 105.0])
    ref_date = datetime.date(2026, 7, 2)

    assert calculate_mtd_return(prices, dates, ref_date) == 0.0


def test_calculate_mtd_return_empty_or_zero_base() -> None:
    """Tests calculate_mtd_return handles empty series and zero base close gracefully."""
    empty_series = pd.Series([], dtype=float)
    empty_dates = pd.Series([], dtype="object")
    assert (
        calculate_mtd_return(empty_series, empty_dates, datetime.date(2026, 7, 2))
        == 0.0
    )

    dates = pd.Series([datetime.date(2026, 6, 30), datetime.date(2026, 7, 1)])
    prices_zero = pd.Series([0.0, 10.0])
    assert calculate_mtd_return(prices_zero, dates, datetime.date(2026, 7, 1)) == 0.0


def test_calculate_mtd_return_lookahead_guard() -> None:
    """Tests that bars after reference_date are strictly excluded (Zero Lookahead-Bias)."""
    dates = pd.Series(
        [
            datetime.date(2026, 6, 30),
            datetime.date(2026, 7, 1),
            datetime.date(2026, 7, 2),
            datetime.date(2026, 7, 3),  # Future bar relative to ref_date
            datetime.date(2026, 7, 6),  # Future bar relative to ref_date
        ]
    )
    prices = pd.Series([100.0, 102.0, 104.0, 120.0, 150.0])
    ref_date = datetime.date(2026, 7, 2)

    # Must calculate using 2026-07-02 (104.0) vs 2026-06-30 (100.0) -> +4%
    result = calculate_mtd_return(prices, dates, ref_date)
    assert result == pytest.approx(0.04, abs=1e-5)


def test_true_range_and_atr_exact_branches() -> None:
    """Exercises all three True Range branches (tr1, tr2, tr3) and Wilder ATR span."""
    from app.tools.indicators import calculate_atr, calculate_true_range

    # Bar 0: high-low=4 (tr1)
    # Bar 1: gap up -> |high - prev_close| = |120 - 100| = 20 (tr2 dominates tr1=5 and tr3=15)
    # Bar 2: gap down -> |low - prev_close| = |80 - 118| = 38 (tr3 dominates tr1=5 and tr2=33)
    # Bar 3: inside bar -> high-low=10 (tr1 dominates tr2=7 and tr3=3)
    high = pd.Series([102.0, 120.0, 85.0, 90.0])
    low = pd.Series([98.0, 115.0, 80.0, 80.0])
    close = pd.Series([100.0, 118.0, 83.0, 85.0])

    tr = calculate_true_range(high, low, close)
    assert pd.isna(tr.iloc[0])
    assert tr.iloc[1:].tolist() == pytest.approx([20.0, 38.0, 10.0])

    atr = calculate_atr(high, low, close, window=3)
    expected_atr = tr.ewm(span=(2 * 3) - 1, adjust=False).mean()
    assert pd.isna(atr.iloc[0])
    assert atr.iloc[1:].tolist() == pytest.approx(expected_atr.iloc[1:].tolist())

    with pytest.raises(ValueError, match="empty"):
        calculate_true_range(
            pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
        )
    with pytest.raises(ValueError, match="empty"):
        calculate_atr(
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            window=14,
        )


def test_ibs_rsi_and_empty_guards_exact_values() -> None:
    """Verifies exact IBS zero-range fallback, RSI edge cases, and empty ValueError guards."""
    from app.tools.indicators import (
        calculate_ibs,
        calculate_roc,
        calculate_rsi,
        calculate_sma,
        calculate_volume_sma,
        extract_safe_float,
    )

    # IBS normal + zero range (high == low -> denominator replaced with 0.01)
    ibs = calculate_ibs(
        high=pd.Series([110.0, 50.0]),
        low=pd.Series([100.0, 50.0]),
        close=pd.Series([107.0, 50.005]),
    )
    assert ibs.iloc[0] == pytest.approx(0.7)
    assert ibs.iloc[1] == pytest.approx(0.5)

    # RSI: flat -> 50.0; monotonic up -> 100.0; monotonic down -> 0.0; mixed -> exact Wilder RSI
    flat_rsi = calculate_rsi(pd.Series([100.0, 100.0, 100.0, 100.0]), window=2)
    assert flat_rsi.iloc[-1] == pytest.approx(50.0)

    up_rsi = calculate_rsi(pd.Series([100.0, 102.0, 105.0, 109.0]), window=2)
    assert up_rsi.iloc[-1] == pytest.approx(100.0)

    down_rsi = calculate_rsi(pd.Series([100.0, 98.0, 95.0, 91.0]), window=2)
    assert down_rsi.iloc[-1] == pytest.approx(0.0)

    mixed = pd.Series([100.0, 104.0, 102.0, 108.0, 105.0])
    rsi_mixed = calculate_rsi(mixed, window=3)
    delta = mixed.diff()
    ag = delta.where(delta > 0, 0).fillna(0).ewm(alpha=1 / 3, adjust=False).mean()
    al = (-delta.where(delta < 0, 0)).fillna(0).ewm(alpha=1 / 3, adjust=False).mean()
    expected_rsi = 100 - (100 / (1 + ag / al))
    assert rsi_mixed.iloc[-1] == pytest.approx(expected_rsi.iloc[-1])

    # Default window=14 differs from window=2
    long_series = pd.Series([100.0 + ((-1) ** i) * (i % 5 + 1) for i in range(25)])
    assert calculate_rsi(long_series).iloc[-1] != pytest.approx(
        calculate_rsi(long_series, window=2).iloc[-1]
    )

    assert extract_safe_float("12.5") == 12.5
    assert extract_safe_float(None, default=-1.0) == -1.0
    assert extract_safe_float("bad", default=3.5) == 3.5

    for fn_call in [
        lambda: calculate_sma(pd.Series(dtype=float), 5),
        lambda: calculate_roc(pd.Series(dtype=float), 5),
        lambda: calculate_volume_sma(pd.Series(dtype=float), 5),
        lambda: calculate_ibs(
            pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
        ),
        lambda: calculate_rsi(pd.Series(dtype=float), 14),
    ]:
        with pytest.raises(ValueError, match="empty"):
            fn_call()


def test_calculate_max_close_for_rsi_both_branches_and_inverse_verification() -> None:
    """Verifies exact inverse property of calculate_max_close_for_rsi for both branches."""
    from app.tools.indicators import calculate_max_close_for_rsi, calculate_rsi

    # Too short (< window + 1) -> NaN
    assert pd.isna(calculate_max_close_for_rsi(pd.Series([100.0, 101.0]), window=2))
    assert pd.isna(calculate_max_close_for_rsi(pd.Series(dtype=float), window=2))

    # Branch 1: rsi_decay >= rsi_target (strong uptrend, must drop to reach RSI <= 40)
    uptrend = pd.Series([100.0, 102.0, 106.0, 112.0])
    max_close_up = calculate_max_close_for_rsi(uptrend, window=2, rsi_target=40.0)
    rsi_at_max_up = calculate_rsi(
        pd.concat([uptrend, pd.Series([max_close_up])], ignore_index=True), window=2
    ).iloc[-1]
    assert rsi_at_max_up == pytest.approx(40.0, abs=1e-6)

    # Branch 2: rsi_decay < rsi_target (downtrend, can even bounce slightly and stay <= 40)
    downtrend = pd.Series([120.0, 115.0, 108.0, 100.0])
    max_close_down = calculate_max_close_for_rsi(downtrend, window=2, rsi_target=40.0)
    rsi_at_max_down = calculate_rsi(
        pd.concat([downtrend, pd.Series([max_close_down])], ignore_index=True), window=2
    ).iloc[-1]
    assert rsi_at_max_down == pytest.approx(40.0, abs=1e-6)

    # Flat series (ag_prev + al_prev == 0 -> rsi_decay = 50.0 >= 40.0)
    flat = pd.Series([100.0, 100.0, 100.0])
    assert calculate_max_close_for_rsi(
        flat, window=2, rsi_target=40.0
    ) == pytest.approx(100.0)


def test_calculate_rsi_exit_target_exact_formula_and_boundaries() -> None:
    """Verifies exact RSI exit target formula across both clamped and positive delta regimes."""
    from app.tools.indicators import calculate_rsi, calculate_rsi_exit_target

    # Too short -> NaN
    assert pd.isna(calculate_rsi_exit_target(pd.Series([100.0, 101.0]), window=2))
    assert pd.isna(calculate_rsi_exit_target(pd.Series(dtype=float), window=2))

    # Oversold downtrend -> required_delta_rsi > 0; appending (target - 0.01) yields exact RSI=75
    downtrend = pd.Series([120.0, 116.0, 110.0, 102.0])
    exit_target = calculate_rsi_exit_target(downtrend, window=2, rsi_target=75.0)
    exact_threshold = exit_target - 0.01
    rsi_at_threshold = calculate_rsi(
        pd.concat([downtrend, pd.Series([exact_threshold])], ignore_index=True),
        window=2,
    ).iloc[-1]
    assert rsi_at_threshold == pytest.approx(75.0, abs=1e-6)
    rsi_at_target = calculate_rsi(
        pd.concat([downtrend, pd.Series([exit_target])], ignore_index=True), window=2
    ).iloc[-1]
    assert rsi_at_target > 75.0

    # Already overbought (required_delta_rsi clamped at 0.0) -> last_close + 0.01
    overbought = pd.Series([100.0, 105.0, 112.0, 120.0])
    assert calculate_rsi_exit_target(
        overbought, window=2, rsi_target=75.0
    ) == pytest.approx(120.01, abs=1e-6)

    # Mixed series (both avg_gain > 0 and avg_loss > 0) using default args (window=2, rsi_target=75.0)
    mixed = pd.Series([100.0, 104.0, 101.0, 103.0, 99.0])
    default_target = calculate_rsi_exit_target(mixed)
    rsi_at_mixed_threshold = calculate_rsi(
        pd.concat([mixed, pd.Series([default_target - 0.01])], ignore_index=True),
        window=2,
    ).iloc[-1]
    assert rsi_at_mixed_threshold == pytest.approx(75.0, abs=1e-6)
    # Also verify exact inverse on mixed series for calculate_max_close_for_rsi with default args
    from app.tools.indicators import calculate_max_close_for_rsi

    default_max_close = calculate_max_close_for_rsi(mixed)
    rsi_at_max = calculate_rsi(
        pd.concat([mixed, pd.Series([default_max_close])], ignore_index=True), window=2
    ).iloc[-1]
    assert rsi_at_max == pytest.approx(40.0, abs=1e-6)


def test_up_days_count_and_mtd_return_boundaries() -> None:
    """Verifies exact boundaries for calculate_up_days_count and calculate_mtd_return."""
    from app.tools.indicators import calculate_mtd_return, calculate_up_days_count

    assert calculate_up_days_count(pd.Series(dtype=float), lookback=3) is None
    assert calculate_up_days_count(pd.Series([10.0, 11.0, 12.0]), lookback=3) is None
    # Exact length lookback + 1 = 4 -> 2 up days (10->11, 11->11 flat not counted, 11->12)
    assert calculate_up_days_count(pd.Series([10.0, 11.0, 11.0, 12.0]), lookback=3) == 2

    # MTD return: empty, DatetimeIndex input, year rollover, and base_close <= 0
    assert (
        calculate_mtd_return(
            pd.Series(dtype=float),
            pd.Series(dtype="datetime64[ns]"),
            datetime.date(2026, 2, 1),
        )
        == 0.0
    )

    dt_index = pd.DatetimeIndex(["2025-12-31", "2026-01-15"])
    assert calculate_mtd_return(
        pd.Series([100.0, 110.0], index=dt_index), dt_index, datetime.date(2026, 1, 15)
    ) == pytest.approx(0.10)

    # All bars after reference_date -> 0.0
    assert (
        calculate_mtd_return(
            pd.Series([100.0]), pd.Series(["2026-03-01"]), datetime.date(2026, 2, 1)
        )
        == 0.0
    )
    # base_close <= 0 -> 0.0
    assert (
        calculate_mtd_return(
            pd.Series([0.0, 105.0]),
            pd.Series(["2026-01-31", "2026-02-05"]),
            datetime.date(2026, 2, 5),
        )
        == 0.0
    )


@pytest.mark.tier1
@pytest.mark.parametrize("window", [2, 5, 14])
def test_calculate_max_close_for_rsi_exact_inverse_across_windows(window: int) -> None:
    """Regression W3_tools-01: Wilder (window - 1) factor must hold for window != 2."""
    uptrend = pd.Series([100.0 + i * 1.5 for i in range(window + 6)])
    max_close_up = calculate_max_close_for_rsi(uptrend, window=window, rsi_target=40.0)
    rsi_up = calculate_rsi(
        pd.concat([uptrend, pd.Series([max_close_up])], ignore_index=True),
        window=window,
    ).iloc[-1]
    assert rsi_up == pytest.approx(40.0, abs=1e-4)

    downtrend = pd.Series([200.0 - i * 1.5 for i in range(window + 6)])
    max_close_down = calculate_max_close_for_rsi(
        downtrend, window=window, rsi_target=40.0
    )
    rsi_down = calculate_rsi(
        pd.concat([downtrend, pd.Series([max_close_down])], ignore_index=True),
        window=window,
    ).iloc[-1]
    assert rsi_down == pytest.approx(40.0, abs=1e-4)


@pytest.mark.tier1
@pytest.mark.parametrize("window", [2, 5, 14])
def test_calculate_rsi_exit_target_exact_threshold_across_windows(window: int) -> None:
    """Regression W3_tools-01: exit target must exceed rsi_target for any window >= 2."""
    downtrend = pd.Series([200.0 - i * 1.5 for i in range(window + 6)])
    exit_target = calculate_rsi_exit_target(downtrend, window=window, rsi_target=75.0)
    exact_threshold = exit_target - 0.01
    rsi_at_threshold = calculate_rsi(
        pd.concat([downtrend, pd.Series([exact_threshold])], ignore_index=True),
        window=window,
    ).iloc[-1]
    assert rsi_at_threshold == pytest.approx(75.0, abs=1e-4)

    rsi_at_target = calculate_rsi(
        pd.concat([downtrend, pd.Series([exit_target])], ignore_index=True),
        window=window,
    ).iloc[-1]
    assert rsi_at_target > 75.0


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("window", "rsi_target"),
    [
        (2, 0.0),
        (2, -10.0),
        (2, 100.0),
        (2, 110.0),
        (0, 40.0),
        (-3, 40.0),
        (1, 40.0),
    ],
)
def test_rsi_target_functions_return_nan_on_degenerate_bounds(
    window: int, rsi_target: float
) -> None:
    """BVA W3_tools-01: Degenerate window <= 1 or rsi_target outside (0, 100) never crash."""
    prices = pd.Series([100.0, 102.0, 101.0, 103.0, 104.0])
    assert pd.isna(
        calculate_max_close_for_rsi(prices, window=window, rsi_target=rsi_target)
    )
    assert pd.isna(
        calculate_rsi_exit_target(prices, window=window, rsi_target=rsi_target)
    )


@pytest.mark.tier2
def test_rsi_inverse_property_hypothesis() -> None:
    """Property fuzzing: max_close and exit_target invert Wilder RSI across random series."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @given(
        window=st.integers(min_value=2, max_value=14),
        rsi_target=st.floats(min_value=10.0, max_value=90.0),
        deltas=st.lists(
            st.floats(
                min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False
            ),
            min_size=16,
            max_size=25,
        ),
    )
    @settings(max_examples=40, deadline=None)
    def check_inverse(window: int, rsi_target: float, deltas: list[float]) -> None:
        prices_list = [500.0]
        for delta in deltas:
            prices_list.append(max(10.0, prices_list[-1] + delta))
        series = pd.Series(prices_list)
        if series.nunique() <= 1:
            return

        max_close = calculate_max_close_for_rsi(
            series, window=window, rsi_target=rsi_target
        )
        rsi_val = calculate_rsi(
            pd.concat([series, pd.Series([max_close])], ignore_index=True),
            window=window,
        ).iloc[-1]
        assert rsi_val == pytest.approx(rsi_target, abs=1e-3)

        exit_target = calculate_rsi_exit_target(
            series, window=window, rsi_target=rsi_target
        )
        rsi_exit = calculate_rsi(
            pd.concat([series, pd.Series([exit_target])], ignore_index=True),
            window=window,
        ).iloc[-1]
        assert rsi_exit > rsi_target

    check_inverse()
