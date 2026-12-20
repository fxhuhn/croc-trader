import datetime

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

MIN_RSI_INVERSION_WINDOW = 2
MIN_PERCENT_RANK_WINDOW = 2
MAX_RSI_VALUE = 100.0


def calculate_sma[T: (pd.Series, pd.DataFrame)](series: T, window: int) -> T:
    """Calculates the Simple Moving Average (SMA)."""
    if series.empty:
        raise ValueError("Cannot calculate SMA: series is empty.")
    return series.rolling(window=window).mean()


def calculate_roc[T: (pd.Series, pd.DataFrame)](series: T, window: int) -> T:
    """Calculates the Rate of Change (ROC) in percentage.

    ROC = ((Close_t - Close_{t-window}) / Close_{t-window}) * 100
    """
    if series.empty:
        raise ValueError("Cannot calculate ROC: series is empty.")
    return series.pct_change(periods=window) * 100


def calculate_true_range(
    high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Calculates the True Range (TR).

    TR = Max(High - Low, |High - PrevClose|, |Low - PrevClose|)
    """
    if close.empty:
        raise ValueError("Cannot calculate True Range: close series is empty.")
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    # Vectorized Max
    tr = tr1.where(tr1 > tr2, tr2).where(lambda x: x > tr3, tr3)
    return tr


def calculate_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int
) -> pd.Series:
    """Calculates the Average True Range (ATR) using Wilder's Smoothing (RMA)."""
    if close.empty:
        raise ValueError("Cannot calculate ATR: close series is empty.")
    tr = calculate_true_range(high, low, close)
    return tr.ewm(span=(2 * window) - 1, adjust=False).mean()


def calculate_volume_sma(volume: pd.Series, window: int) -> pd.Series:
    """Calculates the Volume SMA."""
    if volume.empty:
        raise ValueError("Cannot calculate Volume SMA: volume series is empty.")
    return volume.rolling(window=window).mean()


def calculate_ibs(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Calculates the Internal Bar Strength (IBS).

    IBS = (Close - Low) / (High - Low)
    Handles division by zero by replacing 0 range with 0.01.
    """
    if close.empty:
        raise ValueError("Cannot calculate IBS: close series is empty.")
    high_low_range = (high - low).replace(0, 0.01)
    return (close - low) / high_low_range


def _calculate_wilder_gain_loss(
    series: pd.Series, window: int
) -> tuple[pd.Series, pd.Series]:
    """Computes Wilder's smoothed average gain and average loss series."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    alpha = 1.0 / window
    return (
        gain.ewm(alpha=alpha, adjust=False).mean(),
        loss.ewm(alpha=alpha, adjust=False).mean(),
    )


def calculate_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Calculates the Relative Strength Index (RSI)."""
    if series.empty:
        raise ValueError("Cannot calculate RSI: series is empty.")
    avg_gain, avg_loss = _calculate_wilder_gain_loss(series, window)

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Handle zero loss/gain edge cases (e.g. flat line or monotonic gains)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    return rsi


def calculate_max_close_for_rsi(
    close_series: pd.Series, window: int = 2, rsi_target: float = 40.0
) -> float:
    """Calculates the maximum Close price required today for RSI(window) <= rsi_target.

    Uses Wilder's EWM smoothing matching calculate_rsi. The close_series parameter
    must contain price history up to yesterday (t-1).
    """
    if window < MIN_RSI_INVERSION_WINDOW or not (0.0 < rsi_target < MAX_RSI_VALUE):
        return float("nan")
    min_required_len = window + 1
    if close_series.empty or len(close_series) < min_required_len:
        return float("nan")

    avg_gain_series, avg_loss_series = _calculate_wilder_gain_loss(close_series, window)

    previous_avg_gain = float(avg_gain_series.iloc[-1])
    previous_avg_loss = float(avg_loss_series.iloc[-1])
    previous_close = float(close_series.iloc[-1])

    decay_weight = float(window - 1)
    rs_target = rsi_target / (100.0 - rsi_target)
    total_movement = previous_avg_gain + previous_avg_loss
    rsi_decay = (
        (100.0 * previous_avg_gain / total_movement) if total_movement > 0 else 50.0
    )

    if rsi_decay >= rsi_target:
        required_loss = decay_weight * (
            previous_avg_gain * (100.0 / rsi_target - 1.0) - previous_avg_loss
        )
        return previous_close - required_loss

    allowed_gain = decay_weight * (rs_target * previous_avg_loss - previous_avg_gain)
    return previous_close + allowed_gain


def calculate_rsi_exit_target(
    close_series: pd.Series, window: int = 2, rsi_target: float = 75.0
) -> float:
    """Calculates the minimum Close price required to exceed rsi_target today.

    Uses Wilder's EWM smoothing matching calculate_rsi.
    """
    if window < MIN_RSI_INVERSION_WINDOW or not (0.0 < rsi_target < MAX_RSI_VALUE):
        return float("nan")
    min_required_len = window + 1
    if close_series.empty or len(close_series) < min_required_len:
        return float("nan")

    avg_gain_series, avg_loss_series = _calculate_wilder_gain_loss(close_series, window)

    previous_avg_gain = float(avg_gain_series.iloc[-1])
    previous_avg_loss = float(avg_loss_series.iloc[-1])
    previous_close = float(close_series.iloc[-1])

    decay_weight = float(window - 1)
    rs_multiplier = rsi_target / (100.0 - rsi_target)
    required_delta_rsi = max(
        0.0, decay_weight * ((rs_multiplier * previous_avg_loss) - previous_avg_gain)
    )
    return previous_close + required_delta_rsi + 0.01


def extract_safe_float(value: object, default: float = 0.0) -> float:
    """Safely extracts a float value from a potentially null, NaN, or non-numeric object."""
    if pd.isna(value) or value is None:
        return default
    try:
        return float(value)  # type: ignore[arg-type]  # numpy/pandas scalar from Series.iloc
    except (ValueError, TypeError):
        return default


def calculate_up_days_count(close_series: pd.Series, lookback: int = 225) -> int | None:
    """Counts up-days (Close > Close[1]) over the specified lookback window.

    Returns the integer count of positive daily returns for a single symbol,
    or None if the close series has fewer than (lookback + 1) bars.
    """
    if close_series.empty or len(close_series) < lookback + 1:
        return None
    daily_returns = close_series.iloc[-(lookback + 1) :].diff().iloc[1:]
    return int((daily_returns > 0).sum())


def calculate_mtd_return(
    close_series: pd.Series,
    date_series: pd.Series | pd.DatetimeIndex,
    reference_date: datetime.date,
) -> float:
    """Calculates Month-to-Date (MTD) return relative to prior month-end close.

    Zero Lookahead-Bias Guard: Strictly restricts series up to reference_date.
    Returns 0.0 if no prior month-end close exists or input series is empty.
    """
    if close_series.empty:
        return 0.0

    current_month = reference_date.month
    current_year = reference_date.year

    if isinstance(date_series, pd.DatetimeIndex):
        dates = pd.Series(date_series.date, index=close_series.index)
    else:
        dates = pd.to_datetime(date_series).dt.date

    # Lookahead Guard: Restrict strictly to historical bars at or before reference_date
    historical_mask = (dates <= reference_date).to_numpy()
    valid_closes = close_series[historical_mask]
    valid_dates = dates[historical_mask]

    if valid_closes.empty:
        return 0.0

    # Find bars belonging strictly to prior months/years
    prior_month_mask = (
        (valid_dates.apply(lambda d: d.year) < current_year)
        | (
            (valid_dates.apply(lambda d: d.year) == current_year)
            & (valid_dates.apply(lambda d: d.month) < current_month)
        )
    ).to_numpy()
    prior_closes = valid_closes[prior_month_mask]

    if prior_closes.empty:
        return 0.0

    base_close = float(prior_closes.iloc[-1])
    if base_close <= 0.0:
        return 0.0

    current_close = float(valid_closes.iloc[-1])
    return (current_close / base_close) - 1.0


def calculate_rolling_lowest(series: pd.Series, window: int) -> pd.Series:
    """Calculates the rolling minimum over the last ``window`` bars (inclusive).

    Args:
        series: Input price series (e.g., closing prices).
        window: Positive rolling lookback length.

    Returns:
        pd.Series: Rolling minimum values aligned with ``series.index``.

    Raises:
        ValueError: If ``series`` is empty or ``window < 1``.
    """
    if series.empty:
        raise ValueError("Cannot calculate rolling lowest: series is empty.")
    if window < 1:
        raise ValueError(f"Rolling lowest window must be >= 1, got {window}.")
    return series.rolling(window=window).min()


def calculate_rolling_percent_rank(series: pd.Series, window: int = 252) -> pd.Series:
    """Calculates the RealTest-compatible rolling time-series PercentRank (0..100).

    For each bar ``i >= window - 1``, evaluates the slice ``[i - window + 1 .. i]``
    and computes ``(count(values < current) / (window - 1)) * 100.0``. Windows
    containing any NaN yield NaN. Zero lookahead bias by construction.

    Args:
        series: Numeric indicator series for a single symbol.
        window: Rolling window length (must be >= 2). Defaults to 252.

    Returns:
        pd.Series: Rolling percentile rank series on a 0..100 scale.

    Raises:
        ValueError: If ``series`` is empty or ``window < 2``.
    """
    if series.empty:
        raise ValueError("Cannot calculate PercentRank: series is empty.")
    if window < MIN_PERCENT_RANK_WINDOW:
        raise ValueError(
            f"PercentRank window must be >= {MIN_PERCENT_RANK_WINDOW}, got {window}."
        )

    values = series.to_numpy(dtype=float)
    total_bars = len(values)
    result = np.full(total_bars, np.nan, dtype=float)
    if total_bars < window:
        return pd.Series(result, index=series.index)

    windows = sliding_window_view(values, window_shape=window)
    current_values = windows[:, -1:]
    valid_mask = ~np.isnan(windows).any(axis=1)
    strictly_less_counts = np.sum(windows < current_values, axis=1)
    ranks = (strictly_less_counts / float(window - 1)) * 100.0
    result[window - 1 :] = np.where(valid_mask, ranks, np.nan)
    return pd.Series(result, index=series.index)
