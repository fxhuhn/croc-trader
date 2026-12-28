"""Anchor RUI (Russell 1000 Low Volatility) monthly screening strategy.

Selects the 15 lowest-volatility Russell 1000 equities over a 756-trading-day
window (757 consecutive closes aligned to the SPY trading calendar) using
dividend- and split-adjusted Yahoo Finance daily bars, with an optional
SPY > SMA(200) market regime filter and dual-class deduplication.
"""

import datetime
import logging
import math
import sqlite3
from dataclasses import dataclass
from typing import Literal, TypedDict, override

import numpy as np
import pandas as pd

from ....const import Strategies, TradeStatus
from ....database.repositories.market_data_provider import MarketDataProvider
from ....database.repositories.trade import TradeRepository
from ....services.telegram import TelegramBot
from ....tools.indicators import calculate_sma
from ....tools.market_holidays import MarketHolidayChecker
from ....tools.symbol_filter import SymbolFilter
from ....tools.trading_calendar import (
    get_current_us_trading_date,
    is_last_trading_day_of_month,
)
from ..models import SignalReportItem
from .base import BaseStrategy

logger = logging.getLogger(__name__)

DEFAULT_MAXIMUM_TICKER_COUNT: int = 15
DEFAULT_VOLATILITY_RETURN_WINDOW: int = 756
DEFAULT_ANNUALIZATION_TRADING_DAYS: int = 252
DEFAULT_SPY_SMA_WINDOW: int = 200
DEFAULT_HISTORY_FETCH_DAYS: int = 1200
MIN_VOLATILITY_RETURN_WINDOW: int = 2
BENCHMARK_SYMBOL: str = "SPY"
REQUIRED_MARKET_PROVIDER: str = "yahoo"

type MarketRegime = Literal["INVEST", "CASH"]


@dataclass(frozen=True)
class AnchorRUIConfiguration:
    """Immutable configuration parameters for the Anchor RUI strategy."""

    maximum_ticker_count: int = DEFAULT_MAXIMUM_TICKER_COUNT
    volatility_return_window: int = DEFAULT_VOLATILITY_RETURN_WINDOW
    annualization_trading_days: int = DEFAULT_ANNUALIZATION_TRADING_DAYS
    market_filter_enabled: bool = True
    spy_sma_window: int = DEFAULT_SPY_SMA_WINDOW
    history_fetch_days: int = DEFAULT_HISTORY_FETCH_DAYS

    def __post_init__(self) -> None:
        """Validates core window and portfolio capacity invariants."""
        if self.maximum_ticker_count < 1:
            raise ValueError("maximum_ticker_count must be >= 1")
        if self.volatility_return_window < MIN_VOLATILITY_RETURN_WINDOW:
            raise ValueError(
                f"volatility_return_window must be >= {MIN_VOLATILITY_RETURN_WINDOW}"
            )
        if self.annualization_trading_days < 1:
            raise ValueError("annualization_trading_days must be >= 1")
        if self.spy_sma_window < 1:
            raise ValueError("spy_sma_window must be >= 1")


@dataclass(frozen=True)
class AnchorRUICandidate:
    """Immutable ranked low-volatility equity candidate at a signal date."""

    symbol: str
    daily_volatility: float
    annualized_volatility: float
    close_price: float
    volume: float
    dollar_volume: float
    rank: int = 0


@dataclass(frozen=True)
class MarketFilterStatus:
    """Immutable result of the SPY SMA(200) market regime evaluation."""

    regime: MarketRegime
    spy_close: float
    spy_sma_200: float
    filter_enabled: bool

    @property
    def invest_allowed(self) -> bool:
        """Returns True when new entries and active holdings are permitted."""
        return self.regime == "INVEST"


class AnchorRUIAnalysisResult(TypedDict, total=False):
    """Structured result container returned by AnchorRUIScreener.analyze."""

    triggered: bool
    date: str
    requested_date: str
    is_rebalance_day: bool
    market_regime: MarketRegime
    spy_close: float
    spy_sma_200: float
    leaders: list[AnchorRUICandidate]
    qualified_count: int
    error: str


@dataclass(frozen=True)
class AnchorRUIDependencies:
    """Optional configuration and collaborator overrides for AnchorRUIScreener."""

    configuration: AnchorRUIConfiguration | None = None
    holiday_checker: MarketHolidayChecker | None = None
    symbol_filter: SymbolFilter | None = None


# --- Functional Core (Pure Calculations) ---


def evaluate_spy_market_filter(
    spy_close_series: pd.Series,
    analysis_date: pd.Timestamp,
    *,
    enabled: bool = True,
    sma_window: int = DEFAULT_SPY_SMA_WINDOW,
) -> MarketFilterStatus | None:
    """Evaluates the SPY > SMA(200) market regime strictly up to analysis_date.

    Returns None when SPY lacks sufficient valid history for the SMA window.
    """
    eligible_closes = spy_close_series.loc[spy_close_series.index <= analysis_date]
    eligible_closes = eligible_closes.dropna()
    if analysis_date not in eligible_closes.index or len(eligible_closes) < sma_window:
        return None

    sma_series = calculate_sma(eligible_closes, sma_window)
    spy_close = float(eligible_closes.at[analysis_date])
    spy_sma = float(sma_series.at[analysis_date])

    if not math.isfinite(spy_close) or not math.isfinite(spy_sma) or spy_close <= 0:
        return None

    invest_allowed = (not enabled) or (spy_close > spy_sma)
    regime: MarketRegime = "INVEST" if invest_allowed else "CASH"
    return MarketFilterStatus(
        regime=regime,
        spy_close=spy_close,
        spy_sma_200=spy_sma,
        filter_enabled=enabled,
    )


def calculate_anchor_rui_rankings(
    close_matrix: pd.DataFrame,
    volume_matrix: pd.DataFrame,
    spy_dates: pd.DatetimeIndex,
    analysis_date: pd.Timestamp,
    *,
    configuration: AnchorRUIConfiguration | None = None,
) -> list[AnchorRUICandidate]:
    """Ranks Russell 1000 candidates by 756-day log-return volatility ascending.

    Enforces strict point-in-time evaluation (zero lookahead bias) against the
    SPY trading calendar without forward-filling missing bars. Any symbol with
    a missing or non-positive close across the required 757 dates, or with
    missing/non-positive volume on analysis_date, is excluded.
    """
    active_config = configuration or AnchorRUIConfiguration()
    required_bars = active_config.volatility_return_window + 1
    eligible_spy_dates = spy_dates[spy_dates <= analysis_date].sort_values()
    if len(eligible_spy_dates) < required_bars:
        return []

    required_dates = eligible_spy_dates[-required_bars:]
    if required_dates[-1] != analysis_date:
        return []

    aligned_closes = close_matrix.reindex(required_dates)
    if aligned_closes.empty or analysis_date not in volume_matrix.index:
        return []

    valid_close_mask = aligned_closes.notna().all(axis=0) & (aligned_closes > 0).all(
        axis=0
    )
    signal_volumes = volume_matrix.loc[analysis_date].reindex(aligned_closes.columns)
    valid_volume_mask = signal_volumes.notna() & (signal_volumes > 0)

    valid_symbols = aligned_closes.columns[valid_close_mask & valid_volume_mask]
    if len(valid_symbols) == 0:
        return []

    valid_closes = aligned_closes[valid_symbols]
    log_returns = np.log(valid_closes / valid_closes.shift(1)).iloc[1:]
    daily_volatilities = log_returns.std(ddof=1)
    annualization_factor = math.sqrt(active_config.annualization_trading_days)

    candidates: list[AnchorRUICandidate] = []
    for symbol in valid_symbols:
        daily_vol = float(daily_volatilities.at[symbol])
        if not math.isfinite(daily_vol):
            continue
        close_price = float(valid_closes.at[analysis_date, symbol])
        volume = float(signal_volumes.at[symbol])
        candidates.append(
            AnchorRUICandidate(
                symbol=str(symbol),
                daily_volatility=daily_vol,
                annualized_volatility=daily_vol * annualization_factor,
                close_price=close_price,
                volume=volume,
                dollar_volume=close_price * volume,
            )
        )

    candidates.sort(
        key=lambda candidate: (
            candidate.daily_volatility,
            -candidate.dollar_volume,
            candidate.symbol,
        )
    )
    return candidates


def select_anchor_rui_leaders(
    ranked_candidates: list[AnchorRUICandidate],
    *,
    symbol_filter: SymbolFilter,
    max_positions: int = DEFAULT_MAXIMUM_TICKER_COUNT,
) -> list[AnchorRUICandidate]:
    """Deduplicates dual-class equities via SymbolFilter and selects top N leaders."""
    if not ranked_candidates or max_positions < 1:
        return []

    ordered_symbols = [candidate.symbol for candidate in ranked_candidates]
    preferred_symbols = set(symbol_filter.filter_symbols(ordered_symbols))

    selected: list[AnchorRUICandidate] = []
    for candidate in ranked_candidates:
        if candidate.symbol not in preferred_symbols:
            continue
        selected.append(
            AnchorRUICandidate(
                symbol=candidate.symbol,
                daily_volatility=candidate.daily_volatility,
                annualized_volatility=candidate.annualized_volatility,
                close_price=candidate.close_price,
                volume=candidate.volume,
                dollar_volume=candidate.dollar_volume,
                rank=len(selected) + 1,
            )
        )
        if len(selected) >= max_positions:
            break

    return selected


def serialize_anchor_rui_candidate(
    candidate: AnchorRUICandidate,
) -> dict[str, object]:
    """Converts a ranked Anchor RUI candidate into a JSON-serializable mapping."""
    return {
        "rank": candidate.rank,
        "symbol": candidate.symbol,
        "close_price": round(candidate.close_price, 4),
        "daily_volatility": round(candidate.daily_volatility, 6),
        "annualized_volatility": round(candidate.annualized_volatility, 6),
        "volume": candidate.volume,
        "dollar_volume": round(candidate.dollar_volume, 2),
    }


def compute_anchor_rui_rebalance_diff(
    active_symbols: set[str],
    leaders: list[AnchorRUICandidate],
    market_regime: MarketRegime,
) -> dict[str, list[str]]:
    """Computes simulated month-end entries, exits, and kept positions.

    In CASH regime all active positions exit and no new entries are permitted.
    In INVEST regime entries and kept lists preserve deterministic rank order.
    """
    if market_regime != "INVEST":
        return {
            "active_symbols": sorted(active_symbols),
            "entries": [],
            "exits": sorted(active_symbols),
            "kept": [],
        }

    target_symbols = [candidate.symbol for candidate in leaders]
    target_symbol_set = set(target_symbols)
    return {
        "active_symbols": sorted(active_symbols),
        "entries": [
            symbol for symbol in target_symbols if symbol not in active_symbols
        ],
        "exits": sorted(active_symbols - target_symbol_set),
        "kept": [symbol for symbol in target_symbols if symbol in active_symbols],
    }


def _build_signal_context(
    candidate: AnchorRUICandidate,
    market_filter: MarketFilterStatus,
    date_iso_string: str,
) -> dict[str, object]:
    """Constructs the JSON-serializable signal_context payload for a candidate."""
    return {
        "date": date_iso_string,
        "rank": candidate.rank,
        "daily_volatility": round(candidate.daily_volatility, 6),
        "annualized_volatility": round(candidate.annualized_volatility, 6),
        "dollar_volume": round(candidate.dollar_volume, 2),
        "spy_close": round(market_filter.spy_close, 4),
        "spy_sma_200": round(market_filter.spy_sma_200, 4),
        "market_regime": market_filter.regime,
        "market_filter_enabled": market_filter.filter_enabled,
        "strategy_type": "monthly_low_vol",
    }


# --- Imperative Shell (I/O, Persistence & Notifications) ---


class AnchorRUIScreener(BaseStrategy[AnchorRUIAnalysisResult]):
    """Monthly Russell 1000 Low-Volatility screening strategy (Anchor RUI)."""

    STRATEGY_IDENTIFIER = Strategies.AnchorRUI

    def __init__(
        self,
        trade_repository: TradeRepository,
        data_provider: MarketDataProvider,
        telegram_bot: TelegramBot | None = None,
        *,
        dependencies: AnchorRUIDependencies | None = None,
    ) -> None:
        """Initializes the Anchor RUI screener with injected infrastructure."""
        super().__init__(
            data_provider=data_provider,
            telegram_bot=telegram_bot,
        )
        deps = dependencies or AnchorRUIDependencies()
        self.trade_repository = trade_repository
        self.name = Strategies.AnchorRUI
        self.configuration = deps.configuration or AnchorRUIConfiguration()
        self.holiday_checker = deps.holiday_checker or MarketHolidayChecker()
        self.symbol_filter = deps.symbol_filter or SymbolFilter()

    @override
    def run(
        self,
        days: int = 0,
        analysis_date: str | None = None,
    ) -> int:
        """Executes the Anchor RUI screening routine for the given analysis date."""
        del days
        effective_date = analysis_date or get_current_us_trading_date().strftime(
            "%Y-%m-%d"
        )
        logger.info("[%s] Running screening for %s...", self.name, effective_date)

        result = self.analyze(analysis_date=effective_date, force_run=False)
        if not result.get("triggered"):
            return 0

        leaders = result.get("leaders", [])
        market_regime = result.get("market_regime", "CASH")
        market_filter = MarketFilterStatus(
            regime=market_regime,
            spy_close=float(result.get("spy_close", 0.0)),
            spy_sma_200=float(result.get("spy_sma_200", 0.0)),
            filter_enabled=self.configuration.market_filter_enabled,
        )
        date_iso_string = str(result.get("date", effective_date))
        return self._persist_created_trades(leaders, market_filter, date_iso_string)

    def analyze(
        self,
        analysis_date: str | None = None,
        *,
        force_run: bool = False,
    ) -> AnchorRUIAnalysisResult:
        """Runs the full-universe Russell 1000 volatility analysis for analysis_date."""
        requested_date = analysis_date or get_current_us_trading_date().strftime(
            "%Y-%m-%d"
        )
        loaded = self._load_yahoo_universe_data(requested_date)
        if isinstance(loaded, dict):
            return loaded

        universe_symbols, close_matrix, volume_matrix = loaded
        spy_closes = close_matrix[BENCHMARK_SYMBOL].dropna()
        effective_timestamp = self._resolve_effective_date(
            spy_closes.index, requested_date, force_run=force_run
        )
        if effective_timestamp is None:
            return {
                "triggered": False,
                "date": requested_date,
                "error": f"{requested_date} not in SPY trading calendar",
            }

        is_rebalance_day = is_last_trading_day_of_month(
            effective_timestamp.date(), holiday_checker=self.holiday_checker
        )
        date_iso_string = effective_timestamp.strftime("%Y-%m-%d")
        if not is_rebalance_day and not force_run:
            logger.info(
                "[%s] %s is not the last trading day of the month. Skipping.",
                self.name,
                date_iso_string,
            )
            return {
                "triggered": False,
                "date": date_iso_string,
                "requested_date": requested_date,
                "is_rebalance_day": False,
            }

        market_filter = evaluate_spy_market_filter(
            spy_closes,
            effective_timestamp,
            enabled=self.configuration.market_filter_enabled,
            sma_window=self.configuration.spy_sma_window,
        )
        if market_filter is None:
            logger.warning(
                "[%s] Insufficient SPY history for SMA(%d) on %s.",
                self.name,
                self.configuration.spy_sma_window,
                date_iso_string,
            )
            return {
                "triggered": False,
                "date": date_iso_string,
                "error": "Insufficient SPY history for SMA200",
            }

        equity_columns = [
            symbol for symbol in universe_symbols if symbol in close_matrix.columns
        ]
        ranked_candidates = calculate_anchor_rui_rankings(
            close_matrix[equity_columns],
            volume_matrix[equity_columns],
            pd.DatetimeIndex(spy_closes.index),
            effective_timestamp,
            configuration=self.configuration,
        )
        leaders = select_anchor_rui_leaders(
            ranked_candidates,
            symbol_filter=self.symbol_filter,
            max_positions=self.configuration.maximum_ticker_count,
        )

        logger.info(
            "[%s] %s regime=%s (SPY=%.2f vs SMA200=%.2f), qualified=%d, selected=%d",
            self.name,
            date_iso_string,
            market_filter.regime,
            market_filter.spy_close,
            market_filter.spy_sma_200,
            len(ranked_candidates),
            len(leaders),
        )

        return {
            "triggered": True,
            "date": date_iso_string,
            "requested_date": requested_date,
            "is_rebalance_day": is_rebalance_day,
            "market_regime": market_filter.regime,
            "spy_close": market_filter.spy_close,
            "spy_sma_200": market_filter.spy_sma_200,
            "leaders": leaders,
            "qualified_count": len(ranked_candidates),
        }

    def get_regime_status(
        self,
        *,
        as_of_market_date: datetime.date | None = None,
        upcoming_eod_date: datetime.date | None = None,
    ) -> dict[str, object]:
        """Returns read-only market regime, top-15 leaders, and rebalance diff."""
        del upcoming_eod_date
        analysis_date = (
            as_of_market_date.strftime("%Y-%m-%d")
            if as_of_market_date is not None
            else None
        )
        analysis = self.analyze(analysis_date=analysis_date, force_run=True)
        active_symbols = self._load_active_symbols()

        if not analysis.get("triggered"):
            return {
                "triggered": False,
                "date": analysis.get("date", analysis_date),
                "requested_date": analysis.get("requested_date", analysis_date),
                "is_rebalance_day": bool(analysis.get("is_rebalance_day", False)),
                "error": analysis.get("error"),
                "leaders": [],
                "rebalance": {
                    "active_symbols": sorted(active_symbols),
                    "entries": [],
                    "exits": [],
                    "kept": [],
                },
            }

        market_regime: MarketRegime = analysis.get("market_regime", "CASH")
        leaders = analysis.get("leaders", [])
        return {
            "triggered": True,
            "date": analysis.get("date"),
            "requested_date": analysis.get("requested_date"),
            "is_rebalance_day": bool(analysis.get("is_rebalance_day", False)),
            "market_regime": market_regime,
            "market_filter_enabled": self.configuration.market_filter_enabled,
            "spy_close": round(float(analysis.get("spy_close", 0.0)), 4),
            "spy_sma_200": round(float(analysis.get("spy_sma_200", 0.0)), 4),
            "qualified_count": int(analysis.get("qualified_count", 0)),
            "max_positions": self.configuration.maximum_ticker_count,
            "leaders": [serialize_anchor_rui_candidate(item) for item in leaders],
            "rebalance": compute_anchor_rui_rebalance_diff(
                active_symbols, leaders, market_regime
            ),
        }

    def _load_active_symbols(self) -> set[str]:
        """Loads currently ACTIVE Anchor RUI symbols from the trade repository."""
        trades = self.trade_repository.get_all_by_strategy(self.name)
        return {
            str(trade["symbol"]).strip()
            for trade in trades
            if trade.get("status") == TradeStatus.ACTIVE and trade.get("symbol")
        }

    def _load_yahoo_universe_data(
        self,
        requested_date: str,
    ) -> tuple[list[str], pd.DataFrame, pd.DataFrame] | AnchorRUIAnalysisResult:
        """Loads Yahoo-only adjusted OHLCV matrices for Russell 1000 and SPY."""
        universe_symbols = self.exchange_symbols.russell_1000
        if not universe_symbols:
            logger.error("[%s] Russell 1000 symbol list is empty.", self.name)
            return {
                "triggered": False,
                "date": requested_date,
                "error": "Empty Russell 1000 universe",
            }

        fetch_symbols = sorted(set(universe_symbols) | {BENCHMARK_SYMBOL})
        price_data = self.data_provider.get_universe_daily_data(
            fetch_symbols,
            days=self.configuration.history_fetch_days,
            provider=REQUIRED_MARKET_PROVIDER,
        )
        if not price_data or "close" not in price_data or "volume" not in price_data:
            logger.warning("[%s] No Yahoo market data loaded.", self.name)
            return {
                "triggered": False,
                "date": requested_date,
                "error": "No Yahoo market data",
            }

        close_matrix = price_data["close"]
        volume_matrix = price_data["volume"]
        if BENCHMARK_SYMBOL not in close_matrix.columns:
            logger.warning("[%s] Missing SPY benchmark history.", self.name)
            return {
                "triggered": False,
                "date": requested_date,
                "error": "Missing SPY benchmark history",
            }

        return universe_symbols, close_matrix, volume_matrix

    def _resolve_effective_date(
        self,
        spy_index: pd.Index,
        requested_date: str,
        *,
        force_run: bool,
    ) -> pd.Timestamp | None:
        """Resolves requested_date against the SPY trading calendar without lookahead."""
        if spy_index.empty:
            return None

        target_timestamp = pd.Timestamp(requested_date)
        eligible_dates = spy_index[spy_index <= target_timestamp]
        if eligible_dates.empty:
            return None

        effective_timestamp = pd.Timestamp(eligible_dates[-1])
        if not force_run and effective_timestamp != target_timestamp:
            logger.warning(
                "[%s] %s not present in SPY calendar (latest=%s). Skipping.",
                self.name,
                requested_date,
                effective_timestamp.strftime("%Y-%m-%d"),
            )
            return None
        return effective_timestamp

    def _persist_created_trades(
        self,
        leaders: list[AnchorRUICandidate],
        market_filter: MarketFilterStatus,
        date_iso_string: str,
    ) -> int:
        """Replaces pending CREATED trades for Anchor RUI with the latest month-end batch."""
        self.trade_repository.clear_created_trades(self.name)
        report_action = "BUY MKT" if market_filter.invest_allowed else "CASH / NO ENTRY"
        report_items: list[SignalReportItem] = []
        created_count = 0

        for candidate in leaders:
            try:
                entry_price = round(candidate.close_price, 2)
                trade_context = _build_signal_context(
                    candidate, market_filter, date_iso_string
                )
                self.trade_repository.create_trade(
                    symbol=candidate.symbol,
                    strategy=Strategies.AnchorRUI,
                    size=0,
                    entry=entry_price,
                    stop_loss=0.0,
                    target=0.0,
                    context=trade_context,
                )
                created_count += 1
                report_items.append(
                    SignalReportItem(
                        symbol=candidate.symbol,
                        action=report_action,
                        entry_price=entry_price,
                    )
                )
            except (sqlite3.OperationalError, sqlite3.DatabaseError) as database_error:
                raise RuntimeError(
                    f"[{self.name}] Database unavailable saving trade for "
                    f"{candidate.symbol}: {database_error}"
                ) from database_error
            except (ValueError, KeyError, TypeError) as data_error:
                logger.warning(
                    "[%s] Error creating trade for %s: %s",
                    self.name,
                    candidate.symbol,
                    data_error,
                )

        if self.telegram_bot and report_items:
            self._send_telegram_report("Anchor RUI", report_items, date_iso_string)

        logger.info("[%s] Created %d CREATED trades.", self.name, created_count)
        return created_count
