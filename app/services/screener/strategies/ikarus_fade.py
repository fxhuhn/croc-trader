"""Ikarus Fade Short Strategy — Screener & Pure Domain Core.

Implements the RealTest Ikarus Fade short mean-reversion strategy on the S&P 500
universe:
    - low_5 = Lowest(Close, 5)
    - band_5 = low_5 + 2 * ATR(63)
    - atr_3 = ATR(3)
    - vola = atr_3 / Close
    - vola_pctrank = PercentRank(vola, 252)
    - Setup: vola_pctrank > 85 and Close > band_5
    - Ranking: descending by vola, top 8 new limit orders per evening
    - Entry: Short Limit (SELL LMT, DAY) at Close + ATR(3)
    - Exit: Next Open (BUY MKT, OPG) when Close < Close[1] or BarsHeld >= 4
    - Diversification: MaxSameSym = 1 (with share-class dedup), MaxSameCat = 5 (GICS Sector)
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast, override

import pandas as pd

from ....const import ExitReason, Strategies, TradeStatus
from ....database.repositories.market_data_provider import MarketDataProvider
from ....database.repositories.trade import TradeRepository
from ....services.telegram import TelegramBot
from ....tools.formatting import parse_signal_context
from ....tools.indicators import (
    calculate_atr,
    calculate_rolling_lowest,
    calculate_rolling_percent_rank,
)
from ....tools.symbol_filter import SymbolFilter
from ..models import SignalReportItem
from .base import BaseStrategy

logger = logging.getLogger(__name__)

UNKNOWN_SECTOR = "Unknown"
DEFAULT_HISTORY_FETCH_DAYS = 500
MIN_REQUIRED_HISTORY_BARS = 255
MIN_BARS_FOR_PREV_CLOSE = 2


@dataclass(frozen=True)
class IkarusFadeConfiguration:
    """Immutable parameter configuration for the Ikarus Fade strategy."""

    lowest_window: int = 5
    atr_long_window: int = 63
    atr_short_window: int = 3
    band_atr_multiplier: float = 2.0
    percent_rank_window: int = 252
    min_percent_rank: float = 85.0
    max_setups: int = 8
    max_same_sector: int = 5
    max_bars_held: int = 4
    history_fetch_days: int = DEFAULT_HISTORY_FETCH_DAYS


@dataclass(frozen=True)
class IkarusFadeCandidate:
    """Immutable screener candidate snapshot produced by the functional core."""

    symbol: str
    setup_date: str
    close: float
    low_5: float
    atr_63: float
    band_5: float
    atr_3: float
    vola: float
    vola_pctrank: float
    entry_limit: float
    sector: str


@dataclass(frozen=True)
class IkarusSelectionContext:
    """Portfolio state snapshot used to enforce symbol and GICS sector caps."""

    active_non_exiting_symbols: set[str]
    existing_created_symbols: set[str]
    active_sector_counts: Mapping[str, int]


# ---------------------------------------------------------------------------
# Functional Core (Pure, Deterministic, Zero-Lookahead)
# ---------------------------------------------------------------------------


def _normalize_date(raw_value: object) -> datetime.date | None:
    """Converts a date-like object into a standard datetime.date, or None."""
    if raw_value is None:
        return None
    if isinstance(raw_value, datetime.datetime):
        return raw_value.date()
    if isinstance(raw_value, datetime.date):
        return raw_value
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        return cast(datetime.date, pd.Timestamp(text).date())
    except (ValueError, TypeError):
        return None


def _count_bars_held(
    entry_date: datetime.date | None,
    history_dates: pd.Series,
) -> int:
    """Counts trading bars from entry_date inclusive (entry day = bar 1)."""
    if entry_date is None or history_dates.empty:
        return 0
    return int((history_dates >= entry_date).sum())


def is_ikarus_exit_due(
    trade: Mapping[str, object],
    history_dataframe: pd.DataFrame,
    *,
    max_bars_held: int = 4,
) -> tuple[bool, ExitReason | None, int]:
    """Evaluates whether an active Ikarus Fade short must exit at the next Open.

    Single source of truth shared by the Screener (to exclude exiting positions
    from MaxSameSym and MaxSameCat) and the TradeManager (for runtime exit
    triggers and exit order generation).

    Args:
        trade: Active trade record containing ``entry_date``.
        history_dataframe: Historical OHLCV bars ordered ascending by ``date``.
        max_bars_held: Maximum trading bars held before forced time exit.

    Returns:
        Tuple of ``(is_due, exit_reason, bars_held)``.
    """
    if history_dataframe.empty or "date" not in history_dataframe.columns:
        return False, None, 0

    history_dates = pd.to_datetime(history_dataframe["date"]).dt.date
    entry_date = _normalize_date(trade.get("entry_date"))
    bars_held = _count_bars_held(entry_date, history_dates)

    if len(history_dataframe) >= MIN_BARS_FOR_PREV_CLOSE:
        current_close = float(history_dataframe.iloc[-1]["close"])
        previous_close = float(history_dataframe.iloc[-2]["close"])
        if current_close < previous_close:
            return True, ExitReason.CLOSE_BELOW_PREV_CLOSE, bars_held

    if bars_held >= max_bars_held:
        return True, ExitReason.TIME_STOP, bars_held

    return False, None, bars_held


def evaluate_ikarus_symbol(
    symbol: str,
    history_dataframe: pd.DataFrame,
    target_date: datetime.date,
    *,
    configuration: IkarusFadeConfiguration | None = None,
    sector: str = UNKNOWN_SECTOR,
) -> IkarusFadeCandidate | None:
    """Evaluates Ikarus Fade entry conditions for a single symbol at target_date.

    Enforces zero lookahead bias by slicing strictly to ``date <= target_date``.

    Args:
        symbol: Ticker symbol.
        history_dataframe: Daily OHLCV history DataFrame.
        target_date: Evaluation trading date.
        configuration: Optional strategy parameter overrides.
        sector: GICS sector label for the symbol.

    Returns:
        IkarusFadeCandidate if all setup conditions hold, else None.
    """
    config = configuration or IkarusFadeConfiguration()
    if history_dataframe.empty or "date" not in history_dataframe.columns:
        return None

    dates = pd.to_datetime(history_dataframe["date"]).dt.date
    scoped = history_dataframe[dates <= target_date].reset_index(drop=True)
    if (
        len(scoped) < MIN_REQUIRED_HISTORY_BARS
        or _normalize_date(scoped.iloc[-1]["date"]) != target_date
    ):
        return None

    close_series = scoped["close"].astype(float)
    latest_close = float(close_series.iloc[-1])
    if latest_close <= 0.0:
        return None

    low_5_series = calculate_rolling_lowest(close_series, config.lowest_window)
    atr_63_series = calculate_atr(
        scoped["high"].astype(float),
        scoped["low"].astype(float),
        close_series,
        config.atr_long_window,
    )
    atr_3_series = calculate_atr(
        scoped["high"].astype(float),
        scoped["low"].astype(float),
        close_series,
        config.atr_short_window,
    )

    safe_close = close_series.where(close_series > 0.0)
    vola_series = atr_3_series / safe_close
    pct_rank_series = calculate_rolling_percent_rank(
        vola_series, config.percent_rank_window
    )

    latest_low_5 = float(low_5_series.iloc[-1])
    latest_atr_63 = float(atr_63_series.iloc[-1])
    latest_atr_3 = float(atr_3_series.iloc[-1])
    latest_vola = float(vola_series.iloc[-1])
    latest_pct_rank = float(pct_rank_series.iloc[-1])

    if pd.isna(latest_low_5) or pd.isna(latest_atr_63) or pd.isna(latest_pct_rank):
        return None

    band_5 = latest_low_5 + (config.band_atr_multiplier * latest_atr_63)
    if not (latest_pct_rank > config.min_percent_rank and latest_close > band_5):
        return None

    return IkarusFadeCandidate(
        symbol=symbol,
        setup_date=target_date.strftime("%Y-%m-%d"),
        close=latest_close,
        low_5=latest_low_5,
        atr_63=latest_atr_63,
        band_5=band_5,
        atr_3=latest_atr_3,
        vola=latest_vola,
        vola_pctrank=latest_pct_rank,
        entry_limit=latest_close + latest_atr_3,
        sector=sector or UNKNOWN_SECTOR,
    )


def select_ikarus_candidates(
    candidates: Sequence[IkarusFadeCandidate],
    selection_context: IkarusSelectionContext,
    *,
    configuration: IkarusFadeConfiguration | None = None,
    symbol_filter: SymbolFilter | None = None,
) -> list[IkarusFadeCandidate]:
    """Ranks and filters Ikarus Fade candidates with symbol and GICS sector caps.

    Enforces:
        - Descending ranking by ``vola`` (tie-breaker: symbol ascending).
        - ``MaxSameSym: 1`` including related share classes via ``SymbolFilter``.
        - ``MaxSameCat: 5`` counting non-exiting active positions + new orders.
        - Maximum ``max_setups`` (8) new limit orders per evening.
    """
    config = configuration or IkarusFadeConfiguration()
    active_filter = symbol_filter or SymbolFilter()

    ordered = sorted(candidates, key=lambda item: (-item.vola, item.symbol))
    blocked_symbols = {
        sym.upper().strip()
        for sym in (
            selection_context.active_non_exiting_symbols
            | selection_context.existing_created_symbols
        )
    }
    sector_counts = dict(selection_context.active_sector_counts)
    selected: list[IkarusFadeCandidate] = []

    for candidate in ordered:
        if len(selected) >= config.max_setups:
            break

        related = active_filter.get_related_symbols(candidate.symbol)
        if related & blocked_symbols:
            continue

        sector = candidate.sector
        if (
            sector != UNKNOWN_SECTOR
            and sector_counts.get(sector, 0) >= config.max_same_sector
        ):
            continue

        selected.append(candidate)
        blocked_symbols.update(related)
        if sector != UNKNOWN_SECTOR:
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

    return selected


# ---------------------------------------------------------------------------
# Imperative Shell (Orchestration, Persistence, Telegram)
# ---------------------------------------------------------------------------


class IkarusFadeStrategy(BaseStrategy[IkarusFadeConfiguration]):
    """Screener strategy implementation for Ikarus Fade (Short S&P 500)."""

    STRATEGY_IDENTIFIER: Strategies = Strategies.IkarusFade
    name: str = Strategies.IkarusFade

    def __init__(
        self,
        trade_repository: TradeRepository,
        data_provider: MarketDataProvider,
        telegram_bot: TelegramBot | None = None,
        *,
        configuration: IkarusFadeConfiguration | None = None,
        symbol_filter: SymbolFilter | None = None,
    ) -> None:
        super().__init__(data_provider, telegram_bot)
        self.trade_repository = trade_repository
        self.configuration = configuration or IkarusFadeConfiguration()
        self.symbol_filter = symbol_filter or SymbolFilter()

    def _classify_active_positions(
        self,
        active_trades: Sequence[Mapping[str, object]],
        history_map: Mapping[str, pd.DataFrame],
        sector_map: Mapping[str, str],
        target_date_str: str,
    ) -> tuple[set[str], dict[str, int]]:
        """Separates active trades that stay open from those exiting at next Open."""
        non_exiting_symbols: set[str] = set()
        sector_counts: dict[str, int] = {}

        for trade in active_trades:
            symbol = str(trade.get("symbol", "")).upper().strip()
            if not symbol:
                continue

            context = parse_signal_context(trade.get("signal_context"))
            exit_signal_date = str(context.get("exit_signal_date") or "").strip()
            if exit_signal_date and exit_signal_date <= target_date_str:
                continue

            history = history_map.get(symbol, pd.DataFrame())
            is_due, _, _ = is_ikarus_exit_due(
                trade, history, max_bars_held=self.configuration.max_bars_held
            )
            if is_due:
                continue

            non_exiting_symbols.add(symbol)
            sector = str(
                context.get("sector") or sector_map.get(symbol) or UNKNOWN_SECTOR
            )
            if sector != UNKNOWN_SECTOR:
                sector_counts[sector] = sector_counts.get(sector, 0) + 1

        return non_exiting_symbols, sector_counts

    def _persist_and_report_signals(
        self,
        candidates: Sequence[IkarusFadeCandidate],
        target_date_str: str,
    ) -> None:
        """Persists CREATED short setups and dispatches Telegram notification."""
        report_items: list[SignalReportItem] = []

        for candidate in candidates:
            entry_limit = round(candidate.entry_limit, 4)
            trade_context: dict[str, object] = {
                "direction": "short",
                "date": target_date_str,
                "setup_date": target_date_str,
                "setup_close": round(candidate.close, 4),
                "setup_score": round(candidate.vola, 6),
                "vola_pctrank": round(candidate.vola_pctrank, 2),
                "atr_3": round(candidate.atr_3, 4),
                "atr_63": round(candidate.atr_63, 4),
                "low_5": round(candidate.low_5, 4),
                "band_5": round(candidate.band_5, 4),
                "entry_limit": entry_limit,
                "sector": candidate.sector,
                "source": "ScreenerEngine",
            }
            self.trade_repository.create_trade(
                symbol=candidate.symbol,
                strategy=self.STRATEGY_IDENTIFIER,
                size=0.0,
                entry=entry_limit,
                stop_loss=0.0,
                target=0.0,
                context=trade_context,
            )
            report_items.append(
                SignalReportItem(
                    symbol=candidate.symbol,
                    action="SELL LMT (SHORT)",
                    entry_price=entry_limit,
                    details={
                        "Vola": f"{candidate.vola * 100.0:.2f}%",
                        "PctRank": f"{candidate.vola_pctrank:.1f}%",
                        "Sektor": candidate.sector,
                    },
                )
            )

        if self.telegram_bot and report_items:
            self._send_telegram_report(
                "Ikarus Fade (SHORT)", report_items, target_date_str
            )

    @override
    def run(self, days: int = 0, analysis_date: str | None = None) -> int:
        """Executes the full-universe S&P 500 Ikarus Fade short screen."""
        target_date = self._resolve_analysis_date(days, analysis_date)
        target_date_str = target_date.strftime("%Y-%m-%d")

        universe = self.exchange_symbols.sp_500
        if not universe:
            logger.warning("[%s] S&P 500 universe is empty.", self.name)
            return 0

        sector_map = self.exchange_symbols.sp_500_sectors
        if not sector_map:
            logger.warning(
                "[%s] GICS sector map is empty; sector cap will treat symbols as '%s'.",
                self.name,
                UNKNOWN_SECTOR,
            )

        active_trades = [
            trade
            for trade in self.trade_repository.get_by_status(TradeStatus.ACTIVE)
            if trade.get("strategy") == self.STRATEGY_IDENTIFIER
        ]
        created_trades = [
            trade
            for trade in self.trade_repository.get_by_status(TradeStatus.CREATED)
            if trade.get("strategy") == self.STRATEGY_IDENTIFIER
        ]
        existing_created_symbols = {
            str(t.get("symbol", "")).upper().strip() for t in created_trades
        }
        active_symbols_all = {
            str(t.get("symbol", "")).upper().strip() for t in active_trades
        }

        fetch_symbols = sorted(set(universe) | active_symbols_all)
        history_map = self.data_provider.get_batch_history(
            symbols=fetch_symbols,
            days=self.configuration.history_fetch_days,
            end_date=target_date_str,
        )

        active_non_exiting_symbols, active_sector_counts = (
            self._classify_active_positions(
                active_trades, history_map, sector_map, target_date_str
            )
        )

        raw_candidates: list[IkarusFadeCandidate] = []
        for symbol in universe:
            history = history_map.get(symbol)
            if history is None or history.empty:
                continue
            candidate = evaluate_ikarus_symbol(
                symbol,
                history,
                target_date,
                configuration=self.configuration,
                sector=sector_map.get(symbol, UNKNOWN_SECTOR),
            )
            if candidate is not None:
                raw_candidates.append(candidate)

        if not raw_candidates:
            return 0

        selected = select_ikarus_candidates(
            raw_candidates,
            IkarusSelectionContext(
                active_non_exiting_symbols=active_non_exiting_symbols,
                existing_created_symbols=existing_created_symbols,
                active_sector_counts=active_sector_counts,
            ),
            configuration=self.configuration,
            symbol_filter=self.symbol_filter,
        )
        if not selected:
            return 0

        self._persist_and_report_signals(selected, target_date_str)
        return len(selected)
