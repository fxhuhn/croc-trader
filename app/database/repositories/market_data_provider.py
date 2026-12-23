"""Market data provider service module.

Provides high-performance, cached, and pivoted daily market data access
for quantitative screeners and backtesting modules.
"""

import logging
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager

import pandas as pd

from app.const import CONTINUOUS_FUTURES_SYMBOLS
from app.tools.trading_calendar import get_current_us_trading_timestamp

from ..session import DatabaseSession
from .base import build_in_clause_sql
from .market import PROVIDER_RANK_ORDER

logger = logging.getLogger(__name__)

# Type alias for return structure (Open, High, Low, Close, Volume as DataFrames)
type MarketDataDict = dict[str, pd.DataFrame]


class MarketDataLoadError(RuntimeError):
    """Raised when historical market data cannot be loaded due to DB or memory errors."""


class MarketDataProvider:
    """Central service for accessing market data with in-memory caching and pivoting capabilities."""

    DEFAULT_UNIVERSE_CHUNK_SIZE: int = 500
    MAX_CACHE_ENTRIES: int = 4
    QUORUM_LOOKBACK_DAYS: int = 14

    def __init__(self, session: DatabaseSession) -> None:
        """Initializes MarketDataProvider with a shared DatabaseSession.

        Args:
            session: Shared DatabaseSession instance for database queries.
        """
        self.session: DatabaseSession = session
        self._in_memory_cache: MarketDataDict | None = None
        self._cache_lookback: int = 0
        self._cache_start_date: pd.Timestamp | None = None
        self._all_daily_data_cache: dict[int, MarketDataDict] = {}

    def _build_ranked_query(
        self,
        where_filter: str,
        include_symbol_in_select: bool = True,
        partition_by_symbol: bool = True,
    ) -> str:
        """Constructs a deduplicated, ranked OHLCV query prioritizing TradingView over Yahoo."""
        partition_clause = (
            "PARTITION BY symbol, date" if partition_by_symbol else "PARTITION BY date"
        )
        symbol_col = "symbol, " if include_symbol_in_select else ""
        query_str = (
            "WITH ranked AS ("
            f"    SELECT date, {symbol_col}open, high, low, close, volume, "
            "           ROW_NUMBER() OVER ( "
            f"               {partition_clause} "
            f"               ORDER BY {PROVIDER_RANK_ORDER} "
            "           ) as rank_idx "
            "    FROM market_prices "
            f"   WHERE {where_filter} AND timeframe = '1D'"  # nosec B608
            ") "
            f"SELECT date, {symbol_col}open, high, low, close, volume "
            "FROM ranked "
            "WHERE rank_idx = 1 "
            "ORDER BY date ASC"
        )
        return query_str

    @contextmanager
    def run_cache_scope(self, days: int = 650) -> Generator[None]:
        """Loads market data for the duration of a single batch run and releases RAM on exit.

        Propagates MarketDataLoadError on database failure (fail-closed).
        """
        self.clear_cache()
        try:
            start_date = (
                get_current_us_trading_timestamp() - pd.Timedelta(days=days)
            ).strftime("%Y-%m-%d")
            with self.session.connect() as connection:
                query = self._build_ranked_query("date >= ?")
                dataframe = pd.read_sql_query(query, connection, params=(start_date,))
        except Exception as error:
            logger.error("[MarketData] Scoped cache preload failed: %s", error)
            raise MarketDataLoadError(
                f"Failed to preload daily market data: {error}"
            ) from error

        if not dataframe.empty:
            self._in_memory_cache = self._pivot_data(dataframe)
            self._cache_lookback = days
            self._cache_start_date = pd.Timestamp(start_date)
            logger.info(
                "[MarketData] Scoped cache warm (%d rows, lookback=%dd).",
                len(dataframe),
                days,
            )

        try:
            yield
        finally:
            self.clear_cache()

    def _slice_batch_from_cache(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str,
    ) -> dict[str, pd.DataFrame] | None:
        """Slices per-symbol OHLCV DataFrames from the warm in-memory cache when available."""
        if not self._in_memory_cache:
            return None

        close_matrix = self._in_memory_cache.get("close")
        if close_matrix is None or close_matrix.empty:
            return None

        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if self._cache_start_date is not None and start_ts < self._cache_start_date:
            return None
        date_mask = (close_matrix.index >= start_ts) & (close_matrix.index <= end_ts)
        sliced_dates = close_matrix.index[date_mask]
        if sliced_dates.empty:
            if end_ts < close_matrix.index.min():
                return None
            return {}

        result_dict: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            if symbol not in close_matrix.columns:
                continue
            symbol_frame = pd.DataFrame(
                {
                    "date": sliced_dates,
                    "open": self._in_memory_cache["open"]
                    .loc[sliced_dates, symbol]
                    .values,
                    "high": self._in_memory_cache["high"]
                    .loc[sliced_dates, symbol]
                    .values,
                    "low": self._in_memory_cache["low"]
                    .loc[sliced_dates, symbol]
                    .values,
                    "close": close_matrix.loc[sliced_dates, symbol].values,
                    "volume": self._in_memory_cache["volume"]
                    .loc[sliced_dates, symbol]
                    .values,
                }
            ).dropna(subset=["close"])
            if not symbol_frame.empty:
                symbol_frame["symbol"] = symbol
                result_dict[symbol] = symbol_frame
        return result_dict

    def preload_all_data(self, days: int = 1000) -> None:
        """Loads all market price data into memory for high-speed analysis.

        Args:
            days: Lookback period in days for preloading records.
        """
        logger.info(
            "[MarketData] Preloading ALL data into memory (Lookback: %dd)...",
            days,
        )
        try:
            start_date = (
                get_current_us_trading_timestamp() - pd.Timedelta(days=days)
            ).strftime("%Y-%m-%d")
            with self.session.connect() as connection:
                query = self._build_ranked_query("date >= ?")
                dataframe = pd.read_sql_query(query, connection, params=(start_date,))

            if not dataframe.empty:
                self._in_memory_cache = self._pivot_data(dataframe)
                self._cache_lookback = days
                self._cache_start_date = pd.Timestamp(start_date)
                logger.info("[MarketData] Cache Warm! Loaded %d rows.", len(dataframe))
            else:
                logger.warning("[MarketData] Preload returned empty dataset.")
        except Exception as error:
            logger.error("[MarketData] Preload Failed: %s", error)

    def get_all_daily_data(self, days: int) -> MarketDataDict | None:
        """Loads and pivots daily OHLCV data for all available symbols.

        Args:
            days: Number of lookback days to retrieve.

        Returns:
            MarketDataDict containing pivoted OHLCV DataFrames, or None if empty/error.
        """
        if self._in_memory_cache and days <= self._cache_lookback:
            return self._in_memory_cache

        if days in self._all_daily_data_cache:
            return self._all_daily_data_cache[days]

        start_date = (
            get_current_us_trading_timestamp() - pd.Timedelta(days=days)
        ).strftime("%Y-%m-%d")
        logger.info("[MarketData] Loading data from DB (Lookback: %dd)...", days)

        try:
            with self.session.connect() as connection:
                query = self._build_ranked_query("date >= ?")
                dataframe = pd.read_sql_query(query, connection, params=(start_date,))
        except Exception as error:
            logger.error("[MarketData] DB Error: %s", error)
            raise MarketDataLoadError(
                f"Failed to load daily market data: {error}"
            ) from error

        if dataframe.empty:
            logger.warning("[MarketData] No data found.")
            return None

        pivoted_result = self._pivot_data(dataframe)
        if len(self._all_daily_data_cache) >= self.MAX_CACHE_ENTRIES:
            first_key = next(iter(self._all_daily_data_cache))
            self._all_daily_data_cache.pop(first_key)
        self._all_daily_data_cache[days] = pivoted_result
        return pivoted_result

    def get_universe_daily_data(
        self,
        symbols: list[str],
        days: int,
        *,
        provider: str | None = None,
    ) -> MarketDataDict | None:
        """Loads and pivots data for a specific list of ticker symbols.

        Args:
            symbols: List of ticker symbols to fetch.
            days: Lookback period in days.
            provider: Optional exact provider filter (e.g. 'yahoo') to avoid
                mixing unadjusted and adjusted price series across providers.

        Returns:
            MarketDataDict containing pivoted DataFrames, or None if empty/error.
        """
        if not symbols:
            return None

        if provider is None and self._in_memory_cache and days <= self._cache_lookback:
            filtered_dict: MarketDataDict = {}
            for column_name, dataframe in self._in_memory_cache.items():
                available_columns = [
                    symbol for symbol in symbols if symbol in dataframe.columns
                ]
                if available_columns:
                    filtered_dict[column_name] = dataframe[available_columns]
                else:
                    filtered_dict[column_name] = pd.DataFrame(index=dataframe.index)
            return filtered_dict

        start_date = (
            get_current_us_trading_timestamp() - pd.Timedelta(days=days)
        ).strftime("%Y-%m-%d")
        logger.info(
            "[MarketData] Loading universe data (%d symbols, %dd, provider=%s)...",
            len(symbols),
            days,
            provider or "ranked",
        )

        all_dataframes = self._fetch_universe_chunks(
            symbols=symbols, start_date=start_date, provider=provider
        )

        if not all_dataframes:
            logger.warning("[MarketData] No data found for universe.")
            return None

        full_dataframe = pd.concat(all_dataframes, ignore_index=True)
        return self._pivot_data(full_dataframe)

    def _fetch_universe_chunks(
        self,
        symbols: list[str],
        start_date: str,
        *,
        provider: str | None = None,
    ) -> list[pd.DataFrame]:
        """Fetches market price chunks for large symbol universes to avoid SQLite variable limits.

        Args:
            symbols: Complete list of ticker symbols.
            start_date: Range start date string (YYYY-MM-DD).
            provider: Optional exact provider filter (e.g. 'yahoo').

        Returns:
            List of non-empty DataFrames fetched per chunk.
        """
        all_dataframes: list[pd.DataFrame] = []
        chunk_size = self.DEFAULT_UNIVERSE_CHUNK_SIZE

        try:
            with self.session.connect() as connection:
                for index in range(0, len(symbols), chunk_size):
                    symbol_chunk = symbols[index : index + chunk_size]
                    if provider is not None:
                        query = build_in_clause_sql(
                            "SELECT date, symbol, open, high, low, close, volume "
                            "FROM market_prices "
                            "WHERE symbol IN ({in_placeholders}) "
                            "AND date >= ? AND provider = ? AND timeframe = '1D' "
                            "ORDER BY date ASC",
                            len(symbol_chunk),
                        )
                        query_params: tuple[str, ...] = (
                            *symbol_chunk,
                            start_date,
                            provider,
                        )
                    else:
                        query = build_in_clause_sql(
                            self._build_ranked_query(
                                "symbol IN ({in_placeholders}) AND date >= ?"
                            ),
                            len(symbol_chunk),
                        )
                        query_params = (*symbol_chunk, start_date)
                    chunk_dataframe = pd.read_sql_query(
                        query, connection, params=query_params
                    )
                    if not chunk_dataframe.empty:
                        all_dataframes.append(chunk_dataframe)
        except Exception as error:
            logger.error("[MarketData] Universe Fetch Error: %s", error)
            raise MarketDataLoadError(
                f"Failed to load universe market data: {error}"
            ) from error

        return all_dataframes

    def _pivot_data(self, dataframe: pd.DataFrame) -> MarketDataDict:
        """Pivots raw daily price records into separate OHLCV attribute DataFrames.

        Args:
            dataframe: Raw un-pivoted market price DataFrame.

        Returns:
            Dictionary mapping OHLCV metric names to pivoted DataFrames.
        """
        dataframe["date"] = pd.to_datetime(dataframe["date"])
        metric_columns = ["open", "high", "low", "close", "volume"]
        return {
            column_name: dataframe.pivot(
                index="date", columns="symbol", values=column_name
            )
            for column_name in metric_columns
        }

    def clear_cache(self) -> None:
        """Clears internal memory and daily data caches."""
        self._all_daily_data_cache.clear()
        self._in_memory_cache = None
        self._cache_lookback = 0
        self._cache_start_date = None
        logger.info("[MarketData] Cache cleared.")

    def get_symbol_history(self, symbol: str, days: int = 400) -> pd.DataFrame:
        """Loads OHLCV price history for a single symbol.

        Args:
            symbol: Ticker symbol.
            days: Lookback period in days.

        Returns:
            DataFrame containing daily price history.
        """
        if self._in_memory_cache and days <= self._cache_lookback:
            try:
                cached_data = {}
                has_data = False
                # Anchor relative to latest available date in cached series
                anchor_series = self._in_memory_cache.get("close")
                anchor_date = (
                    anchor_series.index.max()
                    if anchor_series is not None and not anchor_series.empty
                    else get_current_us_trading_timestamp()
                )
                cutoff_timestamp = anchor_date - pd.Timedelta(days=days)

                for column_name in ["open", "high", "low", "close", "volume"]:
                    if symbol in self._in_memory_cache[column_name].columns:
                        series = self._in_memory_cache[column_name][symbol]
                        filtered = series[series.index >= cutoff_timestamp]
                        if not filtered.empty:
                            cached_data[column_name] = filtered
                            has_data = True

                if has_data and "close" in cached_data:
                    dataframe = pd.DataFrame(cached_data)
                    dataframe.index.name = "date"
                    return dataframe.reset_index()
            except Exception as error:
                logger.warning("Failed to extract %s from cache: %s", symbol, error)

        with self.session.connect() as connection:
            start_date = (
                get_current_us_trading_timestamp() - pd.Timedelta(days=days)
            ).strftime("%Y-%m-%d")

            query = self._build_ranked_query(
                "symbol = ? AND date >= ?",
                include_symbol_in_select=False,
                partition_by_symbol=False,
            )
            dataframe = pd.read_sql_query(
                query, connection, params=(symbol, start_date)
            )
            if not dataframe.empty:
                dataframe["date"] = pd.to_datetime(dataframe["date"])
            return dataframe

    def get_batch_history(
        self,
        symbols: list[str],
        days: int = 100,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Loads price history for multiple symbols grouped into a dictionary of DataFrames.

        Args:
            symbols: List of ticker symbols.
            days: Lookback period in days.
            end_date: Optional end date string (YYYY-MM-DD).

        Returns:
            Dictionary mapping symbol strings to daily price DataFrames.
        """
        if not symbols:
            return {}

        resolved_end_date = end_date or get_current_us_trading_timestamp().strftime(
            "%Y-%m-%d"
        )
        start_date = (
            pd.Timestamp(resolved_end_date) - pd.Timedelta(days=days)
        ).strftime("%Y-%m-%d")

        if self._in_memory_cache and days <= self._cache_lookback:
            cached_batch = self._slice_batch_from_cache(
                symbols, start_date, resolved_end_date
            )
            if cached_batch is not None:
                return cached_batch

        with self.session.connect() as connection:
            query = build_in_clause_sql(
                self._build_ranked_query(
                    "symbol IN ({in_placeholders}) AND date >= ? AND date <= ?"
                ),
                len(symbols),
            )

            dataframe = pd.read_sql(
                query, connection, params=symbols + [start_date, resolved_end_date]
            )

        result_dict: dict[str, pd.DataFrame] = {}
        if not dataframe.empty:
            dataframe["date"] = pd.to_datetime(dataframe["date"])
            for symbol_name, group_dataframe in dataframe.groupby("symbol"):
                result_dict[str(symbol_name)] = group_dataframe
        return result_dict

    def get_available_dates(self, start_date: str, end_date: str) -> list[pd.Timestamp]:
        """Retrieves a list of distinct trading dates within a given date range.

        Args:
            start_date: Start date string (YYYY-MM-DD).
            end_date: End date string (YYYY-MM-DD).

        Returns:
            List of pandas Timestamps representing trading days.
        """
        with self.session.connect() as connection:
            query = """
                SELECT DISTINCT date
                FROM market_prices
                WHERE date >= ? AND date <= ? AND timeframe='1D'
                ORDER BY date ASC
            """
            rows = connection.execute(query, (start_date, end_date)).fetchall()

        return [pd.Timestamp(row[0]) for row in rows]

    def _resolve_quorum_latest_date(
        self,
        connection: sqlite3.Connection,
        raw_max_date: str,
    ) -> str:
        """Selects the latest non-futures date meeting the 50% universe quorum."""
        window_start = (
            pd.Timestamp(raw_max_date) - pd.Timedelta(days=self.QUORUM_LOOKBACK_DAYS)
        ).strftime("%Y-%m-%d")
        query = build_in_clause_sql(
            "SELECT substr(date, 1, 10) AS trading_date, "
            "COUNT(DISTINCT symbol) AS symbol_count "
            "FROM market_prices "
            "WHERE timeframe = '1D' AND date >= ? "
            "AND symbol NOT IN ({in_placeholders}) "
            "GROUP BY substr(date, 1, 10) "
            "ORDER BY trading_date DESC",
            len(CONTINUOUS_FUTURES_SYMBOLS),
        )
        rows = connection.execute(
            query, [window_start, *CONTINUOUS_FUTURES_SYMBOLS]
        ).fetchall()
        if not rows:
            return raw_max_date

        max_symbol_count = max(int(row[1]) for row in rows)
        quorum = max(1, (max_symbol_count + 1) // 2)
        for trading_date, symbol_count in rows:
            if int(symbol_count) >= quorum:
                return str(trading_date)
        return raw_max_date

    def get_latest_date(self) -> str | None:
        """Returns the latest available date string on the daily timeframe.

        Excludes continuous futures contracts (e.g. MNQ=F, MES=F) and applies a
        50% symbol-count quorum over a 14-day window to prevent isolated outlier
        bars from distorting equity EOD analysis dates. Falls back to all symbols
        if no non-futures records exist.

        Returns:
            Date string (YYYY-MM-DD), or None if no records exist.
        """
        try:
            with self.session.connect() as connection:
                if CONTINUOUS_FUTURES_SYMBOLS:
                    query = build_in_clause_sql(
                        "SELECT MAX(date) FROM market_prices "
                        "WHERE timeframe = '1D' AND symbol NOT IN ({in_placeholders})",
                        len(CONTINUOUS_FUTURES_SYMBOLS),
                    )
                    row = connection.execute(
                        query, list(CONTINUOUS_FUTURES_SYMBOLS)
                    ).fetchone()
                    if row and row[0]:
                        raw_max_date = str(row[0]).split(" ")[0]
                        return self._resolve_quorum_latest_date(
                            connection, raw_max_date
                        )

                query = "SELECT MAX(date) FROM market_prices WHERE timeframe='1D'"
                row = connection.execute(query).fetchone()
                if row and row[0]:
                    return str(row[0]).split(" ")[0]
        except Exception as error:
            logger.error("[MarketData] Could not determine latest date: %s", error)
        return None
