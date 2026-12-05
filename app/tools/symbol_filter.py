import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import TypedDict

import pandas as pd
import yfinance as yf

from .symbol_lists import ExchangeSymbol

# Setup Logger
logger = logging.getLogger(__name__)

# Constants
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data"
CACHE_FILE = CACHE_DIR / "preferred_symbols.json"
CACHE_MAX_AGE_SECONDS = 30 * 24 * 60 * 60  # 30 days


class SymbolMetadata(TypedDict):
    """Normalized ticker metadata used to rank duplicate company listings."""

    symbol: str
    longName: str
    averageVolume: int


def _compute_preference_mapping(
    raw_metadata: list[SymbolMetadata],
) -> dict[str, list[str]]:
    """Pure Core: Ranks duplicate company listings by descending average volume."""
    if not raw_metadata:
        return {}

    metadata_dataframe = pd.DataFrame(raw_metadata)
    duplicates = metadata_dataframe[
        metadata_dataframe.duplicated(subset=["longName"], keep=False)
    ]
    if duplicates.empty:
        return {}

    duplicates = duplicates.sort_values(
        ["longName", "averageVolume"], ascending=[True, False]
    )
    mapping: dict[str, list[str]] = {}
    for _, group in duplicates.groupby("longName", sort=False):
        if len(group) > 1:
            winner_ticker = str(group["symbol"].iloc[0])
            loser_tickers = [str(item) for item in group["symbol"].iloc[1:].tolist()]
            mapping[winner_ticker] = loser_tickers
    return mapping


class SymbolFilter:
    """
    Singleton class to filter generic symbols based on volume/popularity.

    Example: Prefer GOOG over GOOGL if GOOG has higher volume.
    Loads mapping in background and caches it to disk.
    """

    _instance: "SymbolFilter | None" = None
    _initialized: bool = False
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "SymbolFilter":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        with SymbolFilter._lock:
            if SymbolFilter._initialized:
                return

            self._mapping: dict[str, list[str]] = {}  # Winner -> [Losers]

            # 1. Try to load from cache
            self._load_from_cache()

            # 2. Start background thread to refresh mapping only if cache is missing or stale
            cache_is_fresh = False
            if CACHE_FILE.exists():
                try:
                    cache_mtime = CACHE_FILE.stat().st_mtime
                    if (time.time() - cache_mtime) < CACHE_MAX_AGE_SECONDS:
                        cache_is_fresh = True
                except Exception as error:
                    logger.warning("Failed to check cache modification time: %s", error)

            if not cache_is_fresh:
                threading.Thread(
                    target=self._refresh_mapping_background, daemon=True
                ).start()
            else:
                logger.debug(
                    "Skipping symbol preference refresh; cached mapping is fresh."
                )

            SymbolFilter._initialized = True

    def _load_from_cache(self) -> None:
        """
        Loads preferred symbol mapping from local cache.

        Reads the JSON mapping file and updates the internal state.
        Errors are logged but do not crash the initialization.
        """
        if not CACHE_FILE.exists():
            return

        try:
            with CACHE_FILE.open("r", encoding="utf-8") as cache_file:
                self._mapping = json.load(cache_file)
            logger.debug(
                "✓ Loaded symbol preference mapping with %d rules", len(self._mapping)
            )
        except Exception as error:
            logger.error("Failed to load symbol preference cache: %s", error)

    def _save_to_cache(self) -> None:
        """Atomically persists the current symbol preference mapping to disk."""
        temp_path: Path | None = None
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=CACHE_DIR,
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                json.dump(self._mapping, temp_file, indent=2)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            temp_path.replace(CACHE_FILE)
            logger.debug("✓ Symbol preference cache saved to %s", CACHE_FILE)
        except Exception as error:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            logger.error("Failed to save symbol preference cache: %s", error)

    def _refresh_mapping_background(self) -> None:
        """Fetches volume data for all symbols and builds preference mapping."""
        exchange: ExchangeSymbol = ExchangeSymbol()
        all_symbols: list[str] = exchange.all

        if not all_symbols:
            logger.warning(
                "No symbols found in ExchangeSymbol to build filter mapping."
            )
            return

        logger.debug(
            "Starting background symbol preference analysis for %d symbols...",
            len(all_symbols),
        )

        try:
            new_mapping: dict[str, list[str]] = self._build_mapping(all_symbols)
            if new_mapping:
                self._mapping = new_mapping
                self._save_to_cache()
                logger.debug(
                    "✓ Symbol preference analysis complete. Found %d duplicate groups.",
                    len(self._mapping),
                )
            else:
                logger.warning(
                    "Symbol preference analysis returned no results or was aborted."
                )
        except Exception as error:
            logger.error("Symbol preference analysis failed: %s", error)

    def _build_mapping(self, symbols: list[str]) -> dict[str, list[str]]:
        """Fetches ticker metadata from Yahoo Finance and builds preference rules."""
        # Fail-fast probe before sequential metadata loop
        try:
            _ = yf.Ticker("SPY").info
        except Exception as error:
            logger.warning(
                "Yahoo Finance metadata service (fc.yahoo.com) is unreachable. "
                "Skipping symbol preference analysis: %s",
                error,
            )
            return {}

        raw_metadata_list: list[SymbolMetadata] = []
        for processed_count, symbol in enumerate(symbols, start=1):
            try:
                ticker_metadata = yf.Ticker(symbol).info
                raw_volume = ticker_metadata.get("averageVolume") or 0
                raw_metadata_list.append(
                    SymbolMetadata(
                        symbol=symbol,
                        longName=str(
                            ticker_metadata.get("longName")
                            or ticker_metadata.get("shortName")
                            or symbol
                        ),
                        averageVolume=int(raw_volume),
                    )
                )
                if processed_count % 100 == 0:
                    logger.debug(
                        "Processed %d/%d symbols for preference mapping",
                        processed_count,
                        len(symbols),
                    )
            except Exception as error:
                error_message = str(error)
                if "Too Many Requests" in error_message or "429" in error_message:
                    logger.error(
                        "ERROR: Yahoo Finance rate limit (429) hit. "
                        "Aborting refresh to preserve existing cache."
                    )
                    return {}
                logger.warning("Failed to fetch info for %s: %s", symbol, error)

        return _compute_preference_mapping(raw_metadata_list)

    def filter_symbols(self, candidates: list[str]) -> list[str]:
        """
        Analyzes a list of symbols and removes less liquid duplicates.

        Drops "loser" tickers (e.g., GOOGL) only if their preferred "winner"
        counterpart (e.g., GOOG) is also present in the candidate list.

        Args:
            candidates: A list of ticker symbols to filter.

        Returns:
            A filtered list containing only the preferred tickers.
        """
        candidates_set: set[str] = set(candidates)
        to_remove: set[str] = set()
        mapping_snapshot = self._mapping

        for winner_ticker, loser_tickers in mapping_snapshot.items():
            for loser_ticker in loser_tickers:
                if loser_ticker in candidates_set and winner_ticker in candidates_set:
                    to_remove.add(loser_ticker)

        return [candidate for candidate in candidates if candidate not in to_remove]

    def get_related_symbols(self, symbol: str) -> set[str]:
        """Returns all ticker symbols representing the same company (including symbol itself).

        Args:
            symbol: Ticker symbol to look up.

        Returns:
            A set of related ticker symbols belonging to the same company.
        """
        clean_symbol = symbol.upper().strip()
        mapping_snapshot = self._mapping
        for winner_ticker, loser_tickers in mapping_snapshot.items():
            company_group = {winner_ticker, *loser_tickers}
            if clean_symbol in company_group:
                return company_group
        return {clean_symbol}
