"""Unit tests for SymbolFilter tool in app/tools/symbol_filter.py."""

import json
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from app.tools.symbol_filter import SymbolFilter


@pytest.fixture
def mock_cache_file(tmp_path: Path) -> Path:
    cache_file = tmp_path / "preferred_symbols.json"
    mapping = {"GOOG": ["GOOGL"], "FOXA": ["FOX"]}
    with cache_file.open("w", encoding="utf-8") as f:
        json.dump(mapping, f)
    return cache_file


def test_symbol_filter_singleton() -> None:
    filter1 = SymbolFilter()
    filter2 = SymbolFilter()
    assert filter1 is filter2


def test_symbol_filter_filter_symbols() -> None:
    sf = SymbolFilter()
    sf._mapping = {"GOOG": ["GOOGL"], "FOXA": ["FOX"]}

    # Case 1: Both winner and loser present -> loser removed
    filtered = sf.filter_symbols(["AAPL", "GOOG", "GOOGL", "MSFT"])
    assert "GOOGL" not in filtered
    assert "GOOG" in filtered
    assert "AAPL" in filtered
    assert "MSFT" in filtered

    # Case 2: Only loser present -> loser kept!
    filtered_loser_only = sf.filter_symbols(["AAPL", "GOOGL"])
    assert "GOOGL" in filtered_loser_only


def test_symbol_filter_get_related_symbols() -> None:
    sf = SymbolFilter()
    sf._mapping = {"GOOGL": ["GOOG"], "FOXA": ["FOX"]}

    assert sf.get_related_symbols("GOOG") == {"GOOGL", "GOOG"}
    assert sf.get_related_symbols("GOOGL") == {"GOOGL", "GOOG"}
    assert sf.get_related_symbols("goog") == {"GOOGL", "GOOG"}
    assert sf.get_related_symbols("FOX") == {"FOXA", "FOX"}
    assert sf.get_related_symbols("AAPL") == {"AAPL"}


def test_symbol_filter_load_and_save_cache(tmp_path: Path) -> None:
    sf = SymbolFilter()
    cache_file = tmp_path / "test_cache.json"

    with (
        patch("app.tools.symbol_filter.CACHE_FILE", cache_file),
        patch("app.tools.symbol_filter.CACHE_DIR", tmp_path),
    ):
        sf._mapping = {"AAPL": ["AAPL.OLD"]}
        sf._save_to_cache()
        assert cache_file.exists()

        sf._mapping = {}
        sf._load_from_cache()
        assert sf._mapping == {"AAPL": ["AAPL.OLD"]}


def test_build_mapping_handling(tmp_path: Path) -> None:
    sf = SymbolFilter()

    # Simulate unreachable Yahoo Finance metadata
    with patch("app.tools.symbol_filter.yf.Ticker") as mock_ticker:
        mock_ticker.side_effect = Exception("Service unavailable")
        res = sf._build_mapping(["SPY", "AAPL"])
        assert res == {}


def test_build_mapping_rate_limit_429() -> None:
    sf = SymbolFilter()

    def side_effect(sym: str) -> MagicMock:
        mock_inst = MagicMock()
        if sym == "SPY":
            mock_inst.info = {"longName": "SPY ETF"}
            return mock_inst
        mock_inst.info = {}
        type(mock_inst).info = PropertyMock(
            side_effect=Exception("429 Too Many Requests")
        )
        return mock_inst

    with patch("app.tools.symbol_filter.yf.Ticker") as mock_ticker:
        mock_ticker.side_effect = side_effect
        res = sf._build_mapping(["SPY", "AAPL"])
        assert res == {}


def test_build_mapping_duplicates_sorting() -> None:
    sf = SymbolFilter()

    def side_effect(sym: str) -> MagicMock:
        mock_inst = MagicMock()
        if sym == "GOOG":
            mock_inst.info = {"longName": "Alphabet Inc", "averageVolume": 1000000}
        elif sym == "GOOGL":
            mock_inst.info = {"longName": "Alphabet Inc", "averageVolume": 500000}
        else:
            mock_inst.info = {"longName": "SPY ETF", "averageVolume": 100}
        return mock_inst

    with patch("app.tools.symbol_filter.yf.Ticker", side_effect=side_effect):
        res = sf._build_mapping(["GOOG", "GOOGL"])
        assert res == {"GOOG": ["GOOGL"]}


def test_symbol_filter_cache_load_error(tmp_path: Path) -> None:
    sf = SymbolFilter()
    corrupt_cache = tmp_path / "corrupt.json"
    corrupt_cache.write_text("invalid json {", encoding="utf-8")

    with patch("app.tools.symbol_filter.CACHE_FILE", corrupt_cache):
        sf._load_from_cache()
        # Does not raise, gracefully handles


def test_symbol_filter_save_to_cache_error(tmp_path: Path) -> None:
    sf = SymbolFilter()
    invalid_dir = tmp_path / "file_as_dir"
    invalid_dir.write_text("not a directory", encoding="utf-8")
    invalid_cache = invalid_dir / "cache.json"

    with (
        patch("app.tools.symbol_filter.CACHE_DIR", invalid_dir),
        patch("app.tools.symbol_filter.CACHE_FILE", invalid_cache),
    ):
        sf._save_to_cache()  # Should log error and not crash


def test_refresh_mapping_background_no_symbols() -> None:
    sf = SymbolFilter()
    with (
        patch("time.sleep"),
        patch(
            "app.tools.symbol_filter.ExchangeSymbol.all",
            new_callable=PropertyMock,
            return_value=[],
        ),
    ):
        sf._refresh_mapping_background()
        # Returns early when no symbols found


def test_refresh_mapping_background_success(tmp_path: Path) -> None:
    sf = SymbolFilter()
    cache_file = tmp_path / "bg_cache.json"
    with (
        patch("time.sleep"),
        patch(
            "app.tools.symbol_filter.ExchangeSymbol.all",
            new_callable=PropertyMock,
            return_value=["GOOG", "GOOGL"],
        ),
        patch.object(sf, "_build_mapping", return_value={"GOOG": ["GOOGL"]}),
        patch("app.tools.symbol_filter.CACHE_DIR", tmp_path),
        patch("app.tools.symbol_filter.CACHE_FILE", cache_file),
    ):
        sf._refresh_mapping_background()
        assert sf._mapping == {"GOOG": ["GOOGL"]}


def test_refresh_mapping_background_exception() -> None:
    sf = SymbolFilter()
    with (
        patch("time.sleep"),
        patch(
            "app.tools.symbol_filter.ExchangeSymbol.all",
            new_callable=PropertyMock,
            return_value=["AAPL"],
        ),
        patch.object(sf, "_build_mapping", side_effect=Exception("Failed")),
    ):
        sf._refresh_mapping_background()  # Gracefully logs error


def test_build_mapping_generic_error_and_no_duplicates() -> None:
    sf = SymbolFilter()

    def side_effect(sym: str) -> MagicMock:
        mock_inst = MagicMock()
        if sym == "AAPL":
            mock_inst.info = {"longName": "Apple Inc", "averageVolume": 100}
        else:
            mock_inst.info = {}
            type(mock_inst).info = PropertyMock(
                side_effect=Exception("Generic connection error")
            )
        return mock_inst

    with patch("app.tools.symbol_filter.yf.Ticker", side_effect=side_effect):
        # AAPL has no duplicates -> returns empty dict
        res = sf._build_mapping(["AAPL", "FAIL_SYM"])
        assert res == {}


@pytest.mark.tier1
def test_save_to_cache_is_atomic_on_write_failure(tmp_path: Path) -> None:
    """Regression W3_tools-11: Crash during JSON dump must preserve existing valid cache."""
    sf = SymbolFilter()
    cache_file = tmp_path / "preferred_symbols.json"
    original_content = json.dumps({"GOOG": ["GOOGL"]})
    cache_file.write_text(original_content, encoding="utf-8")

    with (
        patch("app.tools.symbol_filter.CACHE_DIR", tmp_path),
        patch("app.tools.symbol_filter.CACHE_FILE", cache_file),
        patch("json.dump", side_effect=OSError("disk full")),
    ):
        sf._mapping = {"BROKEN": ["DATA"]}
        sf._save_to_cache()

    assert cache_file.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.tier1
def test_refresh_mapping_background_does_not_sleep_five_seconds() -> None:
    """Regression W3_tools-11: Background refresh must not rely on time.sleep(5) heuristic."""
    sf = SymbolFilter()
    with (
        patch("time.sleep") as mock_sleep,
        patch(
            "app.tools.symbol_filter.ExchangeSymbol.all",
            new_callable=PropertyMock,
            return_value=[],
        ),
    ):
        sf._refresh_mapping_background()
        mock_sleep.assert_not_called()
