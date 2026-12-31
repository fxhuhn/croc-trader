import sys
from collections.abc import Generator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import pytest

from app.routes.errors import _rate_limiter


@pytest.fixture(autouse=True)
def _reset_missing_route_rate_limiter() -> Generator[None]:
    """Resets the global 404 rate limiter before and after each test."""
    _rate_limiter._ip_records.clear()
    yield
    _rate_limiter._ip_records.clear()


_TIER_MARKERS: frozenset[str] = frozenset({"tier1", "tier2", "tier3"})
_SLOW_UNIT_MODULES: frozenset[str] = frozenset(
    {
        "test_trade_manager_audit_hardening.py",
        "test_trade_manager_pinning.py",
        "test_market_updater.py",
        "test_tv_provider.py",
        "test_backfill_engine.py",
        "test_views.py",
        "test_api_prio0_baseline.py",
        "test_api_prio3.py",
        "test_route_smoke.py",
        "test_market_quality_service.py",
        "test_symbol_lists.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assigns default tier1/tier2 markers so every test belongs to an explicit tier.

    Explicitly declared @pytest.mark.tier1/tier2/tier3 markers are preserved.
    Hypothesis fuzzing tests, integration/robustness suites, and heavy shell tests
    default to tier2 so `pytest -m tier1` stays under the < 15s fast-gate budget.
    """
    for item in items:
        if any(item.get_closest_marker(name) is not None for name in _TIER_MARKERS):
            continue

        item_path = Path(str(item.path))
        path_parts = item_path.parts
        is_hypothesis = bool(getattr(item.obj, "is_hypothesis_test", False))
        is_heavy_tier2 = (
            is_hypothesis
            or "robustness" in path_parts
            or "integration" in path_parts
            or item_path.name in _SLOW_UNIT_MODULES
        )
        item.add_marker(pytest.mark.tier2 if is_heavy_tier2 else pytest.mark.tier1)
