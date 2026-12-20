"""Unit and characterization tests for AP-05 canonical registry and shared helpers."""

import datetime

import pandas as pd
import pytest

from app.const import (
    ACTIVE_STRATEGY_GROUP_NAMES,
    STRATEGY_REGISTRY,
    Strategies,
    get_strategy_bg_color_map,
    get_strategy_display_label_map,
    get_strategy_groups,
    get_strategy_hex_colors,
    get_strategy_metadata,
)
from app.database.repositories.base import build_in_clause_sql
from app.services.trade_manager.order_export import get_strategy_display_name
from app.tools.formatting import format_iso_date, parse_signal_context


@pytest.mark.tier1
def test_strategy_registry_covers_every_strategy_enum() -> None:
    """Every Strategies enum member has complete canonical metadata."""
    assert set(STRATEGY_REGISTRY.keys()) == set(Strategies)
    for strategy, meta in STRATEGY_REGISTRY.items():
        assert meta.strategy is strategy
        assert meta.display_name
        assert meta.export_name
        assert meta.hex_color.startswith("#")
        assert meta.bg_color_class.startswith("bg-")
        assert meta.badge_class


@pytest.mark.tier1
def test_strategy_registry_derived_maps_preserve_ui_contracts() -> None:
    """Derived group, color, label, and export maps match canonical UI expectations."""
    assert ACTIVE_STRATEGY_GROUP_NAMES == (
        "Dip Buyer",
        "Turnover",
        "Two Percent",
        "NDX Momentum",
        "TGIM",
        "Bridge Scout",
        "Bounce Bandit",
        "Wounded Bull Sprint",
        "Ikarus Fade",
    )
    groups = get_strategy_groups()
    assert list(groups.keys()) == list(ACTIVE_STRATEGY_GROUP_NAMES)
    assert groups["Turnover"] == [
        Strategies.TurnOverTiming,
        Strategies.TurnOverTiming_05,
        Strategies.TurnOverTiming_10,
    ]
    hex_colors = get_strategy_hex_colors()
    assert set(hex_colors.keys()) == set(ACTIVE_STRATEGY_GROUP_NAMES)
    assert hex_colors["Dip Buyer"] == "#6366f1"

    bg_map = get_strategy_bg_color_map()
    assert bg_map["DipBuyer"] == "bg-indigo-500"
    assert bg_map["Dip Buyer"] == "bg-indigo-500"
    assert bg_map["FreeCash"] == "bg-emerald-500"
    assert bg_map["Free Cash"] == "bg-emerald-500"

    label_map = get_strategy_display_label_map()
    assert label_map["TurnoverTiming"] == "Turnover"
    assert label_map["FreeCash"] == "Free Cash"
    assert (
        get_strategy_display_name(Strategies.TurnOverTiming_05) == "TurnoverTiming_0.5"
    )


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("raw", "expected_strategy"),
    [
        (Strategies.DipBuyer, Strategies.DipBuyer),
        ("wbs", Strategies.WoundedBullSprint),
        ("qqq_eom", Strategies.BridgeScout),
        ("turnover 0.5", Strategies.TurnOverTiming_05),
        ("unknown_strategy_xyz", None),
    ],
)
def test_get_strategy_metadata_resolution(
    raw: Strategies | str,
    expected_strategy: Strategies | None,
) -> None:
    meta = get_strategy_metadata(raw)
    if expected_strategy is None:
        assert meta is None
    else:
        assert meta is not None
        assert meta.strategy is expected_strategy


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("raw_value", "default", "expected"),
    [
        (None, "", ""),
        (None, "-", "-"),
        ("", "-", "-"),
        ("   ", "-", "-"),
        ("2026-07-07T13:00:00+02:00", "-", "2026-07-07"),
        ("2026-07-07 09:30:00", "-", "2026-07-07"),
        ("2026-07-07", "-", "2026-07-07"),
        (datetime.date(2026, 7, 7), "", "2026-07-07"),
        (datetime.datetime(2026, 7, 7, 15, 45), "", "2026-07-07"),
        (pd.Timestamp("2026-07-07 16:00:00"), "", "2026-07-07"),
    ],
)
def test_format_iso_date_boundaries(
    raw_value: object, default: str, expected: str
) -> None:
    assert format_iso_date(raw_value, default=default) == expected


@pytest.mark.tier1
def test_parse_signal_context_non_strict_and_defensive_copy() -> None:
    source = {"setup_score": 85}
    parsed = parse_signal_context(source)
    assert parsed == {"setup_score": 85}
    parsed["setup_score"] = 0
    assert source["setup_score"] == 85

    assert parse_signal_context(None) == {}
    assert parse_signal_context("") == {}
    assert parse_signal_context("   ") == {}
    assert parse_signal_context('{"date": "2026-07-07"}') == {"date": "2026-07-07"}
    assert parse_signal_context("{malformed") == {}
    assert parse_signal_context("[1, 2, 3]") == {}
    assert parse_signal_context(12345) == {}


@pytest.mark.tier1
@pytest.mark.parametrize("bad_payload", ["{malformed", "[1, 2]", '"plain"', 12345])
def test_parse_signal_context_raise_on_error(bad_payload: object) -> None:
    with pytest.raises(ValueError):
        parse_signal_context(bad_payload, raise_on_error=True)


@pytest.mark.tier1
def test_build_in_clause_sql_single_and_multiple_markers() -> None:
    assert (
        build_in_clause_sql("SELECT * FROM t WHERE id IN ({in_placeholders})", 1)
        == "SELECT * FROM t WHERE id IN (?)"
    )
    assert (
        build_in_clause_sql(
            "SELECT * FROM t WHERE a IN ({in_placeholders}) AND b NOT IN ({in_placeholders})",
            2,
            3,
        )
        == "SELECT * FROM t WHERE a IN (?,?) AND b NOT IN (?,?,?)"
    )


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("template", "counts"),
    [
        ("SELECT * FROM t WHERE id IN ({in_placeholders})", ()),
        ("SELECT * FROM t WHERE id IN ({in_placeholders})", (0,)),
        ("SELECT * FROM t WHERE id IN ({in_placeholders})", (-2,)),
        ("SELECT * FROM t WHERE id = ?", (1,)),
        (
            "SELECT * FROM t WHERE a IN ({in_placeholders}) AND b IN ({in_placeholders})",
            (2,),
        ),
    ],
)
def test_build_in_clause_sql_rejects_invalid_inputs(
    template: str, counts: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError):
        build_in_clause_sql(template, *counts)
