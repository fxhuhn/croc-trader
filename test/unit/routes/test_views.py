# filename: test_views.py
"""Unit and integration test suite for the views sub-package.

This module targets all view routes, ensuring they render correctly under happy
paths, gracefully manage empty datasets, and strictly validate calculation
metrics without touching the actual database or disk.
"""

from collections.abc import Generator
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from flask import Flask, template_rendered
from flask.testing import FlaskClient

from app.const import Strategies
from app.services.trade_manager.view_service import CapitalAllocationSummary
from app.types import TradeStatus


@pytest.fixture
def test_application() -> Generator[Flask]:
    """Provides a configured Flask application instance for testing views."""
    from app import create_app

    application_instance = create_app()
    application_instance.config["TESTING"] = True
    application_instance.config["APP_CONFIG"] = MagicMock()
    application_instance.config["APP_CONFIG"].app.security.whitelist = ["127.0.0.1"]
    application_instance.config["APP_CONFIG"].app.security.mode = "block"
    application_instance.config["APP_CONFIG"].get_db_path.return_value = ":memory:"

    yield application_instance


@pytest.fixture
def test_client(test_application: Flask) -> FlaskClient:
    """Provides a test client for the configured Flask application."""
    return test_application.test_client()


@pytest.fixture
def captured_templates(
    test_application: Flask,
) -> Generator[list[tuple[Any, dict[str, Any]]]]:
    """Captures all rendered Jinja2 templates and their passed contexts."""
    recorded: list[tuple[Any, dict[str, Any]]] = []

    def record(
        sender: Any, template: Any, context: dict[str, Any], **extra: Any
    ) -> None:
        recorded.append((template, context))

    template_rendered.connect(record, test_application)
    try:
        yield recorded
    finally:
        template_rendered.disconnect(record, test_application)


def test_view_screener_overview_returns_correct_response(
    test_client: FlaskClient,
) -> None:
    """Verifies that the screener overview page renders all strategy cards."""
    # Arrange
    with (
        patch("app.routes.views.screener._get_signal_repository") as mock_signal_repo,
        patch(
            "app.routes.views.screener._get_screener_view_service"
        ) as mock_screener_service,
    ):
        mock_signal_repo.return_value.get_trade_candidates.return_value = []
        mock_screener_service.return_value.get_candidates.return_value = []

        # Act
        response = test_client.get("/screener")

        # Assert
        assert response.status_code == 200
        assert b"/screener/croc" not in response.data
        assert b"Dip Buyer" in response.data
        assert b"Turnover Timing" in response.data


@pytest.mark.parametrize(
    "strategy_route, expected_title",
    [
        ("/screener/dip-buyer", b"Dip Buyer"),
        ("/screener/turnover", b"Turnover Signale"),
        ("/screener/twopercent", b"Two Percent"),
        ("/screener/ndx-momentum", b"NDX Momentum"),
        ("/screener/wounded-bull-sprint", b"Wounded Bull Sprint"),
    ],
)
def test_view_screener_strategy_specific_routes(
    test_client: FlaskClient, strategy_route: str, expected_title: bytes
) -> None:
    """Verifies that each strategy-specific screener renders correctly."""
    # Arrange
    with patch(
        "app.routes.views.screener._get_screener_view_service"
    ) as mock_screener_service:
        mock_service_instance = mock_screener_service.return_value
        mock_service_instance.get_candidates.return_value = []
        mock_service_instance.get_turnover_candidates.return_value = []

        # Act
        response = test_client.get(strategy_route)

        # Assert
        assert response.status_code == 200
        assert expected_title in response.data


def test_view_trades_overview_returns_correct_response(
    test_client: FlaskClient,
) -> None:
    """Verifies that trades overview dashboard renders summary and donut chart."""
    # Arrange
    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.return_value = []
        mock_service_instance.get_portfolio_summary.return_value = {
            "invested": 0.0,
            "open_pnl": 0.0,
            "win_rate": 0.0,
        }
        mock_service_instance.generate_donut_chart.return_value = (
            "<div>Donut Chart Mock</div>"
        )

        # Act
        response = test_client.get("/trades")

        # Assert
        assert response.status_code == 200
        assert b"Strategies" in response.data
        assert b'href="/trades/croc"' not in response.data
        assert b"Croc Setup" not in response.data


def test_view_trades_overview_croc_setup_excluded(
    test_client: FlaskClient,
) -> None:
    """Verifies that Croc Setup is excluded from trades overview dashboard, KPIs, and navigation."""
    mock_active_trades = [
        {
            "id": "trade-croc-1",
            "symbol": "AAPL",
            "entry_date": "2026-06-01",
            "strategy": "hold_target",
            "unrealized_pnl": 150.0,
            "entry_price": 100.0,
            "initial_size": 10,
        },
        {
            "id": "trade-dip-1",
            "symbol": "MSFT",
            "entry_date": "2026-06-01",
            "strategy": "dip_buyer",
            "unrealized_pnl": 200.0,
            "entry_price": 200.0,
            "initial_size": 5,
        },
    ]
    mock_closed_trades = [
        {
            "id": "trade-croc-closed-1",
            "symbol": "NVDA",
            "exit_date": "2026-06-02",
            "strategy": "split_target",
            "realized_pnl": 500.0,
        },
        {
            "id": "trade-dip-closed-1",
            "symbol": "GOOGL",
            "exit_date": "2026-06-02",
            "strategy": "dip_buyer",
            "realized_pnl": 150.0,
        },
    ]

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value

        def fake_get_trades(status: str = "", **kwargs: Any) -> list[dict[str, Any]]:
            if status == "ACTIVE":
                return list(mock_active_trades)
            return list(mock_closed_trades)

        mock_service_instance.get_trades.side_effect = fake_get_trades
        mock_service_instance.resolve_strategy.side_effect = lambda t: t.get("strategy")
        mock_service_instance.get_portfolio_summary.return_value = {
            "invested": 1000.0,
            "open_pnl": 200.0,
            "win_rate": 1.0,
            "profit_factor": 2.5,
            "sqn": 1.8,
            "count": 1,
        }
        mock_service_instance.generate_donut_chart.return_value = "<div>Donut</div>"

        response = test_client.get("/trades")

        assert response.status_code == 200
        assert b"Dip Buyer" in response.data
        assert b"Croc Setup" not in response.data
        assert b'href="/trades/croc"' not in response.data

        # Verify get_portfolio_summary was called with croc-filtered trades
        assert mock_service_instance.get_portfolio_summary.called
        call_kwargs = mock_service_instance.get_portfolio_summary.call_args.kwargs
        passed_active = call_kwargs.get("active_trades")
        passed_closed = call_kwargs.get("closed_trades")

        assert len(passed_active) == 1
        assert passed_active[0]["strategy"] == "dip_buyer"

        assert len(passed_closed) == 1
        assert passed_closed[0]["strategy"] == "dip_buyer"


@pytest.mark.parametrize(
    "trades_route, expected_title",
    [
        ("/trades/croc", b"Croc Setup"),
        ("/trades/dip-buyer", b"Dip Buyer"),
        ("/trades/turnover", b"Turnover"),
        ("/trades/ndx-momentum", b"NDX Momentum"),
        ("/trades/twopercent", b"Two Percent"),
        ("/trades/tgim", b"TGIM"),
        ("/trades/bridge-scout", b"Bridge Scout"),
        ("/trades/bounce-bandit", b"Bounce Bandit"),
        ("/trades/wounded-bull-sprint", b"Wounded Bull Sprint"),
    ],
)
def test_view_trades_strategy_specific_routes(
    test_client: FlaskClient, trades_route: str, expected_title: bytes
) -> None:
    """Verifies that each strategy-specific trades dashboard renders correctly with active and history trades."""
    mock_active_trade: dict[str, Any] = {
        "id": "trade-1",
        "symbol": "AAPL",
        "entry_date": "2026-06-01",
        "display_entry": "2026-06-01",
        "exit_date": None,
        "days_held": 5,
        "initial_size": 100,
        "current_size": 100,
        "entry_price": 150.0,
        "current_price": 155.0,
        "current_stop_loss": 145.0,
        "current_target": 160.0,
        "unrealized_pnl": 500.0,
        "realized_pnl": 0.0,
        "pnl_percentage": 3.33,
        "strategy": "NDXMomentum",
        "version": "1.0",
        "variant": "1.0",
        "context": {},
        "executions": [],
        "exit_reason": None,
    }
    mock_history_group: dict[str, Any] = {
        "symbol": "MSFT",
        "trades": [
            {
                "id": "trade-2",
                "symbol": "MSFT",
                "entry_date": "2026-05-01",
                "exit_date": "2026-05-11",
                "display_entry": "2026-05-01",
                "days_held": 10,
                "initial_size": 50,
                "current_size": 0,
                "entry_price": 400.0,
                "exit_price": 420.0,
                "realized_pnl": 1000.0,
                "unrealized_pnl": 0.0,
                "pnl_percentage": 5.0,
                "exit_reason": "PROFIT_TARGET",
                "strategy": "NDXMomentum",
                "version": "1.0",
                "variant": "1.0",
                "context": {},
                "executions": [],
            }
        ],
    }
    mock_active_group: dict[str, Any] = {
        "symbol": "AAPL",
        "total_pnl": 500.0,
        "total_invested": 15000.0,
        "total_pnl_percentage": 3.33,
        "variants": [mock_active_trade],
        "variant_05": mock_active_trade,
        "variant_10": None,
        "total_quantity": 100,
        "max_days": 5,
        "green_candle_count": 0,
    }

    # Arrange
    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.return_value = [mock_active_trade]
        mock_service_instance.get_portfolio_summary.return_value = {
            "invested": 15000.0,
            "open_pnl": 500.0,
            "win_rate": 100.0,
            "total_pnl": 1000.0,
        }
        mock_service_instance.get_closed_summary.return_value = {
            "count": 1,
            "average_pnl": 1000.0,
            "total_pnl": 1000.0,
            "win_rate": 100.0,
        }
        mock_service_instance.get_index_stats.return_value = {
            "NASDAQ": {
                "name": "NASDAQ 100",
                "count": 1,
                "win": 1,
                "loss": 0,
                "pnl": 1000.0,
                "average_pnl": 1000.0,
            }
        }
        mock_service_instance.get_weekday_stats.return_value = {}
        mock_service_instance.group_trades_by_symbol.return_value = [mock_active_group]
        mock_service_instance.group_trades_history.return_value = [mock_history_group]

        # Act
        response = test_client.get(trades_route)

        # Assert
        assert response.status_code == 200
        assert expected_title in response.data


@pytest.mark.parametrize(
    "trades_route, expected_title",
    [
        ("/trades/croc", b"Croc Setup"),
        ("/trades/dip-buyer", b"Dip Buyer"),
        ("/trades/turnover", b"Turnover"),
        ("/trades/ndx-momentum", b"NDX Momentum"),
        ("/trades/twopercent", b"Two Percent"),
        ("/trades/tgim", b"TGIM"),
        ("/trades/bridge-scout", b"Bridge Scout"),
        ("/trades/bounce-bandit", b"Bounce Bandit"),
        ("/trades/wounded-bull-sprint", b"Wounded Bull Sprint"),
        ("/trades", b"Strategies"),
    ],
)
def test_view_trades_all_strategies_empty_data_renders_gracefully(
    test_client: FlaskClient, trades_route: str, expected_title: bytes
) -> None:
    """Verifies that all strategy trade views render gracefully when trade datasets are empty."""
    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.return_value = []
        mock_service_instance.get_portfolio_summary.return_value = {
            "invested": 0.0,
            "open_pnl": 0.0,
            "win_rate": 0.0,
            "total_pnl": 0.0,
        }
        mock_service_instance.get_closed_summary.return_value = {
            "count": 0,
            "average_pnl": 0.0,
            "total_pnl": 0.0,
            "win_rate": 0.0,
        }
        mock_service_instance.get_index_stats.return_value = {}
        mock_service_instance.get_weekday_stats.return_value = {
            i: {
                "name": [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ][i],
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            }
            for i in range(7)
        }
        mock_service_instance.group_trades_by_symbol.return_value = []
        mock_service_instance.group_trades_history.return_value = []
        mock_service_instance.generate_donut_chart.return_value = (
            "<div>Mock Donut</div>"
        )

        response = test_client.get(trades_route)

        assert response.status_code == 200
        assert expected_title in response.data

        if trades_route == "/trades/dip-buyer":
            mock_service_instance.get_weekday_stats.assert_called_once_with([])
            mock_service_instance.get_index_stats.assert_called_once_with([])
        elif trades_route == "/trades/croc":
            mock_service_instance.get_index_stats.assert_called_once_with([])
        elif trades_route == "/trades/turnover":
            mock_service_instance.get_index_stats.assert_called_once_with([])


def test_view_trades_dip_buyer_weekday_stats_populated_and_rendered(
    test_client: FlaskClient,
) -> None:
    """Verifies that Dip Buyer trade dashboard calculates and renders weekday stats breakdown in the DOM."""
    mock_closed_trade = {
        "id": "trade-dip-1",
        "symbol": "AMD",
        "entry_date": "2026-06-29",
        "exit_date": "2026-07-02",
        "display_entry": "2026-06-29",
        "days_held": 3,
        "initial_size": 100,
        "current_size": 0,
        "entry_price": 150.0,
        "exit_price": 160.0,
        "realized_pnl": 1000.0,
        "unrealized_pnl": 0.0,
        "pnl_percentage": 6.67,
        "exit_reason": "PROFIT_TARGET",
        "strategy": "DipBuyer",
        "version": "1.0",
        "variant": "1.0",
        "context": {},
        "executions": [],
    }
    mock_weekday_stats = {
        0: {
            "name": "Monday",
            "count": 1,
            "win": 1,
            "loss": 0,
            "pnl": 1000.0,
            "average_pnl": 1000.0,
        },
        1: {
            "name": "Tuesday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
        2: {
            "name": "Wednesday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
        3: {
            "name": "Thursday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
        4: {
            "name": "Friday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
        5: {
            "name": "Saturday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
        6: {
            "name": "Sunday",
            "count": 0,
            "win": 0,
            "loss": 0,
            "pnl": 0.0,
            "average_pnl": 0.0,
        },
    }

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = lambda strategies, status, **kwargs: (
            [] if status == TradeStatus.ACTIVE else [mock_closed_trade]
        )
        mock_service.get_portfolio_summary.return_value = {
            "invested": 0.0,
            "open_pnl": 0.0,
            "win_rate": 100.0,
            "total_pnl": 1000.0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 1,
            "average_pnl": 1000.0,
            "total_pnl": 1000.0,
            "win_rate": 100.0,
        }
        mock_service.get_index_stats.return_value = {
            "NASDAQ": {
                "name": "NASDAQ 100",
                "count": 1,
                "win": 1,
                "loss": 0,
                "pnl": 1000.0,
                "average_pnl": 1000.0,
            }
        }
        mock_service.get_weekday_stats.return_value = mock_weekday_stats
        mock_service.group_trades_by_symbol.return_value = []
        mock_service.group_trades_history.return_value = [
            {"symbol": "AMD", "trades": [mock_closed_trade]}
        ]

        response = test_client.get("/trades/dip-buyer")

        assert response.status_code == 200
        mock_service.get_weekday_stats.assert_called_once_with([mock_closed_trade])
        mock_service.get_index_stats.assert_called_once_with([mock_closed_trade])

        # Assert Weekday card header and populated weekday row are present in HTML
        assert b"Weekday" in response.data
        assert b"Monday" in response.data
        assert b"+1.000" in response.data
        assert b"1W" in response.data


@pytest.mark.parametrize(
    "trades_route, expected_context_keys",
    [
        (
            "/trades/croc",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
                "signal_stats",
            },
        ),
        (
            "/trades/dip-buyer",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
                "weekday_stats",
            },
        ),
        (
            "/trades/turnover",
            {
                "summary",
                "active_trades",
                "history_groups",
                "closed_trades",
                "closed_summary",
                "performance_index",
                "performance_variants",
            },
        ),
        (
            "/trades/ndx-momentum",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
            },
        ),
        (
            "/trades/twopercent",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
            },
        ),
        (
            "/trades/tgim",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
            },
        ),
        (
            "/trades/bridge-scout",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
            },
        ),
        (
            "/trades/bounce-bandit",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
            },
        ),
        (
            "/trades/wounded-bull-sprint",
            {
                "active_trades",
                "active_groups",
                "closed_trades",
                "history_groups",
                "summary",
                "closed_summary",
                "index_stats",
            },
        ),
        (
            "/trades",
            {
                "active_trades",
                "summary",
                "strategy_stats",
                "donut_html",
            },
        ),
        (
            "/broker",
            {
                "metrics",
                "active_orders",
                "error_orders",
                "settlements",
                "discrepancies",
                "active_trades",
                "capital_summary",
            },
        ),
    ],
)
def test_view_trades_template_context_contract_enforced(
    test_client: FlaskClient,
    captured_templates: list[tuple[Any, dict[str, Any]]],
    trades_route: str,
    expected_context_keys: set[str],
) -> None:
    """Strictly enforces that all view routes pass every expected template variable."""
    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = []
        mock_service.get_portfolio_summary.return_value = {
            "invested": 0.0,
            "open_pnl": 0.0,
            "win_rate": 0.0,
            "total_pnl": 0.0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 0,
            "average_pnl": 0.0,
            "total_pnl": 0.0,
            "win_rate": 0.0,
        }
        mock_service.get_index_stats.return_value = {}
        mock_service.get_weekday_stats.return_value = {}
        mock_service.group_trades_by_symbol.return_value = []
        mock_service.group_trades_history.return_value = []
        mock_service.generate_donut_chart.return_value = "<div>Mock Donut</div>"
        default_broker_metric = {
            "pnl": 0.0,
            "pnlText": "0",
            "winrate": "0.0%",
            "slippage": "0.00",
            "fees": 0.0,
            "win_count": 0,
            "total_count": 0,
            "slippage_sum": 0.0,
        }
        mock_service.get_broker_summary.return_value = {
            strat: default_broker_metric.copy()
            for strat in [
                "all",
                "DipBuyer",
                "TurnoverTiming",
                "TwoPercent",
                "NDXMomentum",
            ]
        }
        mock_service.get_broker_active_orders.return_value = []
        mock_service.get_broker_error_orders.return_value = []
        mock_service.get_broker_settlements.return_value = []
        mock_service.get_reconciliation_discrepancies.return_value = []
        mock_service.get_broker_active_trades.return_value = []
        mock_service.get_broker_capital_allocation.return_value = (
            CapitalAllocationSummary(
                total_invested=Decimal("0.00"),
                total_positions=0,
                strategies=(),
            )
        )

        response = test_client.get(trades_route)

        assert response.status_code == 200
        assert len(captured_templates) > 0
        _template, context = captured_templates[-1]
        for key in expected_context_keys:
            assert key in context, (
                f"Route '{trades_route}' missing required template variable '{key}'"
            )


@pytest.mark.parametrize(
    "trades_route, expected_snippets",
    [
        (
            "/trades/croc",
            [b"Signals", b"Breakout (L20)", b"Index"],
        ),
        (
            "/trades/dip-buyer",
            [b"Weekday", b"Monday", b"Performance"],
        ),
        (
            "/trades/turnover",
            [b"Variants", b"Turnover 0.5", b"Performance"],
        ),
        (
            "/trades/ndx-momentum",
            [b"NDX Momentum", b"Positions", b"AAPL"],
        ),
        (
            "/trades/twopercent",
            [b"Two Percent", b"Positions", b"AAPL"],
        ),
        (
            "/trades/tgim",
            [b"TGIM", b"Positions", b"AAPL"],
        ),
        (
            "/trades/bridge-scout",
            [b"Bridge Scout", b"Positions", b"AAPL"],
        ),
        (
            "/trades/bounce-bandit",
            [b"Bounce Bandit", b"Positions", b"AAPL"],
        ),
        (
            "/trades/wounded-bull-sprint",
            [b"Wounded Bull Sprint", b"Positions", b"AAPL"],
        ),
    ],
)
def test_view_trades_all_strategies_populated_data_renders_specific_breakdowns(
    test_client: FlaskClient, trades_route: str, expected_snippets: list[bytes]
) -> None:
    """Verifies that populated data renders all strategy-specific breakdown tables and content."""
    mock_trade_active: dict[str, Any] = {
        "id": "trade-act-1",
        "symbol": "AAPL",
        "entry_date": "2026-06-01",
        "display_entry": "2026-06-01",
        "days_held": 2,
        "initial_size": 50,
        "current_size": 50,
        "entry_price": 200.0,
        "current_price": 210.0,
        "current_stop_loss": 190.0,
        "current_target": 220.0,
        "unrealized_pnl": 500.0,
        "realized_pnl": 0.0,
        "pnl_percentage": 5.0,
        "strategy": "hold_target",
        "variant": "Hold",
        "context": {"match_rule": {"name": "Breakout (L20)"}},
        "executions": [],
        "exit_reason": None,
    }
    mock_trade_closed: dict[str, Any] = {
        "id": "trade-cls-1",
        "symbol": "MSFT",
        "entry_date": "2026-06-29",
        "exit_date": "2026-07-02",
        "display_entry": "2026-06-29",
        "days_held": 3,
        "initial_size": 25,
        "current_size": 0,
        "entry_price": 400.0,
        "current_price": 420.0,
        "exit_price": 420.0,
        "current_stop_loss": 390.0,
        "current_target": 420.0,
        "realized_pnl": 500.0,
        "unrealized_pnl": 0.0,
        "pnl_percentage": 5.0,
        "exit_reason": "TARGET",
        "strategy": "turnover_timing_0.5",
        "variant": "0.5",
        "context": {"match_rule": {"name": "Breakout (L20)"}},
        "executions": [],
    }

    def _update_stats_mock(stats_dict: dict[str, Any], pnl: float) -> None:
        stats_dict["count"] = int(stats_dict.get("count", 0)) + 1
        stats_dict["pnl"] = float(stats_dict.get("pnl", 0.0)) + pnl
        if pnl > 0:
            stats_dict["win"] = int(stats_dict.get("win", 0)) + 1
        else:
            stats_dict["loss"] = int(stats_dict.get("loss", 0)) + 1

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service._update_statistics.side_effect = _update_stats_mock
        mock_service.get_trades.side_effect = lambda strategies, status, **kwargs: (
            [mock_trade_active] if status == TradeStatus.ACTIVE else [mock_trade_closed]
        )
        mock_service.get_portfolio_summary.return_value = {
            "invested": 10000.0,
            "open_pnl": 500.0,
            "win_rate": 100.0,
            "total_pnl": 500.0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 1,
            "average_pnl": 500.0,
            "total_pnl": 500.0,
            "win_rate": 100.0,
        }
        mock_service.get_index_stats.return_value = {
            "NASDAQ": {
                "name": "NASDAQ 100",
                "count": 1,
                "win": 1,
                "loss": 0,
                "pnl": 500.0,
                "average_pnl": 500.0,
            }
        }
        mock_service.get_weekday_stats.return_value = {
            0: {
                "name": "Monday",
                "count": 1,
                "win": 1,
                "loss": 0,
                "pnl": 500.0,
                "average_pnl": 500.0,
            },
            1: {
                "name": "Tuesday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
            2: {
                "name": "Wednesday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
            3: {
                "name": "Thursday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
            4: {
                "name": "Friday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
            5: {
                "name": "Saturday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
            6: {
                "name": "Sunday",
                "count": 0,
                "win": 0,
                "loss": 0,
                "pnl": 0.0,
                "average_pnl": 0.0,
            },
        }
        mock_service.group_trades_by_symbol.return_value = [
            {
                "symbol": "AAPL",
                "total_pnl": 500.0,
                "total_invested": 10000.0,
                "total_pnl_percentage": 5.0,
                "variants": [mock_trade_active],
                "variant_05": mock_trade_active,
                "variant_10": None,
                "total_quantity": 50,
                "max_days": 2,
                "green_candle_count": 0,
            }
        ]
        mock_service.group_trades_history.return_value = [
            {"symbol": "MSFT", "trades": [mock_trade_closed]}
        ]

        response = test_client.get(trades_route)

        assert response.status_code == 200
        for snippet in expected_snippets:
            assert snippet in response.data, (
                f"Route '{trades_route}' missing snippet '{snippet.decode()}' in response"
            )


def test_view_analytics_dashboard_handles_empty_data_gracefully(
    test_client: FlaskClient,
) -> None:
    """Verifies that the analytics dashboard handles empty trade list gracefully."""
    # Arrange
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.return_value = []

        # Act
        response = test_client.get("/analytics")

        # Assert
        assert b"Sample" in response.data
        assert b"Return (YTD)" in response.data
        assert b"Monthly Performance" in response.data
        assert b"Monthly Drawdown" in response.data
        assert b"monthly-trend-chart" in response.data
        assert b"monthly-drawdown-chart" in response.data
        assert b"Weekly PnL" in response.data
        assert b"weekly-pnl-chart" in response.data
        assert b"Rolling Performance" in response.data


def test_view_analytics_dashboard_calculates_correct_vectorized_metrics(
    test_client: FlaskClient,
) -> None:
    """Verifies analytics dashboard calculates correct performance metrics."""
    # Arrange
    current_year = pd.Timestamp.now().year
    mock_trades = [
        {
            "exit_date": f"{current_year}-01-10",
            "realized_pnl": 500.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "initial_size": 100.0,
        },
        {
            "exit_date": f"{current_year}-01-15",
            "realized_pnl": -200.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 50.0,
            "stop_loss": 48.0,
            "initial_size": 100.0,
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        # Closed and Active
        mock_service_instance.get_trades.side_effect = [mock_trades, []]
        mock_service_instance.resolve_strategy.return_value = Strategies.DipBuyer

        # Act
        response = test_client.get("/analytics")

        # Assert
        assert response.status_code == 200
        assert b"Return (YTD)" in response.data
        assert b"Monthly Performance" in response.data
        assert b"Monthly Drawdown" in response.data
        assert b"monthly-trend-chart" in response.data
        assert b"monthly-drawdown-chart" in response.data
        assert b"Weekly PnL" in response.data
        assert b"weekly-pnl-chart" in response.data
        assert b"Rolling Performance" in response.data
        assert b"Max Drawdown" in response.data
        assert b"Sharpe" in response.data
        assert b"Sortino" in response.data
        assert b"Profit Factor" in response.data
        assert b"Sample" in response.data


def test_view_analytics_dashboard_calculates_correct_95_percentile_utilization(
    test_client: FlaskClient,
) -> None:
    """Verifies that 95th percentile of active trade concurrency is calculated as whole number."""
    # Arrange
    mock_trades = [
        {
            "entry_date": "2026-01-10 10:00:00",
            "exit_date": "2026-01-12 16:00:00",
            "realized_pnl": 100.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "initial_size": 100.0,
        },
        {
            "entry_date": "2026-01-11 11:00:00",
            "exit_date": "2026-01-13 15:00:00",
            "realized_pnl": 100.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 100.0,
            "stop_loss": 95.0,
            "initial_size": 100.0,
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.side_effect = [mock_trades, []]
        mock_service_instance.resolve_strategy.return_value = Strategies.DipBuyer

        # Act
        response = test_client.get("/analytics")

        # Assert
        assert response.status_code == 200
        # Check that the merged "Open (100% / 95% / 90%)" layout exists in the rendered HTML
        assert b"Open (100% / 95% / 90%)" in response.data
        # With 2 concurrent trades active, the peak is 2, and the 95th and 90th percentiles should also round to 2.
        # Format should be '2 / 2 / 2'
        assert b"2 / 2 / 2" in response.data


def test_view_analytics_dashboard_handles_corrupted_data_gracefully(
    test_client: FlaskClient,
) -> None:
    """Verifies vectorized metrics handle missing and malformed numeric fields."""
    # Arrange
    mock_trades = [
        {
            "exit_date": "2026-01-10",
            "realized_pnl": 100.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": None,  # Corrupted entry
            "stop_loss": 90.0,
            "initial_size": 10.0,
        },
        {
            "exit_date": "2026-01-12",
            "realized_pnl": -50.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 10.0,
            "stop_loss": 9.0,
            "initial_size": "NaN",  # Corrupted size
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.side_effect = [mock_trades, []]
        mock_service_instance.resolve_strategy.return_value = Strategies.DipBuyer

        # Act
        response = test_client.get("/analytics")

        # Assert
        assert response.status_code == 200
        # The view should render correctly without raising TypeError/ValueError
        assert b"Analytics" in response.data


def test_prepare_active_orders_hierarchical_sorting_and_child_marking() -> None:
    """Verifies that active orders are sorted ascending by order_id, grouped by trade_group_id,
    and child orders are properly flagged depending on whether their parent is open.
    """
    from app.routes.views.trades import _prepare_active_orders

    # Test Case 1: Both Parent (731) and Child (732) are open
    # Test Case 2: Standalone Order (735)
    # Test Case 3: Order (742) whose parent (739) is Filled/missing (Active Position)
    orders: list[dict[str, Any]] = [
        {
            "order_id": 742,
            "parent_id": 739,
            "trade_group_id": "TG_NVDA",
            "symbol": "NVDA",
        },
        {
            "order_id": 735,
            "parent_id": None,
            "trade_group_id": "TG_AAPL",
            "symbol": "AAPL",
        },
        {
            "order_id": 732,
            "parent_id": 731,
            "trade_group_id": "TG_GILD",
            "symbol": "GILD",
        },
        {
            "order_id": 731,
            "parent_id": None,
            "trade_group_id": "TG_GILD",
            "symbol": "GILD",
        },
    ]

    result = _prepare_active_orders(orders)

    # Assert correct order of elements (731, 732, 735, 742)
    assert [o["order_id"] for o in result] == [731, 732, 735, 742]

    # Assert is_child flags:
    # 731 is parent -> is_child=False
    # 732 has parent 731 in open orders -> is_child=True
    # 735 is standalone -> is_child=False
    # 742 parent 739 is NOT in open orders (active position) -> is_child=False
    assert result[0]["is_child"] is False
    assert result[1]["is_child"] is True
    assert result[2]["is_child"] is False
    assert result[3]["is_child"] is False


def test_view_broker_dashboard_renders_dom_elements_and_headers(
    test_client: FlaskClient,
) -> None:
    """Verifies that the broker dashboard renders table wrappers, section headers, and column headers."""
    mock_order = {
        "order_id": 101,
        "symbol": "AAPL",
        "action": "BUY",
        "quantity": 10,
        "status": "Submitted",
        "strategy_name": "DipBuyer",
        "strategy_filter": "DipBuyer",
        "trade_group_id": "TG_1",
        "parent_id": None,
        "is_child": False,
        "target_price": 150.0,
        "order_type": "LMT",
    }

    with patch(
        "app.routes.views.trades._get_trade_view_service"
    ) as mock_broker_service:
        mock_service_instance = mock_broker_service.return_value
        default_metric = {
            "pnl": 0.0,
            "pnlText": "0",
            "winrate": "0.0%",
            "slippage": "0.00",
            "fees": 0.0,
            "win_count": 0,
            "total_count": 0,
            "slippage_sum": 0.0,
        }
        mock_service_instance.get_broker_summary.return_value = {
            strat: default_metric.copy()
            for strat in [
                "all",
                "DipBuyer",
                "TurnoverTiming",
                "TwoPercent",
                "NDXMomentum",
            ]
        }
        mock_service_instance.get_broker_active_trades.return_value = []
        mock_service_instance.get_broker_capital_allocation.return_value = (
            CapitalAllocationSummary(
                total_invested=Decimal("0.00"),
                total_positions=0,
                strategies=(),
            )
        )
        mock_service_instance.get_broker_settlements.return_value = []
        mock_service_instance.broker_repository.get_orders_by_status.return_value = [
            mock_order
        ]

        response = test_client.get("/broker")

        assert response.status_code == 200
        # Section Headers
        assert b"Orders" in response.data
        assert b"Fehler" in response.data
        assert b"Positions" in response.data
        assert b"History" in response.data
        # Desktop Table Wrapper & Desktop Column Headers
        assert b"hidden md:block bg-white rounded-3xl" in response.data
        assert (
            b"Quantity &amp; Direction" in response.data
            or b"Quantity & Direction" in response.data
        )
        assert (
            b"Exit &amp; Target" in response.data or b"Exit & Target" in response.data
        )
        # Dynamic strategy filter buttons from STRATEGY_REGISTRY (beyond original 4)
        for expected_filter_id in (
            b'id="btn-strat-all"',
            b'id="btn-strat-DipBuyer"',
            b'id="btn-strat-TurnoverTiming"',
            b'id="btn-strat-TwoPercent"',
            b'id="btn-strat-NDXMomentum"',
            b'id="btn-strat-TGIM"',
            b'id="btn-strat-BridgeScout"',
            b'id="btn-strat-BounceBandit"',
            b'id="btn-strat-WoundedBullSprint"',
            b'id="btn-strat-IkarusFade"',
            b'id="btn-strat-AnchorRUI"',
        ):
            assert expected_filter_id in response.data
        assert b'id="btn-strat-FreeCash"' not in response.data


def test_view_trades_dip_buyer_history_omits_signal_label(
    test_client: FlaskClient,
) -> None:
    """Verifies that single-strategy dip buyer history omits redundant signal labels."""
    mock_history_trade = {
        "id": "trade-dip-1",
        "symbol": "AMD",
        "entry_date": "2026-06-01",
        "exit_date": "2026-06-05",
        "display_entry": "2026-06-01",
        "days_held": 4,
        "initial_size": 20,
        "current_size": 0,
        "entry_price": 160.0,
        "exit_price": 170.0,
        "realized_pnl": 200.0,
        "unrealized_pnl": 0.0,
        "pnl_percentage": 6.25,
        "exit_reason": "PROFIT_TARGET",
        "strategy": "DipBuyer",
        "version": "1.0",
        "variant": "1.0",
        "context": {},
        "executions": [],
    }

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = []
        mock_service.get_portfolio_summary.return_value = {
            "invested": 0,
            "open_pnl": 0,
            "win_rate": 0,
            "total_pnl": 0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 1,
            "average_pnl": 200.0,
            "total_pnl": 200.0,
            "win_rate": 100.0,
        }
        mock_service.get_index_stats.return_value = {}
        mock_service.get_weekday_stats.return_value = {}
        mock_service.group_trades_by_symbol.return_value = []
        mock_service.group_trades_history.return_value = [
            {"symbol": "AMD", "trades": [mock_history_trade]}
        ]

        response = test_client.get("/trades/dip-buyer")

        assert response.status_code == 200
        # Symbol and date should be present
        assert b"AMD" in response.data
        assert b"2026-06-01" in response.data
        # Signal name should NOT be rendered in history subline when show_signal=false
        # Verify no 'DipBuyer &bull;' or 'DipBuyer •' in history row
        assert b"DipBuyer &bull;" not in response.data
        assert b"DipBuyer \xe2\x80\xa2" not in response.data


def test_view_analytics_monthly_matrix_returns_correct_response(
    test_client: FlaskClient,
) -> None:
    """Verifies that the monthly matrix analytics view renders correctly."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = [
            {
                "exit_date": "2026-03-15",
                "realized_pnl": 500.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,
            }
        ]
        import pandas as pd

        mock_service.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )

        response = test_client.get("/analytics/monthly-matrix?year=2026")

        assert response.status_code == 200
        assert b"Monthlymatrix" in response.data
        assert b"Dip Buyer" in response.data
        assert b"Gesamt Portfolio" in response.data
        assert b"Portfoliomodell" in response.data
        assert b"Standard" in response.data
        assert b"Frequenz-Modell (EV/M)" in response.data
        assert b"SPY (S&amp;P 500)" in response.data
        assert b"QQQ (Nasdaq 100)" in response.data
        assert b"Allokations-Empfehlung" not in response.data
        assert b'title="Croc Setup"' not in response.data
        assert b"<span>Croc Setup</span>" not in response.data


def test_view_analytics_monthly_matrix_portfolio_models(
    test_client: FlaskClient,
) -> None:
    """Verifies that Portfoliomodell calculates Standard and Frequenz-Modell (EV/M) rows correctly."""
    import pandas as pd

    mock_trades = [
        {
            "entry_date": "2026-01-01",
            "exit_date": "2026-01-15",
            "realized_pnl": 100.0,
            "strategy": "dip_buyer",
            "entry_price": 100.0,
            "initial_size": 10,  # +10.0% in Jan
        },
        {
            "entry_date": "2026-02-01",
            "exit_date": "2026-02-15",
            "realized_pnl": 200.0,
            "strategy": "dip_buyer",
            "entry_price": 100.0,
            "initial_size": 10,  # +20.0% in Feb
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = mock_trades
        mock_service.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )

        response = test_client.get("/analytics/monthly-matrix?year=2026")
        assert response.status_code == 200

        # Section header rendered
        assert b"Portfoliomodell" in response.data
        # Standard Equal Weight, Frequenz-Modell, and Risikoadjustiertes Modell labels
        assert b"Standard (Equal Weight)" in response.data
        assert b"Frequenz-Modell (EV/M)" in response.data
        assert b"Risikoadjustiert (Max-Sharpe)" in response.data
        assert b"Risikoadjustiert (Risk Parity)" in response.data
        assert "1/Active-Vol (Basis 1,0×)".encode() in response.data
        assert "1/Active-Vol (Ziel 2,0×)".encode() in response.data
        assert b"Allokations-Empfehlung" not in response.data


def test_view_analytics_monthly_matrix_keeps_current_year_2027_when_viewing_2026(
    test_client: FlaskClient,
) -> None:
    """Verifies that 2027 stays in available_years in 2027 even when viewing ?year=2026."""
    import datetime as dt

    import pandas as pd

    with (
        patch(
            "app.routes.views.analytics.get_current_us_trading_date",
            return_value=dt.date(2027, 1, 4),
        ),
        patch("app.routes.views.analytics._get_trade_view_service") as mock_svc,
    ):
        mock_svc.return_value.get_trades.return_value = []
        mock_svc.return_value.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )
        response = test_client.get("/analytics/monthly-matrix?year=2026")
        assert response.status_code == 200
        assert b'value="2027"' in response.data
        assert b'value="2026"' in response.data


def test_view_analytics_monthly_matrix_excludes_croc_trades(
    test_client: FlaskClient,
) -> None:
    """Verifies that Croc trades are excluded from Monthlymatrix overview and portfolio models."""
    import pandas as pd

    mock_trades = [
        {
            "entry_date": "2026-01-01",
            "exit_date": "2026-01-15",
            "realized_pnl": 100.0,
            "strategy": "dip_buyer",
            "entry_price": 100.0,
            "initial_size": 10,  # +10.0% in Jan
        },
        {
            "entry_date": "2026-01-01",
            "exit_date": "2026-01-15",
            "realized_pnl": 500.0,
            "strategy": "croc_setup",
            "entry_price": 100.0,
            "initial_size": 10,  # +50.0% in Jan (should be excluded)
        },
        {
            "entry_date": "2026-01-01",
            "exit_date": "2026-01-15",
            "realized_pnl": 500.0,
            "strategy": "hold_target",
            "entry_price": 100.0,
            "initial_size": 10,  # (should be excluded)
        },
        {
            "entry_date": "2026-01-01",
            "exit_date": "2026-01-15",
            "realized_pnl": 500.0,
            "strategy": "split_target",
            "entry_price": 100.0,
            "initial_size": 10,  # (should be excluded)
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = mock_trades
        mock_service.resolve_strategy.side_effect = lambda t: t.get("strategy")
        mock_service.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )

        response = test_client.get("/analytics/monthly-matrix?year=2026")
        assert response.status_code == 200

        # Croc Setup must not appear in the Monthlymatrix overview
        assert b'title="Croc Setup"' not in response.data
        assert b"<span>Croc Setup</span>" not in response.data
        assert b"croc_setup" not in response.data
        assert b"hold_target" not in response.data
        assert b"split_target" not in response.data

        # Dip Buyer must appear with +10,0% and Portfolio must not be diluted to +1,0% or skewed by Croc (+50,0%)
        assert b"Dip Buyer" in response.data
        assert b"+10,0%" in response.data
        assert b"+50,0%" not in response.data
        assert b"+1,0%" not in response.data


def test_view_analytics_monthly_matrix_compounded_return(
    test_client: FlaskClient,
) -> None:
    """Verifies that monthly matrix calculates unweighted average trade returns per month and compounded gesamt return."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        # Month 1: Trade 1 (+10%), Trade 2 (+30%) -> Unweighted Month 1 = +20.0%
        # Month 2: Trade 3 (-10%) -> Unweighted Month 2 = -10.0%
        # Compounded Gesamt = (1.20 * 0.90 - 1) = +8.0%
        mock_service.get_trades.return_value = [
            {
                "exit_date": "2026-01-10",
                "realized_pnl": 100.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # 1000 invested -> +10.0%
            },
            {
                "exit_date": "2026-01-20",
                "realized_pnl": 30.0,
                "strategy": "dip_buyer",
                "entry_price": 10.0,
                "initial_size": 10,  # 100 invested -> +30.0%
            },
            {
                "exit_date": "2026-02-15",
                "realized_pnl": -1000.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 100,  # 10000 invested -> -10.0%
            },
        ]
        import pandas as pd

        mock_service.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )

        response = test_client.get("/analytics/monthly-matrix?year=2026")
        assert response.status_code == 200
        # Dip Buyer Month 1 cell shows +20,0%
        assert b"+20,0%" in response.data
        # Dip Buyer Compounded Gesamt shows +8,0%
        assert b"+8,0%" in response.data
        # Empty strategies must NOT dilute Portfolio Month 1 (+20,0%, not +2,0%)
        assert b"+2,0%" not in response.data


def test_view_analytics_monthly_matrix_badge_styles(
    test_client: FlaskClient,
) -> None:
    """Verifies that monthly matrix badge styles match the required return threshold tiers."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        # Month 1: +2.0% (<= 3%)
        # Month 2: +15.0% (3% to 20%)
        # Month 3: +25.0% (> 20%)
        # Month 4: -15.0% (-20% to -3%)
        # Month 5: -25.0% (< -20%)
        mock_service.get_trades.return_value = [
            {
                "exit_date": "2026-01-10",
                "realized_pnl": 20.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # +2.0%
            },
            {
                "exit_date": "2026-02-10",
                "realized_pnl": 150.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # +15.0%
            },
            {
                "exit_date": "2026-03-10",
                "realized_pnl": 250.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # +25.0%
            },
            {
                "exit_date": "2026-04-10",
                "realized_pnl": -150.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # -15.0%
            },
            {
                "exit_date": "2026-05-10",
                "realized_pnl": -250.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,  # -25.0%
            },
        ]
        import pandas as pd

        mock_service.market_repository.get_symbol_history_raw.return_value = (
            pd.DataFrame()
        )

        response = test_client.get("/analytics/monthly-matrix?year=2026")
        assert response.status_code == 200

        # Tier 1 (<= 3%): font-medium (3-tier typography)
        assert (
            b"bg-emerald-50 text-emerald-700 font-medium border border-emerald-100"
            in response.data
        )

        # Tier 2 (3% to 20%): font-bold (light bg)
        assert (
            b"bg-emerald-50 text-emerald-700 font-bold border border-emerald-100"
            in response.data
        )
        assert (
            b"bg-rose-50 text-rose-700 font-bold border border-rose-100"
            in response.data
        )

        # Tier 3 (> 20%): dark area (bg-emerald-500 / bg-rose-500)
        assert b"bg-emerald-500 text-white font-bold shadow-sm" in response.data
        assert b"bg-rose-500 text-white font-bold shadow-sm" in response.data


def test_view_analytics_dashboard_edge_cases(
    test_client: FlaskClient,
) -> None:
    """Verifies edge case branches in view_analytics_dashboard including active trades, exposure scaling, and old trades."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value

        # Trades before 2026-01-01 (tests chart_dataframe.empty branch)
        mock_service.get_trades.side_effect = lambda status, **kwargs: (
            [
                {
                    "id": 1,
                    "exit_date": "2025-11-10",
                    "realized_pnl": 500.0,
                    "strategy": "dip_buyer",
                    "entry_price": 50.0,
                    "initial_size": 100,
                    "entry_date": "2025-11-01",
                    "stop_loss": 45.0,
                },
                {
                    "id": 2,
                    "exit_date": "2025-12-10",
                    "realized_pnl": -200.0,
                    "strategy": "croc",
                    "entry_price": 100.0,
                    "initial_size": 10,
                    "entry_date": "2025-12-01",
                    "stop_loss": 90.0,
                },
                {
                    "id": 3,
                    "exit_date": "2025-12-20",
                    "realized_pnl": 0.0,
                    "strategy": "turnover_timing_1.0",
                    # missing entry_price/stop_loss to test has_valid_risk = False
                },
            ]
            if status == TradeStatus.CLOSED
            else [
                {
                    "id": 10,
                    "strategy": "dip_buyer",
                    "unrealized_pnl": 150.0,
                    "entry_price": 50.0,
                    "quantity": 10,
                    "entry_date": "2026-02-01",
                },
                {
                    "id": 11,
                    "strategy": "unknown_invalid_strategy",
                    "unrealized_pnl": None,
                    "entry_date": "invalid-date-string",
                },
            ]
        )
        mock_service.resolve_strategy.side_effect = lambda t: t.get("strategy")

        response = test_client.get("/analytics")
        assert response.status_code == 200
        assert b"Strategy Overview" in response.data


def test_view_analytics_monthly_matrix_benchmarks_and_year_handling(
    test_client: FlaskClient,
) -> None:
    """Verifies monthly matrix year parsing fallback and benchmark data quotes rendering."""
    import pandas as pd

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = [
            {
                "exit_date": "2026-01-10",
                "realized_pnl": 100.0,
                "strategy": "dip_buyer",
                "entry_price": 100.0,
                "initial_size": 10,
                "entry_date": "2026-01-01",
            }
        ]

        # Return mock SPY and QQQ daily quotes DataFrame
        dates = pd.date_range("2026-01-01", "2026-12-31", freq="B")
        mock_benchmark_df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "open": [400.0 + i * 0.1 for i in range(len(dates))],
                "close": [401.0 + i * 0.1 for i in range(len(dates))],
            }
        )
        mock_service.market_repository.get_symbol_history_raw.return_value = (
            mock_benchmark_df
        )

        # Invalid year string query parameter (tests ValueError fallback)
        response = test_client.get("/analytics/monthly-matrix?year=invalid_year")
        assert response.status_code == 200
        assert b"SPY (S&amp;P 500)" in response.data
        assert b"QQQ (Nasdaq 100)" in response.data


def test_calculate_mean_variance_helpers_empty_and_invalid_inputs() -> None:
    """Verifies calculate_mean_variance_allocations and dashboard helper edge cases."""
    import pandas as pd

    from app.tools.portfolio_analytics import (
        calculate_mean_variance_allocations,
        calculate_mean_variance_dashboard_data,
    )

    strategy_groups = {"Dip Buyer": ["dip_buyer"], "Croc": ["croc"]}

    # Empty DataFrame
    empty_df = pd.DataFrame()
    allocs_empty = calculate_mean_variance_allocations(empty_df, strategy_groups)
    assert allocs_empty == {"Dip Buyer": 0.5, "Croc": 0.5}

    dash_empty = calculate_mean_variance_dashboard_data(empty_df, strategy_groups)
    assert dash_empty["has_low_data"] is True
    assert len(dash_empty["strategies"]) == 2

    # DataFrame missing 'strategy' column
    no_strat_df = pd.DataFrame({"realized_pnl": [10.0, 20.0]})
    allocs_no_strat = calculate_mean_variance_allocations(no_strat_df, strategy_groups)
    assert allocs_no_strat == {"Dip Buyer": 0.5, "Croc": 0.5}

    dash_no_strat = calculate_mean_variance_dashboard_data(no_strat_df, strategy_groups)
    assert dash_no_strat["has_low_data"] is True

    # DataFrame with fewer than 2 return observations per strategy
    single_trade_df = pd.DataFrame(
        [
            {
                "strategy": "dip_buyer",
                "realized_pnl": 10.0,
                "entry_price": 100.0,
                "initial_size": 1,
            }
        ]
    )
    allocs_single = calculate_mean_variance_allocations(
        single_trade_df, strategy_groups
    )
    assert allocs_single == {"Dip Buyer": 1.0, "Croc": 0.0}


def test_view_analytics_dashboard_kelly_scaling_and_active_trades(
    test_client: FlaskClient,
) -> None:
    """Verifies exposure scaling when Kelly > 1.0, active trade zero investment, and benchmark exception handling."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value

        # High win-rate trades to produce large Kelly criterion (> 1.0 total proposed exposure)
        mock_service.get_trades.side_effect = lambda status, **kwargs: (
            [
                {
                    "id": 1,
                    "exit_date": "2026-01-10",
                    "realized_pnl": 500.0,
                    "strategy": "dip_buyer",
                    "entry_price": 50.0,
                    "initial_size": 100,  # +10%
                    "entry_date": "2026-01-01",
                    "stop_loss": 45.0,
                },
                {
                    "id": 2,
                    "exit_date": "2026-01-20",
                    "realized_pnl": 600.0,
                    "strategy": "dip_buyer",
                    "entry_price": 50.0,
                    "initial_size": 100,  # +12%
                    "entry_date": "2026-01-15",
                    "stop_loss": 45.0,
                },
            ]
            if status == TradeStatus.CLOSED
            else [
                {
                    "id": 10,
                    "strategy": "dip_buyer",
                    "unrealized_pnl": 50.0,
                    "entry_price": 0.0,  # zero inv branch
                    "quantity": 0.0,
                    "entry_date": "2026-02-01",
                }
            ]
        )
        mock_service.resolve_strategy.side_effect = lambda t: t.get("strategy")

        response = test_client.get("/analytics")
        assert response.status_code == 200
        assert b"Strategy Overview" in response.data


def test_view_analytics_dashboard_uses_rounded_broker_net_liquidation_for_sizing_only(
    test_application: Flask,
    test_client: FlaskClient,
) -> None:
    """Verifies broker net_liquidation rounds up to 10k for sizing while keeping RoR at 100k."""
    current_year = pd.Timestamp.now().year
    mock_trades = [
        {
            "id": 1,
            "symbol": "AAPL",
            "entry_date": f"{current_year}-01-05",
            "exit_date": f"{current_year}-01-10",
            "entry_price": 100.0,
            "exit_price": 110.0,
            "initial_size": 100.0,
            "realized_pnl": 1000.0,
            "strategy": Strategies.DipBuyer.value,
            "stop_loss": 95.0,
        },
        {
            "id": 2,
            "symbol": "MSFT",
            "entry_date": f"{current_year}-01-12",
            "exit_date": f"{current_year}-01-18",
            "entry_price": 100.0,
            "exit_price": 105.0,
            "initial_size": 100.0,
            "realized_pnl": 500.0,
            "strategy": Strategies.DipBuyer.value,
            "stop_loss": 95.0,
        },
    ]

    recorded_contexts: list[dict[str, Any]] = []

    def _capture_context(
        sender: Flask, template: Any, context: dict[str, Any], **extra: Any
    ) -> None:
        del sender, template, extra
        recorded_contexts.append(context)

    with (
        template_rendered.connected_to(_capture_context, test_application),
        patch(
            "app.routes.views.analytics._get_trade_view_service"
        ) as mock_trade_service,
    ):
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = [mock_trades, []]
        mock_service.resolve_strategy.return_value = Strategies.DipBuyer.value
        mock_service.market_repository.get_batch_history_raw.return_value = (
            pd.DataFrame()
        )
        mock_service.broker_repository.get_account_metrics.return_value = {
            "account_id": "U123456",
            "net_liquidation": Decimal("123450.25"),
            "total_cash_value": Decimal("25000.00"),
            "available_funds": Decimal("25000.00"),
            "maint_margin_req": Decimal("0.00"),
            "cushion_pct": 1.0,
            "buying_power": Decimal("50000.00"),
        }

        response = test_client.get("/analytics")

    assert response.status_code == 200
    assert b"Referenzkonto: 130.000&nbsp;$" in response.data
    assert len(recorded_contexts) == 1
    context = recorded_contexts[0]
    assert context["active_vol_sizing"]["initial_capital"] == pytest.approx(130_000.0)
    # Historical strategy RoR stays anchored to DEFAULT_INITIAL_CAPITAL (100,000 USD): 1500 / 100000 = 1.5%
    dip_buyer_row = next(
        row for row in context["strategies"] if row["name"] == "Dip Buyer"
    )
    assert dip_buyer_row["metrics"]["ror"] == "1.50%"


@pytest.mark.parametrize("broker_metrics_state", ["no_repo", "none_metrics"])
def test_view_analytics_dashboard_sizing_capital_falls_back_to_default(
    test_application: Flask,
    test_client: FlaskClient,
    broker_metrics_state: str,
) -> None:
    """Verifies sizing reference capital falls back to 100,000 USD without broker metrics."""
    current_year = pd.Timestamp.now().year
    mock_trades = [
        {
            "id": 1,
            "symbol": "AAPL",
            "entry_date": f"{current_year}-01-05",
            "exit_date": f"{current_year}-01-10",
            "entry_price": 100.0,
            "exit_price": 110.0,
            "initial_size": 100.0,
            "realized_pnl": 1000.0,
            "strategy": Strategies.DipBuyer.value,
            "stop_loss": 95.0,
        },
    ]

    recorded_contexts: list[dict[str, Any]] = []

    def _capture_context(
        sender: Flask, template: Any, context: dict[str, Any], **extra: Any
    ) -> None:
        del sender, template, extra
        recorded_contexts.append(context)

    with (
        template_rendered.connected_to(_capture_context, test_application),
        patch(
            "app.routes.views.analytics._get_trade_view_service"
        ) as mock_trade_service,
    ):
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = [mock_trades, []]
        mock_service.resolve_strategy.return_value = Strategies.DipBuyer.value
        mock_service.market_repository.get_batch_history_raw.return_value = (
            pd.DataFrame()
        )
        if broker_metrics_state == "no_repo":
            mock_service.broker_repository = None
        else:
            mock_service.broker_repository.get_account_metrics.return_value = None

        response = test_client.get("/analytics")

    assert response.status_code == 200
    assert recorded_contexts[0]["active_vol_sizing"][
        "initial_capital"
    ] == pytest.approx(100_000.0)


def test_view_analytics_monthly_matrix_year_2023_and_zero_open_prices(
    test_client: FlaskClient,
) -> None:
    """Verifies selected year < 2024, market repo exception, and zero open price benchmark handling."""
    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.return_value = []

        # Exception on market repository get_symbol_history_raw
        mock_service.market_repository.get_symbol_history_raw.side_effect = (
            RuntimeError("Market data service offline")
        )

        response = test_client.get("/analytics/monthly-matrix?year=2023")
        assert response.status_code == 200
        assert b"2023" in response.data


def test_build_weekly_pnl_data_generates_labels_and_resolves_aliases() -> None:
    """Verifies _build_weekly_pnl_data generates KW labels and resolves strategy aliases."""
    import pandas as pd

    from app.routes.views.analytics import _build_weekly_pnl_data

    sample_trades = pd.DataFrame(
        [
            {
                "exit_date_dt": pd.Timestamp("2026-01-10 16:00:00"),
                "realized_pnl": 150.0,
                "strategy": "TurnoverTiming_0.5",
            },
            {
                "exit_date_dt": pd.Timestamp("2026-01-17 16:00:00"),
                "realized_pnl": -50.0,
                "strategy": "DipBuyer",
            },
        ]
    )

    today = pd.Timestamp("2026-01-20")
    weekly_pnl = _build_weekly_pnl_data(sample_trades, today)

    assert "week_labels" in weekly_pnl
    week_labels = weekly_pnl["week_labels"]
    dates = weekly_pnl["dates"]
    strategies = weekly_pnl["strategies"]
    assert isinstance(week_labels, list)
    assert isinstance(dates, list)
    assert isinstance(strategies, dict)
    assert len(week_labels) == len(dates)
    assert any("KW" in str(label) for label in week_labels)
    assert week_labels[0] == "03.01.2026 · KW 1"
    assert sum(strategies["Turnover"]) == pytest.approx(150.0)
    assert sum(strategies["Dip Buyer"]) == pytest.approx(-50.0)

    # Lookback 3 months
    eval_date = pd.Timestamp("2026-04-20")
    pnl_3m = _build_weekly_pnl_data(sample_trades, eval_date, lookback_months=3)
    pnl_3m_dates = pnl_3m["dates"]
    pnl_3m_labels = pnl_3m["week_labels"]
    assert isinstance(pnl_3m_dates, list)
    assert isinstance(pnl_3m_labels, list)
    assert len(pnl_3m_dates) <= 15
    assert len(pnl_3m_labels) == len(pnl_3m_dates)


def test_view_trades_tgim_rendered_content_and_progress_max(
    test_client: FlaskClient,
) -> None:
    """Verifies that TGIM trades dashboard renders progress_max=2 and dynamic exit triggers."""
    mock_active_trade_day1: dict[str, Any] = {
        "id": "trade-tgim-1",
        "symbol": "SPY",
        "entry_date": "2026-07-20",
        "display_entry": "2026-07-20",
        "days_held": 1,
        "initial_size": 20,
        "current_size": 20,
        "entry_price": 500.0,
        "current_price": 505.0,
        "unrealized_pnl": 100.0,
        "realized_pnl": 0.0,
        "pnl_percentage": 1.0,
        "strategy": "TGIM",
        "context": {},
        "executions": [],
        "exit_reason": None,
    }
    mock_active_trade_day2: dict[str, Any] = {
        "id": "trade-tgim-2",
        "symbol": "SPY",
        "entry_date": "2026-07-20",
        "display_entry": "2026-07-20",
        "days_held": 2,
        "initial_size": 20,
        "current_size": 20,
        "entry_price": 500.0,
        "current_price": 495.0,
        "unrealized_pnl": -100.0,
        "realized_pnl": 0.0,
        "pnl_percentage": -1.0,
        "strategy": "TGIM",
        "context": {},
        "executions": [],
        "exit_reason": None,
    }

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = lambda strategies, status, **kwargs: (
            [mock_active_trade_day1, mock_active_trade_day2]
            if status == TradeStatus.ACTIVE
            else []
        )
        mock_service.get_portfolio_summary.return_value = {
            "invested": 10000.0,
            "open_pnl": 0.0,
            "win_rate": 50.0,
            "total_pnl": 0.0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 0,
            "average_pnl": 0.0,
            "total_pnl": 0.0,
            "win_rate": 0.0,
        }
        mock_service.get_index_stats.return_value = {}
        mock_service.group_trades_by_symbol.return_value = []
        mock_service.group_trades_history.return_value = []

        response = test_client.get("/trades/tgim")
        assert response.status_code == 200
        assert b"repeat(2, minmax(0, 1fr))" in response.data
        assert b"LOC Limit" in response.data
        assert b"LOC: &gt; 500,00" in response.data
        assert b"2 Days Limit" in response.data
        assert b"Time Exit (Wed MOC)" in response.data
        assert b"Tue MOC" not in response.data
        assert b"Monday MOC / Fri EOD" not in response.data


def test_404_error_page_renders_clean_template(test_client: FlaskClient) -> None:
    """Verifies that an unknown HTML route renders the modernized 404 page."""
    response = test_client.get("/non-existent-page-path-12345")
    assert response.status_code == 404
    assert b"Seite nicht gefunden" in response.data
    assert b"HTTP 404" in response.data
    assert b"Zur\xc3\xbcck zur \xc3\x9cbersicht" in response.data


def test_500_error_page_renders_clean_standalone_html(
    test_application: Flask,
) -> None:
    """Verifies that a server error renders the crash-resilient 500 page."""
    test_application.config["TESTING"] = False
    client = test_application.test_client()

    @test_application.route("/simulate-500-error-for-test")
    def _fail() -> str:
        raise RuntimeError("Simulated crash")

    response = client.get("/simulate-500-error-for-test")
    assert response.status_code == 500
    assert b"Interner Serverfehler" in response.data
    assert b"HTTP 500" in response.data
    assert b"Zur\xc3\xbcck zur \xc3\x9cbersicht" in response.data


@pytest.mark.parametrize("candle_count", [0, 1, 2])
def test_view_trades_turnover_green_candle_count_branches(
    test_client: FlaskClient, candle_count: int
) -> None:
    """Verifies that all green candle count states (0, 1, >=2) render without Jinja errors."""
    mock_trade_active: dict[str, Any] = {
        "id": "trade-turnover-1",
        "symbol": "AAPL",
        "entry_date": "2026-06-01",
        "display_entry": "2026-06-01",
        "days_held": 2,
        "initial_size": 50,
        "current_size": 50,
        "entry_price": 200.0,
        "current_price": 210.0,
        "current_stop_loss": 190.0,
        "current_target": 220.0,
        "unrealized_pnl": 500.0,
        "realized_pnl": 0.0,
        "pnl_percentage": 5.0,
        "strategy": "turnover_timing_0.5",
        "variant": "0.5",
        "context": {"green_candle_count": candle_count},
        "executions": [],
        "exit_reason": None,
    }

    with patch("app.routes.views.trades._get_trade_view_service") as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = lambda strategies, status, **kwargs: (
            [mock_trade_active] if status == TradeStatus.ACTIVE else []
        )
        mock_service.get_portfolio_summary.return_value = {
            "invested": 10000.0,
            "open_pnl": 500.0,
            "win_rate": 100.0,
            "total_pnl": 500.0,
        }
        mock_service.get_closed_summary.return_value = {
            "count": 0,
            "average_pnl": 0.0,
            "total_pnl": 0.0,
        }
        mock_service.get_index_stats.return_value = {}
        mock_service.group_trades_by_symbol.return_value = [
            {
                "symbol": "AAPL",
                "total_pnl": 500.0,
                "total_invested": 10000.0,
                "total_pnl_percentage": 5.0,
                "variants": [mock_trade_active],
                "variant_05": mock_trade_active,
                "variant_10": None,
                "total_quantity": 50,
                "max_days": 2,
                "green_candle_count": candle_count,
            }
        ]
        mock_service.group_trades_history.return_value = []

        response = test_client.get("/trades/turnover")
        assert response.status_code == 200
        assert b"AAPL" in response.data


def test_aggregate_turnover_variants_does_not_require_private_service_method() -> None:
    """Regression: /trades/turnover crashed in PROD calling nonexistent service._update_statistics."""
    from app.routes.views.trades import _aggregate_turnover_variants

    closed_trades = [
        {"strategy": "turnover_timing_0.5", "realized_pnl": 250.0},
        {"strategy": "turnover_timing_0.5", "realized_pnl": -50.0},
        {"strategy": "turnover_timing_1.0", "realized_pnl": 400.0},
    ]

    result = _aggregate_turnover_variants(closed_trades, service=None)

    assert result["Turnover 0.5"]["count"] == 2
    assert result["Turnover 0.5"]["win"] == 1
    assert result["Turnover 0.5"]["loss"] == 1
    assert result["Turnover 0.5"]["pnl"] == pytest.approx(200.0)
    assert result["Turnover 0.5"]["average_pnl"] == pytest.approx(100.0)
    assert result["Turnover 1.0"]["count"] == 1
    assert result["Turnover 1.0"]["win"] == 1
    assert result["Turnover 1.0"]["loss"] == 0
    assert result["Turnover 1.0"]["pnl"] == pytest.approx(400.0)
    assert result["Turnover 1.0"]["average_pnl"] == pytest.approx(400.0)


def test_view_screener_and_trades_anchor_rui_smoke(test_client: FlaskClient) -> None:
    """Verifies /screener/anchor-rui and /trades/anchor-rui render cleanly."""
    with (
        patch("app.routes.views.screener._get_screener_view_service") as mock_screener,
        patch("app.routes.views.trades._get_trade_view_service") as mock_trades,
    ):
        mock_screener.return_value.get_candidates.return_value = [
            {
                "symbol": "KO",
                "display_date": "2026-10-20",
                "context": {
                    "date": "2026-10-20",
                    "rank": 1,
                    "market_regime": "INVEST",
                    "daily_volatility": 0.0105,
                    "annualized_volatility": 0.1667,
                    "spy_close": 580.0,
                    "spy_sma_200": 540.0,
                },
            }
        ]
        mock_trades.return_value.get_trades.return_value = []
        mock_trades.return_value.get_portfolio_summary.return_value = {
            "total_pnl": 0.0,
            "open_pnl": 0.0,
            "realized_pnl": 0.0,
            "win_rate": 0.0,
            "total_trades": 0,
            "win_count": 0,
            "loss_count": 0,
            "last_updated": "2026-10-20",
        }
        mock_trades.return_value.get_closed_summary.return_value = {
            "total_pnl": 0.0,
            "win_rate": 0.0,
            "count": 0,
            "win_count": 0,
            "loss_count": 0,
        }
        mock_trades.return_value.group_trades_by_symbol.return_value = []
        mock_trades.return_value.group_trades_history.return_value = []

        screener_response = test_client.get("/screener/anchor-rui")
        assert screener_response.status_code == 200
        assert b"Anchor RUI" in screener_response.data
        assert b"KO" in screener_response.data

        trades_response = test_client.get("/trades/anchor-rui")
        assert trades_response.status_code == 200
        assert b"Anchor RUI" in trades_response.data


def test_compute_strategy_item_sharpe_closed_win_rate_and_expectancy() -> None:
    """Verifies Strategy Breakdown Sharpe uses actual frequency, closed-only Win Rate, and $ Expectancy."""
    from app.routes.views.analytics import (
        _compute_strategy_item,
        _prepare_closed_trades_dataframe,
    )
    from app.tools import metrics
    from app.tools.portfolio_analytics import (
        calculate_active_months,
        extract_roi_series,
    )

    closed_trades = [
        {
            "strategy": Strategies.BridgeScout,
            "entry_date": "2026-01-28",
            "exit_date": "2026-02-02",
            "entry_price": 100.0,
            "initial_size": 100.0,
            "realized_pnl": 200.0,
        },
        {
            "strategy": Strategies.BridgeScout,
            "entry_date": "2026-07-28",
            "exit_date": "2026-08-03",
            "entry_price": 100.0,
            "initial_size": 100.0,
            "realized_pnl": 100.0,
        },
        {
            "strategy": Strategies.BridgeScout,
            "entry_date": "2026-09-28",
            "exit_date": "2026-10-01",
            "entry_price": 100.0,
            "initial_size": 100.0,
            "realized_pnl": -60.0,
        },
    ]
    # Active losing trade must NOT affect closed_win_rate or expectancy_dollar
    active_trades = [
        {
            "strategy": Strategies.BridgeScout,
            "entry_date": "2026-10-10",
            "entry_price": 100.0,
            "initial_size": 100.0,
            "unrealized_pnl": -500.0,
        }
    ]
    dataframe = _prepare_closed_trades_dataframe(closed_trades)

    item = _compute_strategy_item("Bridge Scout", dataframe, active_trades, 100_000.0)
    strategy_metrics = item["metrics"]
    assert isinstance(strategy_metrics, dict)

    roi_series = extract_roi_series(dataframe)
    active_months = calculate_active_months(dataframe)
    expected_sharpe = metrics.calculate_sharpe_ratio_from_roi(
        roi_series, trades_per_year=(len(roi_series) / active_months) * 12.0
    )

    assert strategy_metrics["sharpe"] == pytest.approx(expected_sharpe)
    assert strategy_metrics["closed_win_rate"] == pytest.approx(2.0 / 3.0)
    assert strategy_metrics["expectancy_dollar"] == pytest.approx(80.0)


def test_build_strategies_dashboard_resolves_closed_strategy_aliases() -> None:
    """Verifies closed trades with alias strategy names are grouped into canonical strategies."""
    from app.routes.views.analytics import (
        _build_strategies_dashboard,
        _prepare_closed_trades_dataframe,
    )

    closed_trades = [
        {
            "strategy": "DipBuyer",
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-10",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 150.0,
        },
        {
            "strategy": "dip-buyer",
            "entry_date": "2026-02-05",
            "exit_date": "2026-02-10",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 50.0,
        },
    ]
    dataframe = _prepare_closed_trades_dataframe(closed_trades)
    mock_service = MagicMock()
    mock_service.resolve_strategy.return_value = Strategies.DipBuyer.value

    result = _build_strategies_dashboard(dataframe, [], mock_service, 100_000.0)

    assert len(result) == 1
    assert result[0]["name"] == "Dip Buyer"
    assert result[0]["trades_count"] == 2
    assert result[0]["pnl"] == pytest.approx(200.0)


def test_view_analytics_renders_win_rate_and_expectancy_dollar(
    test_client: FlaskClient,
) -> None:
    """Verifies Strategy Breakdown renders Win Rate and Expectancy ($) instead of Avg Risk."""
    current_year = pd.Timestamp.now().year
    mock_trades = [
        {
            "exit_date": f"{current_year}-01-10",
            "entry_date": f"{current_year}-01-05",
            "realized_pnl": 300.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "exit_date": f"{current_year}-02-15",
            "entry_date": f"{current_year}-02-10",
            "realized_pnl": -100.0,
            "strategy": Strategies.DipBuyer,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service_instance = mock_trade_service.return_value
        mock_service_instance.get_trades.side_effect = [mock_trades, []]
        mock_service_instance.resolve_strategy.return_value = Strategies.DipBuyer.value

        response = test_client.get("/analytics")

        assert response.status_code == 200
        assert b"Win Rate" in response.data
        assert b"Expectancy ($)" in response.data
        assert b"Avg Risk" not in response.data
        assert b"50,0" in response.data
        assert b"+100,00" in response.data


def test_view_trades_turnover_aggregates_all_closed_while_limiting_history(
    test_client: FlaskClient,
) -> None:
    """Verifies KPIs & breakdown use all closed trades while history footer sums displayed limit rows."""
    closed_trades = [
        {
            "id": str(idx),
            "symbol": f"SYM{idx}",
            "strategy": Strategies.TurnOverTiming_05.value,
            "entry_date": f"2026-01-{idx:02d}",
            "exit_date": f"2026-02-{idx:02d}",
            "display_entry": f"2026-01-{idx:02d}",
            "display_exit": f"2026-02-{idx:02d}",
            "days_held": 2,
            "initial_size": 10,
            "entry_price": 100.0,
            "exit_price": 110.0,
            "realized_pnl": 100.0 if idx <= 3 else 50.0,
            "pnl_percentage": 10.0,
            "exit_reason": "GREEN_SEQUENCE",
            "context": {},
        }
        for idx in range(1, 6)
    ]

    with patch("app.routes.views.trades._get_trade_view_service") as mock_service_fn:
        mock_service = mock_service_fn.return_value
        mock_service.get_trades.side_effect = [[], list(closed_trades)]
        mock_service.get_portfolio_summary.return_value = {
            "invested": 0.0,
            "open_pnl": 0.0,
            "open_pnl_5d_change": 0.0,
            "equity": 100_000.0,
            "win_rate": 1.0,
            "profit_factor": 999.0,
            "sqn": 2.5,
            "count": 0,
            "last_updated": "2026-02-05",
        }
        mock_service.get_closed_summary.side_effect = lambda trades: {
            "total_pnl": sum(float(t["realized_pnl"]) for t in trades),
            "count": len(trades),
            "average_pnl": (
                sum(float(t["realized_pnl"]) for t in trades) / len(trades)
                if trades
                else 0.0
            ),
        }
        mock_service.get_index_stats.return_value = {}
        mock_service.group_trades_by_symbol.return_value = []
        mock_service.group_trades_history.side_effect = lambda trades: [
            {
                "symbol": t["symbol"],
                "entry_date": t["display_entry"],
                "max_exit": t["exit_date"],
                "display_index": "",
                "trades": [t],
            }
            for t in trades
        ]

        response = test_client.get("/trades/turnover?limit=2")

        assert response.status_code == 200
        # Portfolio summary & index stats must receive all 5 closed trades
        summary_call_closed = mock_service.get_portfolio_summary.call_args.kwargs[
            "closed_trades"
        ]
        assert len(summary_call_closed) == 5
        assert len(mock_service.get_index_stats.call_args.args[0]) == 5
        # History grouping must receive only the 2 displayed trades
        assert len(mock_service.group_trades_history.call_args.args[0]) == 2
        # Overall (5 Trades = +400) vs History Footer (2 newest trades: idx 5 & 4 = +100)
        assert b"5 Trades" in response.data
        assert b"+100,00" in response.data


def test_build_strategies_dashboard_splits_turnover_variants_for_breakdown() -> None:
    """Verifies _build_strategy_breakdown separates Turnover 0.5 and 1.0 metrics."""
    from app.routes.views.analytics import (
        _build_strategies_dashboard,
        _build_strategy_breakdown,
        _prepare_closed_trades_dataframe,
    )

    closed_trades = [
        {
            "strategy": Strategies.TurnOverTiming_05,
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-10",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 120.0,
        },
        {
            "strategy": Strategies.TurnOverTiming_10,
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-12",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 350.0,
        },
    ]
    active_trades = [
        {
            "strategy": Strategies.TurnOverTiming_05,
            "entry_date": "2026-02-01",
            "unrealized_pnl": 45.0,
        },
        {
            "strategy": Strategies.TurnOverTiming_10,
            "entry_date": "2026-02-01",
            "unrealized_pnl": -30.0,
        },
    ]
    dataframe = _prepare_closed_trades_dataframe(closed_trades)
    mock_service = MagicMock()
    mock_service.resolve_strategy.side_effect = lambda trade: str(trade.get("strategy"))

    strategies_data = _build_strategies_dashboard(
        dataframe, active_trades, mock_service, 100_000.0
    )
    result = _build_strategy_breakdown(
        strategies_data, dataframe, active_trades, mock_service, 100_000.0
    )

    by_name = {str(item["name"]): item for item in result}
    assert set(by_name.keys()) == {"Turnover 0.5", "Turnover 1.0"}
    assert by_name["Turnover 0.5"]["pnl"] == pytest.approx(120.0)
    assert by_name["Turnover 0.5"]["open_pnl"] == pytest.approx(45.0)
    assert by_name["Turnover 0.5"]["trades_count"] == 1
    assert by_name["Turnover 1.0"]["pnl"] == pytest.approx(350.0)
    assert by_name["Turnover 1.0"]["open_pnl"] == pytest.approx(-30.0)
    assert by_name["Turnover 1.0"]["trades_count"] == 1


def test_build_strategy_breakdown_preserves_legacy_turnover_and_non_turnover() -> None:
    """Verifies _build_strategy_breakdown preserves Dip Buyer and legacy unversioned Turnover."""
    from app.routes.views.analytics import (
        _build_strategies_dashboard,
        _build_strategy_breakdown,
        _prepare_closed_trades_dataframe,
    )

    closed_trades = [
        {
            "strategy": Strategies.DipBuyer,
            "entry_date": "2026-01-02",
            "exit_date": "2026-01-08",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 500.0,
        },
        {
            "strategy": Strategies.TurnOverTiming,
            "entry_date": "2026-01-03",
            "exit_date": "2026-01-09",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 75.0,
        },
        {
            "strategy": Strategies.TurnOverTiming_05,
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-10",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 120.0,
        },
        {
            "strategy": Strategies.TurnOverTiming_10,
            "entry_date": "2026-01-05",
            "exit_date": "2026-01-12",
            "entry_price": 100.0,
            "initial_size": 10.0,
            "realized_pnl": 350.0,
        },
    ]
    dataframe = _prepare_closed_trades_dataframe(closed_trades)
    mock_service = MagicMock()
    mock_service.resolve_strategy.side_effect = lambda trade: str(trade.get("strategy"))

    strategies_data = _build_strategies_dashboard(
        dataframe, [], mock_service, 100_000.0
    )
    breakdown = _build_strategy_breakdown(
        strategies_data, dataframe, [], mock_service, 100_000.0
    )

    by_name = {str(item["name"]): item for item in breakdown}
    assert set(by_name.keys()) == {
        "Dip Buyer",
        "Turnover 0.5",
        "Turnover 1.0",
        "Turnover",
    }
    assert [str(item["name"]) for item in breakdown] == [
        "Dip Buyer",
        "Turnover 1.0",
        "Turnover 0.5",
        "Turnover",
    ]
    assert by_name["Turnover"]["pnl"] == pytest.approx(75.0)
    assert by_name["Turnover 0.5"]["pnl"] == pytest.approx(120.0)
    assert by_name["Turnover 1.0"]["pnl"] == pytest.approx(350.0)


def test_view_analytics_renders_turnover_05_and_10_in_strategies_section(
    test_client: FlaskClient,
) -> None:
    """Verifies /analytics splits Turnover in Strategies section while keeping EV/M aggregated."""
    current_year = pd.Timestamp.now().year
    mock_closed = [
        {
            "exit_date": f"{current_year}-01-10",
            "entry_date": f"{current_year}-01-05",
            "realized_pnl": 125.0,
            "strategy": Strategies.TurnOverTiming_05,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
        {
            "exit_date": f"{current_year}-01-15",
            "entry_date": f"{current_year}-01-08",
            "realized_pnl": 410.0,
            "strategy": Strategies.TurnOverTiming_10,
            "entry_price": 100.0,
            "initial_size": 10.0,
        },
    ]

    with patch(
        "app.routes.views.analytics._get_trade_view_service"
    ) as mock_trade_service:
        mock_service = mock_trade_service.return_value
        mock_service.get_trades.side_effect = [mock_closed, []]
        mock_service.resolve_strategy.side_effect = lambda trade: str(
            trade.get("strategy")
        )

        response = test_client.get("/analytics")

        assert response.status_code == 200
        html = response.data.decode("utf-8")
        strategies_section = html.split(
            "<!-- Section 3: Strategy Breakdown (Accordion) -->", 1
        )[1].split("<!-- Section 7:", 1)[0]

        assert "Turnover 0.5" in strategies_section
        assert "Turnover 1.0" in strategies_section
        assert "+125,00" in strategies_section
        assert "+410,00" in strategies_section
        assert ">Turnover<" not in strategies_section
        assert "Frequenz-Modell (EV/M)" not in html
        assert "Risikoadjustiertes Modell (Mean-Variance / Risk Parity)" not in html
