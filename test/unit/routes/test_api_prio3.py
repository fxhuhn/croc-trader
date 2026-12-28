"""Comprehensive unit tests for Prio 3 REST API routes in app/routes/api.py."""

from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from app.routes.api import _parse_boolean_parameter, api_blueprint


@pytest.fixture
def api_app() -> Flask:
    """Configured Flask test app fixture for API testing."""
    test_app = Flask(__name__)
    test_app.config["TESTING"] = True

    mock_config = MagicMock()
    mock_config.get_path.side_effect = lambda name: f"mock_{name}.db"
    mock_config.get_db_path.side_effect = lambda name: f"mock_{name}.db"
    mock_config.app.security.whitelist = ["127.0.0.1"]
    mock_config.app.security.mode = "block"
    test_app.config["APP_CONFIG"] = mock_config

    test_app.register_blueprint(api_blueprint, url_prefix="/api")
    return test_app


def test_parse_boolean_parameter() -> None:
    assert _parse_boolean_parameter(None, True) is True
    assert _parse_boolean_parameter(None, False) is False
    assert _parse_boolean_parameter(True) is True
    assert _parse_boolean_parameter(False) is False
    assert _parse_boolean_parameter("true") is True
    assert _parse_boolean_parameter("false") is False
    assert _parse_boolean_parameter("0") is False


def test_health_check(api_app: Flask) -> None:
    client = api_app.test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_root_check(api_app: Flask) -> None:
    client = api_app.test_client()
    res = client.get("/api/")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_webhook_ingestion_validation(api_app: Flask) -> None:
    client = api_app.test_client()

    # Missing payload
    res1 = client.post("/api/webhook", data="invalid raw json")
    assert res1.status_code == 400
    assert res1.get_json()["message"] == "Invalid JSON"

    # Missing symbol
    res2 = client.post("/api/webhook", json={"timeframe": "1d"})
    assert res2.status_code == 400
    assert "Missing mandatory field: symbol" in res2.get_json()["message"]


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
@patch("app.routes.api.SignalRepository")
@patch("app.routes.api.DatabaseSession")
def test_webhook_ingestion_success(
    mock_session_cls: MagicMock, mock_repo_cls: MagicMock, api_app: Flask
) -> None:
    mock_repo = mock_repo_cls.return_value
    mock_repo.save_signal.return_value = 42

    client = api_app.test_client()
    res = client.post("/api/webhook", json={"symbol": "AAPL", "signal": "DipBuyer"})
    assert res.status_code == 201
    data = res.get_json()
    assert data["status"] == "success"
    assert data["id"] == 42


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_trigger_screener_all(api_app: Flask) -> None:
    client = api_app.test_client()

    # Engine missing
    res1 = client.post("/api/screener/run")
    assert res1.status_code == 503

    # Engine present
    mock_engine = MagicMock()
    mock_engine.run_all.return_value = {"signals": 5}
    api_app.extensions["screener_engine"] = mock_engine

    res2 = client.post("/api/screener/run?days=5&strategy=dip_buyer")
    assert res2.status_code == 200
    assert res2.get_json()["stats"] == {"signals": 5}


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_run_strategy_screener_endpoint(api_app: Flask) -> None:
    client = api_app.test_client()

    # Unknown strategy
    api_app.extensions["screener_engine"] = MagicMock()
    res_unknown = client.post("/api/screener/run/unknown_strat")
    assert res_unknown.status_code == 404

    # Known strategy, missing in engine
    mock_engine = MagicMock()
    mock_engine.get_strategy.return_value = None
    api_app.extensions["screener_engine"] = mock_engine

    res_missing = client.post("/api/screener/run/tgim")
    assert res_missing.status_code == 404

    # Success
    mock_strat = MagicMock()
    mock_strat.run.return_value = 3
    mock_engine.get_strategy.return_value = mock_strat

    res_ok = client.post("/api/screener/run/tgim?date=2026-08-01")
    assert res_ok.status_code == 200
    assert res_ok.get_json()["signals_found"] == 3


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_single_symbol_analyzers(api_app: Flask) -> None:
    client = api_app.test_client()

    # Dip buyer missing symbol
    res_no_sym = client.post("/api/screener/dip-buyer")
    assert res_no_sym.status_code == 400

    # Dip buyer success
    mock_engine = MagicMock()
    mock_strat = MagicMock()
    mock_strat.analyze_single_symbol.return_value = {"symbol": "AAPL", "valid": True}
    mock_engine.get_strategy.return_value = mock_strat
    api_app.extensions["screener_engine"] = mock_engine

    res_dip = client.post("/api/screener/dip-buyer?symbol=AAPL")
    assert res_dip.status_code == 200
    assert res_dip.get_json()["symbol"] == "AAPL"

    # Turnover timing success
    res_turn = client.post("/api/screener/turnover?symbol=MSFT")
    assert res_turn.status_code == 200


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_analyze_ndx_momentum(api_app: Flask) -> None:
    import datetime

    client = api_app.test_client()

    mock_engine = MagicMock()
    mock_ndx_strat = MagicMock(spec=["get_regime_status"])
    mock_ndx_strat.get_regime_status.return_value = {
        "triggered": True,
        "date": "2026-12-24",
        "is_rebalance_day": False,
        "regime": {"bull": False, "combined_regime": "BEAR"},
        "top_leaders": ["MRNA", "PANW"],
        "leaders": [{"rank": 1, "symbol": "MRNA", "momentum_score": 986.27}],
        "rebalance": {
            "active_symbols": ["MRNA", "MU"],
            "kept": ["MRNA"],
            "exits": ["MU"],
            "entries": [],
            "blocked_entries": ["PANW"],
            "open_slots": 4,
        },
    }

    mock_engine.get_strategy.return_value = mock_ndx_strat
    api_app.extensions["screener_engine"] = mock_engine

    res_croc = client.post("/api/screener/croc?days=10")
    assert res_croc.status_code == 404

    res_post = client.post("/api/screener/ndx-momentum")
    assert res_post.status_code == 200
    data_post = res_post.get_json()
    assert data_post["status"] == "success"
    assert data_post["top_leaders"] == ["MRNA", "PANW"]
    assert data_post["rebalance"]["exits"] == ["MU"]
    mock_ndx_strat.get_regime_status.assert_called_with(as_of_market_date=None)

    res_dated = client.post("/api/screener/ndx-momentum?date=2026-12-24")
    assert res_dated.status_code == 200
    mock_ndx_strat.get_regime_status.assert_called_with(
        as_of_market_date=datetime.date(2026, 12, 24)
    )

    res_invalid = client.post("/api/screener/ndx-momentum?date=not-a-date")
    assert res_invalid.status_code == 400


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_analyze_anchor_rui_endpoints(api_app: Flask) -> None:
    import datetime

    from app.const import Strategies

    client = api_app.test_client()

    mock_engine = MagicMock()
    mock_anchor_strat = MagicMock(spec=["name", "get_regime_status"])
    mock_anchor_strat.name = Strategies.AnchorRUI
    mock_anchor_strat.get_regime_status.return_value = {
        "triggered": True,
        "date": "2026-12-24",
        "is_rebalance_day": False,
        "market_regime": "INVEST",
        "spy_close": 740.23,
        "spy_sma_200": 732.85,
        "leaders": [{"rank": 1, "symbol": "KO"}],
        "rebalance": {
            "active_symbols": [],
            "entries": ["KO"],
            "exits": [],
            "kept": [],
        },
    }
    mock_engine.get_strategy.return_value = mock_anchor_strat
    api_app.extensions["screener_engine"] = mock_engine

    res_post_default = client.post("/api/screener/anchor-rui")
    assert res_post_default.status_code == 200
    data_default = res_post_default.get_json()
    assert data_default["status"] == "success"
    assert data_default["market_regime"] == "INVEST"
    assert data_default["rebalance"]["entries"] == ["KO"]
    mock_anchor_strat.get_regime_status.assert_called_with(as_of_market_date=None)

    res_post = client.post("/api/screener/anchor-rui?date=2026-12-24")
    assert res_post.status_code == 200
    mock_anchor_strat.get_regime_status.assert_called_with(
        as_of_market_date=datetime.date(2026, 12, 24)
    )

    res_invalid = client.post("/api/screener/anchor-rui?date=not-a-date")
    assert res_invalid.status_code == 400

    res_debug = client.post("/api/screener/anchor_rui/debug?date=2026-12-24")
    assert res_debug.status_code == 200
    assert res_debug.get_json()["market_regime"] == "INVEST"


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_trigger_orders(api_app: Flask) -> None:
    client = api_app.test_client()

    # Missing trade manager
    res1 = client.post("/api/orders/generate")
    assert res1.status_code == 500

    # Trade manager present
    mock_tm = MagicMock()
    mock_tm.generate_daily_orders.return_value = "/data/orders/orders.csv"
    api_app.extensions["trade_manager"] = mock_tm

    res2 = client.post("/api/orders/generate")
    assert res2.status_code == 201
    assert res2.get_json()["file"] == "/data/orders/orders.csv"


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
def test_trades_backfill_daily_process(api_app: Flask) -> None:
    client = api_app.test_client()

    mock_tm = MagicMock()
    api_app.extensions["trade_manager"] = mock_tm

    res = client.post("/api/trades/backfill")
    assert res.status_code == 200
    mock_tm.run_daily_process.assert_called_once()


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
@patch("app.routes.api.Thread")
def test_market_sync_and_reload(mock_thread_cls: MagicMock, api_app: Flask) -> None:
    from app.routes.api import _market_sync_lock

    client = api_app.test_client()
    try:
        res_sync = client.post("/api/market/sync?full=true&provider=yahoo")
        assert res_sync.status_code == 202
        assert res_sync.get_json()["status"] == "accepted"
        if _market_sync_lock.locked():
            _market_sync_lock.release()

        res_reload = client.post("/api/market/reload?ignore_today=true")
        assert res_reload.status_code == 200
        assert res_reload.get_json()["status"] == "queued"
    finally:
        if _market_sync_lock.locked():
            _market_sync_lock.release()


@patch("app.routes.api.require_ip_whitelist", lambda f: f)
@patch("app.routes.api.run_symbol_universe_update")
def test_symbols_reload_route(mock_update: MagicMock, api_app: Flask) -> None:
    client = api_app.test_client()
    mock_update.return_value = {
        "status": "success",
        "changed": True,
        "diffs": {"sp_500": {"added": ["TWLO"], "removed": [], "total": 503}},
    }

    res = client.post("/api/symbols/reload?force=true")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert data["changed"] is True
    assert data["diffs"]["sp_500"]["added"] == ["TWLO"]
    mock_update.assert_called_once_with(api_app, force=True)
