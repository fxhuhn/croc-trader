"""Unit tests for web security hardening (Findings 5, 8, and 9)."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from mcp.server.mcpserver.exceptions import UnexpectedToolError

from app import create_app
from app.config import BASE_DIR, ConfigManager
from app.extensions import limiter
from app.routes.api import api_blueprint
from app.routes.errors import MissingRouteRateLimiter, errors_bp
from app.routes.honeypot import _sanitize_log_field, honeypot_bp
from app.routes.mcp import mcp_bp
from app.routes.views.dependencies import make_whitelisted_cache_key


@pytest.fixture
def security_app() -> Generator[Flask]:
    """Creates an isolated Flask app via create_app() with scheduler disabled."""
    with patch("app.configure_scheduler"), patch("app.register_services"):
        application = create_app()

    application.config["TESTING"] = True
    application.config["RATELIMIT_ENABLED"] = False

    mock_config = MagicMock()
    mock_config.app.security.mode = "block"
    mock_config.app.security.whitelist = ("127.0.0.1",)
    application.config["APP_CONFIG"] = mock_config

    yield application

    limiter.reset()


# --- FINDING 5: SECURITY HEADERS, MAX_CONTENT_LENGTH, RATE LIMITING ---


def test_security_headers_present_on_http_response(security_app: Flask) -> None:
    """Verifies baseline security headers are applied and HSTS is omitted over HTTP."""
    client = security_app.test_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "geolocation=()" in response.headers["Permissions-Policy"]
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "Strict-Transport-Security" not in response.headers


def test_hsts_header_applied_when_forwarded_proto_is_https(
    security_app: Flask,
) -> None:
    """Verifies HSTS is added when ProxyFix detects an HTTPS upstream connection."""
    client = security_app.test_client()

    response = client.get("/health", headers={"X-Forwarded-Proto": "https"})

    assert response.status_code == 200
    assert (
        response.headers["Strict-Transport-Security"]
        == "max-age=31536000; includeSubDomains"
    )


def test_payload_exceeding_max_content_length_returns_413_json(
    security_app: Flask,
) -> None:
    """Verifies requests exceeding MAX_CONTENT_LENGTH are rejected with 413 JSON."""
    security_app.config["MAX_CONTENT_LENGTH"] = 128
    client = security_app.test_client()

    oversized_body = b'{"symbol": "' + (b"A" * 512) + b'"}'
    response = client.post(
        "/webhook",
        data=oversized_body,
        content_type="application/json",
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )

    assert response.status_code == 413
    payload = response.get_json()
    assert payload == {
        "status": "error",
        "message": "Request payload too large",
    }

    security_app.extensions["mcp_server"] = MagicMock()
    mcp_response = client.post(
        "/mcp",
        data=oversized_body,
        content_type="application/json",
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )
    assert mcp_response.status_code == 413
    assert mcp_response.get_json() == {
        "status": "error",
        "message": "Request payload too large",
    }


def test_flask_limiter_enforces_limit_and_exempts_health(
    security_app: Flask,
) -> None:
    """Verifies Flask-Limiter blocks excessive trigger calls with 429 while /health stays exempt."""
    security_app.config["RATELIMIT_ENABLED"] = True
    limiter.reset()
    client = security_app.test_client()

    for _ in range(15):
        health_response = client.get("/health")
        assert health_response.status_code == 200

    mock_engine = MagicMock()
    mock_engine.run_all.return_value = {}
    security_app.extensions["screener_engine"] = mock_engine

    statuses = [
        client.post(
            "/screener/run",
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        ).status_code
        for _ in range(11)
    ]

    assert statuses[:10] == [200] * 10
    assert statuses[10] == 429


def test_missing_route_rate_limiter_bounds_tracked_ips() -> None:
    """Verifies MissingRouteRateLimiter never grows beyond max_tracked_ips."""
    rate_limiter = MissingRouteRateLimiter(
        max_failures=3, time_window=60, max_tracked_ips=5
    )

    for index in range(25):
        rate_limiter.should_block(f"198.51.100.{index}")

    assert len(rate_limiter._ip_records) == 5
    assert "198.51.100.24" in rate_limiter._ip_records
    assert "198.51.100.0" not in rate_limiter._ip_records


# --- FINDING 8: ERROR SANITIZING, HONEYPOT LOG SANITIZING, CACHE KEYING ---


def test_api_internal_errors_mask_exception_details() -> None:
    """Verifies API 500 responses return generic error_id payloads instead of raw str(error)."""
    app = Flask(__name__)
    app.config["TESTING"] = True
    mock_config = MagicMock()
    mock_config.app.security.mode = "block"
    mock_config.app.security.whitelist = ("127.0.0.1",)
    app.config["APP_CONFIG"] = mock_config
    app.register_blueprint(api_blueprint)
    app.register_blueprint(errors_bp)

    failing_engine = MagicMock()
    failing_engine.run_all.side_effect = RuntimeError(
        "secret_internal_db_path=/private/signals.db"
    )
    app.extensions["screener_engine"] = failing_engine

    failing_trade_manager = MagicMock()
    failing_trade_manager.generate_daily_orders.side_effect = RuntimeError(
        "internal_sql_constraint_details"
    )
    app.extensions["trade_manager"] = failing_trade_manager

    client = app.test_client()

    screener_resp = client.post(
        "/screener/run", environ_base={"REMOTE_ADDR": "127.0.0.1"}
    )
    orders_resp = client.post(
        "/orders/generate", environ_base={"REMOTE_ADDR": "127.0.0.1"}
    )

    for resp in (screener_resp, orders_resp):
        assert resp.status_code == 500
        body = resp.get_json()
        assert body["status"] == "error"
        assert body["message"] == "Internal Server Error"
        assert "error_id" in body
        assert "secret_internal_db_path" not in str(body)
        assert "internal_sql_constraint_details" not in str(body)


def test_mcp_unexpected_errors_mask_internal_exception_details() -> None:
    """Verifies MCP 500 JSON-RPC errors return a correlation ref instead of raw exception text."""
    app = Flask(__name__)
    app.config["TESTING"] = True
    mock_config = MagicMock()
    mock_config.app.security.mode = "block"
    mock_config.app.security.whitelist = ("127.0.0.1",)
    app.config["APP_CONFIG"] = mock_config
    app.register_blueprint(mcp_bp)

    mock_server = MagicMock()

    async def _raise_unexpected(*_args: object, **_kwargs: object) -> None:
        raise UnexpectedToolError("sensitive_internal_stack_detail")

    mock_server.call_tool.side_effect = _raise_unexpected
    app.extensions["mcp_server"] = mock_server

    client = app.test_client()
    response = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "get_system_health", "arguments": {}},
        },
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )

    assert response.status_code == 500
    body = response.get_json()
    assert body["error"]["code"] == -32603
    assert body["error"]["message"].startswith("Internal server error (ref: ")
    assert "sensitive_internal_stack_detail" not in body["error"]["message"]


def test_honeypot_sanitizes_control_characters_and_truncates_payload() -> None:
    """Verifies honeypot log sanitization prevents CRLF log injection and flooding."""
    raw_value = "admin\r\nFAKE LOG ENTRY\t" + ("X" * 200)
    sanitized = _sanitize_log_field(raw_value)

    assert "\r" not in sanitized
    assert "\n" not in sanitized
    assert "\t" not in sanitized
    assert len(sanitized) == 64

    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(honeypot_bp)
    client = app.test_client()

    with patch("app.routes.honeypot.logger.warning") as mock_warn:
        response = client.post(
            "/login",
            data={"username": "user\r\ninjected", "password": "P" * 500},
        )

    assert response.status_code == 401
    args = mock_warn.call_args[0]
    logged_user = args[3]
    logged_pass = args[4]
    assert "\n" not in logged_user and "\r" not in logged_user
    assert len(logged_pass) == 64


def test_whitelisted_cache_key_ignores_arbitrary_query_parameters() -> None:
    """Verifies arbitrary query strings do not create distinct cache keys."""
    app = Flask(__name__)
    key_func = make_whitelisted_cache_key("limit")

    with app.test_request_context("/trades/dip-buyer?limit=50"):
        baseline_key = key_func()

    with app.test_request_context(
        "/trades/dip-buyer?limit=50&attacker_nonce=abc123&other=xyz"
    ):
        polluted_key = key_func()

    with app.test_request_context("/trades/dip-buyer?limit=999999"):
        clamped_key = key_func()

    with app.test_request_context("/trades/dip-buyer?limit=500"):
        max_key = key_func()

    assert baseline_key == polluted_key
    assert clamped_key == max_key


# --- FINDING 9: PATH TRAVERSAL SIBLING-PREFIX PROTECTION ---


def test_config_manager_rejects_sibling_prefix_path_traversal(
    tmp_path: Path,
) -> None:
    """Verifies _is_within_allowed_roots rejects sibling directories sharing the repo prefix."""
    manager = ConfigManager()
    sibling_prefix_path = Path(f"{BASE_DIR.resolve()}_evil") / "secret.db"

    assert manager._is_within_allowed_roots(sibling_prefix_path) is False
    assert manager._is_within_allowed_roots(BASE_DIR / "data" / "signals.db") is True
