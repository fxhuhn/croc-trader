import logging
import time
from collections import OrderedDict
from threading import Lock

from flask import Blueprint, Response, jsonify, render_template, request

logger = logging.getLogger(__name__)
errors_bp = Blueprint("errors", __name__)

BLOCKED_EXTENSIONS = (
    ".php",
    ".php7",
    ".aspx",
    ".jsp",
    ".cgi",
    ".env",
    ".git",
    ".htaccess",
    ".xml",
    ".yaml",
    ".yml",
    ".bak",
    ".old",
)
API_PREFIXES = (
    "/screener",
    "/orders",
    "/api",
    "/mcp",
    "/pipeline",
    "/market",
    "/symbols",
    "/webhook",
)


class MissingRouteRateLimiter:
    """Tracks failed requests (404s) per IP to block scanners.

    Uses a bounded rolling time window with internal lock synchronization to
    drop stale entries and prevent unbounded memory growth under IP rotation.
    """

    max_failures: int
    time_window: int
    max_tracked_ips: int
    _ip_records: OrderedDict[str, list[float]]
    _lock: Lock

    def __init__(
        self,
        max_failures: int = 3,
        time_window: int = 5,
        max_tracked_ips: int = 1000,
    ) -> None:
        self.max_failures = max_failures
        self.time_window = time_window
        self.max_tracked_ips = max_tracked_ips
        self._ip_records = OrderedDict()
        self._lock = Lock()

    def _evict_if_full(self, current_time: float) -> None:
        """Removes stale entries first, then oldest IPs if still at capacity."""
        if len(self._ip_records) < self.max_tracked_ips:
            return

        stale_ips = [
            ip_key
            for ip_key, timestamps in self._ip_records.items()
            if not any(current_time - ts <= self.time_window for ts in timestamps)
        ]
        for ip_key in stale_ips:
            del self._ip_records[ip_key]

        while len(self._ip_records) >= self.max_tracked_ips:
            self._ip_records.popitem(last=False)

    def should_block(self, ip_address: str) -> bool:
        """Records a failure for the given IP and checks if it exceeds the limit."""
        current_time = time.time()
        with self._lock:
            existing = self._ip_records.get(ip_address, [])
            active_failures = [
                timestamp
                for timestamp in existing
                if current_time - timestamp <= self.time_window
            ]
            active_failures.append(current_time)

            if ip_address not in self._ip_records:
                self._evict_if_full(current_time)

            self._ip_records[ip_address] = active_failures
            self._ip_records.move_to_end(ip_address)

            return len(active_failures) > self.max_failures


_rate_limiter = MissingRouteRateLimiter()


@errors_bp.app_errorhandler(404)
def page_not_found(e: Exception) -> tuple[Response | str, int]:
    """Global 404 Handler.

    Features:
    - Suppresses logs for known scanner patterns (script kiddies).
    - Returns JSON for API clients.
    - Returns HTML for Browser clients.

    Args:
        e: The exception object.

    Returns:
        tuple: (Response or HTML string, Status Code 404)
    """
    resolved_ip = request.remote_addr or "0.0.0.0"  # nosec B104

    if _rate_limiter.should_block(resolved_ip):
        return Response("Too Many Requests", mimetype="text/plain"), 429

    path = request.path.lower()

    # Check: is this a script-kiddie scan?
    is_blocked = (
        path.endswith(BLOCKED_EXTENSIONS) or "wp-admin" in path or "wp-login" in path
    )

    if not is_blocked:
        safe_path = request.path.replace("\n", "").replace("\r", "")
        safe_method = request.method.replace("\n", "").replace("\r", "")
        logger.warning(
            "404 Not Found: %s %s - IP: %s", safe_method, safe_path, resolved_ip
        )

    if request.path.startswith(API_PREFIXES) or request.is_json:
        return jsonify(
            {
                "status": "error",
                "message": "Endpoint not found",
                "path": request.path,
            }
        ), 404

    return render_template("404.html"), 404


@errors_bp.app_errorhandler(500)
def internal_server_error(e: Exception) -> tuple[Response | str, int]:
    """Global 500 Handler.

    Catches all unhandled exceptions.
    - Logs the full stacktrace (critical for debugging).
    - Returns JSON for API clients to avoid leaking HTML stacktraces.
    - Returns generic Error Page for Browser clients.

    Args:
        e: The exception object.

    Returns:
        tuple: (Response or HTML string, Status Code 500)
    """
    logger.error("500 Internal Server Error: %s", e, exc_info=True)

    if request.path.startswith(API_PREFIXES) or request.is_json:
        return jsonify({"status": "error", "message": "Internal Server Error"}), 500

    return render_template("500.html"), 500


@errors_bp.app_errorhandler(413)
def request_entity_too_large(e: Exception) -> tuple[Response | str, int]:
    """Global 413 Handler for payloads exceeding MAX_CONTENT_LENGTH."""
    if request.path.startswith(API_PREFIXES) or request.is_json:
        return jsonify({"status": "error", "message": "Request payload too large"}), 413

    return Response("Request Payload Too Large", mimetype="text/plain"), 413


@errors_bp.app_errorhandler(429)
def too_many_requests(e: Exception) -> tuple[Response | str, int]:
    """Global 429 Handler for rate-limited requests."""
    if request.path.startswith(API_PREFIXES) or request.is_json:
        return jsonify({"status": "error", "message": "Too Many Requests"}), 429

    return Response("Too Many Requests", mimetype="text/plain"), 429
