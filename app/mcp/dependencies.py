"""Public dependency accessors and standardized error payloads for MCP tools.

Decouples MCP tool modules from private Flask view dependency helpers.
"""

from pathlib import Path

from ..database.repositories.signal import SignalRepository
from ..routes.views.dependencies import (
    _get_database_path,
    _get_screener_view_service,
    _get_signal_repository,
    _get_trade_view_service,
)
from ..services.screener.view_service import ScreenerViewService
from ..services.trade_manager.view_service import TradeViewService


def get_database_path(db_key: str) -> Path:
    """Resolves a configured SQLite database path by logical key."""
    return _get_database_path(db_key)


def get_trade_view_service() -> TradeViewService:
    """Returns a configured TradeViewService instance for read-only MCP queries."""
    return _get_trade_view_service()


def get_screener_view_service() -> ScreenerViewService:
    """Returns a configured ScreenerViewService instance for MCP screener queries."""
    return _get_screener_view_service()


def get_signal_repository() -> SignalRepository:
    """Returns a SignalRepository bound to signals.db."""
    return _get_signal_repository()


def build_mcp_error(message: str, *, code: str = "error") -> dict[str, str]:
    """Returns a uniform error payload dictionary for MCP tool responses."""
    return {"status": code, "error": message}
