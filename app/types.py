from decimal import Decimal
from typing import Literal, TypedDict

# --- Enums (Moved to app/const.py, imported here for compatibility) ---
from .const import EntryReason, ExitReason, TradeEventType, TradeStatus

__all__ = [
    "EntryReason",
    "ExitReason",
    "TradeEventType",
    "TradeStatus",
    "OrderAction",
    "OrderType",
    "TimeInForce",
    "TradeData",
]

# --- Types (originally from trade_manager/types.py) ---

OrderAction = Literal["BUY", "SELL"]
OrderType = Literal["LMT", "MKT", "LOC", "STP", "MOC"]
TimeInForce = Literal["DAY", "GTC", "GTD", "OPG"]


class TradeData(TypedDict, total=False):
    """
    Strikt typisierte Struktur für das Trade-Objekt aus der DB.
    'total=False' erlaubt partielle Updates, aber wir sollten für Reads vorsichtig sein.
    Wichtige Felder für Strategien:
    """

    id: int | str
    symbol: str
    strategy: str
    status: str  # TradeStatus

    # Entry
    entry_price: Decimal | float | None
    entry_date: str | None
    initial_size: int | None
    current_size: int | None
    budget: Decimal | float | None
    risk_amount: Decimal | float | None

    # Management
    current_stop_loss: Decimal | float | None
    current_target: Decimal | float | None

    # Context
    signal_context: str | None  # JSON String

    # Result
    exit_price: Decimal | float | None
    exit_date: str | None
    exit_reason: str | None
    realized_pnl: Decimal | float | None
