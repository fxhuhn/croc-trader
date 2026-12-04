"""Shared DTOs, TypedDicts, and presentation constants for trade view services."""

from dataclasses import dataclass
from decimal import Decimal
from typing import TypedDict

from ...types import TradeData


@dataclass(frozen=True)
class ViewBuildParams:
    """Encapsulates parameters for constructing a TradeViewData object."""

    trade: dict[str, object]
    context_dict: dict[str, object]
    display_entry: str
    display_exit: str
    days_held: int
    prices: dict[str, float]
    pnl_data: dict[str, object]


@dataclass
class StrategyMetricAccumulator:
    """Accumulator for computing broker strategy statistics with Decimal precision."""

    pnl: Decimal = Decimal("0.00")
    fees: Decimal = Decimal("0.00")
    total_count: int = 0
    win_count: int = 0
    slippage_sum: Decimal = Decimal("0.00")


class TradeViewData(TradeData, total=False):
    """Extended dictionary for trade view data, inheriting from TradeData."""

    display_entry: str
    display_exit: str
    days_held: int
    unrealized_pnl: float
    pnl_percentage: float
    is_critical: bool
    progress: float
    display_size: float
    sparkline: str
    max_days: int | None
    version: str | None
    current_price: float | None
    stop_loss: float | None
    take_profit: float | None
    tws_status: str | None
    tws_orders: list[object]
    green_candle_count: int | None
    context: dict[str, object]


class SymbolTradeGroup(TypedDict):
    """Grouped active trades for a single symbol."""

    symbol: str
    total_pnl: float
    total_invested: float
    total_pnl_percentage: float
    variants: list[TradeViewData]
    variant_05: TradeViewData | None
    variant_10: TradeViewData | None
    total_quantity: int
    max_days: int
    green_candle_count: int


class HistoryTradeGroup(TypedDict):
    """Grouped closed trade history records."""

    symbol: str
    entry_date: str
    max_exit: str
    display_index: str
    trades: list[TradeViewData]


class TradeCandleRecord(TypedDict):
    """Normalized daily candlestick record for Lightweight Charts."""

    time: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class TradeChartPayload(TypedDict):
    """Payload serialized to JSON for client-side Lightweight Charts."""

    candles: list[TradeCandleRecord]
    entry_date: str | None
    exit_date: str | None
    entry_price: float | None
    exit_price: float | None
    target_price: float | None
    exit_reason: str
    is_profitable: bool


class TradeChartContext(TypedDict):
    """Structured context dictionary passed to the trade_chart_window template."""

    trade: TradeViewData
    chart_payload: TradeChartPayload
    candles_json: str
    entry_date: str | None
    exit_date: str | None
    target_price: float | None
    is_empty: bool


@dataclass(frozen=True)
class FutureInstrumentSpec:
    """Instrument specification for derivative futures."""

    multiplier: Decimal
    initial_margin: Decimal
    initial_margin_short: Decimal = Decimal("0.00")
    maintenance_margin: Decimal = Decimal("0.00")
    maintenance_margin_short: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class StrategyCapitalAllocation:
    """Represents capital deployed for a single strategy."""

    strategy_key: str
    strategy_label: str
    invested_capital: Decimal
    market_value: Decimal
    unrealized_pnl: Decimal
    pnl_percentage: float
    allocation_percentage: float
    position_count: int
    color_class: str
    notional_exposure: Decimal = Decimal("0.00")
    is_derivative: bool = False
    is_cash: bool = False


@dataclass(frozen=True)
class CapitalAllocationSummary:
    """Aggregated portfolio capital exposure across strategies."""

    total_invested: Decimal
    total_positions: int
    strategies: tuple[StrategyCapitalAllocation, ...]
    free_cash: Decimal = Decimal("0.00")
    total_capital: Decimal = Decimal("0.00")
    net_liquidation: Decimal = Decimal("0.00")
    available_funds: Decimal = Decimal("0.00")
    buying_power: Decimal = Decimal("0.00")
    cushion_pct: float = 0.0
    metrics_updated_at: str | None = None

    @property
    def invested_percentage(self) -> float:
        """Percentage of total capital invested in active positions."""
        if self.total_capital > Decimal("0.00"):
            return float((self.total_invested / self.total_capital) * 100)
        return 100.0 if self.total_invested > Decimal("0.00") else 0.0

    @property
    def cash_percentage(self) -> float:
        """Percentage of total capital held in free cash."""
        if self.total_capital > Decimal("0.00"):
            return float((self.free_cash / self.total_capital) * 100)
        return 0.0

    @property
    def total_market_value(self) -> Decimal:
        """Total current market value of all non-cash positions."""
        return sum(
            (s.market_value for s in self.strategies if not s.is_cash),
            Decimal("0.00"),
        )

    @property
    def total_unrealized_pnl(self) -> Decimal:
        """Total open unrealized PnL of all non-cash positions."""
        return sum(
            (s.unrealized_pnl for s in self.strategies if not s.is_cash),
            Decimal("0.00"),
        )


@dataclass(frozen=True)
class ParsedAccountMetrics:
    """Parsed and validated IBKR account metrics."""

    free_cash: Decimal
    net_liquidation: Decimal
    available_funds: Decimal
    buying_power: Decimal
    cushion_pct: float
    updated_at: str | None


@dataclass
class StrategyMetricsAggregation:
    """Intermediate aggregates for position capital calculation."""

    totals: dict[str, Decimal]
    market_values: dict[str, Decimal]
    notionals: dict[str, Decimal]
    pnls: dict[str, Decimal]
    is_deriv: dict[str, bool]
    counts: dict[str, int]


STRATEGY_FILTER_TOKEN_MAP: tuple[tuple[str, str], ...] = (
    ("dip", "DipBuyer"),
    ("turnover", "TurnoverTiming"),
    ("twopercent", "TwoPercent"),
    ("percent", "TwoPercent"),
    ("ndx", "NDXMomentum"),
    ("momentum", "NDXMomentum"),
    ("tgim", "TGIM"),
    ("bridge", "BridgeScout"),
    ("scout", "BridgeScout"),
    ("bounce", "BounceBandit"),
    ("bandit", "BounceBandit"),
    ("wounded", "WoundedBullSprint"),
    ("bull", "WoundedBullSprint"),
    ("wbs", "WoundedBullSprint"),
)

FUTURES_INSTRUMENT_SPECS: dict[str, FutureInstrumentSpec] = {
    "MES": FutureInstrumentSpec(
        multiplier=Decimal("5.0"),
        initial_margin=Decimal("3471.98"),
        initial_margin_short=Decimal("2560.80"),
        maintenance_margin=Decimal("2608.00"),
        maintenance_margin_short=Decimal("2328.00"),
    ),
    "MNQ": FutureInstrumentSpec(
        multiplier=Decimal("2.0"),
        initial_margin=Decimal("3800.00"),
        initial_margin_short=Decimal("3100.00"),
        maintenance_margin=Decimal("3040.00"),
        maintenance_margin_short=Decimal("2480.00"),
    ),
    "ES": FutureInstrumentSpec(
        multiplier=Decimal("50.0"),
        initial_margin=Decimal("34719.80"),
        initial_margin_short=Decimal("25608.00"),
        maintenance_margin=Decimal("26080.00"),
        maintenance_margin_short=Decimal("23280.00"),
    ),
    "NQ": FutureInstrumentSpec(
        multiplier=Decimal("20.0"),
        initial_margin=Decimal("38000.00"),
        initial_margin_short=Decimal("31000.00"),
        maintenance_margin=Decimal("30400.00"),
        maintenance_margin_short=Decimal("24800.00"),
    ),
}

STRATEGY_COLOR_MAP: dict[str, str] = {
    "DipBuyer": "bg-indigo-500",
    "Dip Buyer": "bg-indigo-500",
    "TurnoverTiming": "bg-amber-500",
    "Turnover": "bg-amber-500",
    "TwoPercent": "bg-purple-500",
    "Two Percent": "bg-purple-500",
    "NDXMomentum": "bg-rose-500",
    "NDX Momentum": "bg-rose-500",
    "TGIM": "bg-sky-500",
    "BridgeScout": "bg-teal-500",
    "Bridge Scout": "bg-teal-500",
    "BounceBandit": "bg-violet-500",
    "Bounce Bandit": "bg-violet-500",
    "WoundedBullSprint": "bg-emerald-600",
    "Wounded Bull Sprint": "bg-emerald-600",
    "FreeCash": "bg-emerald-500",
    "Free Cash": "bg-emerald-500",
}
DEFAULT_STRATEGY_COLOR: str = "bg-slate-400"

STRATEGY_DISPLAY_LABEL_MAP: dict[str, str] = {
    "DipBuyer": "Dip Buyer",
    "TurnoverTiming": "Turnover",
    "TwoPercent": "Two Percent",
    "NDXMomentum": "NDX Momentum",
    "TGIM": "TGIM",
    "BridgeScout": "Bridge Scout",
    "BounceBandit": "Bounce Bandit",
    "WoundedBullSprint": "Wounded Bull Sprint",
    "FreeCash": "Free Cash",
}
