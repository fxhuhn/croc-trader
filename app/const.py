"""Domain constants and enumerations for trade management."""

from dataclasses import dataclass
from enum import StrEnum


class Strategies(StrEnum):
    """Canonical identifiers for all trading strategies.

    Note:
        Croc variants (CrocSetup, SplitTarget, HoldTarget) are deprecated
        and scheduled for future removal.
    """

    # Core Strategies
    DipBuyer = "dip_buyer"
    TwoPercent = "two_percent"

    # Croc Variants (Deprecated - scheduled for removal)
    CrocSetup = "croc_setup"
    SplitTarget = "split_target"
    HoldTarget = "hold_target"

    # Turnover Variants
    TurnOverTiming = "turnover_timing"
    TurnOverTiming_10 = "turnover_timing_1.0"
    TurnOverTiming_05 = "turnover_timing_0.5"

    # NDX Momentum
    NDXMomentum = "ndx_momentum"

    # TGIM Strategy
    TGIM = "tgim"

    # Bridge Scout Strategy
    BridgeScout = "bridge_scout"

    # Bounce Bandit Strategy
    BounceBandit = "bounce_bandit"

    # Wounded Bull Sprint Strategy
    WoundedBullSprint = "wounded_bull_sprint"

    # Ikarus Fade Strategy (Short)
    IkarusFade = "ikarus_fade"

    # Anchor RUI Strategy (Russell 1000 Low Volatility)
    AnchorRUI = "anchor_rui"


STRATEGY_ALIASES = {
    # Bounce Bandit
    "bounce_bandit": Strategies.BounceBandit,
    "bouncebandit": Strategies.BounceBandit,
    "bounce bandit": Strategies.BounceBandit,
    "qqq_meanrev": Strategies.BounceBandit,
    # Bridge Scout
    "bridge_scout": Strategies.BridgeScout,
    "bridgescout": Strategies.BridgeScout,
    "bridge scout": Strategies.BridgeScout,
    "qqq_eom": Strategies.BridgeScout,
    # TGIM
    "tgim": Strategies.TGIM,
    "tgim_strategy": Strategies.TGIM,
    "thank_god_its_monday": Strategies.TGIM,
    # DipBuyer
    "dipbuyer": Strategies.DipBuyer,
    "dip_buyer": Strategies.DipBuyer,
    "dip buyer": Strategies.DipBuyer,
    # Turnover
    "turnovertiming": Strategies.TurnOverTiming,
    "turnover_timing": Strategies.TurnOverTiming,
    "turnover timing": Strategies.TurnOverTiming,
    "turnovertiming_1.0": Strategies.TurnOverTiming_10,
    "turnover_timing_1.0": Strategies.TurnOverTiming_10,
    "turnovertiming_0.5": Strategies.TurnOverTiming_05,
    "turnover_timing_0.5": Strategies.TurnOverTiming_05,
    # Hold Target / Croc
    "holdtarget": Strategies.HoldTarget,
    "hold_target": Strategies.HoldTarget,
    "hold target": Strategies.HoldTarget,
    "croc_holdtp3": Strategies.HoldTarget,
    "crocholdtp3": Strategies.HoldTarget,
    "croc_tp3": Strategies.HoldTarget,
    "croc_hold": Strategies.HoldTarget,
    # Split Target
    "splittarget": Strategies.SplitTarget,
    "split_target": Strategies.SplitTarget,
    "split target": Strategies.SplitTarget,
    "croc split": Strategies.SplitTarget,
    "croc_split": Strategies.SplitTarget,
    "croc_split (tp1/3)": Strategies.SplitTarget,
    "splits": Strategies.SplitTarget,
    # Two Percent
    "twopercent": Strategies.TwoPercent,
    "two_percent": Strategies.TwoPercent,
    "two percent": Strategies.TwoPercent,
    "twopercentstrategy": Strategies.TwoPercent,
    "two_percent_strategy": Strategies.TwoPercent,
    # NDX Momentum
    "ndx_momentum": Strategies.NDXMomentum,
    "ndxmomatum": Strategies.NDXMomentum,
    "ndx momentum": Strategies.NDXMomentum,
    # Turnover Variants (Explicit user inputs)
    "turnover 1.0": Strategies.TurnOverTiming_10,
    "turnover 0.5": Strategies.TurnOverTiming_05,
    "crocsetup": Strategies.CrocSetup,
    "croc_setup": Strategies.CrocSetup,
    "croc setup": Strategies.CrocSetup,
    # Wounded Bull Sprint
    "wounded_bull_sprint": Strategies.WoundedBullSprint,
    "woundedbullsprint": Strategies.WoundedBullSprint,
    "wounded bull sprint": Strategies.WoundedBullSprint,
    "wbs": Strategies.WoundedBullSprint,
    # Ikarus Fade
    "ikarus_fade": Strategies.IkarusFade,
    "ikarusfade": Strategies.IkarusFade,
    "ikarus fade": Strategies.IkarusFade,
    "ikarus": Strategies.IkarusFade,
    # Anchor RUI
    "anchor_rui": Strategies.AnchorRUI,
    "anchorrui": Strategies.AnchorRUI,
    "anchor rui": Strategies.AnchorRUI,
    "anchor": Strategies.AnchorRUI,
}

# --- Trade Management Enums ---


class TradeStatus(StrEnum):
    """Lifecycle states of a trade record."""

    CREATED = "CREATED"
    ACTIVE = "ACTIVE"
    CLOSED = "CLOSED"
    INVALIDATED = "INVALIDATED"  # Canonical terminal state for invalidated/expired/rejected setups
    MISSED = "MISSED"  # Entry not filled (Limit not reached)
    INVALID = (
        "INVALID"  # Legacy alias for INVALIDATED (retained for fault-tolerant reads)
    )
    SKIPPED = "SKIPPED"  # Rejected by Portfolio Manager


class ExitReason(StrEnum):
    """Reasons why a trade was closed."""

    # Profit Exits
    TAKE_PROFIT = "TAKE_PROFIT"
    LOC_HIT = "LOC_HIT"
    LOC_PROFIT = "LOC_PROFIT"
    TARGET_HIT = "TARGET_HIT"
    CLOSE_BELOW_PREV_CLOSE = "CLOSE_BELOW_PREV_CLOSE"

    # Stop / Time Exits
    STOP_LOSS = "STOP_LOSS"
    TIME_STOP = "TIME_STOP"

    # Validity Exits
    EXPIRED = "EXPIRED"
    INVALIDATED = "INVALIDATED"

    # Other
    MANUAL = "MANUAL"
    GREEN_SEQUENCE = "GREEN_SEQUENCE"


class TradeEventType(StrEnum):
    """Types of events logged in the trade lifecycle."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"

    UPDATE = "UPDATE"
    SL_UPDATE = "SL_UPDATE"
    TP_UPDATE = "TP_UPDATE"
    STATUS_UPDATE = "STATUS_UPDATE"

    PARTIAL_EXIT = "PARTIAL_EXIT"

    INFO = "INFO"


class EntryReason(StrEnum):
    """Specific conditions that triggered a trade entry."""

    GAP_UP = "GAP UP (Stop)"
    BREAKOUT = "BREAKOUT (Stop)"
    BREAKDOWN = "BREAKDOWN (Stop)"


class TargetColumn(StrEnum):
    """Database column names for various take-profit targets."""

    TARGET_PRICE = "target_price"
    TP3 = "tp3"
    TAKE_PROFIT_3 = "take_profit_3"
    TP1 = "tp1"
    TAKE_PROFIT_1 = "take_profit_1"


class IndexAliases(StrEnum):
    """Short-name aliases for major market indices."""

    SPX = "SPX"
    NDX = "NDX"
    DOW = "DOW"
    RUS = "RUS"
    NO_INDEX = "No Index"


# --- Futures Continuous Mapping ---

FUTURES_CONTINUOUS_MAPPING: dict[str, str] = {
    "MNQ": "MNQ=F",
    "MES": "MES=F",
    "NQ": "NQ=F",
    "ES": "ES=F",
}

CONTINUOUS_FUTURES_SYMBOLS: tuple[str, ...] = ("MNQ=F", "MES=F")

TV_CONTINUOUS_FUTURES_MAPPING: dict[str, tuple[str, str]] = {
    "MNQ=F": ("MNQ1!", "CME_MINI"),
    "MES=F": ("MES1!", "CME_MINI"),
    "NQ=F": ("NQ1!", "CME_MINI"),
    "ES=F": ("ES1!", "CME_MINI"),
}


def resolve_strategy_enum(strategy_name: str) -> Strategies | None:
    """Resolves a raw strategy name or alias into a canonical Strategies enum member."""
    raw_name = strategy_name.lower().strip()
    canonical_name = raw_name.replace("-", "_")
    resolved = STRATEGY_ALIASES.get(raw_name) or STRATEGY_ALIASES.get(canonical_name)
    if resolved:
        return resolved
    for item in Strategies:
        if (
            item.value.lower().replace("-", "_") == canonical_name
            or item.name.lower() == canonical_name
        ):
            return item
    return None


@dataclass(frozen=True)
class StrategyMetadata:
    """Canonical display, grouping, export, and styling metadata for a strategy."""

    strategy: Strategies
    display_name: str
    export_name: str
    allocator_label: str
    hex_color: str
    bg_color_class: str
    badge_class: str
    is_active_group: bool = True


_DEFAULT_BADGE_CLASS = "bg-slate-100 text-slate-700 border-slate-200"
_TURNOVER_BADGE_CLASS = "bg-amber-50 text-amber-700 border-amber-200/60"
_CROC_BADGE_CLASS = _DEFAULT_BADGE_CLASS

STRATEGY_REGISTRY: dict[Strategies, StrategyMetadata] = {
    Strategies.DipBuyer: StrategyMetadata(
        strategy=Strategies.DipBuyer,
        display_name="Dip Buyer",
        export_name="DipBuyer",
        allocator_label="DipBuyer",
        hex_color="#6366f1",
        bg_color_class="bg-indigo-500",
        badge_class="bg-indigo-50 text-indigo-700 border-indigo-200/60",
    ),
    Strategies.TurnOverTiming: StrategyMetadata(
        strategy=Strategies.TurnOverTiming,
        display_name="Turnover",
        export_name="TurnoverTiming",
        allocator_label="Turnover",
        hex_color="#f59e0b",
        bg_color_class="bg-amber-500",
        badge_class=_TURNOVER_BADGE_CLASS,
    ),
    Strategies.TurnOverTiming_05: StrategyMetadata(
        strategy=Strategies.TurnOverTiming_05,
        display_name="Turnover",
        export_name="TurnoverTiming_0.5",
        allocator_label="Turnover",
        hex_color="#f59e0b",
        bg_color_class="bg-amber-500",
        badge_class=_TURNOVER_BADGE_CLASS,
    ),
    Strategies.TurnOverTiming_10: StrategyMetadata(
        strategy=Strategies.TurnOverTiming_10,
        display_name="Turnover",
        export_name="TurnoverTiming_1.0",
        allocator_label="Turnover",
        hex_color="#f59e0b",
        bg_color_class="bg-amber-500",
        badge_class=_TURNOVER_BADGE_CLASS,
    ),
    Strategies.TwoPercent: StrategyMetadata(
        strategy=Strategies.TwoPercent,
        display_name="Two Percent",
        export_name="TwoPercent",
        allocator_label="TwoPercent",
        hex_color="#a855f7",
        bg_color_class="bg-purple-500",
        badge_class="bg-purple-50 text-purple-700 border-purple-200/60",
    ),
    Strategies.NDXMomentum: StrategyMetadata(
        strategy=Strategies.NDXMomentum,
        display_name="NDX Momentum",
        export_name="NDXMomentum",
        allocator_label="NDXMomentum",
        hex_color="#f43f5e",
        bg_color_class="bg-rose-500",
        badge_class="bg-rose-50 text-rose-700 border-rose-200/60",
    ),
    Strategies.TGIM: StrategyMetadata(
        strategy=Strategies.TGIM,
        display_name="TGIM",
        export_name="TGIM",
        allocator_label="TGIM",
        hex_color="#0284c7",
        bg_color_class="bg-sky-500",
        badge_class="bg-sky-50 text-sky-700 border-sky-200/60",
    ),
    Strategies.BridgeScout: StrategyMetadata(
        strategy=Strategies.BridgeScout,
        display_name="Bridge Scout",
        export_name="BridgeScout",
        allocator_label="BridgeScout",
        hex_color="#0ea5e9",
        bg_color_class="bg-teal-500",
        badge_class="bg-teal-50 text-teal-700 border-teal-200/60",
    ),
    Strategies.BounceBandit: StrategyMetadata(
        strategy=Strategies.BounceBandit,
        display_name="Bounce Bandit",
        export_name="BounceBandit",
        allocator_label="BounceBandit",
        hex_color="#8b5cf6",
        bg_color_class="bg-violet-500",
        badge_class="bg-violet-50 text-violet-700 border-violet-200/60",
    ),
    Strategies.WoundedBullSprint: StrategyMetadata(
        strategy=Strategies.WoundedBullSprint,
        display_name="Wounded Bull Sprint",
        export_name="WoundedBullSprint",
        allocator_label="WoundedBullSprint",
        hex_color="#10b981",
        bg_color_class="bg-emerald-600",
        badge_class="bg-emerald-50 text-emerald-700 border-emerald-200/60",
    ),
    Strategies.IkarusFade: StrategyMetadata(
        strategy=Strategies.IkarusFade,
        display_name="Ikarus Fade",
        export_name="IkarusFade",
        allocator_label="IkarusFade",
        hex_color="#ea580c",
        bg_color_class="bg-orange-600",
        badge_class="bg-orange-50 text-orange-700 border-orange-200/60",
    ),
    Strategies.AnchorRUI: StrategyMetadata(
        strategy=Strategies.AnchorRUI,
        display_name="Anchor RUI",
        export_name="AnchorRUI",
        allocator_label="AnchorRUI",
        hex_color="#0891b2",
        bg_color_class="bg-cyan-600",
        badge_class="bg-cyan-50 text-cyan-700 border-cyan-200/60",
    ),
    Strategies.CrocSetup: StrategyMetadata(
        strategy=Strategies.CrocSetup,
        display_name="Croc Setup",
        export_name="croc_setup",
        allocator_label="",
        hex_color="#64748b",
        bg_color_class="bg-slate-400",
        badge_class=_CROC_BADGE_CLASS,
        is_active_group=False,
    ),
    Strategies.HoldTarget: StrategyMetadata(
        strategy=Strategies.HoldTarget,
        display_name="Croc Setup",
        export_name="HoldTarget",
        allocator_label="",
        hex_color="#64748b",
        bg_color_class="bg-slate-400",
        badge_class=_CROC_BADGE_CLASS,
        is_active_group=False,
    ),
    Strategies.SplitTarget: StrategyMetadata(
        strategy=Strategies.SplitTarget,
        display_name="Croc Setup",
        export_name="SplitTarget",
        allocator_label="",
        hex_color="#64748b",
        bg_color_class="bg-slate-400",
        badge_class=_CROC_BADGE_CLASS,
        is_active_group=False,
    ),
}

ACTIVE_STRATEGY_GROUP_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        meta.display_name for meta in STRATEGY_REGISTRY.values() if meta.is_active_group
    )
)


def get_strategy_groups() -> dict[str, list[Strategies | str]]:
    """Builds the ordered active UI strategy-group mapping from STRATEGY_REGISTRY."""
    groups: dict[str, list[Strategies | str]] = {}
    for meta in STRATEGY_REGISTRY.values():
        if not meta.is_active_group:
            continue
        groups.setdefault(meta.display_name, []).append(meta.strategy)
    return groups


def get_strategy_hex_colors() -> dict[str, str]:
    """Builds the UI chart hex color mapping per active strategy group."""
    return {
        meta.display_name: meta.hex_color
        for meta in STRATEGY_REGISTRY.values()
        if meta.is_active_group
    }


def get_strategy_bg_color_map() -> dict[str, str]:
    """Builds the Tailwind background color map keyed by export and display names."""
    color_map: dict[str, str] = {}
    for meta in STRATEGY_REGISTRY.values():
        if not meta.is_active_group:
            continue
        if meta.strategy in (
            Strategies.TurnOverTiming_05,
            Strategies.TurnOverTiming_10,
        ):
            continue
        color_map[meta.export_name] = meta.bg_color_class
        color_map[meta.display_name] = meta.bg_color_class
    color_map["FreeCash"] = "bg-emerald-500"
    color_map["Free Cash"] = "bg-emerald-500"
    return color_map


def get_strategy_display_label_map() -> dict[str, str]:
    """Builds the export-name to display-label map for broker overview widgets."""
    label_map: dict[str, str] = {}
    for meta in STRATEGY_REGISTRY.values():
        if not meta.is_active_group:
            continue
        if meta.strategy in (
            Strategies.TurnOverTiming_05,
            Strategies.TurnOverTiming_10,
        ):
            continue
        label_map[meta.export_name] = meta.display_name
    label_map["FreeCash"] = "Free Cash"
    return label_map


def get_strategy_variant_display_name(strategy: Strategies) -> str:
    """Returns a user-facing display name that disambiguates Turnover variants."""
    if strategy == Strategies.TurnOverTiming_05:
        return "Turnover 0.5"
    if strategy == Strategies.TurnOverTiming_10:
        return "Turnover 1.0"
    metadata = STRATEGY_REGISTRY.get(strategy)
    if metadata is not None:
        return metadata.display_name
    return strategy.value
