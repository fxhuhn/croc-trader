"""Routes and views for strategy setups screeners."""

from typing import TypedDict

from flask import render_template

from ...const import Strategies
from .blueprint import views_bp
from .dependencies import (
    SignalRepository,
    _get_screener_view_service,
    _get_signal_repository,
    cache,
    make_whitelisted_cache_key,
    parse_clamped_int_param,
)


class StrategyOverview(TypedDict):
    """Represents a strategy summary for the screener dashboard."""

    id: str
    name: str
    # 'desc' is preserved strictly for frontend template compatibility
    desc: str
    icon: str
    count: int
    is_active: bool


def _get_strategy_overview(
    signals_repository: SignalRepository,
) -> list[StrategyOverview]:
    """Fetches the overview statistics for all trading strategies.

    Args:
        signals_repository: Active repository instance for database access.

    Returns:
        list[StrategyOverview]: Populated strategies metadata and signals count.
    """
    count_dip = len(
        signals_repository.get_trade_candidates(Strategies.DipBuyer, limit=100)
    )
    count_turnover = len(
        signals_repository.get_trade_candidates(Strategies.TurnOverTiming, limit=100)
    )
    count_twopercent = len(
        signals_repository.get_trade_candidates(Strategies.TwoPercent, limit=100)
    )
    count_ndx_momentum = len(
        signals_repository.get_trade_candidates(Strategies.NDXMomentum, limit=100)
    )
    count_tgim = len(
        signals_repository.get_trade_candidates(Strategies.TGIM, limit=100)
    )
    count_bridge_scout = len(
        signals_repository.get_trade_candidates(Strategies.BridgeScout, limit=100)
    )
    count_bounce_bandit = len(
        signals_repository.get_trade_candidates(Strategies.BounceBandit, limit=100)
    )
    count_wbs = len(
        signals_repository.get_trade_candidates(Strategies.WoundedBullSprint, limit=100)
    )
    count_ikarus = len(
        signals_repository.get_trade_candidates(Strategies.IkarusFade, limit=100)
    )
    count_anchor_rui = len(
        signals_repository.get_trade_candidates(Strategies.AnchorRUI, limit=100)
    )

    return [
        {
            "id": "dip-buyer",
            "name": "Dip Buyer",
            "desc": "Kurzfristige Mean-Reversion Setups für Indizes.",
            "icon": "trending-up",
            "count": count_dip,
            "is_active": count_dip > 0,
        },
        {
            "id": "turnover",
            "name": "Turnover Timing",
            "desc": "Saisonale Effekte zum Monatsende und Rebalancing.",
            "icon": "refresh-cw",
            "count": count_turnover,
            "is_active": count_turnover > 0,
        },
        {
            "id": "twopercent",
            "name": "Two Percent",
            "desc": "Intraday Mean-Reversion bei extremen Bewegungen.",
            "icon": "percent",
            "count": count_twopercent,
            "is_active": count_twopercent > 0,
        },
        {
            "id": "ndx-momentum",
            "name": "NDX Momentum",
            "desc": "Top 5 Momentum Leaderboard des Nasdaq 100.",
            "icon": "zap",
            "count": count_ndx_momentum,
            "is_active": count_ndx_momentum > 0,
        },
        {
            "id": "tgim",
            "name": "TGIM",
            "desc": "Thank God It's Monday Mean-Reversion Setup für SPY.",
            "icon": "calendar",
            "count": count_tgim,
            "is_active": count_tgim > 0,
        },
        {
            "id": "bridge-scout",
            "name": "Bridge Scout",
            "desc": "End-of-Month Mean-Reversion Setup für QQQ.",
            "icon": "compass",
            "count": count_bridge_scout,
            "is_active": count_bridge_scout > 0,
        },
        {
            "id": "bounce-bandit",
            "name": "Bounce Bandit",
            "desc": "Mean-Reversion Pullback Setup für QQQ.",
            "icon": "zap",
            "count": count_bounce_bandit,
            "is_active": count_bounce_bandit > 0,
        },
        {
            "id": "wounded-bull-sprint",
            "name": "Wounded Bull Sprint",
            "desc": "Mean-Reversion Pullback auf S&P 100 Titel.",
            "icon": "shield-alert",
            "count": count_wbs,
            "is_active": count_wbs > 0,
        },
        {
            "id": "ikarus-fade",
            "name": "Ikarus Fade",
            "desc": "Short Mean-Reversion auf überdehnte S&P 500 Titel.",
            "icon": "trending-down",
            "count": count_ikarus,
            "is_active": count_ikarus > 0,
        },
        {
            "id": "anchor-rui",
            "name": "Anchor RUI",
            "desc": "Monatliche Low-Volatility-Auswahl aus dem Russell 1000 (Top 15).",
            "icon": "anchor",
            "count": count_anchor_rui,
            "is_active": count_anchor_rui > 0,
        },
    ]


@views_bp.route("/screener", methods=["GET"])
@cache.cached(timeout=86400, query_string=False)
def view_screener_overview() -> str:
    """Displays the overview dashboard page for all available screeners.

    Returns:
        str: Rendered HTML dashboard template.
    """
    signals_repository = _get_signal_repository()

    strategies = _get_strategy_overview(signals_repository)

    return render_template(
        "screener.html",
        strategies=strategies,
    )


@views_bp.route("/screener/dip-buyer", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_dip_buyer() -> str:
    """Displays the Dip Buyer screener details and index candidates.

    Returns:
        str: Rendered HTML template with Dip Buyer candidates list.
    """
    limit = parse_clamped_int_param("limit", 100)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.DipBuyer, limit=limit)
    return render_template("screener_dip_buyer.html", results=results)


@views_bp.route("/screener/turnover", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_turnover() -> str:
    """Displays the Turnover Timing screener results aggregated by symbol.

    Returns:
        str: Rendered HTML template with Turnover candidates list.
    """
    limit = parse_clamped_int_param("limit", 200)
    service = _get_screener_view_service()
    results = service.get_turnover_candidates(limit=limit)
    return render_template("screener_turnover.html", results=results)


@views_bp.route("/screener/twopercent", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_twopercent() -> str:
    """Displays the Two Percent Screener with current candidates.

    Returns:
        str: Rendered HTML template with Two Percent candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.TwoPercent, limit=limit)
    return render_template("screener_twopercent.html", results=results)


@views_bp.route("/screener/ndx-momentum", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_ndx_momentum() -> str:
    """Displays the Nasdaq 100 Momentum screener leaderboard results.

    Returns:
        str: Rendered HTML template with Momentum candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.NDXMomentum, limit=limit)
    return render_template("screener_ndx_momentum.html", results=results)


@views_bp.route("/screener/tgim", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_tgim() -> str:
    """Displays the TGIM screener with current candidates.

    Returns:
        str: Rendered HTML template with TGIM candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.TGIM, limit=limit)
    return render_template("screener_tgim.html", results=results)


@views_bp.route("/screener/bridge-scout", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_bridge_scout() -> str:
    """Displays the Bridge Scout screener with current candidates.

    Returns:
        str: Rendered HTML template with Bridge Scout candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.BridgeScout, limit=limit)
    return render_template("screener_bridge_scout.html", results=results)


@views_bp.route("/screener/bounce-bandit", methods=["GET"])
@views_bp.route("/screener/bounce_bandit", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_bounce_bandit() -> str:
    """Displays the Bounce Bandit screener with current candidates.

    Returns:
        str: Rendered HTML template with Bounce Bandit candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.BounceBandit, limit=limit)
    return render_template("screener_bounce_bandit.html", results=results)


@views_bp.route("/screener/wounded-bull-sprint", methods=["GET"])
@views_bp.route("/screener/wounded_bull_sprint", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_wounded_bull_sprint() -> str:
    """Displays the Wounded Bull Sprint screener with current candidates.

    Returns:
        str: Rendered HTML template with Wounded Bull Sprint candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.WoundedBullSprint, limit=limit)
    return render_template("screener_wounded_bull_sprint.html", results=results)


@views_bp.route("/screener/ikarus-fade", methods=["GET"])
@views_bp.route("/screener/ikarus_fade", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_ikarus_fade() -> str:
    """Displays the Ikarus Fade (Short) screener with current candidates.

    Returns:
        str: Rendered HTML template with Ikarus Fade candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.IkarusFade, limit=limit)
    return render_template("screener_ikarus_fade.html", results=results)


@views_bp.route("/screener/anchor-rui", methods=["GET"])
@views_bp.route("/screener/anchor_rui", methods=["GET"])
@cache.cached(timeout=86400, make_cache_key=make_whitelisted_cache_key("limit"))
def view_screener_anchor_rui() -> str:
    """Displays the Anchor RUI screener with current low-volatility candidates.

    Returns:
        str: Rendered HTML template with Anchor RUI candidates list.
    """
    limit = parse_clamped_int_param("limit", 50)
    service = _get_screener_view_service()
    results = service.get_candidates(Strategies.AnchorRUI, limit=limit)
    return render_template("screener_anchor_rui.html", results=results)
