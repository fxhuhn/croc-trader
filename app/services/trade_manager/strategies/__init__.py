from .abstract import BaseTradeStrategy
from .anchor_rui import AnchorRUITradeStrategy
from .bounce_bandit import BounceBanditTradeStrategy
from .bridge_scout import BridgeScoutTradeStrategy
from .dip_buyer import DipBuyerStrategy
from .hold_target import HoldTargetStrategy
from .ndx_momentum import NDXMomentumTradeStrategy
from .tgim import TGIMTradeStrategy
from .turnover_timing import TurnoverTimingStrategy
from .two_percent_strategy import TwoPercentStrategy
from .wounded_bull_sprint import WoundedBullSprintTradeStrategy

# Uniform naming aliases for consistency
DipBuyerTradeStrategy = DipBuyerStrategy
HoldTargetTradeStrategy = HoldTargetStrategy
TurnoverTimingTradeStrategy = TurnoverTimingStrategy
TwoPercentTradeStrategy = TwoPercentStrategy

__all__ = [
    "AnchorRUITradeStrategy",
    "BaseTradeStrategy",
    "BounceBanditTradeStrategy",
    "BridgeScoutTradeStrategy",
    "DipBuyerStrategy",
    "DipBuyerTradeStrategy",
    "HoldTargetStrategy",
    "HoldTargetTradeStrategy",
    "NDXMomentumTradeStrategy",
    "TGIMTradeStrategy",
    "TurnoverTimingStrategy",
    "TurnoverTimingTradeStrategy",
    "TwoPercentStrategy",
    "TwoPercentTradeStrategy",
    "WoundedBullSprintTradeStrategy",
]
