"""
Live Trading Module for Cryptocurrency Futures.

Components:
- BybitClient: API client for Bybit demo/live trading
- LiveDataFeed: Real-time OHLCV and order book data
- OrderExecutor: Order placement and management
- PositionManager: Real-time position tracking
- TradingBot: Main auto-trading orchestrator
- PositionSizer: Kelly criterion and advanced position sizing
- DynamicStopManager: ATR-based dynamic stop loss
- SmartOrderExecutor: Intelligent order execution
"""

from .bybit_client import BybitClient
from .live_feed import LiveDataFeed
from .executor import OrderExecutor
from .position_manager import PositionManager
from .trading_bot import TradingBot
from .position_sizing import (
    PositionSizer,
    PositionSizingConfig,
    KellyCriterion,
    VolatilityAdjustedSizing,
    CorrelationAwareSizing
)
from .dynamic_stops import (
    DynamicStopManager,
    DynamicStopConfig,
    StopLossTracker,
    ATRCalculator,
    StopType
)
from .smart_executor import (
    SmartOrderExecutor,
    SmartExecutionConfig,
    SlippagePredictor,
    OrderStrategy,
    ExecutionResult
)

__all__ = [
    # Core components
    "BybitClient",
    "LiveDataFeed",
    "OrderExecutor",
    "PositionManager",
    "TradingBot",
    # Position sizing
    "PositionSizer",
    "PositionSizingConfig",
    "KellyCriterion",
    "VolatilityAdjustedSizing",
    "CorrelationAwareSizing",
    # Dynamic stops
    "DynamicStopManager",
    "DynamicStopConfig",
    "StopLossTracker",
    "ATRCalculator",
    "StopType",
    # Smart execution
    "SmartOrderExecutor",
    "SmartExecutionConfig",
    "SlippagePredictor",
    "OrderStrategy",
    "ExecutionResult",
]
