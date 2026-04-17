"""
Dynamic Stop Loss and Take Profit Management.

Includes:
- ATR-based stops
- Volatility-adjusted stops
- Trailing stops
- Time-based exits
- Chandelier exits
"""

import numpy as np
import pandas as pd  # type: ignore[import]
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from loguru import logger


class StopType(Enum):
    """Types of stop loss."""
    FIXED = "fixed"
    ATR = "atr"
    VOLATILITY = "volatility"
    TRAILING = "trailing"
    CHANDELIER = "chandelier"
    TIME = "time"


@dataclass
class DynamicStopConfig:
    """Configuration for dynamic stops."""
    # ATR settings
    atr_period: int = 14
    atr_multiplier_sl: float = 2.0  # Stop loss = 2x ATR
    atr_multiplier_tp: float = 3.0  # Take profit = 3x ATR
    
    # Volatility settings
    vol_period: int = 20
    vol_multiplier: float = 2.0
    
    # Trailing stop
    trailing_activation: float = 0.01  # Activate at 1% profit
    trailing_distance: float = 0.005  # Trail by 0.5%
    
    # Chandelier
    chandelier_period: int = 22
    chandelier_multiplier: float = 3.0
    
    # Time-based
    max_hold_bars: int = 48  # Maximum holding period
    time_decay_start: int = 24  # Start tightening stops after this
    
    # Limits
    min_stop_distance: float = 0.005  # Minimum 0.5% stop
    max_stop_distance: float = 0.10  # Maximum 10% stop


class ATRCalculator:
    """Calculate Average True Range."""
    
    @staticmethod
    def calculate(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Calculate ATR.
        
        Args:
            df: OHLCV DataFrame
            period: ATR period
            
        Returns:
            ATR series
        """
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        
        return atr


class DynamicStopManager:
    """
    Manage dynamic stop loss and take profit levels.
    """
    
    def __init__(self, config: Optional[DynamicStopConfig] = None, create_tracker: bool = True):
        self.config = config or DynamicStopConfig()
        # Initialize tracker lazily to avoid circular reference
        self._tracker: Optional['StopLossTracker'] = None
        self._create_tracker = create_tracker
    
    @property
    def tracker(self) -> Optional['StopLossTracker']:
        """Lazy initialization of tracker to avoid circular reference."""
        if self._tracker is None and self._create_tracker:
            self._tracker = StopLossTracker(self.config)
        return self._tracker
    
    def calculate_atr_stops(
        self,
        df: pd.DataFrame,
        entry_price: float,
        side: str  # "long" or "short"
    ) -> Tuple[float, float]:
        """
        Calculate ATR-based stop loss and take profit.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Entry price
            side: Position side
            
        Returns:
            Tuple of (stop_loss, take_profit)
        """
        atr = ATRCalculator.calculate(df, self.config.atr_period)
        current_atr = atr.iloc[-1]
        
        # ATR as percentage
        atr_pct = current_atr / entry_price
        
        # Calculate distances
        sl_distance = atr_pct * self.config.atr_multiplier_sl
        tp_distance = atr_pct * self.config.atr_multiplier_tp
        
        # Apply limits
        sl_distance = np.clip(sl_distance, self.config.min_stop_distance, self.config.max_stop_distance)
        tp_distance = np.clip(tp_distance, self.config.min_stop_distance, self.config.max_stop_distance)
        
        if side == "long":
            stop_loss = entry_price * (1 - sl_distance)
            take_profit = entry_price * (1 + tp_distance)
        else:
            stop_loss = entry_price * (1 + sl_distance)
            take_profit = entry_price * (1 - tp_distance)
        
        return stop_loss, take_profit
    
    def calculate_volatility_stops(
        self,
        df: pd.DataFrame,
        entry_price: float,
        side: str
    ) -> Tuple[float, float]:
        """
        Calculate volatility-based stops.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Entry price
            side: Position side
            
        Returns:
            Tuple of (stop_loss, take_profit)
        """
        returns = df['close'].pct_change()
        vol = returns.iloc[-self.config.vol_period:].std()
        
        # Stop distance based on volatility
        sl_distance = vol * self.config.vol_multiplier
        tp_distance = vol * self.config.vol_multiplier * 1.5  # 1.5x for take profit
        
        # Apply limits
        sl_distance = np.clip(sl_distance, self.config.min_stop_distance, self.config.max_stop_distance)
        tp_distance = np.clip(tp_distance, self.config.min_stop_distance, self.config.max_stop_distance)
        
        if side == "long":
            stop_loss = entry_price * (1 - sl_distance)
            take_profit = entry_price * (1 + tp_distance)
        else:
            stop_loss = entry_price * (1 + sl_distance)
            take_profit = entry_price * (1 - tp_distance)
        
        return stop_loss, take_profit
    
    def calculate_chandelier_exit(
        self,
        df: pd.DataFrame,
        side: str
    ) -> float:
        """
        Calculate Chandelier Exit stop.
        
        Based on highest high/lowest low minus ATR multiple.
        
        Args:
            df: OHLCV DataFrame
            side: Position side
            
        Returns:
            Stop loss price
        """
        atr = ATRCalculator.calculate(df, self.config.chandelier_period)
        
        period = self.config.chandelier_period
        current_atr = atr.iloc[-1]
        
        if side == "long":
            highest_high = df['high'].iloc[-period:].max()
            stop_loss = highest_high - self.config.chandelier_multiplier * current_atr
        else:
            lowest_low = df['low'].iloc[-period:].min()
            stop_loss = lowest_low + self.config.chandelier_multiplier * current_atr
        
        return stop_loss
    
    def update_trailing_stop(
        self,
        current_price: float,
        entry_price: float,
        current_stop: float,
        side: str,
        highest_price: Optional[float] = None,
        lowest_price: Optional[float] = None
    ) -> float:
        """
        Update trailing stop.
        
        Args:
            current_price: Current market price
            entry_price: Position entry price
            current_stop: Current stop loss level
            side: Position side
            highest_price: Highest price since entry (for long)
            lowest_price: Lowest price since entry (for short)
            
        Returns:
            New stop loss price
        """
        if side == "long":
            # Check if trailing should be activated
            profit_pct = (current_price - entry_price) / entry_price
            
            if profit_pct < self.config.trailing_activation:
                return current_stop
            
            # Calculate trailing stop from highest price
            reference_price = highest_price or current_price
            trailing_stop = reference_price * (1 - self.config.trailing_distance)
            
            # Only move stop up, never down
            return max(current_stop, trailing_stop)
            
        else:  # short
            profit_pct = (entry_price - current_price) / entry_price
            
            if profit_pct < self.config.trailing_activation:
                return current_stop
            
            reference_price = lowest_price or current_price
            trailing_stop = reference_price * (1 + self.config.trailing_distance)
            
            # Only move stop down, never up
            return min(current_stop, trailing_stop)
    
    def get_time_adjusted_stop(
        self,
        current_stop: float,
        entry_price: float,
        bars_held: int,
        side: str
    ) -> float:
        """
        Tighten stops over time.
        
        Args:
            current_stop: Current stop loss
            entry_price: Entry price
            bars_held: Number of bars position held
            side: Position side
            
        Returns:
            Time-adjusted stop loss
        """
        if bars_held < self.config.time_decay_start:
            return current_stop
        
        # Calculate decay factor
        decay_bars = bars_held - self.config.time_decay_start
        remaining_bars = self.config.max_hold_bars - self.config.time_decay_start
        decay_factor = min(1.0, decay_bars / remaining_bars)
        
        # Tighten stop toward entry
        if side == "long":
            stop_distance = entry_price - current_stop
            tightened_distance = stop_distance * (1 - decay_factor * 0.5)  # Reduce by up to 50%
            return entry_price - tightened_distance
        else:
            stop_distance = current_stop - entry_price
            tightened_distance = stop_distance * (1 - decay_factor * 0.5)
            return entry_price + tightened_distance
    
    def should_exit_on_time(self, bars_held: int) -> bool:
        """Check if position should exit based on time."""
        return bars_held >= self.config.max_hold_bars
    
    def get_optimal_stops(
        self,
        df: pd.DataFrame,
        entry_price: float,
        side: str,
        method: str = "atr"
    ) -> Dict[str, float]:
        """
        Get optimal stop levels using specified method.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Entry price
            side: Position side
            method: "atr", "volatility", "chandelier", or "combined"
            
        Returns:
            Dict with stop_loss, take_profit, and metadata
        """
        result = {
            'entry_price': entry_price,
            'side': side,
            'method': method
        }
        
        if method == "atr":
            sl, tp = self.calculate_atr_stops(df, entry_price, side)
        elif method == "volatility":
            sl, tp = self.calculate_volatility_stops(df, entry_price, side)
        elif method == "chandelier":
            sl = self.calculate_chandelier_exit(df, side)
            # Use ATR for take profit
            _, tp = self.calculate_atr_stops(df, entry_price, side)
        elif method == "combined":
            # Use most conservative stop
            atr_sl, atr_tp = self.calculate_atr_stops(df, entry_price, side)
            vol_sl, vol_tp = self.calculate_volatility_stops(df, entry_price, side)
            chandelier_sl = self.calculate_chandelier_exit(df, side)
            
            if side == "long":
                sl = max(atr_sl, vol_sl, chandelier_sl)  # Tightest stop
                tp = min(atr_tp, vol_tp)  # More conservative target
            else:
                sl = min(atr_sl, vol_sl, chandelier_sl)
                tp = max(atr_tp, vol_tp)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        result['stop_loss'] = sl
        result['take_profit'] = tp
        
        # Calculate risk/reward
        if side == "long":
            risk = (entry_price - sl) / entry_price
            reward = (tp - entry_price) / entry_price
        else:
            risk = (sl - entry_price) / entry_price
            reward = (entry_price - tp) / entry_price
        
        result['risk_pct'] = risk
        result['reward_pct'] = reward
        result['risk_reward_ratio'] = reward / risk if risk > 0 else 0
        
        return result


class StopLossTracker:
    """
    Track and update stops for open positions.
    """
    
    def __init__(self, config: Optional[DynamicStopConfig] = None):
        self.config = config or DynamicStopConfig()
        # Create manager without tracker to avoid circular reference
        self.manager = DynamicStopManager(config, create_tracker=False)
        
        # Track position state
        self.positions: Dict[str, Dict] = {}
    
    def add_position(
        self,
        symbol: str,
        entry_price: float,
        side: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        **kwargs,
    ) -> None:
        """Add a new position to track.
        Accepts optional 'initial_stop' kwarg for compatibility.
        """
        if stop_loss is None:
            stop_loss = kwargs.get('initial_stop')
        self.positions[symbol] = {
            'entry_price': entry_price,
            'side': side,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'highest_price': entry_price if side == 'long' else None,
            'lowest_price': entry_price if side == 'short' else None,
            'bars_held': 0,
        }
    
    def update(
        self,
        symbol: str,
        current_price: float,
        df: Optional[pd.DataFrame] = None
    ) -> Dict:
        """
        Update position tracking.
        
        Args:
            symbol: Symbol to update
            current_price: Current market price
            df: Optional OHLCV data for recalculation
            
        Returns:
            Dict with updated levels and any exit signals
        """
        if symbol not in self.positions:
            return {}
        
        pos = self.positions[symbol]
        pos['bars_held'] += 1
        
        # Update highest/lowest
        if pos['side'] == 'long':
            if pos['highest_price'] is None or current_price > pos['highest_price']:
                pos['highest_price'] = current_price
        else:
            if pos['lowest_price'] is None or current_price < pos['lowest_price']:
                pos['lowest_price'] = current_price
        
        # Update trailing stop
        new_stop = self.manager.update_trailing_stop(
            current_price,
            pos['entry_price'],
            pos['stop_loss'],
            pos['side'],
            pos['highest_price'],
            pos['lowest_price']
        )
        
        # Time adjustment
        new_stop = self.manager.get_time_adjusted_stop(
            new_stop,
            pos['entry_price'],
            pos['bars_held'],
            pos['side']
        )
        
        pos['stop_loss'] = new_stop
        
        # Check exit conditions
        exit_signal = None
        
        if pos['side'] == 'long':
            if current_price <= pos['stop_loss']:
                exit_signal = 'stop_loss'
            elif current_price >= pos['take_profit']:
                exit_signal = 'take_profit'
        else:
            if current_price >= pos['stop_loss']:
                exit_signal = 'stop_loss'
            elif current_price <= pos['take_profit']:
                exit_signal = 'take_profit'
        
        if self.manager.should_exit_on_time(pos['bars_held']):
            exit_signal = 'time_exit'
        
        return {
            'stop_loss': pos['stop_loss'],
            'take_profit': pos['take_profit'],
            'bars_held': pos['bars_held'],
            'exit_signal': exit_signal
        }
    
    def remove_position(self, symbol: str) -> None:
        """Remove a position from tracking."""
        if symbol in self.positions:
            del self.positions[symbol]
