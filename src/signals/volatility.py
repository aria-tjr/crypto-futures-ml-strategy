"""Volatility signals."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import BaseSignal


class VolatilitySignals(BaseSignal):
    """
    Generates volatility-based trading signals.
    
    Includes:
    - Volatility breakout
    - Volatility compression
    - ATR trend
    - Volatility regime indicators
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        self.atr_period = config.get("atr_period", 14)
        self.vol_short = config.get("vol_short", 5)
        self.vol_long = config.get("vol_long", 20)
        self.breakout_threshold = config.get("breakout_threshold", 1.5)
    
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate all volatility signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            
        Returns:
            DataFrame with volatility signals
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # Volatility ratio
        signals["vol_ratio"] = self._volatility_ratio(ohlcv)
        
        # Volatility breakout
        signals["vol_breakout"] = self._volatility_breakout(ohlcv)
        
        # Volatility compression
        signals["vol_compression"] = self._volatility_compression(ohlcv)
        
        # ATR trend
        signals["atr_trend"] = self._atr_trend(ohlcv)
        
        # Bollinger Band width
        signals["bb_width"] = self._bb_width(ohlcv)
        signals["bb_width_percentile"] = self._bb_width_percentile(ohlcv)
        
        # Volatility regime
        signals["vol_regime"] = self._volatility_regime(ohlcv)
        
        # Range expansion
        signals["range_expansion"] = self._range_expansion(ohlcv)
        
        return signals
    
    def _calculate_atr(self, ohlcv: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Average True Range."""
        high_low = ohlcv["high"] - ohlcv["low"]
        high_close = abs(ohlcv["high"] - ohlcv["close"].shift(1))
        low_close = abs(ohlcv["low"] - ohlcv["close"].shift(1))
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(period).mean()
        
        return atr
    
    def _volatility_ratio(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Ratio of short-term to long-term volatility.
        
        > 1 indicates increasing volatility
        < 1 indicates decreasing volatility
        """
        returns = ohlcv["close"].pct_change()
        
        vol_short = returns.rolling(self.vol_short).std()
        vol_long = returns.rolling(self.vol_long).std()
        
        ratio = vol_short / (vol_long + 1e-10)
        
        return ratio
    
    def _volatility_breakout(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volatility breakout signal.
        
        Signals when volatility expands significantly with directional move.
        """
        vol_ratio = self._volatility_ratio(ohlcv)
        returns_short = ohlcv["close"].pct_change(self.vol_short)
        
        # Breakout occurs when vol ratio exceeds threshold
        is_breakout = vol_ratio > self.breakout_threshold
        
        # Direction of breakout
        signal = np.where(
            is_breakout,
            np.sign(returns_short) * np.minimum(vol_ratio - 1, 1),
            0
        )
        
        return pd.Series(signal, index=ohlcv.index)
    
    def _volatility_compression(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volatility compression indicator.
        
        High values indicate low volatility (potential breakout setup).
        """
        vol_ratio = self._volatility_ratio(ohlcv)
        
        # Compression is inverse of volatility ratio
        compression = 1 - np.minimum(vol_ratio, 1)
        
        return compression
    
    def _atr_trend(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        ATR trend signal.
        
        Rising ATR with price trend indicates strong momentum.
        """
        atr = self._calculate_atr(ohlcv, self.atr_period)
        atr_change = atr.pct_change(10)
        
        returns = ohlcv["close"].pct_change(10)
        
        # Signal is positive when ATR rising with price direction
        signal = np.sign(returns) * np.tanh(atr_change)
        
        return pd.Series(signal, index=ohlcv.index)
    
    def _bb_width(self, ohlcv: pd.DataFrame, period: int = 20) -> pd.Series:
        """
        Bollinger Band width.
        
        Measures volatility relative to price.
        """
        ma = ohlcv["close"].rolling(period).mean()
        std = ohlcv["close"].rolling(period).std()
        
        width = (2 * std) / ma
        
        return width
    
    def _bb_width_percentile(self, ohlcv: pd.DataFrame, period: int = 20) -> pd.Series:
        """
        Bollinger Band width percentile.
        
        Current width relative to historical range.
        """
        width = self._bb_width(ohlcv, period)
        
        # Rolling percentile
        percentile = width.rolling(100).apply(
            lambda x: (x.iloc[-1] <= x).mean() if len(x) > 0 else 0.5
        )
        
        return percentile
    
    def _volatility_regime(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volatility regime indicator.
        
        0 = low volatility
        1 = normal volatility
        2 = high volatility
        """
        returns = ohlcv["close"].pct_change()
        current_vol = returns.rolling(20).std()
        long_vol = returns.rolling(100).std()
        
        vol_ratio = current_vol / (long_vol + 1e-10)
        
        regime = pd.Series(1, index=ohlcv.index)  # Normal
        regime[vol_ratio < 0.7] = 0  # Low
        regime[vol_ratio > 1.5] = 2  # High
        
        return regime
    
    def _range_expansion(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Range expansion signal.
        
        Current range vs average range.
        """
        current_range = (ohlcv["high"] - ohlcv["low"]) / ohlcv["close"]
        avg_range = current_range.rolling(20).mean()
        
        expansion = current_range / (avg_range + 1e-10) - 1
        
        return self.normalize_signal(expansion, method="tanh")
    
    def get_signal_names(self) -> List[str]:
        return [
            "vol_ratio", "vol_breakout", "vol_compression",
            "atr_trend", "bb_width", "bb_width_percentile",
            "vol_regime", "range_expansion"
        ]
