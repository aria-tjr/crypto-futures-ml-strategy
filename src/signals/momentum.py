"""Momentum signals."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import BaseSignal


class MomentumSignals(BaseSignal):
    """
    Generates momentum-based trading signals.
    
    Includes:
    - Time-series momentum (TSMOM)
    - Cross-sectional momentum (XSMOM)
    - Moving average crossovers
    - Trend strength indicators
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # Default lookbacks (in periods)
        self.tsmom_lookbacks = config.get("tsmom_lookbacks", [15, 60, 240, 1440])
        self.xsmom_lookbacks = config.get("xsmom_lookbacks", [240, 1440, 10080])
        self.ema_fast = config.get("ema_fast", 12)
        self.ema_slow = config.get("ema_slow", 26)
    
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate all momentum signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            
        Returns:
            DataFrame with momentum signals
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # Time-series momentum
        for lookback in self.tsmom_lookbacks:
            if lookback <= len(ohlcv):
                signals[f"tsmom_{lookback}"] = self._tsmom(ohlcv, lookback)
        
        # Moving average crossover
        signals["mac"] = self._mac(ohlcv)
        signals["mac_normalized"] = self._mac_normalized(ohlcv)
        
        # Trend strength
        signals["trend_20"] = self._trend_strength(ohlcv, 20)
        signals["trend_50"] = self._trend_strength(ohlcv, 50)
        
        # Price momentum
        signals["price_momentum_5"] = self._price_momentum(ohlcv, 5)
        signals["price_momentum_20"] = self._price_momentum(ohlcv, 20)
        signals["price_momentum_60"] = self._price_momentum(ohlcv, 60)
        
        # Composite momentum signal
        signals["momentum_composite"] = self._composite_momentum(signals)
        
        return signals
    
    def _tsmom(self, ohlcv: pd.DataFrame, lookback: int) -> pd.Series:
        """
        Time-series momentum signal.
        
        TSMOM = cumulative_return / volatility
        """
        returns = np.log(ohlcv["close"] / ohlcv["close"].shift(1))
        
        # Cumulative return over lookback
        cum_return = np.log(ohlcv["close"] / ohlcv["close"].shift(lookback))
        
        # Volatility over lookback
        volatility = returns.rolling(lookback).std() * np.sqrt(lookback)
        
        # TSMOM signal
        tsmom = cum_return / (volatility + 1e-10)
        
        # Normalize with tanh
        return self.normalize_signal(tsmom, method="tanh")
    
    def _mac(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Moving average crossover signal.
        
        Returns: EMA_fast - EMA_slow
        """
        ema_fast = ohlcv["close"].ewm(span=self.ema_fast).mean()
        ema_slow = ohlcv["close"].ewm(span=self.ema_slow).mean()
        
        return ema_fast - ema_slow
    
    def _mac_normalized(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Normalized moving average crossover.
        
        Normalized by ATR.
        """
        mac = self._mac(ohlcv)
        
        # ATR for normalization
        high_low = ohlcv["high"] - ohlcv["low"]
        high_close = abs(ohlcv["high"] - ohlcv["close"].shift(1))
        low_close = abs(ohlcv["low"] - ohlcv["close"].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(self.ema_slow).mean()
        
        normalized = mac / (atr + 1e-10)
        return self.normalize_signal(normalized, method="tanh")
    
    def _trend_strength(self, ohlcv: pd.DataFrame, period: int) -> pd.Series:
        """
        Trend strength based on linear regression slope.
        
        Higher values indicate stronger trends.
        """
        def calc_slope(x):
            if len(x) < 2:
                return 0
            try:
                return np.polyfit(range(len(x)), x, 1)[0]
            except:
                return 0
        
        slopes = ohlcv["close"].rolling(period).apply(calc_slope)
        
        # Normalize by price level
        normalized = slopes / ohlcv["close"]
        
        return self.normalize_signal(normalized, method="zscore")
    
    def _price_momentum(self, ohlcv: pd.DataFrame, period: int) -> pd.Series:
        """
        Simple price momentum (return over period).
        """
        returns = ohlcv["close"].pct_change(period)
        volatility = ohlcv["close"].pct_change().rolling(period).std()
        
        # Risk-adjusted momentum
        risk_adj_mom = returns / (volatility * np.sqrt(period) + 1e-10)
        
        return self.normalize_signal(risk_adj_mom, method="tanh")
    
    def _composite_momentum(self, signals: pd.DataFrame) -> pd.Series:
        """
        Combine momentum signals into composite.
        """
        mom_cols = [col for col in signals.columns if "tsmom" in col or "momentum" in col]
        
        if not mom_cols:
            return pd.Series(0, index=signals.index)
        
        # Equal weight average
        composite = signals[mom_cols].mean(axis=1)
        
        return self.normalize_signal(composite, method="tanh")
    
    def calculate_xsmom(
        self,
        all_signals: Dict[str, pd.DataFrame],
        lookback: int = 1440
    ) -> Dict[str, pd.Series]:
        """
        Calculate cross-sectional momentum.
        
        Args:
            all_signals: Dictionary of symbol -> signals DataFrame
            lookback: Lookback period
            
        Returns:
            Dictionary of symbol -> XSMOM signal
        """
        # Extract momentum for each symbol
        momentum = {}
        for symbol, signals in all_signals.items():
            if f"tsmom_{lookback}" in signals.columns:
                momentum[symbol] = signals[f"tsmom_{lookback}"]
        
        if not momentum:
            return {}
        
        # Cross-sectional standardization
        return self.cross_sectional_zscore(momentum)
    
    def get_signal_names(self) -> List[str]:
        names = []
        for lb in self.tsmom_lookbacks:
            names.append(f"tsmom_{lb}")
        names.extend([
            "mac", "mac_normalized",
            "trend_20", "trend_50",
            "price_momentum_5", "price_momentum_20", "price_momentum_60",
            "momentum_composite"
        ])
        return names
