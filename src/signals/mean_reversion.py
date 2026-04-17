"""Mean reversion signals."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import BaseSignal


class MeanReversionSignals(BaseSignal):
    """
    Generates mean reversion trading signals.
    
    Includes:
    - RSI-based reversal
    - Bollinger Band deviation
    - Z-score from moving averages
    - Overnight gap reversal
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        self.rsi_period = config.get("rsi_period", 14)
        self.bb_period = config.get("bollinger_period", 20)
        self.bb_std = config.get("bollinger_std", 2.0)
    
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate all mean reversion signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            
        Returns:
            DataFrame with mean reversion signals
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # RSI reversal
        signals["rsi_reversal"] = self._rsi_reversal(ohlcv)
        signals["rsi_extreme"] = self._rsi_extreme(ohlcv)
        
        # Bollinger Band signals
        signals["bb_deviation"] = self._bb_deviation(ohlcv)
        signals["bb_reversal"] = self._bb_reversal(ohlcv)
        
        # Z-score from moving averages
        signals["ma_zscore_20"] = self._ma_zscore(ohlcv, 20)
        signals["ma_zscore_50"] = self._ma_zscore(ohlcv, 50)
        
        # Gap reversal
        signals["gap_reversal"] = self._gap_reversal(ohlcv)
        
        # VWAP deviation
        signals["vwap_deviation"] = self._vwap_deviation(ohlcv)
        
        # Consecutive moves reversal
        signals["consecutive_reversal"] = self._consecutive_reversal(ohlcv)
        
        # Composite mean reversion
        signals["mr_composite"] = self._composite_mr(signals)
        
        return signals
    
    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _rsi_reversal(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        RSI-based reversal signal.
        
        Signal is positive when RSI < 50 (expect up).
        Signal is negative when RSI > 50 (expect down).
        """
        rsi = self._calculate_rsi(ohlcv["close"], self.rsi_period)
        
        # Convert to reversal signal
        reversal = -(rsi - 50) / 50
        
        return reversal
    
    def _rsi_extreme(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        RSI extreme zones signal.
        
        Only generates signals at extremes (< 30 or > 70).
        """
        rsi = self._calculate_rsi(ohlcv["close"], self.rsi_period)
        
        signal = pd.Series(0, index=ohlcv.index)
        signal[rsi < 30] = (30 - rsi[rsi < 30]) / 30  # Oversold -> buy
        signal[rsi > 70] = -(rsi[rsi > 70] - 70) / 30  # Overbought -> sell
        
        return signal
    
    def _bb_deviation(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Bollinger Band deviation.
        
        Normalized position within bands.
        """
        ma = ohlcv["close"].rolling(self.bb_period).mean()
        std = ohlcv["close"].rolling(self.bb_period).std()
        
        deviation = (ohlcv["close"] - ma) / (self.bb_std * std + 1e-10)
        
        return deviation
    
    def _bb_reversal(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Bollinger Band reversal signal.
        
        Contrarian signal based on band position.
        """
        deviation = self._bb_deviation(ohlcv)
        
        # Invert for mean reversion
        return -np.tanh(deviation)
    
    def _ma_zscore(self, ohlcv: pd.DataFrame, period: int) -> pd.Series:
        """
        Z-score deviation from moving average.
        """
        ma = ohlcv["close"].rolling(period).mean()
        std = ohlcv["close"].rolling(period).std()
        
        zscore = (ohlcv["close"] - ma) / (std + 1e-10)
        
        # Invert for mean reversion signal
        return -self.normalize_signal(zscore, method="tanh")
    
    def _gap_reversal(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Gap reversal signal.
        
        Large gaps tend to partially reverse.
        """
        gap = (ohlcv["open"] - ohlcv["close"].shift(1)) / ohlcv["close"].shift(1)
        volatility = ohlcv["close"].pct_change().rolling(20).std()
        
        # Normalize by volatility
        normalized_gap = gap / (volatility + 1e-10)
        
        # Reversal signal (opposite to gap)
        reversal = -np.sign(normalized_gap) * np.minimum(np.abs(normalized_gap), 2)
        
        return self.normalize_signal(reversal, method="tanh")
    
    def _vwap_deviation(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        VWAP deviation signal.
        """
        typical_price = (ohlcv["high"] + ohlcv["low"] + ohlcv["close"]) / 3
        vwap = (typical_price * ohlcv["volume"]).rolling(20).sum() / ohlcv["volume"].rolling(20).sum()
        
        deviation = (ohlcv["close"] - vwap) / ohlcv["close"].rolling(20).std()
        
        # Invert for mean reversion
        return -self.normalize_signal(deviation, method="tanh")
    
    def _consecutive_reversal(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Consecutive up/down days reversal.
        
        After many consecutive moves in one direction, expect reversal.
        """
        returns = ohlcv["close"].pct_change()
        
        # Count consecutive up/down
        up = (returns > 0).astype(int)
        down = (returns < 0).astype(int)
        
        # Running count of consecutive moves
        consecutive_up = up.groupby((up != up.shift()).cumsum()).cumsum()
        consecutive_down = down.groupby((down != down.shift()).cumsum()).cumsum()
        
        # Reversal signal increases with consecutive count
        signal = pd.Series(0, index=ohlcv.index)
        signal -= consecutive_up / 10  # After many up days -> sell signal
        signal += consecutive_down / 10  # After many down days -> buy signal
        
        return self.normalize_signal(signal, method="tanh")
    
    def _composite_mr(self, signals: pd.DataFrame) -> pd.Series:
        """
        Combine mean reversion signals into composite.
        """
        mr_cols = [col for col in signals.columns if col != "mr_composite"]
        
        if not mr_cols:
            return pd.Series(0, index=signals.index)
        
        # Equal weight average
        composite = signals[mr_cols].mean(axis=1)
        
        return self.normalize_signal(composite, method="tanh")
    
    def get_signal_names(self) -> List[str]:
        return [
            "rsi_reversal", "rsi_extreme",
            "bb_deviation", "bb_reversal",
            "ma_zscore_20", "ma_zscore_50",
            "gap_reversal", "vwap_deviation",
            "consecutive_reversal", "mr_composite"
        ]
