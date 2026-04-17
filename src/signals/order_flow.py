"""Order flow signals."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import BaseSignal


class OrderFlowSignals(BaseSignal):
    """
    Generates order flow based trading signals.
    
    Includes:
    - Volume imbalance
    - Volume-price divergence
    - Liquidation cascade signals
    - Open interest divergence
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        self.voi_lookbacks = config.get("voi_lookbacks", [5, 15, 60])
    
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate all order flow signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            **kwargs: May include 'liquidations', 'open_interest'
            
        Returns:
            DataFrame with order flow signals
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # Volume imbalance (approximated from OHLCV)
        for lb in self.voi_lookbacks:
            signals[f"volume_imbalance_{lb}"] = self._volume_imbalance(ohlcv, lb)
        
        # Volume-price divergence
        signals["volume_price_div"] = self._volume_price_divergence(ohlcv)
        
        # Volume trend
        signals["volume_trend"] = self._volume_trend(ohlcv)
        
        # Volume spike
        signals["volume_spike"] = self._volume_spike(ohlcv)
        
        # Up/down volume ratio
        signals["up_down_volume"] = self._up_down_volume_ratio(ohlcv)
        
        # Money flow
        signals["money_flow"] = self._money_flow(ohlcv)
        
        # Accumulation/Distribution
        signals["acc_dist"] = self._accumulation_distribution(ohlcv)
        
        # OBV trend
        signals["obv_trend"] = self._obv_trend(ohlcv)
        
        # Liquidation signals if available
        if "liquidations" in kwargs and kwargs["liquidations"] is not None:
            liq_signals = self._liquidation_signals(ohlcv, kwargs["liquidations"])
            signals = signals.join(liq_signals)
        
        # Open interest signals if available
        if "open_interest" in kwargs and kwargs["open_interest"] is not None:
            oi_signals = self._open_interest_signals(ohlcv, kwargs["open_interest"])
            signals = signals.join(oi_signals)
        
        # Composite
        signals["order_flow_composite"] = self._composite_order_flow(signals)
        
        return signals
    
    def _estimate_buy_volume(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Estimate buy volume from OHLCV data.
        
        Uses close position within high-low range as proxy.
        """
        high_low_range = ohlcv["high"] - ohlcv["low"]
        close_position = (ohlcv["close"] - ohlcv["low"]) / (high_low_range + 1e-10)
        
        buy_volume = ohlcv["volume"] * close_position
        return buy_volume
    
    def _volume_imbalance(self, ohlcv: pd.DataFrame, lookback: int) -> pd.Series:
        """
        Volume-weighted order imbalance.
        
        Estimates buy vs sell pressure.
        """
        buy_volume = self._estimate_buy_volume(ohlcv)
        sell_volume = ohlcv["volume"] - buy_volume
        
        buy_sum = buy_volume.rolling(lookback).sum()
        sell_sum = sell_volume.rolling(lookback).sum()
        
        imbalance = (buy_sum - sell_sum) / (buy_sum + sell_sum + 1e-10)
        
        return imbalance
    
    def _volume_price_divergence(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volume-price divergence signal.
        
        Divergence between price trend and volume trend.
        """
        price_trend = ohlcv["close"].pct_change(20)
        volume_trend = ohlcv["volume"].pct_change(20)
        
        # Divergence when trends don't match
        divergence = np.sign(price_trend) != np.sign(volume_trend)
        
        # Signal strength based on magnitude
        signal = -np.sign(price_trend) * divergence.astype(float)
        signal *= np.abs(price_trend) / (np.abs(price_trend).rolling(50).mean() + 1e-10)
        
        return self.normalize_signal(signal, method="tanh")
    
    def _volume_trend(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volume trend indicator.
        """
        volume_ma_short = ohlcv["volume"].rolling(5).mean()
        volume_ma_long = ohlcv["volume"].rolling(20).mean()
        
        trend = (volume_ma_short / volume_ma_long) - 1
        
        return self.normalize_signal(trend, method="tanh")
    
    def _volume_spike(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Volume spike detection.
        
        High values indicate unusual volume.
        """
        volume_ma = ohlcv["volume"].rolling(20).mean()
        volume_std = ohlcv["volume"].rolling(20).std()
        
        zscore = (ohlcv["volume"] - volume_ma) / (volume_std + 1e-10)
        
        return zscore
    
    def _up_down_volume_ratio(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Ratio of up volume to down volume.
        """
        returns = ohlcv["close"].pct_change()
        
        up_volume = ohlcv["volume"].where(returns > 0, 0)
        down_volume = ohlcv["volume"].where(returns < 0, 0)
        
        up_sum = up_volume.rolling(20).sum()
        down_sum = down_volume.rolling(20).sum()
        
        ratio = up_sum / (down_sum + 1e-10)
        
        # Log transform and normalize
        log_ratio = np.log(ratio + 1e-10)
        return self.normalize_signal(log_ratio, method="tanh")
    
    def _money_flow(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Money Flow Index.
        """
        typical_price = (ohlcv["high"] + ohlcv["low"] + ohlcv["close"]) / 3
        money_flow = typical_price * ohlcv["volume"]
        
        returns = typical_price.diff()
        
        positive_flow = money_flow.where(returns > 0, 0)
        negative_flow = money_flow.where(returns < 0, 0)
        
        positive_sum = positive_flow.rolling(14).sum()
        negative_sum = negative_flow.rolling(14).sum()
        
        mfi = 100 - (100 / (1 + positive_sum / (negative_sum + 1e-10)))
        
        # Normalize to [-1, 1]
        return (mfi - 50) / 50
    
    def _accumulation_distribution(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        Accumulation/Distribution Line trend.
        """
        clv = ((ohlcv["close"] - ohlcv["low"]) - (ohlcv["high"] - ohlcv["close"])) / \
              (ohlcv["high"] - ohlcv["low"] + 1e-10)
        
        ad = (clv * ohlcv["volume"]).cumsum()
        
        # Return trend of A/D line
        ad_ma = ad.rolling(20).mean()
        trend = (ad - ad_ma) / (ad.rolling(20).std() + 1e-10)
        
        return self.normalize_signal(trend, method="tanh")
    
    def _obv_trend(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        On-Balance Volume trend.
        """
        returns = ohlcv["close"].diff()
        
        obv = (np.sign(returns) * ohlcv["volume"]).cumsum()
        
        # Return trend
        obv_ma = obv.rolling(20).mean()
        trend = (obv - obv_ma) / (obv.rolling(20).std() + 1e-10)
        
        return self.normalize_signal(trend, method="tanh")
    
    def _liquidation_signals(
        self,
        ohlcv: pd.DataFrame,
        liquidations: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Signals from liquidation data.
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # Align liquidation data
        liq = liquidations.reindex(ohlcv.index, method="ffill")
        
        if "long_liq" in liq.columns and "short_liq" in liq.columns:
            total_liq = liq["long_liq"] + liq["short_liq"]
            net_liq = liq["long_liq"] - liq["short_liq"]
            
            # Liquidation imbalance (contrarian)
            signals["liq_imbalance"] = -np.sign(net_liq) * np.minimum(
                total_liq / total_liq.rolling(30).mean(), 2
            )
            
            # Liquidation spike
            signals["liq_spike"] = total_liq / (total_liq.rolling(30).mean() + 1e-10) - 1
        
        return signals
    
    def _open_interest_signals(
        self,
        ohlcv: pd.DataFrame,
        open_interest: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Signals from open interest data.
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        # Align OI data
        oi = open_interest.reindex(ohlcv.index, method="ffill")
        
        if "open_interest" in oi.columns:
            oi_change = oi["open_interest"].pct_change()
            price_change = ohlcv["close"].pct_change()
            
            # OI divergence
            signals["oi_divergence"] = np.sign(price_change) * oi_change
            signals["oi_divergence"] = self.normalize_signal(signals["oi_divergence"], method="tanh")
            
            # OI trend
            signals["oi_trend"] = oi_change.rolling(20).mean()
            signals["oi_trend"] = self.normalize_signal(signals["oi_trend"], method="tanh")
        
        return signals
    
    def _composite_order_flow(self, signals: pd.DataFrame) -> pd.Series:
        """
        Combine order flow signals into composite.
        """
        # Exclude composite from averaging
        of_cols = [col for col in signals.columns if col != "order_flow_composite"]
        
        if not of_cols:
            return pd.Series(0, index=signals.index)
        
        composite = signals[of_cols].mean(axis=1)
        
        return self.normalize_signal(composite, method="tanh")
    
    def get_signal_names(self) -> List[str]:
        names = []
        for lb in self.voi_lookbacks:
            names.append(f"volume_imbalance_{lb}")
        names.extend([
            "volume_price_div", "volume_trend", "volume_spike",
            "up_down_volume", "money_flow", "acc_dist", "obv_trend",
            "order_flow_composite"
        ])
        return names
