"""Funding rate signals."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import BaseSignal


class FundingSignals(BaseSignal):
    """
    Generates funding rate based trading signals.
    
    Includes:
    - Funding carry
    - Funding mean reversion
    - Funding momentum
    - Basis signals
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        self.funding_threshold = config.get("funding_threshold", 0.001)  # 0.1%
    
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        funding: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate all funding rate signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            funding: Funding rate DataFrame
            
        Returns:
            DataFrame with funding signals
        """
        signals = pd.DataFrame(index=ohlcv.index)
        
        if funding is None or funding.empty:
            # Return empty signals
            for name in self.get_signal_names():
                signals[name] = 0
            return signals
        
        # Align funding to OHLCV index
        funding_aligned = funding.reindex(ohlcv.index, method="ffill")
        
        if "funding_rate" not in funding_aligned.columns:
            for name in self.get_signal_names():
                signals[name] = 0
            return signals
        
        fr = funding_aligned["funding_rate"]
        
        # Funding carry signal
        signals["funding_carry"] = self._funding_carry(fr, ohlcv)
        
        # Funding mean reversion
        signals["funding_mr"] = self._funding_mean_reversion(fr)
        
        # Funding momentum
        signals["funding_momentum"] = self._funding_momentum(fr)
        
        # Funding extreme
        signals["funding_extreme"] = self._funding_extreme(fr)
        
        # Annualized funding
        signals["funding_annual"] = self._annualized_funding(fr)
        
        # Funding zscore
        signals["funding_zscore"] = self._funding_zscore(fr)
        
        # Composite
        signals["funding_composite"] = self._composite_funding(signals)
        
        return signals
    
    def _funding_carry(
        self,
        funding_rate: pd.Series,
        ohlcv: pd.DataFrame
    ) -> pd.Series:
        """
        Funding carry signal.
        
        Position opposite to funding rate to collect carry.
        Scaled by volatility.
        """
        # Annualized funding
        annual_funding = funding_rate * 3 * 365  # 3 funding periods per day
        
        # Volatility for scaling
        returns = ohlcv["close"].pct_change()
        annual_vol = returns.rolling(20).std() * np.sqrt(365 * 24 * 12)  # 5-min bars
        
        # Risk-adjusted carry
        carry = -annual_funding / (annual_vol + 1e-10)
        
        return self.normalize_signal(carry, method="tanh")
    
    def _funding_mean_reversion(self, funding_rate: pd.Series) -> pd.Series:
        """
        Funding rate mean reversion.
        
        Extreme funding rates tend to revert.
        """
        signal = -np.sign(funding_rate) * np.minimum(
            np.abs(funding_rate) / self.funding_threshold,
            1
        )
        
        return signal
    
    def _funding_momentum(self, funding_rate: pd.Series) -> pd.Series:
        """
        Funding rate momentum.
        
        Trend in funding rates indicates persistent sentiment.
        """
        fr_ma = funding_rate.rolling(7).mean()
        fr_std = funding_rate.rolling(30).std()
        
        momentum = (funding_rate - fr_ma) / (fr_std + 1e-10)
        
        # Negative because rising funding = more longs = contrarian short
        return -self.normalize_signal(momentum, method="tanh")
    
    def _funding_extreme(self, funding_rate: pd.Series) -> pd.Series:
        """
        Funding extreme indicator.
        
        Binary signal for extreme funding rates.
        """
        signal = pd.Series(0, index=funding_rate.index)
        
        # Extreme positive funding -> short signal
        signal[funding_rate > self.funding_threshold] = -1
        
        # Extreme negative funding -> long signal
        signal[funding_rate < -self.funding_threshold] = 1
        
        return signal
    
    def _annualized_funding(self, funding_rate: pd.Series) -> pd.Series:
        """
        Annualized funding rate.
        """
        return funding_rate * 3 * 365
    
    def _funding_zscore(self, funding_rate: pd.Series) -> pd.Series:
        """
        Z-score of funding rate.
        """
        mean = funding_rate.rolling(30).mean()
        std = funding_rate.rolling(30).std()
        
        zscore = (funding_rate - mean) / (std + 1e-10)
        
        # Contrarian signal
        return -self.normalize_signal(zscore, method="tanh")
    
    def _composite_funding(self, signals: pd.DataFrame) -> pd.Series:
        """
        Combine funding signals into composite.
        """
        funding_cols = [col for col in signals.columns 
                       if col not in ["funding_composite", "funding_annual"]]
        
        if not funding_cols:
            return pd.Series(0, index=signals.index)
        
        composite = signals[funding_cols].mean(axis=1)
        
        return self.normalize_signal(composite, method="tanh")
    
    def get_signal_names(self) -> List[str]:
        return [
            "funding_carry", "funding_mr", "funding_momentum",
            "funding_extreme", "funding_annual", "funding_zscore",
            "funding_composite"
        ]
