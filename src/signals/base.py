"""Base signal class."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class BaseSignal(ABC):
    """Abstract base class for all signal generators."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize signal generator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
    
    @abstractmethod
    def calculate(
        self,
        ohlcv: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Calculate signals.
        
        Args:
            ohlcv: OHLCV DataFrame
            **kwargs: Additional data (funding, order book, etc.)
            
        Returns:
            DataFrame with signal columns
        """
        pass
    
    @staticmethod
    def normalize_signal(
        signal: pd.Series,
        method: str = "tanh",
        clip: float = 3.0
    ) -> pd.Series:
        """
        Normalize signal to [-1, 1] range.
        
        Args:
            signal: Raw signal series
            method: Normalization method (tanh, zscore, rank)
            clip: Clipping threshold for zscore
            
        Returns:
            Normalized signal
        """
        if method == "tanh":
            return np.tanh(signal / 2)
        elif method == "zscore":
            mean = signal.rolling(60, min_periods=20).mean()
            std = signal.rolling(60, min_periods=20).std()
            zscore = (signal - mean) / (std + 1e-10)
            return zscore.clip(-clip, clip) / clip
        elif method == "rank":
            return signal.rank(pct=True) * 2 - 1
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    @staticmethod
    def cross_sectional_zscore(
        signals: Dict[str, pd.Series]
    ) -> Dict[str, pd.Series]:
        """
        Cross-sectionally standardize signals.
        
        Args:
            signals: Dictionary of symbol -> signal series
            
        Returns:
            Dictionary of standardized signals
        """
        # Stack all signals
        combined = pd.DataFrame(signals)
        
        # Calculate cross-sectional mean and std
        cs_mean = combined.mean(axis=1)
        cs_std = combined.std(axis=1)
        
        # Standardize
        result = {}
        for symbol in signals:
            result[symbol] = (combined[symbol] - cs_mean) / (cs_std + 1e-10)
        
        return result
    
    @staticmethod
    def cross_sectional_rank(
        signals: Dict[str, pd.Series]
    ) -> Dict[str, pd.Series]:
        """
        Cross-sectionally rank signals.
        
        Args:
            signals: Dictionary of symbol -> signal series
            
        Returns:
            Dictionary of ranked signals [0, 1]
        """
        combined = pd.DataFrame(signals)
        ranked = combined.rank(axis=1, pct=True)
        
        return {symbol: ranked[symbol] for symbol in signals}
    
    def get_signal_names(self) -> List[str]:
        """Get list of signal names produced by this generator."""
        return []
