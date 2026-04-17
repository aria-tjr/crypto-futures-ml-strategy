"""
Advanced Position Sizing Strategies.

Includes:
- Kelly Criterion (optimal sizing)
- Fractional Kelly (conservative)
- Volatility-adjusted sizing
- Correlation-aware sizing
- Risk parity
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger


@dataclass
class PositionSizingConfig:
    """Configuration for position sizing."""
    # Kelly
    kelly_fraction: float = 0.25  # Quarter Kelly (conservative)
    max_kelly_size: float = 0.20  # Maximum 20% of capital
    
    # Risk-based
    base_risk_per_trade: float = 0.01  # 1% risk per trade
    max_risk_per_trade: float = 0.03  # Maximum 3% risk
    
    # Volatility adjustment
    target_volatility: float = 0.15  # 15% annualized target
    vol_lookback: int = 20
    
    # Correlation
    max_correlated_exposure: float = 0.30  # Maximum 30% in correlated assets
    correlation_threshold: float = 0.7  # Consider correlated if > 0.7
    
    # Limits
    min_position_size: float = 0.01  # 1% minimum
    max_position_size: float = 0.20  # 20% maximum


class KellyCriterion:
    """
    Kelly Criterion position sizing.
    
    Formula: f* = (p * b - q) / b
    
    Where:
    - f* = fraction of capital to bet
    - p = probability of winning
    - q = probability of losing (1 - p)
    - b = win/loss ratio
    """
    
    def __init__(self, config: Optional[PositionSizingConfig] = None):
        self.config = config or PositionSizingConfig()
    
    def calculate_kelly_fraction(
        self,
        win_prob: float,
        win_loss_ratio: float
    ) -> float:
        """
        Calculate optimal Kelly fraction.
        
        Args:
            win_prob: Probability of winning (0-1)
            win_loss_ratio: Average win / average loss
            
        Returns:
            Optimal fraction to bet
        """
        if win_prob <= 0 or win_prob >= 1 or win_loss_ratio <= 0:
            return 0
        
        q = 1 - win_prob
        
        # Kelly formula
        kelly_full = (win_prob * win_loss_ratio - q) / win_loss_ratio
        
        # Apply fraction (quarter/half Kelly)
        kelly_adjusted = kelly_full * self.config.kelly_fraction
        
        # Clip to limits
        kelly_adjusted = max(0, min(kelly_adjusted, self.config.max_kelly_size))
        
        return kelly_adjusted
    
    def calculate_from_confidence(
        self,
        confidence: float,
        avg_win: float = 0.04,
        avg_loss: float = 0.02
    ) -> float:
        """
        Calculate Kelly fraction from model confidence.
        
        Args:
            confidence: Model confidence (0.5-1.0)
            avg_win: Average winning trade return
            avg_loss: Average losing trade return
            
        Returns:
            Position size as fraction of capital
        """
        # Map confidence to win probability
        # Confidence 0.5 = 50% win, 1.0 = ~90% win (realistic ceiling)
        win_prob = 0.5 + (confidence - 0.5) * 0.8  # Scales 0.5-1.0 to 0.5-0.9
        
        win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 2.0
        
        return self.calculate_kelly_fraction(win_prob, win_loss_ratio)
    
    def calculate_from_history(
        self,
        trade_returns: List[float]
    ) -> float:
        """
        Calculate Kelly fraction from historical trades.
        
        Args:
            trade_returns: List of trade returns
            
        Returns:
            Optimal fraction based on history
        """
        if not trade_returns or len(trade_returns) < 10:
            return self.config.min_position_size
        
        returns = np.array(trade_returns)
        
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        
        if len(wins) == 0 or len(losses) == 0:
            return self.config.min_position_size
        
        win_prob = len(wins) / len(returns)
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))
        
        win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 2.0
        
        return self.calculate_kelly_fraction(win_prob, win_loss_ratio)


class VolatilityAdjustedSizing:
    """
    Volatility-adjusted position sizing.
    
    Reduces position size in high volatility, increases in low volatility.
    Target: Consistent risk-adjusted returns.
    """
    
    def __init__(self, config: Optional[PositionSizingConfig] = None):
        self.config = config or PositionSizingConfig()
    
    def calculate_size(
        self,
        df: pd.DataFrame,
        base_size: float,
        annualization_factor: float = 252  # For hourly: 252 * 24
    ) -> float:
        """
        Calculate volatility-adjusted position size.
        
        Args:
            df: OHLCV DataFrame
            base_size: Base position size
            annualization_factor: Factor to annualize volatility
            
        Returns:
            Adjusted position size
        """
        if len(df) < self.config.vol_lookback:
            return base_size
        
        returns = df['close'].pct_change().dropna()
        
        # Calculate annualized volatility
        recent_vol = returns.iloc[-self.config.vol_lookback:].std()
        annualized_vol = recent_vol * np.sqrt(annualization_factor)
        
        # Volatility scalar
        if annualized_vol > 0:
            vol_scalar = self.config.target_volatility / annualized_vol
        else:
            vol_scalar = 1.0
        
        # Clip scalar
        vol_scalar = np.clip(vol_scalar, 0.5, 2.0)
        
        # Adjusted size
        adjusted_size = base_size * vol_scalar
        
        # Apply limits
        adjusted_size = np.clip(
            adjusted_size,
            self.config.min_position_size,
            self.config.max_position_size
        )
        
        return adjusted_size
    
    def get_volatility_regime(self, df: pd.DataFrame) -> str:
        """Classify current volatility regime."""
        if len(df) < 100:
            return "normal"
        
        returns = df['close'].pct_change().dropna()
        
        recent_vol = returns.iloc[-20:].std()
        historical_vol = returns.iloc[-100:-20].std()
        
        vol_ratio = recent_vol / (historical_vol + 1e-10)
        
        if vol_ratio > 1.5:
            return "high"
        elif vol_ratio < 0.7:
            return "low"
        else:
            return "normal"


class CorrelationAwareSizing:
    """
    Correlation-aware position sizing.
    
    Reduces size when adding correlated positions to portfolio.
    """
    
    def __init__(self, config: Optional[PositionSizingConfig] = None):
        self.config = config or PositionSizingConfig()
    
    def calculate_adjustment(
        self,
        symbol: str,
        current_positions: Dict[str, float],
        correlation_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate position adjustment based on correlations.
        
        Args:
            symbol: Symbol to add
            current_positions: Dict of symbol -> position size
            correlation_matrix: Correlation matrix of symbols
            
        Returns:
            Adjustment multiplier (0-1)
        """
        if symbol not in correlation_matrix.columns:
            return 1.0
        
        if not current_positions:
            return 1.0
        
        # Calculate weighted average correlation to existing positions
        total_corr = 0
        total_weight = 0
        
        for pos_symbol, pos_size in current_positions.items():
            if pos_symbol in correlation_matrix.columns and pos_symbol != symbol:
                corr = abs(correlation_matrix.loc[symbol, pos_symbol])
                total_corr += corr * abs(pos_size)
                total_weight += abs(pos_size)
        
        if total_weight == 0:
            return 1.0
        
        avg_correlation = total_corr / total_weight
        
        # Reduce size if highly correlated
        if avg_correlation > self.config.correlation_threshold:
            adjustment = 1 - (avg_correlation - self.config.correlation_threshold) / (1 - self.config.correlation_threshold)
            adjustment = max(0.3, adjustment)  # At least 30%
        else:
            adjustment = 1.0
        
        return adjustment
    
    def get_max_additional_exposure(
        self,
        symbol: str,
        current_positions: Dict[str, float],
        correlation_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate maximum additional exposure allowed.
        
        Args:
            symbol: Symbol to add
            current_positions: Current portfolio positions
            correlation_matrix: Correlation matrix
            
        Returns:
            Maximum position size allowed
        """
        if symbol not in correlation_matrix.columns:
            return self.config.max_position_size
        
        # Calculate current correlated exposure
        correlated_exposure = 0
        
        for pos_symbol, pos_size in current_positions.items():
            if pos_symbol in correlation_matrix.columns and pos_symbol != symbol:
                corr = abs(correlation_matrix.loc[symbol, pos_symbol])
                if corr > self.config.correlation_threshold:
                    correlated_exposure += abs(pos_size) * corr
        
        # Maximum additional
        remaining = self.config.max_correlated_exposure - correlated_exposure
        remaining = max(0, remaining)
        
        return min(remaining, self.config.max_position_size)


class PositionSizer:
    """
    Combined position sizing with multiple strategies.
    """
    
    def __init__(self, config: Optional[PositionSizingConfig] = None):
        self.config = config or PositionSizingConfig()
        
        self.kelly = KellyCriterion(config)
        self.volatility = VolatilityAdjustedSizing(config)
        self.correlation = CorrelationAwareSizing(config)
    
    def calculate_position_size(
        self,
        confidence: float,
        df: pd.DataFrame,
        current_positions: Optional[Dict[str, float]] = None,
        correlation_matrix: Optional[pd.DataFrame] = None,
        symbol: Optional[str] = None,
        method: str = "combined"
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate optimal position size.
        
        Args:
            confidence: Model confidence (0.5-1.0)
            df: OHLCV DataFrame for volatility
            current_positions: Current portfolio positions
            correlation_matrix: Symbol correlation matrix
            symbol: Current symbol
            method: "kelly", "volatility", "combined"
            
        Returns:
            Tuple of (position_size, breakdown_dict)
        """
        breakdown = {}
        
        # Kelly-based size
        kelly_size = self.kelly.calculate_from_confidence(confidence)
        breakdown['kelly_raw'] = kelly_size
        
        if method == "kelly":
            return kelly_size, breakdown
        
        # Volatility adjustment
        vol_adjusted = self.volatility.calculate_size(df, kelly_size)
        breakdown['vol_adjusted'] = vol_adjusted
        
        if method == "volatility":
            return vol_adjusted, breakdown
        
        # Correlation adjustment
        if current_positions and correlation_matrix is not None and symbol:
            corr_multiplier = self.correlation.calculate_adjustment(
                symbol, current_positions, correlation_matrix
            )
            max_exposure = self.correlation.get_max_additional_exposure(
                symbol, current_positions, correlation_matrix
            )
            
            breakdown['corr_multiplier'] = corr_multiplier
            breakdown['max_corr_exposure'] = max_exposure
            
            final_size = vol_adjusted * corr_multiplier
            final_size = min(final_size, max_exposure)
        else:
            final_size = vol_adjusted
        
        # Apply final limits
        final_size = np.clip(
            final_size,
            self.config.min_position_size,
            self.config.max_position_size
        )
        
        breakdown['final_size'] = final_size
        
        return final_size, breakdown
    
    def calculate_risk_based_size(
        self,
        entry_price: float,
        stop_loss_price: float,
        account_equity: float,
        risk_percent: Optional[float] = None
    ) -> float:
        """
        Calculate position size based on risk.
        
        Args:
            entry_price: Entry price
            stop_loss_price: Stop loss price
            account_equity: Total account equity
            risk_percent: Risk percentage (default from config)
            
        Returns:
            Position size in base currency
        """
        if risk_percent is None:
            risk_percent = self.config.base_risk_per_trade
        
        # Risk amount
        risk_amount = account_equity * risk_percent
        
        # Price distance to stop
        price_diff = abs(entry_price - stop_loss_price)
        
        if price_diff == 0:
            return 0
        
        # Position size
        position_size = risk_amount / price_diff
        
        # As fraction of equity
        position_pct = (position_size * entry_price) / account_equity
        
        # Apply limits
        position_pct = np.clip(
            position_pct,
            self.config.min_position_size,
            self.config.max_position_size
        )
        
        return position_pct
