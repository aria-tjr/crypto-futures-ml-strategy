"""Risk management module."""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from loguru import logger


class RiskAction(Enum):
    """Risk management actions."""
    NONE = "none"
    REDUCE_LEVERAGE = "reduce_leverage"
    REDUCE_POSITION = "reduce_position"
    CLOSE_POSITION = "close_position"
    HALT_TRADING = "halt_trading"


@dataclass
class RiskAlert:
    """Risk alert information."""
    level: str  # "warning", "critical"
    action: RiskAction
    message: str
    symbol: Optional[str] = None
    value: Optional[float] = None


class RiskManager:
    """
    Portfolio and position risk management.
    
    Implements:
    - Stop-loss rules
    - Drawdown controls
    - VaR limits
    - Leverage management
    - Position sizing
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize risk manager.
        
        Args:
            config: Configuration dictionary
        """
        config = config or {}
        
        # Drawdown limits
        self.max_drawdown = config.get("max_drawdown", 0.20)
        self.drawdown_reduce_25 = config.get("drawdown_reduce_25", 0.05)
        self.drawdown_reduce_50 = config.get("drawdown_reduce_50", 0.10)
        self.drawdown_halt = config.get("drawdown_halt", 0.15)
        
        # VaR limits
        self.daily_var_limit = config.get("daily_var_limit", 0.05)
        self.weekly_var_limit = config.get("weekly_var_limit", 0.10)
        
        # Stop-loss settings
        self.stop_loss_atr_mult = config.get("stop_loss_atr_mult", 2.0)
        self.stop_loss_min = config.get("stop_loss_min", 0.02)
        self.stop_loss_max = config.get("stop_loss_max", 0.10)
        self.trailing_stop = config.get("trailing_stop", 0.03)
        self.trailing_activation = config.get("trailing_activation", 0.015)
        
        # Leverage settings
        self.max_leverage = config.get("max_leverage", 3.0)
        self.liquidation_buffer = config.get("liquidation_buffer", 0.25)
        
        # Holding period
        self.max_holding_hours = config.get("max_holding_hours", 48)
        
        # Correlation-aware limits
        self.max_correlation_exposure = config.get("max_correlation_exposure", 0.60)
        self.kelly_fraction = config.get("kelly_fraction", 0.25)
        self.drawdown_reduction_start = config.get("drawdown_reduction_start", 0.08)
        self.drawdown_reduction_full = config.get("drawdown_reduction_full", 0.12)
        
        # State tracking
        self.high_water_mark = 0.0
        self.position_entries: Dict[str, Dict] = {}
        self.alerts: List[RiskAlert] = []
        self.correlation_matrix: Optional[pd.DataFrame] = None
    
    def check_portfolio_risk(
        self,
        portfolio_value: float,
        weights: Dict[str, float],
        covariance: pd.DataFrame,
        current_pnl: float = 0
    ) -> List[RiskAlert]:
        """
        Check portfolio-level risk metrics.
        
        Args:
            portfolio_value: Current portfolio value
            weights: Current position weights
            covariance: Covariance matrix
            current_pnl: Current session PnL
            
        Returns:
            List of risk alerts
        """
        self.alerts = []
        
        # Update high water mark
        if portfolio_value > self.high_water_mark:
            self.high_water_mark = portfolio_value
        
        # Check drawdown
        self._check_drawdown(portfolio_value)
        
        # Check VaR
        self._check_var(weights, covariance)
        
        # Check leverage
        self._check_leverage(weights)
        
        return self.alerts
    
    def _check_drawdown(self, portfolio_value: float) -> None:
        """Check drawdown levels."""
        if self.high_water_mark <= 0:
            return
        
        drawdown = (self.high_water_mark - portfolio_value) / self.high_water_mark
        
        if drawdown >= self.drawdown_halt:
            self.alerts.append(RiskAlert(
                level="critical",
                action=RiskAction.HALT_TRADING,
                message=f"Drawdown {drawdown:.1%} exceeds halt threshold",
                value=drawdown
            ))
        elif drawdown >= self.drawdown_reduce_50:
            self.alerts.append(RiskAlert(
                level="critical",
                action=RiskAction.REDUCE_LEVERAGE,
                message=f"Drawdown {drawdown:.1%} - reduce leverage by 50%",
                value=drawdown
            ))
        elif drawdown >= self.drawdown_reduce_25:
            self.alerts.append(RiskAlert(
                level="warning",
                action=RiskAction.REDUCE_LEVERAGE,
                message=f"Drawdown {drawdown:.1%} - reduce leverage by 25%",
                value=drawdown
            ))
    
    def _check_var(
        self,
        weights: Dict[str, float],
        covariance: pd.DataFrame
    ) -> None:
        """Check Value at Risk."""
        symbols = [s for s in weights.keys() if s in covariance.index]
        
        if not symbols:
            return
        
        w = np.array([weights[s] for s in symbols])
        cov = covariance.loc[symbols, symbols].values
        
        # Portfolio volatility (daily)
        portfolio_vol = np.sqrt(w @ cov @ w)
        
        # VaR 95%
        var_95 = 1.645 * portfolio_vol
        
        if var_95 > self.daily_var_limit:
            self.alerts.append(RiskAlert(
                level="warning",
                action=RiskAction.REDUCE_LEVERAGE,
                message=f"Daily VaR {var_95:.1%} exceeds limit {self.daily_var_limit:.1%}",
                value=var_95
            ))
    
    def _check_leverage(self, weights: Dict[str, float]) -> None:
        """Check leverage levels."""
        gross_exposure = sum(abs(w) for w in weights.values())
        
        if gross_exposure > self.max_leverage:
            self.alerts.append(RiskAlert(
                level="warning",
                action=RiskAction.REDUCE_LEVERAGE,
                message=f"Gross leverage {gross_exposure:.1f}x exceeds limit {self.max_leverage:.1f}x",
                value=gross_exposure
            ))
    
    def check_position_risk(
        self,
        symbol: str,
        entry_price: float,
        current_price: float,
        position_size: float,
        entry_time: pd.Timestamp,
        current_time: pd.Timestamp,
        atr: Optional[float] = None
    ) -> List[RiskAlert]:
        """
        Check position-level risk.
        
        Args:
            symbol: Position symbol
            entry_price: Entry price
            current_price: Current price
            position_size: Position size (positive = long, negative = short)
            entry_time: Entry timestamp
            current_time: Current timestamp
            atr: Average True Range (optional)
            
        Returns:
            List of risk alerts
        """
        alerts = []
        
        # Calculate P&L percentage
        if position_size > 0:  # Long
            pnl_pct = (current_price - entry_price) / entry_price
        else:  # Short
            pnl_pct = (entry_price - current_price) / entry_price
        
        # Calculate stop-loss level
        stop_loss = self._calculate_stop_loss(atr, entry_price)
        
        # Check stop-loss
        if pnl_pct < -stop_loss:
            alerts.append(RiskAlert(
                level="critical",
                action=RiskAction.CLOSE_POSITION,
                message=f"Stop-loss triggered: {pnl_pct:.1%} loss",
                symbol=symbol,
                value=pnl_pct
            ))
        
        # Check holding period
        holding_hours = (current_time - entry_time).total_seconds() / 3600
        if holding_hours > self.max_holding_hours:
            alerts.append(RiskAlert(
                level="warning",
                action=RiskAction.REDUCE_POSITION,
                message=f"Max holding period exceeded: {holding_hours:.1f}h",
                symbol=symbol,
                value=holding_hours
            ))
        
        # Update position tracking
        self.position_entries[symbol] = {
            "entry_price": entry_price,
            "entry_time": entry_time,
            "high_price": max(
                self.position_entries.get(symbol, {}).get("high_price", current_price),
                current_price
            ) if position_size > 0 else entry_price,
            "low_price": min(
                self.position_entries.get(symbol, {}).get("low_price", current_price),
                current_price
            ) if position_size < 0 else entry_price
        }
        
        # Check trailing stop
        trailing_alert = self._check_trailing_stop(
            symbol, current_price, position_size
        )
        if trailing_alert:
            alerts.append(trailing_alert)
        
        return alerts
    
    def _calculate_stop_loss(
        self,
        atr: Optional[float],
        entry_price: float
    ) -> float:
        """Calculate stop-loss percentage."""
        if atr is not None:
            # ATR-based stop
            atr_pct = atr / entry_price
            stop = self.stop_loss_atr_mult * atr_pct
        else:
            # Default to middle of range
            stop = (self.stop_loss_min + self.stop_loss_max) / 2
        
        # Clip to limits
        return np.clip(stop, self.stop_loss_min, self.stop_loss_max)
    
    def _check_trailing_stop(
        self,
        symbol: str,
        current_price: float,
        position_size: float
    ) -> Optional[RiskAlert]:
        """Check trailing stop-loss."""
        if symbol not in self.position_entries:
            return None
        
        entry = self.position_entries[symbol]
        
        if position_size > 0:  # Long
            high_price = entry.get("high_price", current_price)
            trail_price = high_price * (1 - self.trailing_stop)
            
            if current_price < trail_price:
                return RiskAlert(
                    level="warning",
                    action=RiskAction.CLOSE_POSITION,
                    message=f"Trailing stop triggered at {current_price:.2f}",
                    symbol=symbol,
                    value=current_price
                )
        else:  # Short
            low_price = entry.get("low_price", current_price)
            trail_price = low_price * (1 + self.trailing_stop)
            
            if current_price > trail_price:
                return RiskAlert(
                    level="warning",
                    action=RiskAction.CLOSE_POSITION,
                    message=f"Trailing stop triggered at {current_price:.2f}",
                    symbol=symbol,
                    value=current_price
                )
        
        return None
    
    def calculate_position_size(
        self,
        portfolio_value: float,
        target_weight: float,
        price: float,
        volatility: float,
        regime: str = "normal"
    ) -> float:
        """
        Calculate position size with risk adjustments.
        
        Args:
            portfolio_value: Total portfolio value
            target_weight: Target position weight
            price: Asset price
            volatility: Asset volatility
            regime: Market regime
            
        Returns:
            Position size in units
        """
        # Regime-based leverage adjustment
        regime_multipliers = {
            "trending": 1.0,
            "mean_reverting": 0.9,
            "high_volatility": 0.5,
            "low_volatility": 0.8
        }
        
        regime_mult = regime_multipliers.get(regime, 1.0)
        
        # Volatility scaling (target 1% daily vol per unit of weight)
        target_vol = 0.01
        vol_scale = target_vol / (volatility + 1e-10)
        vol_scale = np.clip(vol_scale, 0.5, 2.0)
        
        # Adjusted weight
        adjusted_weight = target_weight * regime_mult * vol_scale
        
        # Position value
        position_value = portfolio_value * adjusted_weight
        
        # Convert to units
        position_size = position_value / price
        
        return position_size
    
    def get_leverage_multiplier(
        self,
        current_drawdown: float,
        regime: str = "normal"
    ) -> float:
        """
        Get leverage multiplier based on risk state.
        
        Args:
            current_drawdown: Current drawdown percentage
            regime: Market regime
            
        Returns:
            Leverage multiplier [0, 1]
        """
        # Drawdown-based scaling
        if current_drawdown >= self.drawdown_halt:
            dd_mult = 0.0
        elif current_drawdown >= self.drawdown_reduce_50:
            dd_mult = 0.5
        elif current_drawdown >= self.drawdown_reduce_25:
            dd_mult = 0.75
        else:
            dd_mult = 1.0
        
        # Regime-based scaling
        regime_mults = {
            "trending": 1.0,
            "mean_reverting": 0.85,
            "high_volatility": 0.5,
            "low_volatility": 0.7
        }
        regime_mult = regime_mults.get(regime, 1.0)
        
        return dd_mult * regime_mult
    
    def reset(self) -> None:
        """Reset risk manager state."""
        self.high_water_mark = 0.0
        self.position_entries = {}
        self.alerts = []
        self.correlation_matrix = None
    
    def update_correlation_matrix(self, covariance: pd.DataFrame) -> None:
        """Update correlation matrix from covariance."""
        # Convert covariance to correlation
        std = np.sqrt(np.diag(covariance.values))
        std_matrix = np.outer(std, std)
        std_matrix[std_matrix == 0] = 1  # Avoid division by zero
        self.correlation_matrix = pd.DataFrame(
            covariance.values / std_matrix,
            index=covariance.index,
            columns=covariance.columns
        )
    
    def check_correlation_exposure(
        self,
        weights: Dict[str, float],
        covariance: pd.DataFrame
    ) -> List[RiskAlert]:
        """
        Check for excessive correlated exposure.
        
        Identifies when positions are too correlated, reducing diversification.
        """
        alerts = []
        
        # Update correlation matrix
        self.update_correlation_matrix(covariance)
        
        if self.correlation_matrix is None:
            return alerts
        
        # Calculate weighted correlation exposure
        symbols = [s for s in weights.keys() if s in self.correlation_matrix.index]
        
        if len(symbols) < 2:
            return alerts
        
        # Pairwise correlation-weighted exposure
        total_corr_exposure = 0
        for i, s1 in enumerate(symbols):
            for s2 in symbols[i+1:]:
                if s1 in self.correlation_matrix.index and s2 in self.correlation_matrix.columns:
                    corr = abs(self.correlation_matrix.loc[s1, s2])
                    weight_product = abs(weights[s1]) * abs(weights[s2])
                    total_corr_exposure += corr * weight_product
        
        # Normalize by total weight
        total_weight = sum(abs(w) for w in weights.values())
        if total_weight > 0:
            avg_corr_exposure = total_corr_exposure / (total_weight ** 2)
        else:
            avg_corr_exposure = 0
        
        if avg_corr_exposure > self.max_correlation_exposure:
            alerts.append(RiskAlert(
                level="warning",
                action=RiskAction.REDUCE_POSITION,
                message=f"High correlation exposure: {avg_corr_exposure:.2%}",
                value=avg_corr_exposure
            ))
        
        return alerts
    
    def kelly_position_size(
        self,
        expected_return: float,
        volatility: float,
        win_rate: float = 0.5
    ) -> float:
        """
        Calculate Kelly criterion position size.
        
        Args:
            expected_return: Expected return per trade
            volatility: Strategy volatility
            win_rate: Historical win rate
            
        Returns:
            Optimal position size as fraction of portfolio
        """
        if volatility <= 0 or expected_return <= 0:
            return 0.0
        
        # Kelly formula: f* = (p * b - q) / b
        # Where p = win prob, q = loss prob, b = win/loss ratio
        
        # Approximate with Sharpe-based Kelly: f* = mu / sigma^2
        sharpe_kelly = expected_return / (volatility ** 2)
        
        # Apply fractional Kelly for safety
        position_size = sharpe_kelly * self.kelly_fraction
        
        # Cap at reasonable level
        return min(position_size, 0.25)
    
    def dynamic_leverage_limit(
        self,
        current_drawdown: float,
        volatility_regime: str = "normal",
        correlation_level: float = 0.5
    ) -> float:
        """
        Calculate dynamic leverage limit based on market conditions.
        
        Args:
            current_drawdown: Current portfolio drawdown
            volatility_regime: Current volatility regime
            correlation_level: Average cross-asset correlation
            
        Returns:
            Maximum allowed leverage
        """
        base_leverage = self.max_leverage
        
        # Drawdown adjustment (smooth ramp down)
        if current_drawdown >= self.drawdown_reduction_full:
            dd_mult = 0.25
        elif current_drawdown >= self.drawdown_reduction_start:
            # Linear interpolation
            progress = (current_drawdown - self.drawdown_reduction_start) / \
                      (self.drawdown_reduction_full - self.drawdown_reduction_start)
            dd_mult = 1.0 - 0.75 * progress
        else:
            dd_mult = 1.0
        
        # Volatility regime adjustment
        vol_mults = {
            "low": 1.0,
            "normal": 0.85,
            "high": 0.5,
            "extreme": 0.25
        }
        vol_mult = vol_mults.get(volatility_regime, 0.85)
        
        # Correlation adjustment (higher correlation = lower leverage)
        corr_mult = 1.0 - 0.5 * max(0, correlation_level - 0.3)
        
        return base_leverage * dd_mult * vol_mult * corr_mult
    
    def get_risk_summary(
        self,
        portfolio_value: float,
        weights: Dict[str, float],
        covariance: pd.DataFrame
    ) -> Dict:
        """
        Get comprehensive risk summary.
        
        Args:
            portfolio_value: Current portfolio value
            weights: Current position weights
            covariance: Covariance matrix
            
        Returns:
            Risk summary dictionary
        """
        # Drawdown
        if self.high_water_mark > 0:
            drawdown = (self.high_water_mark - portfolio_value) / self.high_water_mark
        else:
            drawdown = 0.0
        
        # Leverage
        gross_leverage = sum(abs(w) for w in weights.values())
        net_exposure = sum(weights.values())
        
        # VaR
        symbols = [s for s in weights.keys() if s in covariance.index]
        if symbols:
            w = np.array([weights[s] for s in symbols])
            cov = covariance.loc[symbols, symbols].values
            portfolio_vol = np.sqrt(w @ cov @ w)
            var_95 = 1.645 * portfolio_vol
            cvar_95 = 2.063 * portfolio_vol  # Approximation for normal
        else:
            portfolio_vol = 0
            var_95 = 0
            cvar_95 = 0
        
        return {
            "portfolio_value": portfolio_value,
            "high_water_mark": self.high_water_mark,
            "drawdown": drawdown,
            "gross_leverage": gross_leverage,
            "net_exposure": net_exposure,
            "portfolio_volatility": portfolio_vol,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "n_positions": len([w for w in weights.values() if abs(w) > 0.001]),
            "alerts": len(self.alerts)
        }
