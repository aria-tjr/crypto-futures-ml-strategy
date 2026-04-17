"""Portfolio optimization with constraints."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False
    logger.warning("cvxpy not available, using simple optimization")


class PortfolioOptimizer:
    """
    Mean-variance portfolio optimizer with transaction costs and constraints.
    
    Supports:
    - Position limits
    - Leverage constraints
    - Sector exposure limits
    - Turnover penalties
    - Transaction cost modeling
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize portfolio optimizer.
        
        Args:
            config: Configuration dictionary
        """
        config = config or {}
        
        # Risk aversion parameter
        self.risk_aversion = config.get("risk_aversion", 2.0)
        
        # Position limits
        self.max_position = config.get("max_position", 0.10)
        self.max_position_major = config.get("max_position_major", 0.20)
        self.major_assets = config.get("major_assets", ["BTC", "ETH"])
        
        # Leverage limits
        self.max_leverage = config.get("max_leverage", 3.0)
        self.max_net_exposure = config.get("max_net_exposure", 1.0)
        
        # Sector limits
        self.max_sector_exposure = config.get("max_sector_exposure", 0.40)
        
        # Transaction costs
        self.tx_cost_bps = config.get("tx_cost_bps", 10)  # 10 bps round-trip
        self.turnover_penalty = config.get("turnover_penalty", 0.001)
        
        # Covariance shrinkage
        self.shrinkage_factor = config.get("shrinkage_factor", 0.5)
    
    def optimize(
        self,
        alphas: Dict[str, float],
        covariance: pd.DataFrame,
        current_weights: Optional[Dict[str, float]] = None,
        symbols: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Optimize portfolio weights.
        
        Args:
            alphas: Dictionary of symbol -> alpha score
            covariance: Covariance matrix DataFrame
            current_weights: Current portfolio weights
            symbols: List of symbols to include
            
        Returns:
            Dictionary of symbol -> optimal weight
        """
        if symbols is None:
            symbols = list(alphas.keys())
        
        # Filter to common symbols
        symbols = [s for s in symbols if s in alphas and s in covariance.index]
        n = len(symbols)
        
        if n == 0:
            return {}
        
        # Prepare inputs
        alpha_vec = np.array([alphas.get(s, 0) for s in symbols])
        cov_matrix = covariance.loc[symbols, symbols].values
        
        # Shrink covariance
        cov_matrix = self._shrink_covariance(cov_matrix)
        
        # Current weights
        if current_weights is None:
            w_prev = np.zeros(n)
        else:
            w_prev = np.array([current_weights.get(s, 0) for s in symbols])
        
        # Position limits
        pos_limits = np.array([
            self.max_position_major if any(major in s.upper() for major in self.major_assets)
            else self.max_position
            for s in symbols
        ])
        
        if CVXPY_AVAILABLE:
            weights = self._optimize_cvxpy(
                alpha_vec, cov_matrix, w_prev, pos_limits, symbols
            )
        else:
            weights = self._optimize_simple(
                alpha_vec, cov_matrix, w_prev, pos_limits
            )
        
        return dict(zip(symbols, weights))
    
    def _shrink_covariance(self, cov: np.ndarray) -> np.ndarray:
        """Apply shrinkage to covariance matrix."""
        n = cov.shape[0]
        
        # Target: scaled identity (average variance)
        avg_var = np.trace(cov) / n
        target = avg_var * np.eye(n)
        
        # Shrunk covariance
        shrunk = self.shrinkage_factor * target + (1 - self.shrinkage_factor) * cov
        
        # Ensure positive definite
        min_eig = np.min(np.linalg.eigvalsh(shrunk))
        if min_eig < 1e-6:
            shrunk += (1e-6 - min_eig) * np.eye(n)
        
        return shrunk
    
    def _optimize_cvxpy(
        self,
        alpha: np.ndarray,
        cov: np.ndarray,
        w_prev: np.ndarray,
        pos_limits: np.ndarray,
        symbols: List[str]
    ) -> np.ndarray:
        """Optimize using CVXPY."""
        n = len(alpha)
        
        # Variables
        w = cp.Variable(n)
        
        # Objective: maximize alpha - risk - transaction costs
        expected_return = alpha @ w
        risk = cp.quad_form(w, cov)
        turnover = cp.norm(w - w_prev, 1)
        
        objective = cp.Maximize(
            expected_return - 
            (self.risk_aversion / 2) * risk - 
            self.turnover_penalty * turnover
        )
        
        # Constraints
        constraints = [
            # Position limits
            w >= -pos_limits,
            w <= pos_limits,
            
            # Gross leverage
            cp.norm(w, 1) <= self.max_leverage,
            
            # Net exposure
            cp.sum(w) >= -self.max_net_exposure,
            cp.sum(w) <= self.max_net_exposure,
        ]
        
        # Solve
        problem = cp.Problem(objective, constraints)
        
        try:
            problem.solve(solver=cp.ECOS, verbose=False)
            
            if problem.status in ["optimal", "optimal_inaccurate"]:
                return w.value
            else:
                logger.warning(f"Optimization status: {problem.status}, using fallback")
                return self._optimize_simple(alpha, cov, w_prev, pos_limits)
                
        except Exception as e:
            logger.warning(f"CVXPY optimization failed: {e}, using fallback")
            return self._optimize_simple(alpha, cov, w_prev, pos_limits)
    
    def _optimize_simple(
        self,
        alpha: np.ndarray,
        cov: np.ndarray,
        w_prev: np.ndarray,
        pos_limits: np.ndarray
    ) -> np.ndarray:
        """Simple optimization without CVXPY."""
        n = len(alpha)
        
        # Risk parity base weights
        variances = np.diag(cov)
        inv_vol = 1 / np.sqrt(variances + 1e-10)
        risk_parity_weights = inv_vol / inv_vol.sum()
        
        # Alpha tilt
        alpha_normalized = alpha / (np.std(alpha) + 1e-10)
        tilt_factor = 0.5
        
        weights = risk_parity_weights * (1 + tilt_factor * alpha_normalized)
        
        # Normalize to target leverage
        target_gross = min(self.max_leverage, 1.0)
        weights = weights / (np.abs(weights).sum() + 1e-10) * target_gross
        
        # Apply position limits
        weights = np.clip(weights, -pos_limits, pos_limits)
        
        # Re-normalize
        if np.abs(weights).sum() > self.max_leverage:
            weights = weights / np.abs(weights).sum() * self.max_leverage
        
        return weights
    
    def calculate_expected_return(
        self,
        weights: Dict[str, float],
        alphas: Dict[str, float]
    ) -> float:
        """Calculate expected portfolio return."""
        return sum(weights.get(s, 0) * alphas.get(s, 0) for s in weights)
    
    def calculate_portfolio_risk(
        self,
        weights: Dict[str, float],
        covariance: pd.DataFrame
    ) -> float:
        """Calculate portfolio volatility."""
        symbols = list(weights.keys())
        w = np.array([weights[s] for s in symbols])
        cov = covariance.loc[symbols, symbols].values
        
        variance = w @ cov @ w
        return np.sqrt(variance)
    
    def calculate_turnover(
        self,
        new_weights: Dict[str, float],
        old_weights: Dict[str, float]
    ) -> float:
        """Calculate portfolio turnover."""
        all_symbols = set(new_weights.keys()) | set(old_weights.keys())
        
        turnover = sum(
            abs(new_weights.get(s, 0) - old_weights.get(s, 0))
            for s in all_symbols
        )
        
        return turnover / 2  # One-way turnover
    
    def calculate_transaction_costs(
        self,
        new_weights: Dict[str, float],
        old_weights: Dict[str, float],
        portfolio_value: float
    ) -> float:
        """Calculate transaction costs for rebalancing."""
        turnover = self.calculate_turnover(new_weights, old_weights)
        trade_value = turnover * portfolio_value
        
        cost = trade_value * self.tx_cost_bps / 10000
        return cost
    
    def rebalance(
        self,
        alphas: Dict[str, float],
        covariance: pd.DataFrame,
        current_weights: Dict[str, float],
        portfolio_value: float,
        min_trade_value: float = 100
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Calculate rebalancing trades.
        
        Args:
            alphas: Dictionary of symbol -> alpha score
            covariance: Covariance matrix
            current_weights: Current portfolio weights
            portfolio_value: Total portfolio value
            min_trade_value: Minimum trade size
            
        Returns:
            Tuple of (target_weights, trades)
        """
        # Optimize for target weights
        target_weights = self.optimize(alphas, covariance, current_weights)
        
        # Calculate trades
        trades = {}
        for symbol in set(target_weights.keys()) | set(current_weights.keys()):
            target = target_weights.get(symbol, 0)
            current = current_weights.get(symbol, 0)
            
            trade_weight = target - current
            trade_value = abs(trade_weight * portfolio_value)
            
            if trade_value >= min_trade_value:
                trades[symbol] = trade_weight
        
        return target_weights, trades


def estimate_covariance(
    returns_data: Dict[str, pd.Series],
    method: str = "exponential",
    halflife: int = 20,
    min_periods: int = 60
) -> pd.DataFrame:
    """
    Estimate covariance matrix from returns.
    
    Args:
        returns_data: Dictionary of symbol -> returns series
        method: Estimation method (exponential, simple)
        halflife: Half-life for exponential weighting
        min_periods: Minimum periods required
        
    Returns:
        Covariance matrix DataFrame
    """
    # Create returns DataFrame
    returns_df = pd.DataFrame(returns_data)
    
    # Drop columns with insufficient data
    valid_cols = returns_df.columns[returns_df.count() >= min_periods]
    returns_df = returns_df[valid_cols]
    
    if len(returns_df.columns) == 0:
        return pd.DataFrame()
    
    if method == "exponential":
        # Exponentially weighted covariance
        alpha = 1 - np.exp(-np.log(2) / halflife)
        cov = returns_df.ewm(alpha=alpha, min_periods=min_periods).cov().iloc[-len(valid_cols):]
        cov.index = cov.index.droplevel(0)
    else:
        # Simple covariance
        cov = returns_df.cov()
    
    return cov
