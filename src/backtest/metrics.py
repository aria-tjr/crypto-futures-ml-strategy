"""Performance metrics calculation."""

from typing import Dict, List, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from loguru import logger


class PerformanceMetrics:
    """
    Calculate performance metrics for backtest results.
    """
    
    def __init__(
        self,
        equity_series: pd.Series,
        risk_free_rate: float = 0.0,
        periods_per_year: Optional[int] = None
    ):
        """
        Initialize metrics calculator.
        
        Args:
            equity_series: Series of portfolio equity values
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year (auto-detected if None)
        """
        self.equity = equity_series
        self.rf = risk_free_rate
        
        # Auto-detect period frequency
        if periods_per_year is None:
            self.periods = self._detect_periods_per_year(equity_series)
        else:
            self.periods = periods_per_year
        
        # Calculate returns
        self.returns = equity_series.pct_change().dropna()
    
    def _detect_periods_per_year(self, equity_series: pd.Series) -> int:
        """Auto-detect periods per year from index frequency."""
        if len(equity_series) < 2:
            return 365 * 24  # Default to hourly
        
        # Calculate median time difference
        time_diffs = equity_series.index.to_series().diff().dropna()
        if len(time_diffs) == 0:
            return 365 * 24
        
        median_diff = time_diffs.median()
        
        # Convert to seconds
        if hasattr(median_diff, 'total_seconds'):
            seconds = median_diff.total_seconds()
        else:
            seconds = 3600  # Default 1 hour
        
        # Calculate periods per year
        seconds_per_year = 365 * 24 * 3600
        periods = int(seconds_per_year / max(seconds, 1))
        
        # Reasonable bounds
        return max(52, min(periods, 365 * 24 * 12))
    
    def total_return(self) -> float:
        """Calculate total return."""
        if len(self.equity) < 2:
            return 0.0
        return (self.equity.iloc[-1] / self.equity.iloc[0]) - 1
    
    def annualized_return(self) -> float:
        """Calculate annualized return."""
        total = self.total_return()
        n_periods = len(self.returns)
        
        if n_periods == 0:
            return 0.0
        
        years = n_periods / self.periods
        if years <= 0:
            return 0.0
        
        return (1 + total) ** (1 / years) - 1
    
    def volatility(self, annualize: bool = True) -> float:
        """Calculate volatility (standard deviation of returns)."""
        if len(self.returns) < 2:
            return 0.0
        
        vol = self.returns.std()
        
        if annualize:
            vol *= np.sqrt(self.periods)
        
        return vol
    
    def downside_volatility(self, threshold: float = 0.0, annualize: bool = True) -> float:
        """Calculate downside volatility."""
        downside_returns = self.returns[self.returns < threshold]
        
        if len(downside_returns) < 2:
            return 0.0
        
        down_vol = downside_returns.std()
        
        if annualize:
            down_vol *= np.sqrt(self.periods)
        
        return down_vol
    
    def sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio with reasonable bounds."""
        if len(self.returns) < 10:
            return 0.0
        
        # Calculate using simple method: mean/std * sqrt(periods)
        mean_return = self.returns.mean()
        std_return = self.returns.std()
        
        if std_return < 1e-10:
            return 0.0
        
        sharpe = (mean_return / std_return) * np.sqrt(self.periods)
        
        # Apply reasonable bounds [-5, 10]
        sharpe = np.clip(sharpe, -5.0, 10.0)
        
        return float(sharpe)
    
    def sortino_ratio(self) -> float:
        """Calculate Sortino ratio with reasonable bounds."""
        if len(self.returns) < 10:
            return 0.0
        
        mean_return = self.returns.mean()
        
        # Downside deviation
        negative_returns = self.returns[self.returns < 0]
        if len(negative_returns) < 2:
            return 0.0
        
        downside_std = negative_returns.std()
        
        if downside_std < 1e-10:
            return 0.0
        
        sortino = (mean_return / downside_std) * np.sqrt(self.periods)
        
        # Apply reasonable bounds
        sortino = np.clip(sortino, -5.0, 15.0)
        
        return float(sortino)
    
    def max_drawdown(self) -> float:
        """Calculate maximum drawdown."""
        if len(self.equity) < 2:
            return 0.0
        
        rolling_max = self.equity.expanding().max()
        drawdowns = (self.equity - rolling_max) / rolling_max
        
        return abs(drawdowns.min())
    
    def calmar_ratio(self) -> float:
        """Calculate Calmar ratio (return / max drawdown)."""
        ann_return = self.annualized_return()
        max_dd = self.max_drawdown()
        
        if max_dd == 0:
            return 0.0
        
        return ann_return / max_dd
    
    def drawdown_duration(self) -> int:
        """Calculate maximum drawdown duration in periods."""
        if len(self.equity) < 2:
            return 0
        
        rolling_max = self.equity.expanding().max()
        in_drawdown = self.equity < rolling_max
        
        # Find consecutive drawdown periods
        max_duration = 0
        current_duration = 0
        
        for is_dd in in_drawdown:
            if is_dd:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0
        
        return max_duration
    
    def var(self, confidence: float = 0.95) -> float:
        """Calculate Value at Risk."""
        if len(self.returns) < 10:
            return 0.0
        
        return -np.percentile(self.returns, (1 - confidence) * 100)
    
    def cvar(self, confidence: float = 0.95) -> float:
        """Calculate Conditional Value at Risk (Expected Shortfall)."""
        if len(self.returns) < 10:
            return 0.0
        
        var = self.var(confidence)
        tail_returns = self.returns[self.returns <= -var]
        
        if len(tail_returns) == 0:
            return var
        
        return -tail_returns.mean()
    
    def omega_ratio(self, threshold: float = 0.0) -> float:
        """Calculate Omega ratio."""
        gains = self.returns[self.returns > threshold] - threshold
        losses = threshold - self.returns[self.returns <= threshold]
        
        if losses.sum() == 0:
            return float("inf")
        
        return gains.sum() / losses.sum()
    
    def win_rate(self, trades: Optional[List] = None) -> float:
        """Calculate win rate from trades or returns."""
        if trades:
            if len(trades) == 0:
                return 0.0
            wins = sum(1 for t in trades if getattr(t, "pnl", 0) > 0)
            return wins / len(trades)
        else:
            if len(self.returns) == 0:
                return 0.0
            return (self.returns > 0).mean()
    
    def profit_factor(self, trades: Optional[List] = None) -> float:
        """Calculate profit factor."""
        if trades:
            gross_profit = sum(t.pnl for t in trades if getattr(t, "pnl", 0) > 0)
            gross_loss = abs(sum(t.pnl for t in trades if getattr(t, "pnl", 0) < 0))
        else:
            gross_profit = self.returns[self.returns > 0].sum()
            gross_loss = abs(self.returns[self.returns < 0].sum())
        
        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0
        
        return gross_profit / gross_loss
    
    def average_win(self, trades: Optional[List] = None) -> float:
        """Calculate average winning trade."""
        if trades:
            wins = [t.pnl for t in trades if getattr(t, "pnl", 0) > 0]
        else:
            wins = self.returns[self.returns > 0]
        
        if len(wins) == 0:
            return 0.0
        
        return np.mean(wins)
    
    def average_loss(self, trades: Optional[List] = None) -> float:
        """Calculate average losing trade."""
        if trades:
            losses = [t.pnl for t in trades if getattr(t, "pnl", 0) < 0]
        else:
            losses = self.returns[self.returns < 0]
        
        if len(losses) == 0:
            return 0.0
        
        return np.mean(losses)
    
    def expectancy(self, trades: Optional[List] = None) -> float:
        """Calculate expectancy (expected value per trade)."""
        win_rate = self.win_rate(trades)
        avg_win = self.average_win(trades)
        avg_loss = abs(self.average_loss(trades))
        
        return (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
    
    def information_ratio(self, benchmark_returns: pd.Series) -> float:
        """Calculate information ratio vs benchmark."""
        if len(self.returns) != len(benchmark_returns):
            # Align
            common_idx = self.returns.index.intersection(benchmark_returns.index)
            strategy_returns = self.returns.loc[common_idx]
            bench_returns = benchmark_returns.loc[common_idx]
        else:
            strategy_returns = self.returns
            bench_returns = benchmark_returns
        
        excess_returns = strategy_returns - bench_returns
        
        if excess_returns.std() == 0:
            return 0.0
        
        return excess_returns.mean() / excess_returns.std() * np.sqrt(self.periods)
    
    def monthly_returns(self) -> pd.Series:
        """Calculate monthly returns."""
        monthly = self.equity.resample("ME").last()
        return monthly.pct_change().dropna()
    
    def rolling_sharpe(self, window: int = 60) -> pd.Series:
        """Calculate rolling Sharpe ratio."""
        rolling_mean = self.returns.rolling(window).mean()
        rolling_std = self.returns.rolling(window).std()
        
        return (rolling_mean / rolling_std) * np.sqrt(self.periods)
    
    def summary(self, trades: Optional[List] = None) -> Dict:
        """Get comprehensive metrics summary."""
        # Basic metrics
        metrics = {
            "total_return": self.total_return(),
            "annualized_return": self.annualized_return(),
            "volatility": self.volatility(),
            "sharpe_ratio": self.sharpe_ratio(),
            "sortino_ratio": self.sortino_ratio(),
            "max_drawdown": self.max_drawdown(),
            "calmar_ratio": self.calmar_ratio(),
            "var_95": self.var(0.95),
            "cvar_95": self.cvar(0.95),
            "omega_ratio": min(self.omega_ratio(), 100.0),  # Cap omega
            "win_rate": self.win_rate(trades),
            "profit_factor": min(self.profit_factor(trades), 100.0),  # Cap PF
            "expectancy": self.expectancy(trades),
            "n_periods": len(self.returns),
            "n_trades": len(trades) if trades else 0
        }
        
        # Trade statistics
        if trades and len(trades) > 0:
            pnls = [t.pnl for t in trades if hasattr(t, 'pnl')]
            if pnls:
                metrics["avg_trade_pnl"] = np.mean(pnls)
                metrics["median_trade_pnl"] = np.median(pnls)
                metrics["best_trade"] = max(pnls)
                metrics["worst_trade"] = min(pnls)
                metrics["std_trade_pnl"] = np.std(pnls) if len(pnls) > 1 else 0
            
            # Trade duration
            durations = []
            for t in trades:
                if hasattr(t, 'entry_time') and hasattr(t, 'exit_time') and t.exit_time:
                    dur = (t.exit_time - t.entry_time).total_seconds() / 3600
                    durations.append(dur)
            if durations:
                metrics["avg_trade_duration_hours"] = np.mean(durations)
                metrics["max_trade_duration_hours"] = max(durations)
        
        # Equity curve statistics
        if len(self.equity) > 0:
            metrics["initial_equity"] = float(self.equity.iloc[0])
            metrics["final_equity"] = float(self.equity.iloc[-1])
            metrics["peak_equity"] = float(self.equity.max())
            
            # Time in market calculation
            if len(self.returns) > 0:
                active_periods = (self.returns.abs() > 1e-8).sum()
                metrics["time_in_market"] = active_periods / len(self.returns)
        
        return metrics
    
    def print_summary(self, trades: Optional[List] = None) -> None:
        """Print formatted metrics summary."""
        summary = self.summary(trades)
        
        print("\n" + "=" * 50)
        print("PERFORMANCE SUMMARY")
        print("=" * 50)
        print(f"Total Return:      {summary['total_return']:>10.2%}")
        print(f"Annualized Return: {summary['annualized_return']:>10.2%}")
        print(f"Volatility:        {summary['volatility']:>10.2%}")
        print("-" * 50)
        print(f"Sharpe Ratio:      {summary['sharpe_ratio']:>10.2f}")
        print(f"Sortino Ratio:     {summary['sortino_ratio']:>10.2f}")
        print(f"Calmar Ratio:      {summary['calmar_ratio']:>10.2f}")
        print("-" * 50)
        print(f"Max Drawdown:      {summary['max_drawdown']:>10.2%}")
        print(f"VaR (95%):         {summary['var_95']:>10.2%}")
        print(f"CVaR (95%):        {summary['cvar_95']:>10.2%}")
        print("-" * 50)
        print(f"Win Rate:          {summary['win_rate']:>10.2%}")
        print(f"Profit Factor:     {summary['profit_factor']:>10.2f}")
        print(f"Expectancy:        {summary['expectancy']:>10.4f}")
        print("-" * 50)
        print(f"Total Trades:      {summary['n_trades']:>10}")
        print("=" * 50 + "\n")
