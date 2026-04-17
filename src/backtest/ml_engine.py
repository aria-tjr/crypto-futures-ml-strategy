"""
ML-Enhanced Backtesting Engine.

Integrates pre-trained AI models (GRU, CryptoMamba, Ensemble)
into the backtesting pipeline with:
- Walk-forward validation
- Regime-aware model switching
- Circuit breakers
- Drift detection
- Realistic execution simulation
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from loguru import logger

from ..models import (
    ModelManager,
    ModelManagerConfig,
    MarketRegime,
    create_trading_predictor
)
from ..portfolio.optimizer import PortfolioOptimizer, estimate_covariance
from ..portfolio.risk_manager import RiskManager
from .metrics import PerformanceMetrics


@dataclass
class MLBacktestConfig:
    """Configuration for ML-enhanced backtest."""
    # Capital
    initial_capital: float = 100000
    
    # Models
    use_gru: bool = True
    use_cryptomamba: bool = True
    use_ensemble: bool = True
    use_timesfm: bool = False
    
    # Trading
    min_confidence: float = 0.60
    min_consensus: float = 0.55
    position_size_method: str = "confidence"  # "fixed", "confidence", "kelly"
    max_position_pct: float = 0.15
    
    # Execution costs
    slippage_bps: float = 10  # Realistic: 0.1%
    commission_bps: float = 8  # 0.08% round trip
    
    # Risk
    max_drawdown: float = 0.10
    stop_loss_pct: float = 0.03
    take_profit_pct: float = 0.05
    
    # Walk-forward
    train_days: int = 60
    test_days: int = 20
    retrain_frequency_days: int = 20


@dataclass
class Position:
    """Active position."""
    symbol: str
    side: str  # "long" or "short"
    size: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_loss: float
    take_profit: float
    pnl: float = 0.0


class MLBacktestEngine:
    """
    Backtesting engine that uses pre-trained ML models for signals.
    
    Implements the research framework:
    - Phase 1: Realistic execution simulation
    - Phase 3: Regime-aware ensemble
    - Phase 4: Circuit breakers
    - Phase 5: Continuous monitoring
    """
    
    def __init__(self, config: Optional[MLBacktestConfig] = None):
        self.config = config or MLBacktestConfig()
        
        # Initialize model manager
        model_config = ModelManagerConfig(
            use_gru=self.config.use_gru,
            use_cryptomamba=self.config.use_cryptomamba,
            use_ensemble=self.config.use_ensemble,
            use_timesfm=self.config.use_timesfm
        )
        self.model_manager = ModelManager(model_config)
        
        # Portfolio components
        self.risk_manager = RiskManager({
            'max_drawdown': self.config.max_drawdown,
            'stop_loss_min': self.config.stop_loss_pct,
            'trailing_stop': self.config.stop_loss_pct
        })
        
        # State
        self.positions: Dict[str, Position] = {}
        self.equity = self.config.initial_capital
        self.cash = self.config.initial_capital
        self.high_water_mark = self.config.initial_capital
        
        # History
        self.equity_curve: List[Dict] = []
        self.trades: List[Dict] = []
        self.signals_log: List[Dict] = []
        
        # Metrics
        self.total_trades = 0
        self.winning_trades = 0
        self.total_pnl = 0.0
    
    def run_walk_forward(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run walk-forward backtest with ML models.
        
        Args:
            ohlcv_data: Dict of symbol -> OHLCV DataFrame
            funding_data: Optional funding rate data
            verbose: Print progress
            
        Returns:
            Backtest results
        """
        if not ohlcv_data:
            logger.error("No data provided")
            return {}
        
        # Get common date range
        first_symbol = list(ohlcv_data.keys())[0]
        dates = ohlcv_data[first_symbol].index
        
        start_date = dates.min()
        end_date = dates.max()
        total_days = (end_date - start_date).days
        
        logger.info(f"Walk-forward backtest: {start_date} to {end_date} ({total_days} days)")
        
        # Calculate fold dates
        train_days = self.config.train_days
        test_days = self.config.test_days
        
        fold_results = []
        current_start = start_date
        fold_num = 0
        
        while current_start + timedelta(days=train_days + test_days) <= end_date:
            fold_num += 1
            
            train_end = current_start + timedelta(days=train_days)
            test_end = train_end + timedelta(days=test_days)
            
            if verbose:
                logger.info(f"\n=== Fold {fold_num} ===")
                logger.info(f"Train: {current_start.date()} to {train_end.date()}")
                logger.info(f"Test: {train_end.date()} to {test_end.date()}")
            
            # Slice data for training
            train_data = {}
            for symbol, df in ohlcv_data.items():
                mask = (df.index >= current_start) & (df.index < train_end)
                if mask.sum() > 100:  # Minimum data requirement
                    train_data[symbol] = df[mask]
            
            if len(train_data) < 3:
                logger.warning(f"Insufficient training data for fold {fold_num}")
                current_start += timedelta(days=self.config.retrain_frequency_days)
                continue
            
            # Train models
            try:
                # Use first symbol for training (or combine)
                primary_symbol = list(train_data.keys())[0]
                self.model_manager.fit(train_data[primary_symbol], verbose=False)
            except Exception as e:
                logger.error(f"Training failed for fold {fold_num}: {e}")
                current_start += timedelta(days=self.config.retrain_frequency_days)
                continue
            
            # Slice data for testing
            test_data = {}
            for symbol, df in ohlcv_data.items():
                mask = (df.index >= train_end) & (df.index < test_end)
                if mask.sum() > 0:
                    test_data[symbol] = df[mask]
            
            # Run backtest on test period
            fold_result = self._run_test_period(test_data, funding_data, verbose)
            fold_result['fold'] = fold_num
            fold_result['train_start'] = str(current_start.date())
            fold_result['train_end'] = str(train_end.date())
            fold_result['test_start'] = str(train_end.date())
            fold_result['test_end'] = str(test_end.date())
            
            fold_results.append(fold_result)
            
            if verbose:
                logger.info(f"Fold {fold_num} - Return: {fold_result.get('total_return', 0):.2%}, "
                           f"Trades: {fold_result.get('n_trades', 0)}")
            
            # Move to next fold
            current_start += timedelta(days=self.config.retrain_frequency_days)
        
        # Aggregate results
        final_results = self._aggregate_results(fold_results)
        
        return final_results
    
    def _run_test_period(
        self,
        test_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]],
        verbose: bool
    ) -> Dict[str, Any]:
        """Run backtest on a single test period."""
        # Reset state
        self.equity = self.config.initial_capital
        self.cash = self.config.initial_capital
        self.positions = {}
        self.equity_curve = []
        self.trades = []
        
        if not test_data:
            return {'total_return': 0, 'n_trades': 0}
        
        # Get common timestamps
        first_symbol = list(test_data.keys())[0]
        timestamps = test_data[first_symbol].index
        
        for i, ts in enumerate(timestamps):
            # Get current data slice for all symbols
            current_prices = {}
            for symbol, df in test_data.items():
                if ts in df.index:
                    current_prices[symbol] = df.loc[ts, 'close']
            
            # Update positions with current prices
            self._update_positions(current_prices, ts)
            
            # Check stop loss / take profit
            self._check_exits(current_prices, ts)
            
            # Get ML predictions for each symbol
            if i >= 60:  # Need history for prediction
                for symbol, df in test_data.items():
                    context = df[df.index <= ts].tail(100)
                    if len(context) < 60:
                        continue
                    
                    # Get prediction
                    pred = self.model_manager.predict(context, check_circuit_breakers=False)
                    
                    if pred and pred.get('should_trade', False):
                        self._execute_signal(symbol, pred, current_prices.get(symbol), ts)
            
            # Record equity
            self._record_equity(ts)
            
            # Check drawdown circuit breaker
            if self._check_drawdown_halt():
                logger.warning(f"Drawdown limit hit at {ts}")
                break
        
        # Close all positions
        self._close_all_positions(current_prices, timestamps[-1])
        
        # Calculate metrics
        return self._calculate_period_metrics()
    
    def _update_positions(self, prices: Dict[str, float], ts: pd.Timestamp) -> None:
        """Update position values with current prices."""
        for symbol, pos in list(self.positions.items()):
            if symbol in prices:
                current_price = prices[symbol]
                if pos.side == "long":
                    pos.pnl = (current_price - pos.entry_price) * pos.size
                else:  # short
                    pos.pnl = (pos.entry_price - current_price) * pos.size
    
    def _check_exits(self, prices: Dict[str, float], ts: pd.Timestamp) -> None:
        """Check stop loss and take profit."""
        for symbol, pos in list(self.positions.items()):
            if symbol not in prices:
                continue
            
            current_price = prices[symbol]
            
            # Calculate P&L percentage
            if pos.side == "long":
                pnl_pct = (current_price - pos.entry_price) / pos.entry_price
                hit_sl = current_price <= pos.stop_loss
                hit_tp = current_price >= pos.take_profit
            else:
                pnl_pct = (pos.entry_price - current_price) / pos.entry_price
                hit_sl = current_price >= pos.stop_loss
                hit_tp = current_price <= pos.take_profit
            
            if hit_sl or hit_tp:
                reason = "stop_loss" if hit_sl else "take_profit"
                self._close_position(symbol, current_price, ts, reason)
    
    def _execute_signal(
        self,
        symbol: str,
        pred: Dict,
        current_price: float,
        ts: pd.Timestamp
    ) -> None:
        """Execute trading signal."""
        if current_price is None:
            return
        
        direction = pred.get('direction', 0)
        confidence = pred.get('confidence', 0.5)
        
        # Skip neutral signals
        if direction == 0:
            return
        
        # Already have position?
        if symbol in self.positions:
            existing = self.positions[symbol]
            # If signal is opposite, close and reverse
            if (direction > 0 and existing.side == "short") or \
               (direction < 0 and existing.side == "long"):
                self._close_position(symbol, current_price, ts, "signal_reversal")
            else:
                return  # Same direction, hold
        
        # Calculate position size
        if self.config.position_size_method == "confidence":
            size_pct = self.config.max_position_pct * confidence
        elif self.config.position_size_method == "kelly":
            # Simplified Kelly
            edge = 2 * (confidence - 0.5)  # Estimated edge
            size_pct = edge * 0.25  # Quarter Kelly
            size_pct = min(size_pct, self.config.max_position_pct)
        else:
            size_pct = self.config.max_position_pct
        
        position_value = self.equity * size_pct
        
        # Check if we have enough cash
        if position_value > self.cash:
            position_value = self.cash * 0.9
        
        if position_value < 100:  # Minimum position
            return
        
        # Calculate size
        size = position_value / current_price
        
        # Apply slippage
        slippage = current_price * (self.config.slippage_bps / 10000)
        if direction > 0:
            entry_price = current_price + slippage
        else:
            entry_price = current_price - slippage
        
        # Apply commission
        commission = position_value * (self.config.commission_bps / 10000)
        self.cash -= commission
        
        # Calculate stops
        if direction > 0:
            stop_loss = entry_price * (1 - self.config.stop_loss_pct)
            take_profit = entry_price * (1 + self.config.take_profit_pct)
            side = "long"
        else:
            stop_loss = entry_price * (1 + self.config.stop_loss_pct)
            take_profit = entry_price * (1 - self.config.take_profit_pct)
            side = "short"
        
        # Create position
        self.positions[symbol] = Position(
            symbol=symbol,
            side=side,
            size=size,
            entry_price=entry_price,
            entry_time=ts,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        self.cash -= position_value
        self.total_trades += 1
        
        # Log signal
        self.signals_log.append({
            'timestamp': ts,
            'symbol': symbol,
            'direction': direction,
            'confidence': confidence,
            'entry_price': entry_price,
            'position_value': position_value
        })
    
    def _close_position(
        self,
        symbol: str,
        exit_price: float,
        ts: pd.Timestamp,
        reason: str
    ) -> None:
        """Close a position."""
        if symbol not in self.positions:
            return
        
        pos = self.positions[symbol]
        
        # Apply slippage
        slippage = exit_price * (self.config.slippage_bps / 10000)
        if pos.side == "long":
            actual_exit = exit_price - slippage
            pnl = (actual_exit - pos.entry_price) * pos.size
        else:
            actual_exit = exit_price + slippage
            pnl = (pos.entry_price - actual_exit) * pos.size
        
        # Apply commission
        position_value = actual_exit * pos.size
        commission = position_value * (self.config.commission_bps / 10000)
        pnl -= commission
        
        # Update cash
        if pos.side == "long":
            self.cash += position_value
        else:
            self.cash += pos.entry_price * pos.size * 2 - position_value  # Return margin + pnl
        
        # Record trade
        self.trades.append({
            'symbol': symbol,
            'side': pos.side,
            'entry_time': pos.entry_time,
            'exit_time': ts,
            'entry_price': pos.entry_price,
            'exit_price': actual_exit,
            'size': pos.size,
            'pnl': pnl,
            'pnl_pct': pnl / (pos.entry_price * pos.size),
            'reason': reason
        })
        
        if pnl > 0:
            self.winning_trades += 1
        self.total_pnl += pnl
        
        del self.positions[symbol]
    
    def _close_all_positions(self, prices: Dict[str, float], ts: pd.Timestamp) -> None:
        """Close all open positions."""
        for symbol in list(self.positions.keys()):
            if symbol in prices:
                self._close_position(symbol, prices[symbol], ts, "end_of_period")
    
    def _record_equity(self, ts: pd.Timestamp) -> None:
        """Record current equity."""
        # Calculate position value
        position_value = sum(
            abs(pos.pnl) + (pos.entry_price * pos.size if pos.side == "long" else pos.entry_price * pos.size)
            for pos in self.positions.values()
        )
        
        # This is simplified - actual implementation would track properly
        self.equity = self.cash + sum(pos.pnl for pos in self.positions.values()) + sum(
            pos.entry_price * pos.size for pos in self.positions.values()
        )
        
        if self.equity > self.high_water_mark:
            self.high_water_mark = self.equity
        
        self.equity_curve.append({
            'timestamp': ts,
            'equity': self.equity,
            'cash': self.cash,
            'n_positions': len(self.positions),
            'drawdown': (self.high_water_mark - self.equity) / self.high_water_mark if self.high_water_mark > 0 else 0
        })
    
    def _check_drawdown_halt(self) -> bool:
        """Check if drawdown limit hit."""
        if self.high_water_mark <= 0:
            return False
        
        drawdown = (self.high_water_mark - self.equity) / self.high_water_mark
        return drawdown >= self.config.max_drawdown
    
    def _calculate_period_metrics(self) -> Dict[str, Any]:
        """Calculate metrics for the test period."""
        if not self.equity_curve:
            return {'total_return': 0, 'n_trades': 0}
        
        equity_df = pd.DataFrame(self.equity_curve)
        equity_series = equity_df.set_index('timestamp')['equity']
        
        # Use PerformanceMetrics
        metrics = PerformanceMetrics(equity_series)
        
        result = metrics.summary(self.trades)
        result['n_trades'] = len(self.trades)
        result['win_rate'] = self.winning_trades / len(self.trades) if self.trades else 0
        result['total_pnl'] = self.total_pnl
        result['final_equity'] = self.equity
        
        return result
    
    def _aggregate_results(self, fold_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate results across all folds."""
        if not fold_results:
            return {'success': False, 'error': 'No folds completed'}
        
        # Calculate aggregate metrics
        returns = [f.get('total_return', 0) for f in fold_results]
        sharpes = [f.get('sharpe_ratio', 0) for f in fold_results]
        drawdowns = [f.get('max_drawdown', 0) for f in fold_results]
        win_rates = [f.get('win_rate', 0) for f in fold_results]
        
        return {
            'success': True,
            'n_folds': len(fold_results),
            'fold_results': fold_results,
            'aggregate': {
                'avg_return': np.mean(returns),
                'std_return': np.std(returns),
                'avg_sharpe': np.mean([s for s in sharpes if not np.isnan(s)]),
                'avg_max_drawdown': np.mean(drawdowns),
                'avg_win_rate': np.mean(win_rates),
                'positive_folds': sum(1 for r in returns if r > 0),
                'total_trades': sum(f.get('n_trades', 0) for f in fold_results)
            }
        }


def run_ml_backtest(
    ohlcv_data: Dict[str, pd.DataFrame],
    config: Optional[MLBacktestConfig] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to run ML-enhanced backtest.
    
    Args:
        ohlcv_data: Dict of symbol -> OHLCV DataFrame
        config: Backtest configuration
        verbose: Print progress
        
    Returns:
        Backtest results
    """
    engine = MLBacktestEngine(config)
    return engine.run_walk_forward(ohlcv_data, verbose=verbose)
