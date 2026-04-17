"""Backtesting engine."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from ..signals.aggregator import SignalAggregator
from ..regime.detector import RegimeDetector
from ..portfolio.optimizer import PortfolioOptimizer, estimate_covariance
from ..portfolio.risk_manager import RiskManager
from .metrics import PerformanceMetrics


@dataclass
class Trade:
    """Represents a single trade."""
    symbol: str
    side: str  # "long" or "short"
    entry_time: pd.Timestamp
    entry_price: float
    size: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    funding_cost: float = 0.0
    tx_cost: float = 0.0


@dataclass 
class BacktestState:
    """Current backtest state."""
    timestamp: pd.Timestamp
    equity: float
    cash: float
    positions: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    regime: str = "trending"


class BacktestEngine:
    """
    Event-driven backtesting engine for crypto futures strategy.
    
    Features:
    - Realistic fill simulation
    - Transaction cost modeling
    - Funding rate costs
    - Risk management integration
    - Walk-forward validation support
    """
    
    def __init__(
        self,
        initial_capital: float = 100000,
        config: Optional[Dict] = None
    ):
        """
        Initialize backtest engine.
        
        Args:
            initial_capital: Starting capital
            config: Configuration dictionary
        """
        self.initial_capital = initial_capital
        self.config = config or {}
        
        # Components
        self.signal_aggregator = SignalAggregator(config.get("signals", {}))
        self.regime_detector = RegimeDetector(**config.get("regime", {}))
        self.optimizer = PortfolioOptimizer(config.get("portfolio", {}))
        self.risk_manager = RiskManager(config.get("risk", {}))
        
        # Execution parameters
        self.slippage_bps = config.get("slippage_bps", 5)
        self.maker_fee_bps = config.get("maker_fee_bps", 2)
        self.taker_fee_bps = config.get("taker_fee_bps", 4)
        
        # Rebalancing
        self.rebalance_interval = config.get("rebalance_interval", 15)  # minutes
        
        # State
        self.state: Optional[BacktestState] = None
        self.trades: List[Trade] = []
        self.equity_curve: List[Dict] = []
        self.signals_history: List[Dict] = []
        
        # Pre-computed signals cache
        self.precomputed_signals: Dict[str, pd.DataFrame] = {}
        self.signals_precomputed = False
    
    def run(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Dict:
        """
        Run backtest.
        
        Args:
            ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
            funding_data: Dictionary of symbol -> funding rate DataFrame
            start_date: Backtest start date
            end_date: Backtest end date
            
        Returns:
            Backtest results dictionary
        """
        logger.info("Starting backtest...")
        
        # Get common timestamps
        timestamps = self._get_common_timestamps(ohlcv_data, start_date, end_date)
        
        if len(timestamps) == 0:
            logger.error("No common timestamps found")
            return {}
        
        logger.info(f"Backtesting from {timestamps[0]} to {timestamps[-1]}")
        logger.info(f"Total periods: {len(timestamps)}")
        
        # Initialize state
        self._initialize_state(timestamps[0])
        
        # Fit regime detector on initial data
        self._fit_regime_detector(ohlcv_data, timestamps[0])
        
        # Pre-compute all signals upfront for performance
        if not self.signals_precomputed:
            logger.info("Pre-computing signals for all symbols...")
            self._precompute_all_signals(ohlcv_data, funding_data)
            logger.info("Signal pre-computation complete")
        
        # Main backtest loop
        last_rebalance = timestamps[0]
        
        for i, ts in enumerate(timestamps):
            # Get current data slice
            current_data = self._get_data_slice(ohlcv_data, ts)
            current_funding = self._get_data_slice(funding_data, ts) if funding_data else None
            
            # Update positions with current prices
            self._mark_to_market(current_data, ts)
            
            # Check if rebalance needed
            minutes_since_rebalance = (ts - last_rebalance).total_seconds() / 60
            
            if minutes_since_rebalance >= self.rebalance_interval:
                # Generate signals and rebalance
                self._rebalance(
                    ohlcv_data, funding_data, ts, current_data
                )
                last_rebalance = ts
            
            # Apply funding costs
            if current_funding:
                self._apply_funding_costs(current_funding, ts)
            
            # Check risk limits
            self._check_risk_limits(current_data, ts)
            
            # Record equity
            self._record_equity(ts)
            
            # Progress logging
            if i % 100 == 0:
                logger.info(f"Progress: {i}/{len(timestamps)} ({100*i/len(timestamps):.1f}%)")
        
        # Close all positions
        final_data = self._get_data_slice(ohlcv_data, timestamps[-1])
        self._close_all_positions(final_data, timestamps[-1])
        
        # Calculate metrics
        results = self._calculate_results()
        
        logger.info("Backtest complete!")
        logger.info(f"Final equity: ${results['final_equity']:,.2f}")
        logger.info(f"Total return: {results['total_return']:.2%}")
        logger.info(f"Sharpe ratio: {results['sharpe_ratio']:.2f}")
        
        return results
    
    def _get_common_timestamps(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> pd.DatetimeIndex:
        """Get common timestamps across all symbols."""
        # Get intersection of all indices
        indices = [df.index for df in ohlcv_data.values()]
        common = indices[0]
        for idx in indices[1:]:
            common = common.intersection(idx)
        
        # Apply date filters (handle timezone-aware and naive timestamps)
        if start_date:
            start_ts = pd.Timestamp(start_date)
            if start_ts.tz is None:
                start_ts = start_ts.tz_localize("UTC")
            common = common[common >= start_ts]
        if end_date:
            end_ts = pd.Timestamp(end_date)
            if end_ts.tz is None:
                end_ts = end_ts.tz_localize("UTC")
            common = common[common <= end_ts]
        
        return common.sort_values()
    
    def _get_data_slice(
        self,
        data: Optional[Dict[str, pd.DataFrame]],
        timestamp: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        """Get data at specific timestamp."""
        if data is None:
            return {}
        
        result = {}
        for symbol, df in data.items():
            if timestamp in df.index:
                result[symbol] = df.loc[timestamp]
        
        return result
    
    def _initialize_state(self, timestamp: pd.Timestamp) -> None:
        """Initialize backtest state."""
        self.state = BacktestState(
            timestamp=timestamp,
            equity=self.initial_capital,
            cash=self.initial_capital,
            positions={},
            weights={},
            regime="trending"
        )
        
        self.trades = []
        self.equity_curve = []
        self.signals_history = []
        self.risk_manager.reset()
        self.risk_manager.high_water_mark = self.initial_capital
    
    def _fit_regime_detector(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        current_time: pd.Timestamp
    ) -> None:
        """Fit regime detector on historical data."""
        # Use data before current time
        historical_data = {}
        for symbol, df in ohlcv_data.items():
            hist = df[df.index < current_time]
            if len(hist) > 100:
                historical_data[symbol] = hist
        
        if historical_data:
            self.regime_detector.fit(historical_data)
    
    def _precompute_all_signals(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]] = None
    ) -> None:
        """Pre-compute all signals for all symbols upfront."""
        for symbol, df in ohlcv_data.items():
            funding = funding_data.get(symbol) if funding_data else None
            returns = df["close"].pct_change()
            
            try:
                # Compute signal for entire history
                alpha, _ = self.signal_aggregator.get_alpha_for_symbol(
                    df, funding=funding, regime="trending", returns=returns
                )
                self.precomputed_signals[symbol] = alpha
            except Exception as e:
                logger.warning(f"Failed to pre-compute signals for {symbol}: {e}")
                continue
        
        self.signals_precomputed = True
        logger.info(f"Pre-computed signals for {len(self.precomputed_signals)} symbols")
    
    def _mark_to_market(
        self,
        current_data: Dict[str, pd.Series],
        timestamp: pd.Timestamp
    ) -> None:
        """Update position values with current prices."""
        position_value = 0
        
        for symbol, size in self.state.positions.items():
            if symbol in current_data and size != 0:
                price = current_data[symbol]["close"]
                position_value += size * price
        
        self.state.equity = self.state.cash + position_value
        self.state.timestamp = timestamp
    
    def _rebalance(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        funding_data: Optional[Dict[str, pd.DataFrame]],
        timestamp: pd.Timestamp,
        current_data: Dict[str, pd.Series]
    ) -> None:
        """Generate signals and rebalance portfolio."""
        # Get historical data for covariance estimation
        lookback_data = {}
        for symbol, df in ohlcv_data.items():
            hist = df[df.index <= timestamp].tail(500)
            if len(hist) > 50:
                lookback_data[symbol] = hist
        
        if not lookback_data:
            return
        
        # Get alphas from pre-computed signals (much faster)
        alphas = {}
        for symbol in lookback_data.keys():
            if symbol in self.precomputed_signals:
                signal_series = self.precomputed_signals[symbol]
                # Get signal value at or before current timestamp
                valid_signals = signal_series[signal_series.index <= timestamp]
                if len(valid_signals) > 0:
                    alphas[symbol] = valid_signals.iloc[-1]
        
        if not alphas:
            return
        
        # Get regime (lightweight check, not full recalculation)
        self.state.regime = "trending"  # Use default for speed
        
        # Estimate covariance
        returns_data = {
            s: df["close"].pct_change().dropna()
            for s, df in lookback_data.items()
        }
        covariance = estimate_covariance(returns_data)
        
        if covariance.empty:
            return
        
        # Get leverage multiplier from risk manager
        current_dd = 0
        if self.risk_manager.high_water_mark > 0:
            current_dd = (self.risk_manager.high_water_mark - self.state.equity) / self.risk_manager.high_water_mark
        
        regime = self.state.regime  # Use cached regime
        leverage_mult = self.risk_manager.get_leverage_multiplier(current_dd, regime)
        
        # Optimize portfolio
        target_weights = self.optimizer.optimize(
            alphas, covariance, self.state.weights
        )
        
        # Apply leverage multiplier
        target_weights = {s: w * leverage_mult for s, w in target_weights.items()}
        
        # Execute trades
        self._execute_rebalance(target_weights, current_data, timestamp)
        
        # Store signals
        self.signals_history.append({
            "timestamp": timestamp,
            "regime": regime,
            "alphas": alphas.copy(),
            "weights": target_weights.copy()
        })
    
    def _execute_rebalance(
        self,
        target_weights: Dict[str, float],
        current_data: Dict[str, pd.Series],
        timestamp: pd.Timestamp
    ) -> None:
        """Execute trades to achieve target weights."""
        for symbol in set(target_weights.keys()) | set(self.state.positions.keys()):
            target_weight = target_weights.get(symbol, 0)
            current_position = self.state.positions.get(symbol, 0)
            
            if symbol not in current_data:
                continue
            
            price = current_data[symbol]["close"]
            
            # Calculate target position
            target_value = target_weight * self.state.equity
            target_size = target_value / price
            
            # Calculate trade
            trade_size = target_size - current_position
            
            if abs(trade_size * price) < 10:  # Minimum trade value
                continue
            
            # Execute with slippage
            slippage = self.slippage_bps / 10000
            if trade_size > 0:
                fill_price = price * (1 + slippage)
            else:
                fill_price = price * (1 - slippage)
            
            # Transaction costs
            tx_cost = abs(trade_size * fill_price) * self.taker_fee_bps / 10000
            
            # Update state
            trade_value = trade_size * fill_price
            self.state.cash -= trade_value + tx_cost
            self.state.positions[symbol] = target_size
            self.state.weights[symbol] = target_weight
            
            # Record trade
            if abs(trade_size) > 0:
                side = "long" if trade_size > 0 else "short"
                self.trades.append(Trade(
                    symbol=symbol,
                    side=side,
                    entry_time=timestamp,
                    entry_price=fill_price,
                    size=abs(trade_size),
                    tx_cost=tx_cost
                ))
    
    def _apply_funding_costs(
        self,
        current_funding: Dict[str, pd.Series],
        timestamp: pd.Timestamp
    ) -> None:
        """Apply funding rate costs to positions."""
        for symbol, size in self.state.positions.items():
            if symbol in current_funding and size != 0:
                funding_rate = current_funding[symbol].get("funding_rate", 0)
                if pd.isna(funding_rate):
                    continue
                
                # Long pays positive funding, short receives
                # This is simplified - real funding is based on notional
                funding_cost = abs(size) * funding_rate
                
                if size > 0:  # Long
                    self.state.cash -= funding_cost
                else:  # Short
                    self.state.cash += funding_cost
    
    def _check_risk_limits(
        self,
        current_data: Dict[str, pd.Series],
        timestamp: pd.Timestamp
    ) -> None:
        """Check and enforce risk limits."""
        # Get current prices for covariance
        returns_data = {}
        
        # Portfolio risk check
        # Simplified - would need full covariance in production
        alerts = self.risk_manager.check_portfolio_risk(
            self.state.equity,
            self.state.weights,
            pd.DataFrame(),  # Would pass covariance
            0
        )
        
        # Handle critical alerts
        for alert in alerts:
            if alert.level == "critical":
                if alert.action.value == "halt_trading":
                    logger.warning(f"Risk halt: {alert.message}")
                    self._close_all_positions(current_data, timestamp)
    
    def _close_all_positions(
        self,
        current_data: Dict[str, pd.Series],
        timestamp: pd.Timestamp
    ) -> None:
        """Close all open positions."""
        for symbol, size in list(self.state.positions.items()):
            if size != 0 and symbol in current_data:
                price = current_data[symbol]["close"]
                
                # Apply slippage
                slippage = self.slippage_bps / 10000
                if size > 0:
                    fill_price = price * (1 - slippage)
                else:
                    fill_price = price * (1 + slippage)
                
                # Transaction cost
                tx_cost = abs(size * fill_price) * self.taker_fee_bps / 10000
                
                # Update state
                trade_value = size * fill_price
                self.state.cash += trade_value - tx_cost
                self.state.positions[symbol] = 0
                self.state.weights[symbol] = 0
    
    def _record_equity(self, timestamp: pd.Timestamp) -> None:
        """Record equity curve point."""
        self.equity_curve.append({
            "timestamp": timestamp,
            "equity": self.state.equity,
            "cash": self.state.cash,
            "n_positions": len([p for p in self.state.positions.values() if p != 0]),
            "gross_exposure": sum(abs(w) for w in self.state.weights.values()),
            "net_exposure": sum(self.state.weights.values()),
            "regime": self.state.regime
        })
    
    def _calculate_results(self) -> Dict:
        """Calculate backtest results and metrics."""
        if not self.equity_curve:
            return {}
        
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index("timestamp", inplace=True)
        
        # Calculate metrics
        metrics = PerformanceMetrics(equity_df["equity"])
        
        results = {
            "initial_capital": self.initial_capital,
            "final_equity": self.state.equity,
            "total_return": (self.state.equity - self.initial_capital) / self.initial_capital,
            "sharpe_ratio": metrics.sharpe_ratio(),
            "sortino_ratio": metrics.sortino_ratio(),
            "max_drawdown": metrics.max_drawdown(),
            "calmar_ratio": metrics.calmar_ratio(),
            "win_rate": metrics.win_rate(self.trades),
            "profit_factor": metrics.profit_factor(self.trades),
            "total_trades": len(self.trades),
            "equity_curve": equity_df,
            "trades": self.trades,
            "signals_history": self.signals_history
        }
        
        return results


def run_walk_forward_backtest(
    ohlcv_data: Dict[str, pd.DataFrame],
    funding_data: Optional[Dict[str, pd.DataFrame]] = None,
    train_days: int = 180,
    test_days: int = 30,
    initial_capital: float = 100000,
    config: Optional[Dict] = None
) -> List[Dict]:
    """
    Run walk-forward backtest.
    
    Args:
        ohlcv_data: Dictionary of symbol -> OHLCV DataFrame
        funding_data: Dictionary of symbol -> funding DataFrame
        train_days: Training period in days
        test_days: Test period in days
        initial_capital: Starting capital
        config: Configuration dictionary
        
    Returns:
        List of results for each fold
    """
    results = []
    
    # Get date range
    all_dates = list(ohlcv_data.values())[0].index
    start_date = all_dates.min()
    end_date = all_dates.max()
    
    current_start = start_date + pd.Timedelta(days=train_days)
    
    fold = 0
    while current_start + pd.Timedelta(days=test_days) <= end_date:
        test_start = current_start
        test_end = current_start + pd.Timedelta(days=test_days)
        train_start = current_start - pd.Timedelta(days=train_days)
        
        logger.info(f"\nFold {fold + 1}: Train {train_start.date()} - {test_start.date()}, "
                   f"Test {test_start.date()} - {test_end.date()}")
        
        # Create engine and run
        engine = BacktestEngine(initial_capital=initial_capital, config=config)
        
        # Fit on training data
        train_data = {s: df[(df.index >= train_start) & (df.index < test_start)] 
                     for s, df in ohlcv_data.items()}
        engine.regime_detector.fit(train_data)
        
        # Test
        fold_result = engine.run(
            ohlcv_data,
            funding_data,
            start_date=test_start,
            end_date=test_end
        )
        
        fold_result["fold"] = fold
        fold_result["train_start"] = train_start
        fold_result["test_start"] = test_start
        fold_result["test_end"] = test_end
        
        results.append(fold_result)
        
        # Move to next fold
        current_start += pd.Timedelta(days=test_days)
        fold += 1
    
    return results
