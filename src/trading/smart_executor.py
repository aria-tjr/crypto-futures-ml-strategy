"""
Smart Order Execution Engine.

Features:
- Adaptive order type selection (market vs limit)
- Slippage prediction
- Time-weighted execution (TWAP)
- Spread-aware execution
- Iceberg orders for large sizes
"""

import asyncio
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from loguru import logger


class OrderStrategy(Enum):
    """Order execution strategies."""
    MARKET = "market"  # Immediate fill
    LIMIT = "limit"  # Wait for price
    TWAP = "twap"  # Time-weighted average
    ICEBERG = "iceberg"  # Hidden size
    ADAPTIVE = "adaptive"  # Auto-select


@dataclass
class SmartExecutionConfig:
    """Configuration for smart execution."""
    # Spread thresholds
    max_spread_for_market: float = 0.001  # Use market if spread < 0.1%
    limit_offset_pct: float = 0.0005  # Offset for limit orders
    
    # Confidence thresholds
    min_confidence_for_market: float = 0.70  # Only market when confident
    
    # TWAP settings
    twap_intervals: int = 5  # Number of slices
    twap_duration_seconds: int = 300  # 5 minutes
    
    # Iceberg settings
    iceberg_visible_pct: float = 0.20  # Show 20% of order
    large_order_threshold: float = 0.10  # 10% of avg volume = large
    
    # Slippage
    max_slippage: float = 0.005  # Maximum 0.5% slippage
    slippage_lookback: int = 50  # Bars for slippage estimation
    
    # Retry
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@dataclass
class ExecutionResult:
    """Result of order execution."""
    order_id: str
    symbol: str
    side: str
    strategy: str
    requested_qty: float
    filled_qty: float
    avg_fill_price: float
    expected_price: float
    slippage: float
    execution_time_ms: int
    num_fills: int
    success: bool
    error: Optional[str] = None


class SlippagePredictor:
    """
    Predict expected slippage for orders.
    
    Based on:
    - Order size relative to volume
    - Current volatility
    - Spread
    - Time of day
    """
    
    def __init__(self, config: Optional[SmartExecutionConfig] = None):
        self.config = config or SmartExecutionConfig()
        self._historical_slippage: List[float] = []
    
    def predict_slippage(
        self,
        order_size: float,
        current_price: float,
        df: pd.DataFrame,
        spread: float,
        side: str
    ) -> float:
        """
        Predict slippage for an order.
        
        Args:
            order_size: Order size in base currency
            current_price: Current market price
            df: OHLCV DataFrame
            spread: Current bid-ask spread
            side: Order side
            
        Returns:
            Predicted slippage as decimal
        """
        if len(df) < self.config.slippage_lookback:
            return spread / 2
        
        recent = df.iloc[-self.config.slippage_lookback:]
        
        # Size impact
        avg_volume = recent['volume'].mean()
        size_ratio = order_size / (avg_volume * current_price + 1e-10)
        size_impact = np.sqrt(size_ratio) * 0.001  # Square root impact
        
        # Volatility impact
        returns = recent['close'].pct_change()
        volatility = returns.std()
        vol_impact = volatility * 0.5
        
        # Spread component
        spread_impact = spread * 0.5
        
        # Time of day (simplified - higher during low liquidity hours)
        if hasattr(df.index, 'hour'):
            hour = df.index[-1].hour
            # Lower liquidity during night hours (UTC 0-6)
            if 0 <= hour < 6:
                time_multiplier = 1.3
            else:
                time_multiplier = 1.0
        else:
            time_multiplier = 1.0
        
        # Combine
        predicted = (size_impact + vol_impact + spread_impact) * time_multiplier
        
        # Use historical adjustment if available
        if self._historical_slippage:
            historical_avg = np.mean(self._historical_slippage[-50:])
            predicted = 0.7 * predicted + 0.3 * historical_avg
        
        return min(predicted, self.config.max_slippage)
    
    def record_actual_slippage(self, slippage: float) -> None:
        """Record actual slippage for model improvement."""
        self._historical_slippage.append(slippage)


class SmartOrderExecutor:
    """
    Smart order execution engine.
    
    Selects optimal execution strategy based on:
    - Order size
    - Market conditions
    - Confidence level
    """
    
    def __init__(self, config: Optional[SmartExecutionConfig] = None):
        self.config = config or SmartExecutionConfig()
        self.slippage_predictor = SlippagePredictor(config)
        
        self._pending_orders: Dict[str, Dict] = {}
        self._execution_stats: List[ExecutionResult] = []
    
    def select_strategy(
        self,
        order_size: float,
        current_price: float,
        df: pd.DataFrame,
        spread: float,
        confidence: float
    ) -> OrderStrategy:
        """
        Select optimal execution strategy.
        
        Args:
            order_size: Order size in base currency
            current_price: Current market price
            df: OHLCV DataFrame
            spread: Current bid-ask spread
            confidence: Model confidence
            
        Returns:
            Selected OrderStrategy
        """
        # Calculate size relative to volume
        avg_volume = df['volume'].iloc[-20:].mean()
        size_ratio = order_size / (avg_volume * current_price + 1e-10)
        
        # Large orders -> TWAP or Iceberg
        if size_ratio > self.config.large_order_threshold:
            if size_ratio > 0.5:
                return OrderStrategy.ICEBERG
            else:
                return OrderStrategy.TWAP
        
        # High confidence + tight spread -> Market
        if confidence >= self.config.min_confidence_for_market:
            if spread <= self.config.max_spread_for_market:
                return OrderStrategy.MARKET
        
        # Default to limit
        return OrderStrategy.LIMIT
    
    def calculate_limit_price(
        self,
        current_price: float,
        side: str,
        spread: float,
        aggressive: bool = False
    ) -> float:
        """
        Calculate limit order price.
        
        Args:
            current_price: Current market price
            side: Order side (buy/sell)
            spread: Current spread
            aggressive: Cross the spread if True
            
        Returns:
            Limit price
        """
        offset = self.config.limit_offset_pct
        
        if aggressive:
            # Cross the spread for faster fill
            if side == "buy":
                return current_price * (1 + spread * 0.5)
            else:
                return current_price * (1 - spread * 0.5)
        else:
            # Place inside the spread
            if side == "buy":
                return current_price * (1 - offset)
            else:
                return current_price * (1 + offset)
    
    def create_twap_schedule(
        self,
        total_qty: float,
        n_slices: Optional[int] = None,
        duration_seconds: Optional[int] = None
    ) -> List[Dict]:
        """
        Create TWAP execution schedule.
        
        Args:
            total_qty: Total quantity to execute
            n_slices: Number of slices
            duration_seconds: Total duration
            
        Returns:
            List of slice specifications
        """
        n = n_slices or self.config.twap_intervals
        duration = duration_seconds or self.config.twap_duration_seconds
        
        slice_qty = total_qty / n
        interval = duration / n
        
        schedule = []
        for i in range(n):
            schedule.append({
                'slice_num': i + 1,
                'quantity': slice_qty,
                'delay_seconds': i * interval,
                'executed': False
            })
        
        return schedule
    
    def create_iceberg_order(
        self,
        total_qty: float,
        visible_pct: Optional[float] = None
    ) -> Dict:
        """
        Create iceberg order specification.
        
        Args:
            total_qty: Total quantity
            visible_pct: Visible portion percentage
            
        Returns:
            Iceberg order spec
        """
        visible = visible_pct or self.config.iceberg_visible_pct
        
        return {
            'total_quantity': total_qty,
            'visible_quantity': total_qty * visible,
            'remaining': total_qty,
            'fills': []
        }
    
    async def execute_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        current_price: float,
        df: pd.DataFrame,
        spread: float,
        confidence: float,
        client: Any,  # BybitClient or similar
        strategy: Optional[OrderStrategy] = None
    ) -> ExecutionResult:
        """
        Execute an order with smart routing.
        
        Args:
            symbol: Trading symbol
            side: Order side
            quantity: Order quantity
            current_price: Current price
            df: OHLCV DataFrame
            spread: Current spread
            confidence: Model confidence
            client: Exchange client
            strategy: Force specific strategy (optional)
            
        Returns:
            ExecutionResult
        """
        start_time = datetime.now()
        
        # Select strategy
        if strategy is None:
            strategy = self.select_strategy(
                quantity * current_price,
                current_price,
                df,
                spread,
                confidence
            )
        
        logger.info(f"Executing {side} {quantity} {symbol} with {strategy.value} strategy")
        
        # Predict slippage
        expected_slippage = self.slippage_predictor.predict_slippage(
            quantity * current_price,
            current_price,
            df,
            spread,
            side
        )
        
        try:
            if strategy == OrderStrategy.MARKET:
                result = await self._execute_market(
                    client, symbol, side, quantity, current_price
                )
            elif strategy == OrderStrategy.LIMIT:
                limit_price = self.calculate_limit_price(
                    current_price, side, spread, aggressive=confidence > 0.75
                )
                result = await self._execute_limit(
                    client, symbol, side, quantity, limit_price, current_price
                )
            elif strategy == OrderStrategy.TWAP:
                result = await self._execute_twap(
                    client, symbol, side, quantity, current_price, df
                )
            elif strategy == OrderStrategy.ICEBERG:
                result = await self._execute_iceberg(
                    client, symbol, side, quantity, current_price
                )
            else:
                result = await self._execute_market(
                    client, symbol, side, quantity, current_price
                )
            
            # Calculate actual slippage
            actual_slippage = abs(result.avg_fill_price - current_price) / current_price
            result.slippage = actual_slippage
            
            # Record for learning
            self.slippage_predictor.record_actual_slippage(actual_slippage)
            
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            result.execution_time_ms = int(execution_time)
            
            self._execution_stats.append(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Execution error: {e}")
            execution_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return ExecutionResult(
                order_id="",
                symbol=symbol,
                side=side,
                strategy=strategy.value,
                requested_qty=quantity,
                filled_qty=0,
                avg_fill_price=0,
                expected_price=current_price,
                slippage=0,
                execution_time_ms=int(execution_time),
                num_fills=0,
                success=False,
                error=str(e)
            )
    
    async def _execute_market(
        self,
        client: Any,
        symbol: str,
        side: str,
        quantity: float,
        expected_price: float
    ) -> ExecutionResult:
        """Execute market order."""
        order_side = "Buy" if side == "buy" else "Sell"
        
        result = await client.place_order(
            category="linear",
            symbol=symbol,
            side=order_side,
            orderType="Market",
            qty=str(quantity)
        )
        
        # Get fill details
        if result.get('retCode') == 0:
            order_info = result.get('result', {})
            order_id = order_info.get('orderId', '')
            
            # Get executed price
            avg_price = float(order_info.get('avgPrice', expected_price))
            filled_qty = float(order_info.get('cumExecQty', quantity))
            
            return ExecutionResult(
                order_id=order_id,
                symbol=symbol,
                side=side,
                strategy="market",
                requested_qty=quantity,
                filled_qty=filled_qty,
                avg_fill_price=avg_price,
                expected_price=expected_price,
                slippage=0,  # Calculated later
                execution_time_ms=0,
                num_fills=1,
                success=True
            )
        else:
            raise Exception(result.get('retMsg', 'Unknown error'))
    
    async def _execute_limit(
        self,
        client: Any,
        symbol: str,
        side: str,
        quantity: float,
        limit_price: float,
        expected_price: float,
        timeout_seconds: int = 30
    ) -> ExecutionResult:
        """Execute limit order with timeout."""
        order_side = "Buy" if side == "buy" else "Sell"
        
        result = await client.place_order(
            category="linear",
            symbol=symbol,
            side=order_side,
            orderType="Limit",
            qty=str(quantity),
            price=str(limit_price)
        )
        
        if result.get('retCode') != 0:
            raise Exception(result.get('retMsg', 'Unknown error'))
        
        order_id = result.get('result', {}).get('orderId', '')
        
        # Wait for fill or timeout
        start = datetime.now()
        filled_qty = 0
        avg_price = limit_price
        
        while (datetime.now() - start).total_seconds() < timeout_seconds:
            # Check order status
            order_status = await client.get_open_orders(
                category="linear",
                symbol=symbol,
                orderId=order_id
            )
            
            orders = order_status.get('result', {}).get('list', [])
            
            if not orders:
                # Order filled or cancelled
                # Get from history
                history = await client.get_order_history(
                    category="linear",
                    symbol=symbol,
                    orderId=order_id
                )
                hist_orders = history.get('result', {}).get('list', [])
                
                if hist_orders:
                    order = hist_orders[0]
                    filled_qty = float(order.get('cumExecQty', 0))
                    avg_price = float(order.get('avgPrice', limit_price))
                break
            
            order = orders[0]
            filled_qty = float(order.get('cumExecQty', 0))
            
            if filled_qty >= quantity * 0.99:
                break
            
            await asyncio.sleep(1)
        
        # Cancel remaining if not fully filled
        if filled_qty < quantity * 0.99:
            await client.cancel_order(
                category="linear",
                symbol=symbol,
                orderId=order_id
            )
        
        return ExecutionResult(
            order_id=order_id,
            symbol=symbol,
            side=side,
            strategy="limit",
            requested_qty=quantity,
            filled_qty=filled_qty,
            avg_fill_price=avg_price,
            expected_price=expected_price,
            slippage=0,
            execution_time_ms=0,
            num_fills=1,
            success=filled_qty > 0
        )
    
    async def _execute_twap(
        self,
        client: Any,
        symbol: str,
        side: str,
        quantity: float,
        expected_price: float,
        df: pd.DataFrame
    ) -> ExecutionResult:
        """Execute TWAP order."""
        schedule = self.create_twap_schedule(quantity)
        
        total_filled = 0
        total_value = 0
        fills = 0
        
        for slice_spec in schedule:
            if slice_spec['delay_seconds'] > 0:
                await asyncio.sleep(slice_spec['delay_seconds'])
            
            # Execute slice as market
            slice_result = await self._execute_market(
                client, symbol, side, slice_spec['quantity'], expected_price
            )
            
            if slice_result.success:
                total_filled += slice_result.filled_qty
                total_value += slice_result.filled_qty * slice_result.avg_fill_price
                fills += 1
        
        avg_price = total_value / total_filled if total_filled > 0 else expected_price
        
        return ExecutionResult(
            order_id=f"twap_{datetime.now().timestamp()}",
            symbol=symbol,
            side=side,
            strategy="twap",
            requested_qty=quantity,
            filled_qty=total_filled,
            avg_fill_price=avg_price,
            expected_price=expected_price,
            slippage=0,
            execution_time_ms=0,
            num_fills=fills,
            success=total_filled >= quantity * 0.9
        )
    
    async def _execute_iceberg(
        self,
        client: Any,
        symbol: str,
        side: str,
        quantity: float,
        expected_price: float
    ) -> ExecutionResult:
        """Execute iceberg order."""
        iceberg = self.create_iceberg_order(quantity)
        
        total_filled = 0
        total_value = 0
        fills = 0
        
        while iceberg['remaining'] > 0:
            slice_qty = min(iceberg['visible_quantity'], iceberg['remaining'])
            
            slice_result = await self._execute_market(
                client, symbol, side, slice_qty, expected_price
            )
            
            if slice_result.success:
                total_filled += slice_result.filled_qty
                total_value += slice_result.filled_qty * slice_result.avg_fill_price
                iceberg['remaining'] -= slice_result.filled_qty
                fills += 1
            else:
                break
            
            # Small delay between slices
            await asyncio.sleep(0.5)
        
        avg_price = total_value / total_filled if total_filled > 0 else expected_price
        
        return ExecutionResult(
            order_id=f"iceberg_{datetime.now().timestamp()}",
            symbol=symbol,
            side=side,
            strategy="iceberg",
            requested_qty=quantity,
            filled_qty=total_filled,
            avg_fill_price=avg_price,
            expected_price=expected_price,
            slippage=0,
            execution_time_ms=0,
            num_fills=fills,
            success=total_filled >= quantity * 0.9
        )
    
    def get_execution_stats(self) -> Dict:
        """Get execution statistics."""
        if not self._execution_stats:
            return {}
        
        slippages = [r.slippage for r in self._execution_stats if r.success]
        exec_times = [r.execution_time_ms for r in self._execution_stats]
        
        return {
            'total_orders': len(self._execution_stats),
            'success_rate': sum(1 for r in self._execution_stats if r.success) / len(self._execution_stats),
            'avg_slippage': np.mean(slippages) if slippages else 0,
            'max_slippage': max(slippages) if slippages else 0,
            'avg_execution_time_ms': np.mean(exec_times),
            'by_strategy': self._get_stats_by_strategy()
        }
    
    def _get_stats_by_strategy(self) -> Dict:
        """Get stats grouped by strategy."""
        stats = {}
        
        for strategy in OrderStrategy:
            results = [r for r in self._execution_stats if r.strategy == strategy.value]
            if results:
                slippages = [r.slippage for r in results if r.success]
                stats[strategy.value] = {
                    'count': len(results),
                    'success_rate': sum(1 for r in results if r.success) / len(results),
                    'avg_slippage': np.mean(slippages) if slippages else 0
                }
        
        return stats
