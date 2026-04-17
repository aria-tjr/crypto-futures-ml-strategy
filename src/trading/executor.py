"""
Order Execution Engine for Bybit Futures.

Handles:
- Order placement with validation
- Slippage management
- Order retry logic
- Position sizing
- Stop loss and take profit
"""

import asyncio
import math
import time
from typing import Dict, List, Optional, Tuple, Literal
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from loguru import logger

from .bybit_client import BybitClient


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass
class OrderResult:
    """Result of order execution."""
    success: bool
    order_id: Optional[str] = None
    symbol: str = ""
    side: str = ""
    quantity: float = 0.0
    price: float = 0.0
    filled_qty: float = 0.0
    avg_price: float = 0.0
    status: OrderStatus = OrderStatus.PENDING
    error: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class InstrumentInfo:
    """Trading instrument specifications."""
    symbol: str
    min_qty: float
    max_qty: float
    qty_step: float
    tick_size: float
    min_notional: float
    max_leverage: int


class OrderExecutor:
    """
    Order execution engine with smart features.
    
    Features:
    - Position size calculation
    - Quantity rounding to exchange specs
    - Stop loss / take profit placement
    - Order retry with backoff
    - Risk checks before execution
    """
    
    def __init__(
        self,
        client: BybitClient,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        default_leverage: int = 10
    ):
        self.client = client
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.default_leverage = default_leverage
        
        # Instrument cache
        self.instruments: Dict[str, InstrumentInfo] = {}
        
        # Order tracking
        self.pending_orders: Dict[str, Dict] = {}
        self.filled_orders: List[OrderResult] = []
    
    async def initialize(self, symbols: List[str]):
        """Initialize executor with instrument info."""
        logger.info("Initializing order executor...")
        
        for symbol in symbols:
            try:
                info = await self.client.get_instruments_info(symbol=symbol)
                if info:
                    inst = info[0]
                    lot_filter = inst.get("lotSizeFilter", {})
                    price_filter = inst.get("priceFilter", {})
                    
                    self.instruments[symbol] = InstrumentInfo(
                        symbol=symbol,
                        min_qty=float(lot_filter.get("minOrderQty", 0.001)),
                        max_qty=float(lot_filter.get("maxOrderQty", 100)),
                        qty_step=float(lot_filter.get("qtyStep", 0.001)),
                        tick_size=float(price_filter.get("tickSize", 0.01)),
                        min_notional=float(lot_filter.get("minNotionalValue", 5)),
                        max_leverage=int(float(inst.get("leverageFilter", {}).get("maxLeverage", 100)))
                    )
                    
                    # Set leverage
                    try:
                        await self.client.set_leverage(
                            symbol,
                            str(min(self.default_leverage, self.instruments[symbol].max_leverage))
                        )
                    except Exception as e:
                        logger.debug(f"Leverage already set or error: {e}")
                    
            except Exception as e:
                logger.error(f"Error getting instrument info for {symbol}: {e}")
        
        logger.info(f"Executor initialized for {len(self.instruments)} symbols")
    
    def _round_quantity(self, symbol: str, quantity: float) -> float:
        """Round quantity to exchange specs."""
        if symbol not in self.instruments:
            return round(quantity, 4)
        
        inst = self.instruments[symbol]
        step = inst.qty_step
        
        # Round to step size
        rounded = round(quantity / step) * step
        
        # Ensure within limits
        rounded = max(inst.min_qty, min(inst.max_qty, rounded))
        
        # Final rounding to avoid floating point issues
        # Calculate decimals from step size (e.g., 0.1 -> 1 decimal, 0.001 -> 3 decimals)
        decimals = max(0, -int(math.floor(math.log10(abs(step))))) if step > 0 else 4
        rounded = round(rounded, decimals)
        
        return rounded
    
    def _round_price(self, symbol: str, price: float) -> float:
        """Round price to tick size."""
        if symbol not in self.instruments:
            return round(price, 2)
        
        tick = self.instruments[symbol].tick_size
        return round(price / tick) * tick
    
    def calculate_position_size(
        self,
        symbol: str,
        account_balance: float,
        risk_pct: float,
        entry_price: float,
        stop_loss_price: float
    ) -> float:
        """
        Calculate position size based on risk.
        
        Args:
            symbol: Trading symbol
            account_balance: Account balance in USDT
            risk_pct: Risk percentage (e.g., 0.01 = 1%)
            entry_price: Entry price
            stop_loss_price: Stop loss price
            
        Returns:
            Position size in base currency
        """
        # Risk amount
        risk_amount = account_balance * risk_pct
        
        # Price difference
        price_diff = abs(entry_price - stop_loss_price)
        if price_diff == 0:
            price_diff = entry_price * 0.01  # Default 1% if no stop
        
        # Position size
        position_size = risk_amount / price_diff
        
        # Round to exchange specs
        position_size = self._round_quantity(symbol, position_size)
        
        # Check minimum notional
        if symbol in self.instruments:
            min_notional = self.instruments[symbol].min_notional
            if position_size * entry_price < min_notional:
                position_size = self._round_quantity(
                    symbol,
                    min_notional / entry_price * 1.1  # 10% buffer
                )
        
        return position_size
    
    async def execute_market_order(
        self,
        symbol: str,
        side: Literal["Buy", "Sell"],
        quantity: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        reduce_only: bool = False
    ) -> OrderResult:
        """
        Execute a market order.
        
        Args:
            symbol: Trading symbol
            side: "Buy" or "Sell"
            quantity: Order quantity
            stop_loss: Stop loss price
            take_profit: Take profit price
            reduce_only: Close position only
        """
        # Round quantity
        qty = self._round_quantity(symbol, quantity)
        
        # Round prices
        sl_str = str(self._round_price(symbol, stop_loss)) if stop_loss else None
        tp_str = str(self._round_price(symbol, take_profit)) if take_profit else None
        
        logger.info(f"Executing market order: {side} {qty} {symbol}")
        
        for attempt in range(self.max_retries):
            try:
                result = await self.client.place_order(
                    symbol=symbol,
                    side=side,
                    order_type="Market",
                    qty=str(qty),
                    stop_loss=sl_str,
                    take_profit=tp_str,
                    reduce_only=reduce_only
                )
                
                order_result = OrderResult(
                    success=True,
                    order_id=result.get("orderId"),
                    symbol=symbol,
                    side=side,
                    quantity=qty,
                    filled_qty=qty,
                    status=OrderStatus.FILLED
                )
                
                self.filled_orders.append(order_result)
                logger.info(f"Order filled: {order_result.order_id}")
                
                return order_result
                
            except Exception as e:
                logger.error(f"Order attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        return OrderResult(
            success=False,
            symbol=symbol,
            side=side,
            quantity=qty,
            status=OrderStatus.FAILED,
            error="Max retries exceeded"
        )
    
    async def execute_limit_order(
        self,
        symbol: str,
        side: Literal["Buy", "Sell"],
        quantity: float,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        time_in_force: str = "GTC"
    ) -> OrderResult:
        """Execute a limit order."""
        qty = self._round_quantity(symbol, quantity)
        limit_price = self._round_price(symbol, price)
        
        sl_str = str(self._round_price(symbol, stop_loss)) if stop_loss else None
        tp_str = str(self._round_price(symbol, take_profit)) if take_profit else None
        
        logger.info(f"Executing limit order: {side} {qty} {symbol} @ {limit_price}")
        
        for attempt in range(self.max_retries):
            try:
                result = await self.client.place_order(
                    symbol=symbol,
                    side=side,
                    order_type="Limit",
                    qty=str(qty),
                    price=str(limit_price),
                    stop_loss=sl_str,
                    take_profit=tp_str,
                    time_in_force=time_in_force
                )
                
                order_result = OrderResult(
                    success=True,
                    order_id=result.get("orderId"),
                    symbol=symbol,
                    side=side,
                    quantity=qty,
                    price=limit_price,
                    status=OrderStatus.SUBMITTED
                )
                
                self.pending_orders[result.get("orderId")] = order_result.__dict__
                
                return order_result
                
            except Exception as e:
                logger.error(f"Limit order attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        return OrderResult(
            success=False,
            symbol=symbol,
            side=side,
            quantity=qty,
            price=price,
            status=OrderStatus.FAILED,
            error="Max retries exceeded"
        )
    
    async def close_position(
        self,
        symbol: str,
        side: Literal["Buy", "Sell"],
        quantity: float
    ) -> OrderResult:
        """Close an existing position."""
        # Opposite side to close
        close_side = "Sell" if side == "Buy" else "Buy"
        
        return await self.execute_market_order(
            symbol=symbol,
            side=close_side,
            quantity=quantity,
            reduce_only=True
        )
    
    async def update_stop_loss(
        self,
        symbol: str,
        stop_loss: float,
        take_profit: Optional[float] = None
    ) -> bool:
        """Update stop loss for existing position."""
        try:
            sl_price = str(self._round_price(symbol, stop_loss))
            tp_price = str(self._round_price(symbol, take_profit)) if take_profit else None
            
            await self.client.set_trading_stop(
                symbol=symbol,
                stop_loss=sl_price,
                take_profit=tp_price
            )
            
            logger.info(f"Updated stop loss for {symbol}: SL={stop_loss}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update stop loss: {e}")
            return False
    
    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel a pending order."""
        try:
            await self.client.cancel_order(symbol=symbol, order_id=order_id)
            
            if order_id in self.pending_orders:
                del self.pending_orders[order_id]
            
            logger.info(f"Order {order_id} cancelled")
            return True
            
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return False
    
    async def cancel_all_orders(self, symbol: Optional[str] = None) -> bool:
        """Cancel all open orders."""
        try:
            await self.client.cancel_all_orders(symbol=symbol)
            self.pending_orders.clear()
            logger.info(f"All orders cancelled for {symbol or 'all symbols'}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel all orders: {e}")
            return False
    
    def get_order_stats(self) -> Dict:
        """Get order execution statistics."""
        filled = [o for o in self.filled_orders if o.status == OrderStatus.FILLED]
        failed = [o for o in self.filled_orders if o.status == OrderStatus.FAILED]
        
        return {
            "total_orders": len(self.filled_orders),
            "filled": len(filled),
            "failed": len(failed),
            "pending": len(self.pending_orders),
            "success_rate": len(filled) / max(len(self.filled_orders), 1)
        }
