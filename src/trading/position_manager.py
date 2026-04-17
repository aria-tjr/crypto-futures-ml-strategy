"""
Position Manager for Live Trading.

Handles:
- Real-time position tracking
- PnL calculation
- Risk monitoring
- Position sync with exchange
- Circuit breakers
"""

import asyncio
import time
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from loguru import logger

from .bybit_client import BybitClient


class PositionSide(Enum):
    """Position side."""
    LONG = "Buy"
    SHORT = "Sell"
    NONE = "None"


@dataclass
class Position:
    """Live position data."""
    symbol: str
    side: PositionSide
    size: float
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    realized_pnl: float
    leverage: int
    liquidation_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    created_time: datetime = field(default_factory=datetime.now)
    
    @property
    def position_value(self) -> float:
        """Position value in USDT."""
        return self.size * self.entry_price
    
    @property
    def pnl_pct(self) -> float:
        """Unrealized PnL percentage."""
        if self.entry_price == 0:
            return 0
        if self.side == PositionSide.LONG:
            return (self.mark_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - self.mark_price) / self.entry_price


@dataclass
class AccountState:
    """Account state snapshot."""
    equity: float
    available_balance: float
    used_margin: float
    unrealized_pnl: float
    realized_pnl: float
    margin_ratio: float
    timestamp: datetime = field(default_factory=datetime.now)


class PositionManager:
    """
    Real-time position and account manager.
    
    Features:
    - Sync positions with exchange
    - Track real-time PnL
    - Monitor risk levels
    - Circuit breaker triggers
    - Position state persistence
    """
    
    def __init__(
        self,
        client: BybitClient,
        symbols: List[str],
        max_drawdown: float = 0.10,  # 10% max drawdown
        max_position_pct: float = 0.20,  # 20% max per position
        sync_interval: float = 5.0  # Seconds between syncs
    ):
        self.client = client
        self.symbols = symbols
        self.max_drawdown = max_drawdown
        self.max_position_pct = max_position_pct
        self.sync_interval = sync_interval
        
        # State
        self.positions: Dict[str, Position] = {}
        self.account: Optional[AccountState] = None
        self.initial_equity: Optional[float] = None
        self.high_water_mark: float = 0
        
        # Monitoring
        self.running = False
        self._sync_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.on_position_update: Optional[Callable[[Position], None]] = None
        self.on_drawdown_alert: Optional[Callable[[float], None]] = None
        self.on_circuit_breaker: Optional[Callable[[str], None]] = None
        
        # Circuit breaker state
        self.circuit_breaker_triggered = False
        self.circuit_breaker_reason: Optional[str] = None
        
        # Statistics
        self.total_realized_pnl = 0.0
        self.total_trades = 0
        self.winning_trades = 0
    
    async def start(self):
        """Start position monitoring."""
        self.running = True
        
        # Initial sync
        await self.sync_account()
        await self.sync_positions()
        
        # Set initial equity
        if self.account and self.account.equity:
            self.initial_equity = self.account.equity
            self.high_water_mark = self.account.equity
        else:
            # Default to demo account starting balance if sync failed
            self.initial_equity = 10000.0
            self.high_water_mark = 10000.0
            logger.warning("Could not get account equity, using default: $10,000")
        
        # Start sync loop
        self._sync_task = asyncio.create_task(self._sync_loop())
        
        logger.info(f"Position manager started. Initial equity: ${self.initial_equity:,.2f}")
    
    async def stop(self):
        """Stop position monitoring."""
        self.running = False
        if self._sync_task:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Position manager stopped")
    
    async def _sync_loop(self):
        """Background sync loop."""
        while self.running:
            try:
                await self.sync_account()
                await self.sync_positions()
                self._check_risk()
                
            except Exception as e:
                logger.error(f"Sync error: {e}")
            
            await asyncio.sleep(self.sync_interval)
    
    def _safe_float(self, value, default: float = 0.0) -> float:
        """Safely convert value to float, handling empty strings."""
        if value is None or value == '':
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default
    
    async def sync_account(self):
        """Sync account state from exchange."""
        try:
            result = await self.client.get_wallet_balance()
            
            if "list" in result and result["list"]:
                account_data = result["list"][0]
                
                # Get equity - try totalEquity first, then coin-level
                equity = self._safe_float(account_data.get("totalEquity"), 0)
                
                # Get available balance - try totalAvailableBalance first, then coin-level
                available_balance = self._safe_float(account_data.get("totalAvailableBalance"), 0)
                
                # If available balance is 0, check coin-level data (USDT)
                if available_balance == 0:
                    coins = account_data.get("coin", [])
                    for coin in coins:
                        if coin.get("coin") == "USDT":
                            # Use walletBalance - totalPositionIM as available
                            wallet = self._safe_float(coin.get("walletBalance"), 0)
                            position_im = self._safe_float(coin.get("totalPositionIM"), 0)
                            available_balance = wallet - position_im
                            if equity == 0:
                                equity = self._safe_float(coin.get("equity"), wallet)
                            break
                
                self.account = AccountState(
                    equity=equity,
                    available_balance=available_balance,
                    used_margin=self._safe_float(account_data.get("totalInitialMargin"), 0),
                    unrealized_pnl=self._safe_float(account_data.get("totalPerpUPL"), 0),
                    realized_pnl=0,  # Calculated separately
                    margin_ratio=self._safe_float(account_data.get("accountIMRate"), 0)
                )
                
                # Update high water mark
                if self.account.equity > self.high_water_mark:
                    self.high_water_mark = self.account.equity
                    
        except Exception as e:
            logger.error(f"Error syncing account: {e}")
    
    async def sync_positions(self):
        """Sync positions from exchange."""
        try:
            positions = await self.client.get_positions()
            
            current_symbols = set()
            
            for pos_data in positions:
                symbol = pos_data.get("symbol")
                size = float(pos_data.get("size", 0))
                
                if size == 0:
                    continue
                
                current_symbols.add(symbol)
                
                side = PositionSide.LONG if pos_data.get("side") == "Buy" else PositionSide.SHORT
                
                position = Position(
                    symbol=symbol,
                    side=side,
                    size=size,
                    entry_price=float(pos_data.get("avgPrice", 0)),
                    mark_price=float(pos_data.get("markPrice", 0)),
                    unrealized_pnl=float(pos_data.get("unrealisedPnl", 0)),
                    realized_pnl=float(pos_data.get("cumRealisedPnl", 0)),
                    leverage=int(pos_data.get("leverage", 1)),
                    liquidation_price=float(pos_data.get("liqPrice", 0) or 0),
                    stop_loss=float(pos_data.get("stopLoss", 0) or 0) or None,
                    take_profit=float(pos_data.get("takeProfit", 0) or 0) or None
                )
                
                # Check if position changed
                if symbol in self.positions:
                    old_pos = self.positions[symbol]
                    if old_pos.size != position.size:
                        # Position changed - track trade
                        if position.size < old_pos.size:
                            # Partial close
                            pnl = position.realized_pnl - old_pos.realized_pnl
                            self.total_realized_pnl += pnl
                            self.total_trades += 1
                            if pnl > 0:
                                self.winning_trades += 1
                
                self.positions[symbol] = position
                
                if self.on_position_update:
                    self.on_position_update(position)
            
            # Remove closed positions
            closed = set(self.positions.keys()) - current_symbols
            for symbol in closed:
                if symbol in self.positions:
                    old_pos = self.positions[symbol]
                    self.total_realized_pnl += old_pos.realized_pnl
                    self.total_trades += 1
                    if old_pos.unrealized_pnl > 0:
                        self.winning_trades += 1
                    del self.positions[symbol]
                    logger.info(f"Position closed: {symbol}")
                    
        except Exception as e:
            logger.error(f"Error syncing positions: {e}")
    
    def _check_risk(self):
        """Check risk levels and trigger circuit breakers."""
        if not self.account or not self.initial_equity:
            return
        
        # Check drawdown
        drawdown = (self.high_water_mark - self.account.equity) / self.high_water_mark
        
        if drawdown >= self.max_drawdown:
            self._trigger_circuit_breaker(
                f"Max drawdown exceeded: {drawdown:.1%} >= {self.max_drawdown:.1%}"
            )
            if self.on_drawdown_alert:
                self.on_drawdown_alert(drawdown)
        
        # Check margin ratio (approaching liquidation)
        if self.account.margin_ratio > 0.8:
            self._trigger_circuit_breaker(
                f"High margin ratio: {self.account.margin_ratio:.1%}"
            )
    
    def _trigger_circuit_breaker(self, reason: str):
        """Trigger circuit breaker."""
        if self.circuit_breaker_triggered:
            return
        
        self.circuit_breaker_triggered = True
        self.circuit_breaker_reason = reason
        
        logger.warning(f"CIRCUIT BREAKER TRIGGERED: {reason}")
        
        if self.on_circuit_breaker:
            self.on_circuit_breaker(reason)
    
    def reset_circuit_breaker(self):
        """Reset circuit breaker after manual review."""
        self.circuit_breaker_triggered = False
        self.circuit_breaker_reason = None
        logger.info("Circuit breaker reset")
    
    def can_open_position(
        self,
        symbol: str,
        position_value: float
    ) -> Tuple[bool, str]:
        """Check if new position can be opened."""
        # Circuit breaker
        if self.circuit_breaker_triggered:
            return False, f"Circuit breaker active: {self.circuit_breaker_reason}"
        
        # Account check
        if not self.account:
            return False, "Account not synced"
        
        # Available balance
        if position_value > self.account.available_balance:
            return False, f"Insufficient balance: need ${position_value:.2f}, have ${self.account.available_balance:.2f}"
        
        # Position size limit
        max_size = self.account.equity * self.max_position_pct
        if position_value > max_size:
            return False, f"Position too large: ${position_value:.2f} > ${max_size:.2f} (max {self.max_position_pct:.0%})"
        
        # Already have position?
        if symbol in self.positions:
            return False, f"Already have position in {symbol}"
        
        return True, "OK"
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for symbol."""
        return self.positions.get(symbol)
    
    def has_position(self, symbol: str) -> bool:
        """Check if have position."""
        return symbol in self.positions and self.positions[symbol].size > 0
    
    def get_total_exposure(self) -> float:
        """Get total position exposure in USDT."""
        return sum(pos.position_value for pos in self.positions.values())
    
    def get_current_drawdown(self) -> float:
        """Get current drawdown from high water mark."""
        if not self.account or self.high_water_mark == 0:
            return 0
        return (self.high_water_mark - self.account.equity) / self.high_water_mark
    
    def get_stats(self) -> Dict:
        """Get position manager statistics."""
        return {
            "equity": self.account.equity if self.account else 0,
            "initial_equity": self.initial_equity or 0,
            "high_water_mark": self.high_water_mark,
            "current_drawdown": self.get_current_drawdown(),
            "total_exposure": self.get_total_exposure(),
            "open_positions": len(self.positions),
            "total_unrealized_pnl": sum(p.unrealized_pnl for p in self.positions.values()),
            "total_realized_pnl": self.total_realized_pnl,
            "total_trades": self.total_trades,
            "win_rate": self.winning_trades / max(self.total_trades, 1),
            "circuit_breaker": self.circuit_breaker_triggered,
            "circuit_breaker_reason": self.circuit_breaker_reason
        }
    
    def get_positions_summary(self) -> List[Dict]:
        """Get summary of all positions."""
        return [
            {
                "symbol": pos.symbol,
                "side": pos.side.value,
                "size": pos.size,
                "entry": pos.entry_price,
                "mark": pos.mark_price,
                "pnl": pos.unrealized_pnl,
                "pnl_pct": pos.pnl_pct,
                "leverage": pos.leverage
            }
            for pos in self.positions.values()
        ]
