"""
Auto Trading Bot for Bybit Futures.

Main orchestrator that combines:
- ML models for signal generation
- Live data feed
- Order execution
- Position management
- Risk controls
"""

import asyncio
import signal
import os
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from loguru import logger

from .bybit_client import BybitClient, BybitConfig, create_bybit_client
from .live_feed import LiveDataFeed, CandleData
from .executor import OrderExecutor, OrderResult
from .position_manager import PositionManager, Position, PositionSide
from .position_sizing import PositionSizer, PositionSizingConfig
from .dynamic_stops import DynamicStopManager, DynamicStopConfig


@dataclass
class TradingBotConfig:
    """Trading bot configuration."""
    # API credentials
    api_key: str = ""
    api_secret: str = ""
    demo: bool = True  # Use demo account
    
    # Trading symbols
    symbols: List[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    
    # Timeframes
    timeframes: List[str] = field(default_factory=lambda: ["5", "15"])  # 5m, 15m
    signal_timeframe: str = "5"  # Primary timeframe for signals
    
    # Strategy
    strategy_interval_seconds: int = 60  # Run strategy every N seconds
    min_confidence: float = 0.60
    min_data_points: int = 100
    
    # Risk management
    risk_per_trade: float = 0.01  # 1% risk per trade
    max_position_pct: float = 0.15  # 15% max per position
    max_drawdown: float = 0.10  # 10% max drawdown
    leverage: int = 10
    
    # Stop loss / Take profit
    stop_loss_pct: float = 0.02  # 2% stop loss
    take_profit_pct: float = 0.04  # 4% take profit
    trailing_stop: bool = True
    
    # State persistence
    state_file: str = "bot_state.json"


@dataclass
class TradeSignal:
    """Trading signal from strategy."""
    symbol: str
    direction: int  # 1=long, -1=short, 0=neutral
    confidence: float
    predicted_return: float
    stop_loss: float
    take_profit: float
    timestamp: datetime = field(default_factory=datetime.now)


class TradingBot:
    """
    Main auto-trading bot.
    
    Features:
    - Integrates ML models for signals
    - Real-time data feed
    - Automatic order execution
    - Position and risk management
    - State persistence
    - Graceful shutdown
    """
    
    def __init__(self, config: TradingBotConfig):
        self.config = config
        
        # Initialize Bybit client
        self.client = create_bybit_client(
            api_key=config.api_key,
            api_secret=config.api_secret,
            demo=config.demo
        )
        
        # Components (initialized on start)
        self.data_feed: Optional[LiveDataFeed] = None
        self.executor: Optional[OrderExecutor] = None
        self.position_manager: Optional[PositionManager] = None
        
        # ML model manager (optional - can use simpler signals)
        self.model_manager = None
        self.upgraded_predictor = None  # Upgraded stacking ensemble with advanced features
        
        # Advanced risk management components
        self.position_sizer = PositionSizer(PositionSizingConfig(
            kelly_fraction=0.25,  # Quarter Kelly for safety
            max_position_size=config.max_position_pct,
            target_volatility=0.15,  # 15% annualized
            base_risk_per_trade=config.risk_per_trade
        ))
        self.stop_manager = DynamicStopManager(DynamicStopConfig(
            atr_period=14,
            atr_multiplier_sl=2.0,
            atr_multiplier_tp=3.0,
            trailing_activation=0.01  # Activate trailing at 1% profit
        ))
        
        # State
        self.running = False
        self.last_signals: Dict[str, TradeSignal] = {}
        self.trade_count = 0
        self.start_time: Optional[datetime] = None
        
        # Event loop
        self._strategy_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
    
    async def initialize(self):
        """Initialize all components."""
        logger.info("="*60)
        logger.info("INITIALIZING TRADING BOT")
        logger.info("="*60)
        logger.info(f"Mode: {'DEMO' if self.config.demo else 'LIVE'}")
        logger.info(f"Symbols: {self.config.symbols}")
        logger.info(f"Timeframes: {self.config.timeframes}")
        
        # Initialize data feed
        self.data_feed = LiveDataFeed(
            client=self.client,
            symbols=self.config.symbols,
            intervals=self.config.timeframes,
            on_candle=self._on_candle
        )
        
        # Initialize executor
        self.executor = OrderExecutor(
            client=self.client,
            default_leverage=self.config.leverage
        )
        await self.executor.initialize(self.config.symbols)
        
        # Initialize position manager
        self.position_manager = PositionManager(
            client=self.client,
            symbols=self.config.symbols,
            max_drawdown=self.config.max_drawdown,
            max_position_pct=self.config.max_position_pct
        )
        self.position_manager.on_circuit_breaker = self._on_circuit_breaker
        
        # Try to load ML models
        await self._load_models()
        
        # Load saved state
        self._load_state()
        
        logger.info("Bot initialized successfully")
    
    async def _load_models(self):
        """Load ML models if available."""
        # First try to load upgraded predictor (best models)
        try:
            from ..models.upgraded_predictor import UpgradedPredictor, UpgradedPredictorConfig
            
            upgraded_config = UpgradedPredictorConfig(
                model_dir="models/upgraded",
                use_sentiment=True,
                use_order_flow=True,
                use_advanced_features=True,
                confidence_threshold=self.config.min_confidence
            )
            
            self.upgraded_predictor = UpgradedPredictor(upgraded_config)
            if self.upgraded_predictor.load():
                logger.info("Loaded UPGRADED predictor with stacking ensemble and advanced features")
            else:
                self.upgraded_predictor = None
                
        except Exception as e:
            logger.warning(f"Could not load upgraded predictor: {e}")
            self.upgraded_predictor = None
        
        # Fallback to old model manager
        try:
            from ..models import ModelManager, ModelManagerConfig
            
            model_config = ModelManagerConfig(
                use_gru=True,
                use_cryptomamba=True,
                use_ensemble=True,
                use_timesfm=False
            )
            
            self.model_manager = ModelManager(model_config)
            
            # Try to load pre-trained models
            model_path = Path("models/model_manager")
            if model_path.exists():
                self.model_manager.load(str(model_path))
                logger.info("Loaded pre-trained ML models (fallback)")
            else:
                logger.info("No pre-trained models found, will use technical signals")
                self.model_manager = None
                
        except Exception as e:
            logger.warning(f"Could not load ML models: {e}")
            self.model_manager = None
    
    async def start(self):
        """Start the trading bot."""
        self.running = True
        self.start_time = datetime.now()
        
        logger.info("="*60)
        logger.info("STARTING TRADING BOT")
        logger.info("="*60)
        
        # Start components
        await self.data_feed.start()
        await self.position_manager.start()
        
        # Start strategy loop
        self._strategy_task = asyncio.create_task(self._strategy_loop())
        
        logger.info("Trading bot is now running")
        logger.info("Press Ctrl+C to stop")
        
        # Wait for shutdown signal
        await self._shutdown_event.wait()
    
    async def stop(self):
        """Stop the trading bot gracefully."""
        logger.info("Stopping trading bot...")
        self.running = False
        
        # Cancel strategy task
        if self._strategy_task:
            self._strategy_task.cancel()
            try:
                await self._strategy_task
            except asyncio.CancelledError:
                pass
        
        # Stop components
        if self.data_feed:
            await self.data_feed.stop()
        
        if self.position_manager:
            await self.position_manager.stop()
        
        # Close client
        await self.client.close()
        
        # Save state
        self._save_state()
        
        # Print final stats
        self._print_stats()
        
        logger.info("Trading bot stopped")
    
    async def _strategy_loop(self):
        """Main strategy execution loop."""
        logger.info(f"Strategy loop started (interval: {self.config.strategy_interval_seconds}s)")
        
        while self.running:
            try:
                await self._run_strategy()
                
            except Exception as e:
                logger.error(f"Strategy error: {e}")
            
            await asyncio.sleep(self.config.strategy_interval_seconds)
    
    async def _run_strategy(self):
        """Execute trading strategy."""
        # Check circuit breaker
        if self.position_manager.circuit_breaker_triggered:
            logger.warning("Circuit breaker active - skipping strategy")
            return
        
        for symbol in self.config.symbols:
            try:
                await self._process_symbol(symbol)
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
    
    async def _process_symbol(self, symbol: str):
        """Process trading signals for a symbol."""
        # Get data
        df = self.data_feed.get_ohlcv_for_strategy(
            symbol=symbol,
            interval=self.config.signal_timeframe,
            limit=self.config.min_data_points
        )
        
        if len(df) < self.config.min_data_points:
            logger.debug(f"Insufficient data for {symbol}: {len(df)} < {self.config.min_data_points}")
            return
        
        # Generate signal
        signal = await self._generate_signal(symbol, df)
        
        if signal is None:
            return
        
        self.last_signals[symbol] = signal
        
        # Check if should trade
        if abs(signal.direction) == 0:
            return
        
        if signal.confidence < self.config.min_confidence:
            logger.debug(f"{symbol}: Low confidence {signal.confidence:.2%}")
            return
        
        # Execute signal
        await self._execute_signal(signal)
    
    async def _generate_signal(self, symbol: str, df) -> Optional[TradeSignal]:
        """Generate trading signal."""
        current_price = df['close'].iloc[-1]
        
        # PRIORITY 1: Use upgraded predictor (stacking ensemble with advanced features)
        if self.upgraded_predictor and self.upgraded_predictor.is_loaded:
            try:
                pred = self.upgraded_predictor.predict(df)
                
                # Log predictions
                direction = pred.get('direction', 0)
                confidence = pred.get('confidence', 0.5)
                should_trade = pred.get('should_trade', False)
                
                # Only log if potentially trading
                if should_trade or confidence > 0.65:
                    trend_info = pred.get('trend_confirmation', {})
                    logger.info(f"{symbol}: dir={direction} conf={confidence:.2%} trade={should_trade} "
                               f"momentum={trend_info.get('momentum_score', 'N/A')} "
                               f"conflict={trend_info.get('model_price_conflict', False)}")
                
                if pred and should_trade:
                    # Calculate stops
                    if direction > 0:
                        stop_loss = current_price * (1 - self.config.stop_loss_pct)
                        take_profit = current_price * (1 + self.config.take_profit_pct)
                    else:
                        stop_loss = current_price * (1 + self.config.stop_loss_pct)
                        take_profit = current_price * (1 - self.config.take_profit_pct)
                    
                    logger.info(f"{symbol}: TRADE SIGNAL - {pred.get('model')} | dir={direction} conf={confidence:.2%} regime={pred.get('regime')}")
                    
                    return TradeSignal(
                        symbol=symbol,
                        direction=direction,
                        confidence=confidence,
                        predicted_return=pred.get('predicted_return', 0),
                        stop_loss=stop_loss,
                        take_profit=take_profit
                    )
            except Exception as e:
                logger.warning(f"Upgraded prediction failed for {symbol}: {e}")
        
        # PRIORITY 2: Use old model manager as fallback
        if self.model_manager and self.model_manager.is_fitted:
            try:
                pred = self.model_manager.predict(df, check_circuit_breakers=False)
                
                if pred and pred.get('should_trade'):
                    direction = pred.get('direction', 0)
                    confidence = pred.get('confidence', 0.5)
                    
                    # Calculate stops
                    if direction > 0:
                        stop_loss = current_price * (1 - self.config.stop_loss_pct)
                        take_profit = current_price * (1 + self.config.take_profit_pct)
                    else:
                        stop_loss = current_price * (1 + self.config.stop_loss_pct)
                        take_profit = current_price * (1 - self.config.take_profit_pct)
                    
                    return TradeSignal(
                        symbol=symbol,
                        direction=direction,
                        confidence=confidence,
                        predicted_return=pred.get('predicted_return', 0),
                        stop_loss=stop_loss,
                        take_profit=take_profit
                    )
            except Exception as e:
                logger.debug(f"ML prediction unavailable for {symbol}: {e}")
        
        # PRIORITY 3: Fallback to technical signals
        return self._generate_technical_signal(symbol, df, current_price)
    
    def _generate_technical_signal(self, symbol: str, df, current_price: float) -> Optional[TradeSignal]:
        """Generate signal from technical indicators."""
        import numpy as np
        
        # Calculate indicators
        closes = df['close'].values
        
        # Moving averages
        sma_fast = np.mean(closes[-10:])
        sma_slow = np.mean(closes[-30:])
        
        # RSI
        delta = np.diff(closes[-15:])
        gain = np.mean(np.maximum(delta, 0))
        loss = np.mean(np.abs(np.minimum(delta, 0)))
        rsi = 100 - (100 / (1 + gain / (loss + 1e-10)))
        
        # Momentum
        momentum = (closes[-1] - closes[-10]) / closes[-10]
        
        # Volatility - use returns for standard deviation
        volatility = np.std(np.diff(closes[-20:]) / closes[-20:-1])
        
        # Generate signal
        direction = 0
        confidence = 0.5
        
        # Trend following
        if sma_fast > sma_slow * 1.005:  # Fast above slow by 0.5%
            direction = 1
            confidence = 0.55 + min(momentum * 5, 0.25)  # Up to 0.80
        elif sma_fast < sma_slow * 0.995:  # Fast below slow by 0.5%
            direction = -1
            confidence = 0.55 + min(-momentum * 5, 0.25)
        
        # RSI filter
        if direction == 1 and rsi > 70:
            direction = 0  # Overbought
        elif direction == -1 and rsi < 30:
            direction = 0  # Oversold
        
        # Volatility filter - reduce confidence in high vol
        if volatility > 0.03:
            confidence *= 0.8
        
        # Calculate stops
        if direction > 0:
            stop_loss = current_price * (1 - self.config.stop_loss_pct)
            take_profit = current_price * (1 + self.config.take_profit_pct)
        elif direction < 0:
            stop_loss = current_price * (1 + self.config.stop_loss_pct)
            take_profit = current_price * (1 - self.config.take_profit_pct)
        else:
            stop_loss = current_price
            take_profit = current_price
        
        return TradeSignal(
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            predicted_return=momentum,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
    
    async def _execute_signal(self, signal: TradeSignal):
        """Execute a trading signal."""
        symbol = signal.symbol
        
        # Check if already have position
        if self.position_manager.has_position(symbol):
            existing = self.position_manager.get_position(symbol)
            
            # Check if signal is opposite - might want to close
            if (signal.direction > 0 and existing.side == PositionSide.SHORT) or \
               (signal.direction < 0 and existing.side == PositionSide.LONG):
                
                # ANTI-WHIPSAW: Don't flip unless confidence is very high (>80%)
                # This prevents frequent flipping that causes losses
                if signal.confidence < 0.80:
                    logger.debug(f"Skipping flip for {symbol}: confidence {signal.confidence:.1%} < 80% required")
                    return
                
                # Check if position was opened recently (minimum 20 min hold)
                if hasattr(existing, 'created_time') and existing.created_time:
                    from datetime import datetime, timedelta
                    min_hold_time = timedelta(minutes=20)
                    if datetime.now() - existing.created_time < min_hold_time:
                        logger.debug(f"Skipping flip for {symbol}: position too recent")
                        return
                
                # Close existing position
                logger.info(f"Closing opposite position for {symbol} (confidence: {signal.confidence:.1%})")
                await self.executor.close_position(
                    symbol=symbol,
                    side=existing.side.value,
                    quantity=existing.size
                )
            else:
                # Same direction, skip
                return
        
        # Get current price and OHLCV data for advanced calculations
        current_price = self.data_feed.get_current_price(symbol)
        if not current_price:
            logger.warning(f"Could not get current price for {symbol}")
            return
        
        df = self.data_feed.get_ohlcv_for_strategy(
            symbol=symbol,
            interval=self.config.signal_timeframe,
            limit=50
        )
        
        # Calculate position size using Kelly Criterion
        account_balance = self.position_manager.account.equity if self.position_manager.account else 10000
        
        # Use advanced position sizing with Kelly Criterion and volatility adjustment
        kelly_size, sizing_details = self.position_sizer.calculate_position_size(
            confidence=signal.confidence,
            df=df,
            method="combined"  # Uses Kelly + volatility adjustment
        )
        
        # Convert to actual position size (fraction of account)
        position_value = account_balance * kelly_size
        position_size = position_value / current_price
        
        # Round to exchange specs
        position_size = self.executor._round_quantity(symbol, position_size)
        
        if position_size <= 0:
            logger.debug(f"{symbol}: Position size too small")
            return
        
        # Calculate dynamic stops using ATR
        side_str = "long" if signal.direction > 0 else "short"
        atr_stop_loss, atr_take_profit = self.stop_manager.calculate_atr_stops(
            df=df,
            entry_price=current_price,
            side=side_str
        )
        
        # Use ATR-based stops (more adaptive than fixed %)
        final_stop_loss = atr_stop_loss
        final_take_profit = atr_take_profit
        
        position_value = position_size * current_price
        
        # Check if can open position
        can_trade, reason = self.position_manager.can_open_position(symbol, position_value)
        
        if not can_trade:
            logger.warning(f"Cannot open position: {reason}")
            return
        
        # Execute order
        side = "Buy" if signal.direction > 0 else "Sell"
        
        logger.info(f"Executing {side} {position_size:.4f} {symbol}")
        logger.info(f"  Price: ${current_price:.2f}")
        logger.info(f"  ATR Stop Loss: ${final_stop_loss:.2f}")
        logger.info(f"  ATR Take Profit: ${final_take_profit:.2f}")
        logger.info(f"  Confidence: {signal.confidence:.2%}")
        logger.info(f"  Kelly Size: {kelly_size:.2%} of account")
        
        result = await self.executor.execute_market_order(
            symbol=symbol,
            side=side,
            quantity=position_size,
            stop_loss=final_stop_loss,
            take_profit=final_take_profit
        )
        
        if result.success:
            self.trade_count += 1
            logger.info(f"Order executed successfully: {result.order_id}")
            
            # Track stop for trailing updates
            if self.stop_manager.tracker is not None:
                self.stop_manager.tracker.add_position(
                    symbol=symbol,
                    entry_price=current_price,
                    initial_stop=final_stop_loss,
                    side=side_str
                )
        else:
            logger.error(f"Order failed: {result.error}")
    
    def _on_candle(self, candle: CandleData):
        """Handle new candle."""
        if candle.is_closed:
            logger.debug(f"New {candle.interval}m candle for {candle.symbol}: close={candle.close:.2f}")
    
    def _on_circuit_breaker(self, reason: str):
        """Handle circuit breaker trigger."""
        logger.warning(f"CIRCUIT BREAKER: {reason}")
        logger.warning("Trading is now paused")
        
        # Could add notification here
    
    def _save_state(self):
        """Save bot state to file."""
        state = {
            "last_run": datetime.now().isoformat(),
            "trade_count": self.trade_count,
            "last_signals": {
                k: {
                    "direction": v.direction,
                    "confidence": v.confidence,
                    "timestamp": v.timestamp.isoformat()
                }
                for k, v in self.last_signals.items()
            },
            "position_stats": self.position_manager.get_stats() if self.position_manager else {}
        }
        
        try:
            with open(self.config.state_file, 'w') as f:
                json.dump(state, f, indent=2, default=str)
            logger.info(f"State saved to {self.config.state_file}")
        except Exception as e:
            logger.error(f"Error saving state: {e}")
    
    def _load_state(self):
        """Load saved state."""
        if os.path.exists(self.config.state_file):
            try:
                with open(self.config.state_file, 'r') as f:
                    state = json.load(f)
                self.trade_count = state.get("trade_count", 0)
                logger.info(f"Loaded state: {self.trade_count} previous trades")
            except Exception as e:
                logger.warning(f"Error loading state: {e}")
    
    def _print_stats(self):
        """Print final statistics."""
        logger.info("\n" + "="*60)
        logger.info("TRADING BOT SESSION SUMMARY")
        logger.info("="*60)
        
        if self.start_time:
            duration = datetime.now() - self.start_time
            logger.info(f"Session duration: {duration}")
        
        logger.info(f"Total trades: {self.trade_count}")
        
        if self.position_manager:
            stats = self.position_manager.get_stats()
            logger.info(f"Final equity: ${stats.get('equity', 0):,.2f}")
            logger.info(f"Total realized PnL: ${stats.get('total_realized_pnl', 0):,.2f}")
            logger.info(f"Max drawdown: {stats.get('current_drawdown', 0):.2%}")
            logger.info(f"Win rate: {stats.get('win_rate', 0):.2%}")
        
        if self.executor:
            exec_stats = self.executor.get_order_stats()
            logger.info(f"Order success rate: {exec_stats.get('success_rate', 0):.2%}")
        
        logger.info("="*60)


async def run_trading_bot(config: TradingBotConfig):
    """Run the trading bot."""
    bot = TradingBot(config)
    
    # Setup signal handlers for graceful shutdown
    loop = asyncio.get_event_loop()
    
    def signal_handler():
        logger.info("Shutdown signal received")
        bot._shutdown_event.set()
    
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)
    
    try:
        await bot.initialize()
        await bot.start()
    finally:
        await bot.stop()
