"""
Live Data Feed for Bybit Futures Trading.

Provides:
- Real-time OHLCV candle updates via WebSocket
- Order book streaming
- Ticker updates
- Trade stream
- Automatic reconnection
"""

import asyncio
import json
import time
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
import pandas as pd
import numpy as np
from loguru import logger

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    logger.warning("websockets not installed. Install with: pip install websockets")

from .bybit_client import BybitClient, BybitConfig


@dataclass
class CandleData:
    """Real-time candle data."""
    symbol: str
    interval: str
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float
    is_closed: bool = False


class LiveDataFeed:
    """
    Real-time data feed using Bybit WebSocket.
    
    Features:
    - Multiple symbol subscription
    - Automatic reconnection
    - Candle building from ticks
    - Callback-based updates
    - Historical data fetching
    """
    
    def __init__(
        self,
        client: BybitClient,
        symbols: List[str],
        intervals: List[str] = ["1"],  # Default 1 minute
        on_candle: Optional[Callable[[CandleData], None]] = None,
        on_ticker: Optional[Callable[[Dict], None]] = None,
        on_orderbook: Optional[Callable[[Dict], None]] = None
    ):
        self.client = client
        self.symbols = symbols
        self.intervals = intervals
        
        # Callbacks
        self.on_candle = on_candle
        self.on_ticker = on_ticker
        self.on_orderbook = on_orderbook
        
        # WebSocket - use main Bybit stream for public data (market data is the same)
        # Demo only affects account/trading, not market data
        self.ws_url = "wss://stream.bybit.com/v5/public/linear"
        self.ws: Optional[Any] = None
        self.running = False
        self.reconnect_delay = 5
        
        # Data storage
        self.candles: Dict[str, Dict[str, pd.DataFrame]] = defaultdict(dict)
        self.current_candle: Dict[str, Dict[str, CandleData]] = defaultdict(dict)
        self.tickers: Dict[str, Dict] = {}
        self.orderbooks: Dict[str, Dict] = {}
        
        # Heartbeat
        self._last_pong = time.time()
        self._ping_interval = 20
    
    async def start(self):
        """Start the data feed."""
        if not WEBSOCKETS_AVAILABLE:
            logger.error("websockets library not available")
            return
        
        self.running = True
        
        # Fetch initial historical data
        await self._fetch_historical_data()
        
        # Start WebSocket connection
        asyncio.create_task(self._run_websocket())
        
        logger.info(f"LiveDataFeed started for {len(self.symbols)} symbols")
    
    async def stop(self):
        """Stop the data feed."""
        self.running = False
        if self.ws:
            await self.ws.close()
        logger.info("LiveDataFeed stopped")
    
    async def _fetch_historical_data(self):
        """Fetch historical candles for each symbol and interval."""
        logger.info("Fetching historical data...")
        
        for symbol in self.symbols:
            for interval in self.intervals:
                try:
                    klines = await self.client.get_klines(
                        symbol=symbol,
                        interval=interval,
                        limit=200
                    )
                    
                    if klines:
                        df = self._klines_to_dataframe(klines)
                        self.candles[symbol][interval] = df
                        logger.debug(f"Loaded {len(df)} candles for {symbol} {interval}m")
                        
                except Exception as e:
                    logger.error(f"Error fetching {symbol} {interval}: {e}")
        
        logger.info(f"Historical data loaded for {len(self.candles)} symbols")
    
    def _klines_to_dataframe(self, klines: List) -> pd.DataFrame:
        """Convert Bybit klines to DataFrame."""
        # Bybit returns: [startTime, openPrice, highPrice, lowPrice, closePrice, volume, turnover]
        data = []
        for k in klines:
            data.append({
                'timestamp': pd.to_datetime(int(k[0]), unit='ms'),
                'open': float(k[1]),
                'high': float(k[2]),
                'low': float(k[3]),
                'close': float(k[4]),
                'volume': float(k[5]),
                'turnover': float(k[6])
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values('timestamp')
        df = df.set_index('timestamp')
        return df
    
    async def _run_websocket(self):
        """Run WebSocket connection with auto-reconnect."""
        while self.running:
            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=self._ping_interval,
                    ping_timeout=10
                ) as ws:
                    self.ws = ws
                    logger.info(f"WebSocket connected to {self.ws_url}")
                    
                    # Subscribe to channels
                    await self._subscribe()
                    
                    # Listen for messages
                    async for message in ws:
                        await self._handle_message(message)
                        
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                if self.running:
                    logger.info(f"Reconnecting in {self.reconnect_delay}s...")
                    await asyncio.sleep(self.reconnect_delay)
    
    async def _subscribe(self):
        """Subscribe to market data channels."""
        # Subscribe to klines
        for symbol in self.symbols:
            for interval in self.intervals:
                sub_msg = {
                    "op": "subscribe",
                    "args": [f"kline.{interval}.{symbol}"]
                }
                await self.ws.send(json.dumps(sub_msg))
        
        # Subscribe to tickers
        ticker_args = [f"tickers.{symbol}" for symbol in self.symbols]
        sub_msg = {
            "op": "subscribe",
            "args": ticker_args
        }
        await self.ws.send(json.dumps(sub_msg))
        
        logger.info(f"Subscribed to {len(self.symbols)} symbols")
    
    async def _handle_message(self, message: str):
        """Handle incoming WebSocket message."""
        try:
            data = json.loads(message)
            
            # Handle subscription confirmation
            if data.get("op") == "subscribe":
                if data.get("success"):
                    logger.debug(f"Subscription confirmed")
                return
            
            # Handle pong
            if data.get("op") == "pong":
                self._last_pong = time.time()
                return
            
            topic = data.get("topic", "")
            
            # Handle kline updates
            if topic.startswith("kline."):
                await self._handle_kline(data)
            
            # Handle ticker updates
            elif topic.startswith("tickers."):
                await self._handle_ticker(data)
                
        except Exception as e:
            logger.error(f"Error handling message: {e}")
    
    async def _handle_kline(self, data: Dict):
        """Handle kline/candle update."""
        topic = data.get("topic", "")
        parts = topic.split(".")
        if len(parts) >= 3:
            interval = parts[1]
            symbol = parts[2]
        else:
            return
        
        kline_data = data.get("data", [])
        if not kline_data:
            return
        
        for k in kline_data:
            candle = CandleData(
                symbol=symbol,
                interval=interval,
                open_time=datetime.fromtimestamp(int(k["start"]) / 1000),
                open=float(k["open"]),
                high=float(k["high"]),
                low=float(k["low"]),
                close=float(k["close"]),
                volume=float(k["volume"]),
                turnover=float(k["turnover"]),
                is_closed=k.get("confirm", False)
            )
            
            # Update current candle
            self.current_candle[symbol][interval] = candle
            
            # If candle is closed, add to history
            if candle.is_closed:
                self._add_candle_to_history(candle)
            
            # Callback
            if self.on_candle:
                try:
                    self.on_candle(candle)
                except Exception as e:
                    logger.error(f"Candle callback error: {e}")
    
    async def _handle_ticker(self, data: Dict):
        """Handle ticker update."""
        topic = data.get("topic", "")
        parts = topic.split(".")
        if len(parts) >= 2:
            symbol = parts[1]
        else:
            return
        
        ticker_data = data.get("data", {})
        
        # Merge with existing data (Bybit sends delta updates)
        if symbol not in self.tickers:
            self.tickers[symbol] = {}
        self.tickers[symbol].update(ticker_data)
        
        if self.on_ticker:
            try:
                self.on_ticker(self.tickers[symbol])
            except Exception as e:
                logger.error(f"Ticker callback error: {e}")
    
    def _add_candle_to_history(self, candle: CandleData):
        """Add closed candle to historical data."""
        symbol = candle.symbol
        interval = candle.interval
        
        new_row = pd.DataFrame([{
            'timestamp': candle.open_time,
            'open': candle.open,
            'high': candle.high,
            'low': candle.low,
            'close': candle.close,
            'volume': candle.volume,
            'turnover': candle.turnover
        }])
        new_row = new_row.set_index('timestamp')
        
        if symbol in self.candles and interval in self.candles[symbol]:
            df = self.candles[symbol][interval]
            # Avoid duplicates
            if candle.open_time not in df.index:
                self.candles[symbol][interval] = pd.concat([df, new_row])
                # Keep last 500 candles
                self.candles[symbol][interval] = self.candles[symbol][interval].tail(500)
        else:
            self.candles[symbol][interval] = new_row
    
    def get_candles(
        self,
        symbol: str,
        interval: str = "1",
        limit: int = 100
    ) -> pd.DataFrame:
        """Get historical candles as DataFrame."""
        if symbol in self.candles and interval in self.candles[symbol]:
            df = self.candles[symbol][interval].tail(limit).copy()
            return df
        return pd.DataFrame()
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price from ticker or last candle."""
        # Try ticker lastPrice first
        if symbol in self.tickers:
            last_price = self.tickers[symbol].get("lastPrice")
            if last_price:
                return float(last_price)
        
        # Fallback to current candle (being built from live data)
        for interval in self.intervals:
            if symbol in self.current_candle and interval in self.current_candle[symbol]:
                return self.current_candle[symbol][interval].close
        
        # Fallback to historical candle data
        for interval in self.intervals:
            if symbol in self.candles and interval in self.candles[symbol]:
                df = self.candles[symbol][interval]
                if len(df) > 0:
                    return float(df['close'].iloc[-1])
        
        return None
    
    def get_ohlcv_for_strategy(
        self,
        symbol: str,
        interval: str = "1",
        limit: int = 100
    ) -> pd.DataFrame:
        """Get OHLCV data formatted for strategy."""
        df = self.get_candles(symbol, interval, limit)
        
        if df.empty:
            return df
        
        # Ensure proper column names
        df = df.rename(columns={
            'open': 'open',
            'high': 'high',
            'low': 'low',
            'close': 'close',
            'volume': 'volume'
        })
        
        return df[['open', 'high', 'low', 'close', 'volume']]


class DataFeedManager:
    """
    Manager for multiple data feeds.
    
    Handles:
    - Multiple timeframes
    - Data aggregation
    - Signal generation triggers
    """
    
    def __init__(self, client: BybitClient, symbols: List[str]):
        self.client = client
        self.symbols = symbols
        self.feeds: Dict[str, LiveDataFeed] = {}
        self.running = False
    
    async def start(
        self,
        intervals: List[str] = ["1", "5", "15"],
        on_candle: Optional[Callable] = None
    ):
        """Start data feeds for all intervals."""
        self.running = True
        
        # Create single feed with all intervals
        self.feeds["main"] = LiveDataFeed(
            client=self.client,
            symbols=self.symbols,
            intervals=intervals,
            on_candle=on_candle
        )
        
        await self.feeds["main"].start()
    
    async def stop(self):
        """Stop all data feeds."""
        self.running = False
        for feed in self.feeds.values():
            await feed.stop()
    
    def get_data(
        self,
        symbol: str,
        interval: str = "1",
        limit: int = 100
    ) -> pd.DataFrame:
        """Get data from the main feed."""
        if "main" in self.feeds:
            return self.feeds["main"].get_ohlcv_for_strategy(symbol, interval, limit)
        return pd.DataFrame()
