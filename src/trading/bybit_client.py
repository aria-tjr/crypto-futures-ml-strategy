"""
Bybit API Client for Demo and Live Trading.

Supports:
- Bybit Demo Account (not testnet) - uses real market data with virtual funds
- USDT Perpetual Futures
- REST API for orders and account info
- WebSocket for real-time data

Demo vs Testnet:
- Demo: api-demo.bybit.com (real prices, virtual money)
- Testnet: api-testnet.bybit.com (test environment)
- Live: api.bybit.com (real trading)
"""

import time
import hmac
import hashlib
import json
from typing import Dict, List, Optional, Any, Literal
from dataclasses import dataclass
from datetime import datetime
import asyncio

import aiohttp
import requests
from loguru import logger


@dataclass
class BybitConfig:
    """Bybit API configuration."""
    api_key: str
    api_secret: str
    demo: bool = True  # Use demo account by default
    testnet: bool = False
    recv_window: int = 5000
    
    @property
    def base_url(self) -> str:
        """Get base URL based on environment."""
        if self.testnet:
            return "https://api-testnet.bybit.com"
        elif self.demo:
            return "https://api-demo.bybit.com"
        else:
            return "https://api.bybit.com"
    
    @property
    def ws_url(self) -> str:
        """Get WebSocket URL."""
        if self.testnet:
            return "wss://stream-testnet.bybit.com"
        elif self.demo:
            return "wss://stream-demo.bybit.com"
        else:
            return "wss://stream.bybit.com"


class BybitClient:
    """
    Bybit API client for futures trading.
    
    Features:
    - Async and sync methods
    - Automatic signature generation
    - Rate limiting
    - Error handling with retries
    - Position and order management
    """
    
    def __init__(self, config: BybitConfig):
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
        self._last_request_time = 0
        self._min_request_interval = 0.1  # 100ms between requests
    
    def _generate_signature(self, timestamp: int, params: str) -> str:
        """Generate HMAC SHA256 signature."""
        param_str = f"{timestamp}{self.config.api_key}{self.config.recv_window}{params}"
        return hmac.new(
            self.config.api_secret.encode('utf-8'),
            param_str.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
    
    def _get_headers(self, params: str = "") -> Dict[str, str]:
        """Get authenticated headers."""
        timestamp = int(time.time() * 1000)
        signature = self._generate_signature(timestamp, params)
        
        return {
            "X-BAPI-API-KEY": self.config.api_key,
            "X-BAPI-SIGN": signature,
            "X-BAPI-TIMESTAMP": str(timestamp),
            "X-BAPI-RECV-WINDOW": str(self.config.recv_window),
            "Content-Type": "application/json"
        }
    
    async def _ensure_session(self):
        """Ensure aiohttp session exists."""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()
    
    async def close(self):
        """Close the session."""
        if self.session and not self.session.closed:
            await self.session.close()
    
    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        signed: bool = True
    ) -> Dict:
        """Make async API request."""
        await self._ensure_session()
        
        # Rate limiting
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)
        
        url = f"{self.config.base_url}{endpoint}"
        params = params or {}
        
        try:
            if method == "GET":
                param_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
                headers = self._get_headers(param_str) if signed else {}
                
                async with self.session.get(url, params=params, headers=headers) as resp:
                    data = await resp.json()
                    
            else:  # POST
                # Sort keys for consistent signature
                param_str = json.dumps(params, separators=(',', ':'), sort_keys=True)
                headers = self._get_headers(param_str) if signed else {}
                
                async with self.session.post(url, data=param_str, headers=headers) as resp:
                    data = await resp.json()
            
            self._last_request_time = time.time()
            
            if data.get("retCode") != 0:
                logger.error(f"Bybit API error: {data}")
                raise Exception(f"Bybit error: {data.get('retMsg', 'Unknown error')}")
            
            return data.get("result", data)
            
        except Exception as e:
            logger.error(f"Request failed: {e}")
            raise
    
    def _request_sync(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        signed: bool = True
    ) -> Dict:
        """Make synchronous API request."""
        url = f"{self.config.base_url}{endpoint}"
        params = params or {}
        
        try:
            if method == "GET":
                param_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
                headers = self._get_headers(param_str) if signed else {}
                resp = requests.get(url, params=params, headers=headers)
            else:
                param_str = json.dumps(params, separators=(',', ':'))
                headers = self._get_headers(param_str) if signed else {}
                resp = requests.post(url, json=params, headers=headers)
            
            data = resp.json()
            
            if data.get("retCode") != 0:
                logger.error(f"Bybit API error: {data}")
                raise Exception(f"Bybit error: {data.get('retMsg', 'Unknown error')}")
            
            return data.get("result", data)
            
        except Exception as e:
            logger.error(f"Request failed: {e}")
            raise
    
    # ==================== Account Methods ====================
    
    async def get_wallet_balance(self, account_type: str = "UNIFIED") -> Dict:
        """Get wallet balance."""
        return await self._request(
            "GET",
            "/v5/account/wallet-balance",
            {"accountType": account_type}
        )
    
    def get_wallet_balance_sync(self, account_type: str = "UNIFIED") -> Dict:
        """Get wallet balance (sync)."""
        return self._request_sync(
            "GET",
            "/v5/account/wallet-balance",
            {"accountType": account_type}
        )
    
    async def get_positions(
        self,
        category: str = "linear",
        symbol: Optional[str] = None,
        settle_coin: str = "USDT"
    ) -> List[Dict]:
        """Get open positions."""
        params = {"category": category}
        if symbol:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = settle_coin
        
        result = await self._request("GET", "/v5/position/list", params)
        return result.get("list", [])
    
    def get_positions_sync(
        self,
        category: str = "linear",
        symbol: Optional[str] = None
    ) -> List[Dict]:
        """Get open positions (sync)."""
        params = {"category": category}
        if symbol:
            params["symbol"] = symbol
        
        result = self._request_sync("GET", "/v5/position/list", params)
        return result.get("list", [])
    
    # ==================== Order Methods ====================
    
    async def place_order(
        self,
        symbol: str,
        side: Literal["Buy", "Sell"],
        order_type: Literal["Market", "Limit"],
        qty: str,
        price: Optional[str] = None,
        time_in_force: str = "GTC",
        reduce_only: bool = False,
        close_on_trigger: bool = False,
        stop_loss: Optional[str] = None,
        take_profit: Optional[str] = None,
        position_idx: int = 0  # 0=one-way, 1=buy-side, 2=sell-side
    ) -> Dict:
        """
        Place a new order.
        
        Args:
            symbol: Trading pair (e.g., "BTCUSDT")
            side: "Buy" or "Sell"
            order_type: "Market" or "Limit"
            qty: Order quantity
            price: Limit price (required for Limit orders)
            time_in_force: "GTC", "IOC", "FOK"
            reduce_only: Close position only
            stop_loss: Stop loss price
            take_profit: Take profit price
            position_idx: Position mode (0=one-way)
        """
        params = {
            "category": "linear",
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "qty": qty,
            "timeInForce": time_in_force,
            "positionIdx": position_idx,
            "reduceOnly": reduce_only,
            "closeOnTrigger": close_on_trigger
        }
        
        if price and order_type == "Limit":
            params["price"] = price
        
        if stop_loss:
            params["stopLoss"] = stop_loss
        
        if take_profit:
            params["takeProfit"] = take_profit
        
        result = await self._request("POST", "/v5/order/create", params)
        logger.info(f"Order placed: {side} {qty} {symbol} @ {price or 'market'}")
        return result
    
    def place_order_sync(
        self,
        symbol: str,
        side: Literal["Buy", "Sell"],
        order_type: Literal["Market", "Limit"],
        qty: str,
        price: Optional[str] = None,
        time_in_force: str = "GTC",
        reduce_only: bool = False,
        stop_loss: Optional[str] = None,
        take_profit: Optional[str] = None,
        position_idx: int = 0
    ) -> Dict:
        """Place order (sync version)."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "qty": qty,
            "timeInForce": time_in_force,
            "positionIdx": position_idx,
            "reduceOnly": reduce_only
        }
        
        if price and order_type == "Limit":
            params["price"] = price
        
        if stop_loss:
            params["stopLoss"] = stop_loss
        
        if take_profit:
            params["takeProfit"] = take_profit
        
        result = self._request_sync("POST", "/v5/order/create", params)
        logger.info(f"Order placed: {side} {qty} {symbol} @ {price or 'market'}")
        return result
    
    async def cancel_order(
        self,
        symbol: str,
        order_id: Optional[str] = None,
        order_link_id: Optional[str] = None
    ) -> Dict:
        """Cancel an order."""
        params = {
            "category": "linear",
            "symbol": symbol
        }
        
        if order_id:
            params["orderId"] = order_id
        elif order_link_id:
            params["orderLinkId"] = order_link_id
        else:
            raise ValueError("Must provide order_id or order_link_id")
        
        return await self._request("POST", "/v5/order/cancel", params)
    
    async def cancel_all_orders(self, symbol: Optional[str] = None) -> Dict:
        """Cancel all open orders."""
        params = {"category": "linear"}
        if symbol:
            params["symbol"] = symbol
        
        return await self._request("POST", "/v5/order/cancel-all", params)
    
    async def get_open_orders(
        self,
        symbol: Optional[str] = None,
        category: str = "linear"
    ) -> List[Dict]:
        """Get open orders."""
        params = {"category": category}
        if symbol:
            params["symbol"] = symbol
        
        result = await self._request("GET", "/v5/order/realtime", params)
        return result.get("list", [])
    
    # ==================== Market Data Methods ====================
    
    async def get_klines(
        self,
        symbol: str,
        interval: str = "60",  # 1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M
        limit: int = 200,
        start: Optional[int] = None,
        end: Optional[int] = None
    ) -> List[Dict]:
        """Get kline/candlestick data."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
        
        if start:
            params["start"] = start
        if end:
            params["end"] = end
        
        result = await self._request("GET", "/v5/market/kline", params, signed=False)
        return result.get("list", [])
    
    def get_klines_sync(
        self,
        symbol: str,
        interval: str = "60",
        limit: int = 200
    ) -> List[Dict]:
        """Get klines (sync)."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
        
        result = self._request_sync("GET", "/v5/market/kline", params, signed=False)
        return result.get("list", [])
    
    async def get_tickers(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get ticker info."""
        params = {"category": "linear"}
        if symbol:
            params["symbol"] = symbol
        
        result = await self._request("GET", "/v5/market/tickers", params, signed=False)
        return result.get("list", [])
    
    async def get_orderbook(self, symbol: str, limit: int = 25) -> Dict:
        """Get order book."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "limit": limit
        }
        
        return await self._request("GET", "/v5/market/orderbook", params, signed=False)
    
    # ==================== Position Management ====================
    
    async def set_leverage(self, symbol: str, leverage: str) -> Dict:
        """Set leverage for a symbol."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "buyLeverage": leverage,
            "sellLeverage": leverage
        }
        
        return await self._request("POST", "/v5/position/set-leverage", params)
    
    async def set_trading_stop(
        self,
        symbol: str,
        stop_loss: Optional[str] = None,
        take_profit: Optional[str] = None,
        trailing_stop: Optional[str] = None,
        position_idx: int = 0
    ) -> Dict:
        """Set stop loss, take profit, or trailing stop for position."""
        params = {
            "category": "linear",
            "symbol": symbol,
            "positionIdx": position_idx
        }
        
        if stop_loss:
            params["stopLoss"] = stop_loss
        if take_profit:
            params["takeProfit"] = take_profit
        if trailing_stop:
            params["trailingStop"] = trailing_stop
        
        return await self._request("POST", "/v5/position/trading-stop", params)
    
    async def close_position(self, symbol: str, position_idx: int = 0) -> Dict:
        """Close an entire position at market."""
        positions = await self.get_positions(symbol=symbol)
        
        for pos in positions:
            if pos["symbol"] == symbol and float(pos["size"]) != 0:
                side = "Sell" if pos["side"] == "Buy" else "Buy"
                return await self.place_order(
                    symbol=symbol,
                    side=side,
                    order_type="Market",
                    qty=pos["size"],
                    reduce_only=True,
                    position_idx=position_idx
                )
        
        return {"message": "No position to close"}
    
    # ==================== Instruments ====================
    
    async def get_instruments_info(
        self,
        symbol: Optional[str] = None,
        category: str = "linear"
    ) -> List[Dict]:
        """Get trading instrument info (contract specs)."""
        params = {"category": category}
        if symbol:
            params["symbol"] = symbol
        
        result = await self._request("GET", "/v5/market/instruments-info", params, signed=False)
        return result.get("list", [])
    
    def get_instruments_info_sync(
        self,
        symbol: Optional[str] = None,
        category: str = "linear"
    ) -> List[Dict]:
        """Get instruments info (sync)."""
        params = {"category": category}
        if symbol:
            params["symbol"] = symbol
        
        result = self._request_sync("GET", "/v5/market/instruments-info", params, signed=False)
        return result.get("list", [])


def create_bybit_client(
    api_key: str,
    api_secret: str,
    demo: bool = True
) -> BybitClient:
    """Create Bybit client with configuration."""
    config = BybitConfig(
        api_key=api_key,
        api_secret=api_secret,
        demo=demo,
        testnet=False
    )
    return BybitClient(config)
