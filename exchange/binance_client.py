"""
MATIS Binance Client — Fetches free public market data from Binance.

No authentication required. Uses /api/v3/klines for OHLCV and /api/v3/ticker for prices.
"""

import asyncio
import time
from typing import List, Dict, Optional

import aiohttp
import pandas as pd
from loguru import logger

log = logger.bind(name="binance")

# Rate limit: max 1200 requests/min for Binance public API
_MAX_RETRIES = 3
_RETRY_DELAY = 2  # seconds


class BinanceClient:
    """Async client for Binance public market data API."""

    def __init__(self, base_url: str = "https://api.binance.com"):
        self.base_url = base_url
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=30)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def _request(
        self, endpoint: str, params: Dict = None
    ) -> Optional[any]:
        """Make a GET request with retry logic."""
        url = f"{self.base_url}{endpoint}"
        session = await self._get_session()

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                async with session.get(url, params=params) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    elif resp.status == 429:
                        # Rate limited
                        retry_after = int(resp.headers.get("Retry-After", _RETRY_DELAY * attempt))
                        log.warning(
                            "⚠️  Rate limited by Binance, retrying in {}s (attempt {}/{})",
                            retry_after, attempt, _MAX_RETRIES,
                        )
                        await asyncio.sleep(retry_after)
                    else:
                        text = await resp.text()
                        log.error(
                            "Binance API error: {} {} — {}",
                            resp.status, endpoint, text,
                        )
                        if attempt < _MAX_RETRIES:
                            await asyncio.sleep(_RETRY_DELAY * attempt)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                log.error(
                    "Binance request failed (attempt {}/{}): {}",
                    attempt, _MAX_RETRIES, e,
                )
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(_RETRY_DELAY * attempt)

        log.error("❌ All {} attempts failed for {}", _MAX_RETRIES, endpoint)
        return None

    # ── OHLCV / Klines ──────────────────────────────────────────────────

    async def get_klines(
        self,
        symbol: str,
        interval: str = "1m",
        limit: int = 200,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV kline/candlestick data.

        Args:
            symbol: Trading pair (e.g., "BTCUSDT")
            interval: Candle interval (1m, 5m, 15m, 1h, 4h, 1d)
            limit: Number of candles (max 1000)
            start_time: Start time in milliseconds
            end_time: End time in milliseconds

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        params = {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        data = await self._request("/api/v3/klines", params)
        if data is None:
            return None

        df = pd.DataFrame(
            data,
            columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades", "taker_buy_base",
                "taker_buy_quote", "ignore",
            ],
        )

        # Convert types
        for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["timestamp"] = pd.to_numeric(df["timestamp"])

        # Keep only essential columns
        df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]].copy()
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")

        log.debug(
            "📊 Fetched {} candles for {} ({})",
            len(df), symbol, interval,
        )
        return df

    # ── Current Price ────────────────────────────────────────────────────

    async def get_ticker(self, symbol: str) -> Optional[Dict]:
        """
        Get current ticker price for a symbol.

        Returns:
            {"symbol": "BTCUSDT", "price": 95000.50, "time": 1234567890}
        """
        data = await self._request(
            "/api/v3/ticker/price", {"symbol": symbol}
        )
        if data is None:
            return None

        return {
            "symbol": data["symbol"],
            "price": float(data["price"]),
            "time": int(time.time() * 1000),
        }

    async def get_all_tickers(
        self, symbols: List[str] = None
    ) -> Optional[Dict[str, float]]:
        """
        Get current prices for multiple symbols.

        Returns:
            {"BTCUSDT": 95000.50, "ETHUSDT": 3500.25, ...}
        """
        data = await self._request("/api/v3/ticker/price")
        if data is None:
            return None

        prices = {item["symbol"]: float(item["price"]) for item in data}

        if symbols:
            return {s: prices.get(s, 0) for s in symbols}
        return prices

    # ── Order Book ───────────────────────────────────────────────────────

    async def get_order_book(
        self, symbol: str, limit: int = 20
    ) -> Optional[Dict]:
        """
        Get order book (depth) for a symbol.

        Returns:
            {"bids": [[price, qty], ...], "asks": [[price, qty], ...]}
        """
        data = await self._request(
            "/api/v3/depth", {"symbol": symbol, "limit": min(limit, 100)}
        )
        if data is None:
            return None

        return {
            "bids": [[float(p), float(q)] for p, q in data.get("bids", [])],
            "asks": [[float(p), float(q)] for p, q in data.get("asks", [])],
            "spread": (
                float(data["asks"][0][0]) - float(data["bids"][0][0])
                if data.get("asks") and data.get("bids")
                else 0
            ),
        }

    # ── 24h Stats ────────────────────────────────────────────────────────

    async def get_24h_stats(self, symbol: str) -> Optional[Dict]:
        """Get 24-hour price change statistics."""
        data = await self._request(
            "/api/v3/ticker/24hr", {"symbol": symbol}
        )
        if data is None:
            return None

        return {
            "symbol": data["symbol"],
            "price_change": float(data["priceChange"]),
            "price_change_pct": float(data["priceChangePercent"]),
            "high": float(data["highPrice"]),
            "low": float(data["lowPrice"]),
            "volume": float(data["volume"]),
            "quote_volume": float(data["quoteVolume"]),
            "weighted_avg_price": float(data["weightedAvgPrice"]),
        }
