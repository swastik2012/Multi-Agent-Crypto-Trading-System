"""
MATIS Market Data Agent — Fetches real-time OHLCV data and computes indicators.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Dict, Optional, List
import pandas as pd

from agents.base_agent import BaseAgent
from exchange.binance_client import BinanceClient
from core.indicators import compute_all_indicators, get_latest_indicators
from data.storage import Storage


@dataclass
class MarketSnapshot:
    """Structured output from the Market Data Agent."""
    symbol: str
    current_price: float
    ohlcv: Optional[pd.DataFrame]
    indicators: Dict
    stats_24h: Optional[Dict] = None
    order_book: Optional[Dict] = None
    timestamp: float = 0


class MarketDataAgent(BaseAgent):
    """
    Fetches market data from Binance and computes technical indicators.
    """

    def __init__(
        self, binance_client: BinanceClient, storage: Storage,
        symbols: List[str], interval: str = "1m", limit: int = 200,
    ):
        super().__init__("market_data")
        self.client = binance_client
        self.storage = storage
        self.symbols = symbols
        self.interval = interval
        self.limit = limit
        self._cache: Dict[str, MarketSnapshot] = {}

    async def execute(self, context: dict) -> Dict[str, MarketSnapshot]:
        """
        Fetch OHLCV + indicators for all symbols.

        Returns:
            Dict of symbol -> MarketSnapshot
        """
        snapshots = {}
        tasks = [self._fetch_symbol(symbol) for symbol in self.symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for symbol, result in zip(self.symbols, results):
            if isinstance(result, Exception):
                self.log.error("Failed to fetch {}: {}", symbol, result)
                # Use cache if available
                if symbol in self._cache:
                    snapshots[symbol] = self._cache[symbol]
            elif result is not None:
                snapshots[symbol] = result
                self._cache[symbol] = result

        self.log.info("Fetched data for {}/{} symbols", len(snapshots), len(self.symbols))
        return snapshots

    async def _fetch_symbol(self, symbol: str) -> Optional[MarketSnapshot]:
        """Fetch data for a single symbol."""
        # Fetch OHLCV
        df = await self.client.get_klines(symbol, self.interval, self.limit)
        if df is None or df.empty:
            self.log.warning("No OHLCV data for {}", symbol)
            return None

        # Compute indicators
        df = compute_all_indicators(df)
        indicators = get_latest_indicators(df)
        current_price = float(df.iloc[-1]["close"])

        # Fetch 24h stats (non-critical, don't fail if unavailable)
        stats_24h = None
        try:
            stats_24h = await self.client.get_24h_stats(symbol)
        except Exception:
            pass

        # Store candles
        try:
            candles = df[["timestamp", "open", "high", "low", "close", "volume"]].to_dict("records")
            await self.storage.store_candles(symbol, self.interval, candles)
        except Exception as e:
            self.log.warning("Failed to store candles for {}: {}", symbol, e)

        snapshot = MarketSnapshot(
            symbol=symbol,
            current_price=current_price,
            ohlcv=df,
            indicators=indicators,
            stats_24h=stats_24h,
            timestamp=float(df.iloc[-1]["timestamp"]),
        )

        self.log.debug("{}: ${:.2f} | RSI: {:.1f} | MACD: {:.4f}",
            symbol, current_price,
            indicators.get("RSI", 0),
            indicators.get("MACD", 0))

        return snapshot

    async def shutdown(self) -> None:
        await self.client.close()
        await super().shutdown()
