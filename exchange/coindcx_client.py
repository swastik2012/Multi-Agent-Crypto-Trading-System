"""
MATIS CoinDCX Client — Stubbed for Phase 2+ live trading.

Implements HMAC-SHA256 authentication and order management methods.
All methods raise NotImplementedError in paper trading mode.
"""

import hmac
import hashlib
import json
import time
from typing import Dict, Optional

import aiohttp
from loguru import logger

log = logger.bind(name="coindcx")

COINDCX_BASE_URL = "https://api.coindcx.com"


class CoinDCXClient:
    """
    CoinDCX exchange client for live trading.

    ⚠️  Phase 1: All trading methods are stubbed.
    They will be implemented when transitioning to live trading.
    """

    def __init__(self, api_key: str = "", api_secret: str = ""):
        self.api_key = api_key
        self.api_secret = api_secret.encode("utf-8") if api_secret else b""
        self._session: Optional[aiohttp.ClientSession] = None
        self._is_configured = bool(api_key and api_secret)

    def _generate_signature(self, payload: Dict) -> str:
        """Generate HMAC-SHA256 signature for CoinDCX API."""
        json_body = json.dumps(payload, separators=(",", ":"))
        signature = hmac.new(
            self.api_secret, json_body.encode(), hashlib.sha256
        ).hexdigest()
        return signature

    def _get_headers(self, payload: Dict) -> Dict[str, str]:
        """Generate authenticated headers."""
        return {
            "Content-Type": "application/json",
            "X-AUTH-APIKEY": self.api_key,
            "X-AUTH-SIGNATURE": self._generate_signature(payload),
        }

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30)
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _check_configured(self) -> None:
        """Verify API keys are set."""
        if not self._is_configured:
            raise RuntimeError(
                "CoinDCX API keys not configured. "
                "Set COINDCX_API_KEY and COINDCX_API_SECRET in .env file."
            )

    # ── Account ──────────────────────────────────────────────────────────

    async def get_balances(self) -> Dict:
        """
        Get account balances.

        🔒 Requires API keys.
        """
        self._check_configured()

        payload = {"timestamp": int(time.time() * 1000)}
        session = await self._get_session()

        async with session.post(
            f"{COINDCX_BASE_URL}/exchange/v1/users/balances",
            headers=self._get_headers(payload),
            data=json.dumps(payload, separators=(",", ":")),
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                return {item["currency"]: float(item["balance"]) for item in data}
            else:
                text = await resp.text()
                log.error("CoinDCX balance error: {} — {}", resp.status, text)
                return {}

    # ── Orders ───────────────────────────────────────────────────────────

    async def create_order(
        self,
        market: str,
        side: str,
        order_type: str,
        quantity: float,
        price: float = None,
    ) -> Dict:
        """
        Create an order on CoinDCX.

        Args:
            market: Trading pair (e.g., "BTCUSDT")
            side: "buy" or "sell"
            order_type: "market_order" or "limit_order"
            quantity: Amount to trade
            price: Price for limit orders

        🔒 Requires API keys.
        ⚠️  Phase 2: Not yet active in paper mode.
        """
        self._check_configured()

        payload = {
            "side": side,
            "order_type": order_type,
            "market": market,
            "total_quantity": quantity,
            "timestamp": int(time.time() * 1000),
        }

        if price is not None and order_type == "limit_order":
            payload["price_per_unit"] = price

        session = await self._get_session()

        async with session.post(
            f"{COINDCX_BASE_URL}/exchange/v1/orders/create",
            headers=self._get_headers(payload),
            data=json.dumps(payload, separators=(",", ":")),
        ) as resp:
            data = await resp.json()
            if resp.status == 200:
                log.info(
                    "✅ CoinDCX order created: {} {} {} @ {}",
                    side, quantity, market, price,
                )
                return data
            else:
                log.error("❌ CoinDCX order failed: {}", data)
                return {"error": data}

    async def cancel_order(self, order_id: str) -> Dict:
        """Cancel an active order."""
        self._check_configured()

        payload = {
            "id": order_id,
            "timestamp": int(time.time() * 1000),
        }

        session = await self._get_session()

        async with session.post(
            f"{COINDCX_BASE_URL}/exchange/v1/orders/cancel",
            headers=self._get_headers(payload),
            data=json.dumps(payload, separators=(",", ":")),
        ) as resp:
            data = await resp.json()
            if resp.status == 200:
                log.info("✅ CoinDCX order cancelled: {}", order_id)
            else:
                log.error("❌ CoinDCX cancel failed: {}", data)
            return data

    async def get_active_orders(self, market: str = None) -> list:
        """Get all active orders."""
        self._check_configured()

        payload = {"timestamp": int(time.time() * 1000)}
        if market:
            payload["market"] = market

        session = await self._get_session()

        async with session.post(
            f"{COINDCX_BASE_URL}/exchange/v1/orders/active_orders",
            headers=self._get_headers(payload),
            data=json.dumps(payload, separators=(",", ":")),
        ) as resp:
            if resp.status == 200:
                return await resp.json()
            return []

    # ── Market Data (Public) ─────────────────────────────────────────────

    async def get_markets(self) -> list:
        """Get all available markets (public, no auth)."""
        session = await self._get_session()
        async with session.get(
            f"{COINDCX_BASE_URL}/exchange/v1/markets"
        ) as resp:
            if resp.status == 200:
                return await resp.json()
            return []
