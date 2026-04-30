"""
MATIS News Fetcher — Collects crypto news from multiple free sources.

Sources:
1. CoinGecko (free, no key) — trending coins + market status
2. CryptoPanic (free with key) — aggregated crypto news
3. RSS Feeds (free, no key) — CoinDesk, CoinTelegraph, etc.
4. Alternative.me Fear & Greed Index (free, no key)

All sources work async with aiohttp for non-blocking fetches.
"""

import asyncio
import time
import re
import json
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import aiohttp
from loguru import logger

log = logger.bind(name="news_fetcher")

# ── Symbol to search terms mapping ───────────────────────────────────────
SYMBOL_TERMS = {
    "BTCUSDT": ["bitcoin", "btc", "₿"],
    "ETHUSDT": ["ethereum", "eth", "ether"],
    "XRPUSDT": ["xrp", "ripple"],
    "SOLUSDT": ["solana", "sol"],
    "DOGEUSDT": ["dogecoin", "doge"],
    "ADAUSDT": ["cardano", "ada"],
    "BNBUSDT": ["bnb", "binance coin"],
}

# General crypto terms (apply to all symbols)
GENERAL_TERMS = ["crypto", "cryptocurrency", "blockchain", "defi", "web3"]


@dataclass
class NewsItem:
    """A single news item."""
    title: str
    source: str
    url: str
    published_at: str
    symbol_relevance: List[str] = field(default_factory=list)  # Which symbols this relates to

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "published_at": self.published_at,
            "symbol_relevance": self.symbol_relevance,
        }


class NewsFetcher:
    """
    Fetches crypto news from multiple free sources.
    Deduplicates and assigns relevance to trading symbols.
    """

    def __init__(
        self,
        symbols: List[str],
        cryptopanic_key: str = "",
        cache_ttl: int = 120,  # 2-minute cache
    ):
        self.symbols = symbols
        self.cryptopanic_key = cryptopanic_key
        self.cache_ttl = cache_ttl
        self._session: Optional[aiohttp.ClientSession] = None
        self._cache: Dict[str, tuple] = {}  # source -> (timestamp, items)
        self._seen_titles: set = set()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15),
                headers={"User-Agent": "MATIS/0.5.0 CryptoTrader"},
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    def _is_cached(self, key: str) -> bool:
        if key in self._cache:
            ts, _ = self._cache[key]
            return (time.time() - ts) < self.cache_ttl
        return False

    def _get_cached(self, key: str) -> List[NewsItem]:
        if key in self._cache:
            return self._cache[key][1]
        return []

    def _set_cache(self, key: str, items: List[NewsItem]):
        self._cache[key] = (time.time(), items)

    # ── Fetch All Sources ─────────────────────────────────────────────────

    async def fetch_all(self) -> List[NewsItem]:
        """Fetch news from all available sources."""
        tasks = [
            self._fetch_coingecko_news(),
            self._fetch_fear_greed(),
        ]

        # Only add CryptoPanic if key is available
        if self.cryptopanic_key:
            tasks.append(self._fetch_cryptopanic())

        # RSS feeds (always free)
        tasks.append(self._fetch_rss_feeds())

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_items = []
        for result in results:
            if isinstance(result, Exception):
                log.warning("News source failed: {}", result)
                continue
            if result:
                all_items.extend(result)

        # Deduplicate
        unique = self._deduplicate(all_items)

        # Assign symbol relevance
        for item in unique:
            item.symbol_relevance = self._match_symbols(item.title)

        log.info("Fetched {} unique news items from {} sources",
                 len(unique), sum(1 for r in results if not isinstance(r, Exception) and r))

        return unique

    def get_for_symbol(self, items: List[NewsItem], symbol: str) -> List[NewsItem]:
        """Filter news items relevant to a specific symbol."""
        relevant = []
        for item in items:
            if symbol in item.symbol_relevance or not item.symbol_relevance:
                relevant.append(item)
        return relevant

    # ── Source 1: CoinGecko Status / Trending ─────────────────────────────

    async def _fetch_coingecko_news(self) -> List[NewsItem]:
        """Fetch trending data from CoinGecko (free, no key)."""
        cache_key = "coingecko"
        if self._is_cached(cache_key):
            return self._get_cached(cache_key)

        items = []
        session = await self._get_session()

        try:
            # Trending coins
            async with session.get(
                "https://api.coingecko.com/api/v3/search/trending"
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    coins = data.get("coins", [])
                    for coin in coins[:5]:
                        item_data = coin.get("item", {})
                        name = item_data.get("name", "")
                        symbol = item_data.get("symbol", "")
                        rank = item_data.get("score", 0) + 1
                        price_change = item_data.get("data", {}).get(
                            "price_change_percentage_24h", {}).get("usd", 0)

                        direction = "surging" if price_change > 0 else "declining"
                        items.append(NewsItem(
                            title=f"🔥 Trending #{rank}: {name} ({symbol}) is {direction} — "
                                  f"24h change: {price_change:+.1f}%",
                            source="CoinGecko Trending",
                            url=f"https://www.coingecko.com/en/coins/{item_data.get('id', '')}",
                            published_at=datetime.utcnow().isoformat(),
                        ))
        except Exception as e:
            log.debug("CoinGecko trending fetch failed: {}", e)

        try:
            # Global market data
            async with session.get(
                "https://api.coingecko.com/api/v3/global"
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    global_data = data.get("data", {})
                    market_cap_change = global_data.get(
                        "market_cap_change_percentage_24h_usd", 0)
                    btc_dom = global_data.get("market_cap_percentage", {}).get("btc", 0)

                    sentiment = "bullish" if market_cap_change > 0 else "bearish"
                    items.append(NewsItem(
                        title=f"Global crypto market is {sentiment}: "
                              f"Total market cap change {market_cap_change:+.2f}% | "
                              f"BTC dominance: {btc_dom:.1f}%",
                        source="CoinGecko Global",
                        url="https://www.coingecko.com/en/global_charts",
                        published_at=datetime.utcnow().isoformat(),
                    ))
        except Exception as e:
            log.debug("CoinGecko global fetch failed: {}", e)

        self._set_cache(cache_key, items)
        return items

    # ── Source 2: CryptoPanic (requires free API key) ─────────────────────

    async def _fetch_cryptopanic(self) -> List[NewsItem]:
        """Fetch news from CryptoPanic API."""
        cache_key = "cryptopanic"
        if self._is_cached(cache_key):
            return self._get_cached(cache_key)

        items = []
        session = await self._get_session()

        try:
            currencies = ",".join(
                sym.replace("USDT", "") for sym in self.symbols
            )
            params = {
                "auth_token": self.cryptopanic_key,
                "currencies": currencies,
                "kind": "news",
                "filter": "important",
            }
            async with session.get(
                "https://cryptopanic.com/api/v1/posts/",
                params=params,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    for post in data.get("results", [])[:15]:
                        items.append(NewsItem(
                            title=post.get("title", ""),
                            source=post.get("source", {}).get("title", "CryptoPanic"),
                            url=post.get("url", ""),
                            published_at=post.get("published_at", ""),
                        ))
                else:
                    log.debug("CryptoPanic returned status {}", resp.status)
        except Exception as e:
            log.debug("CryptoPanic fetch failed: {}", e)

        self._set_cache(cache_key, items)
        return items

    # ── Source 3: RSS Feeds ───────────────────────────────────────────────

    async def _fetch_rss_feeds(self) -> List[NewsItem]:
        """Fetch from crypto RSS/Atom feeds (free, no key)."""
        cache_key = "rss"
        if self._is_cached(cache_key):
            return self._get_cached(cache_key)

        feeds = [
            ("https://cointelegraph.com/rss", "CoinTelegraph"),
            ("https://www.coindesk.com/arc/outboundfeeds/rss/", "CoinDesk"),
            ("https://cryptonews.com/news/feed/", "CryptoNews"),
            ("https://bitcoinmagazine.com/feed", "Bitcoin Magazine"),
            ("https://decrypt.co/feed", "Decrypt"),
            ("https://beincrypto.com/feed/", "BeInCrypto"),
            ("https://www.theblock.co/rss.xml", "The Block"),
        ]

        items = []
        session = await self._get_session()

        for url, source in feeds:
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        parsed = self._parse_rss(text, source)
                        items.extend(parsed[:5])  # Top 5 per feed
            except Exception as e:
                log.debug("RSS feed {} failed: {}", source, e)

        self._set_cache(cache_key, items)
        return items

    def _parse_rss(self, xml_text: str, source: str) -> List[NewsItem]:
        """Simple RSS/Atom parser without external XML libraries."""
        items = []

        # Extract <item> or <entry> blocks
        # Try RSS format: <item><title>...<link>...<pubDate>...
        item_pattern = re.compile(
            r'<item[^>]*>(.*?)</item>', re.DOTALL | re.IGNORECASE
        )
        entry_pattern = re.compile(
            r'<entry[^>]*>(.*?)</entry>', re.DOTALL | re.IGNORECASE
        )

        blocks = item_pattern.findall(xml_text)
        if not blocks:
            blocks = entry_pattern.findall(xml_text)

        for block in blocks[:10]:
            title = self._extract_tag(block, "title")
            link = self._extract_tag(block, "link")
            pub_date = (
                self._extract_tag(block, "pubDate")
                or self._extract_tag(block, "published")
                or self._extract_tag(block, "updated")
            )

            # For Atom feeds, link might be in href attribute
            if not link:
                link_match = re.search(r'<link[^>]*href=["\']([^"\']+)["\']', block)
                if link_match:
                    link = link_match.group(1)

            if title:
                # Clean CDATA
                title = re.sub(r'<!\[CDATA\[(.*?)\]\]>', r'\1', title)
                title = re.sub(r'<[^>]+>', '', title).strip()

                items.append(NewsItem(
                    title=title,
                    source=source,
                    url=link or "",
                    published_at=pub_date or "",
                ))

        return items

    def _extract_tag(self, text: str, tag: str) -> str:
        """Extract content from an XML tag."""
        match = re.search(
            rf'<{tag}[^>]*>(.*?)</{tag}>',
            text, re.DOTALL | re.IGNORECASE
        )
        if match:
            content = match.group(1).strip()
            # Clean CDATA
            content = re.sub(r'<!\[CDATA\[(.*?)\]\]>', r'\1', content, flags=re.DOTALL)
            return content.strip()
        return ""

    # ── Source 4: Fear & Greed Index ──────────────────────────────────────

    async def _fetch_fear_greed(self) -> List[NewsItem]:
        """Fetch the Crypto Fear & Greed Index (free, no key)."""
        cache_key = "fear_greed"
        if self._is_cached(cache_key):
            return self._get_cached(cache_key)

        items = []
        session = await self._get_session()

        try:
            async with session.get(
                "https://api.alternative.me/fng/?limit=1"
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    fng = data.get("data", [{}])[0]
                    value = int(fng.get("value", 50))
                    classification = fng.get("value_classification", "Neutral")

                    # Generate sentiment-rich headline
                    if value >= 75:
                        mood = "Extreme Greed dominates crypto markets"
                    elif value >= 55:
                        mood = "Greed sentiment in crypto markets"
                    elif value >= 45:
                        mood = "Neutral sentiment in crypto markets"
                    elif value >= 25:
                        mood = "Fear sentiment gripping crypto markets"
                    else:
                        mood = "Extreme Fear — panic in crypto markets"

                    items.append(NewsItem(
                        title=f"📊 Fear & Greed Index: {value}/100 ({classification}) — {mood}",
                        source="Alternative.me",
                        url="https://alternative.me/crypto/fear-and-greed-index/",
                        published_at=datetime.utcnow().isoformat(),
                    ))
        except Exception as e:
            log.debug("Fear & Greed fetch failed: {}", e)

        self._set_cache(cache_key, items)
        return items

    # ── Utilities ─────────────────────────────────────────────────────────

    def _match_symbols(self, text: str) -> List[str]:
        """Determine which trading symbols a headline relates to."""
        text_lower = text.lower()
        matched = []

        for symbol, terms in SYMBOL_TERMS.items():
            if symbol in self.symbols:
                for term in terms:
                    if term in text_lower:
                        matched.append(symbol)
                        break

        return matched if matched else []  # Empty means general crypto news

    def _deduplicate(self, items: List[NewsItem]) -> List[NewsItem]:
        """Remove duplicate headlines."""
        unique = []
        seen = set()

        for item in items:
            # Normalize title for comparison
            normalized = re.sub(r'[^a-z0-9\s]', '', item.title.lower()).strip()
            key = normalized[:80]

            if key not in seen and key:
                seen.add(key)
                unique.append(item)

        return unique
