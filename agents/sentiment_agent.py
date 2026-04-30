"""
MATIS Sentiment Agent — Fetches crypto news and analyzes sentiment.

Data Sources:
- CoinGecko (trending coins, global market) — free, no key
- CryptoPanic (aggregated news) — free with API key
- RSS Feeds (CoinDesk, CoinTelegraph, CryptoNews, Bitcoin Magazine) — free
- Alternative.me Fear & Greed Index — free, no key

Sentiment Analysis:
- Crypto-tuned lexicon-based analyzer (no NLTK dependency)
- Domain-specific bullish/bearish scoring
- Negation and intensifier handling
- Per-symbol aggregation with confidence scoring

The sentiment score feeds into the strategy ensemble as a signal modifier.
"""

from typing import Dict, List, Optional
from agents.base_agent import BaseAgent
from core.news_fetcher import NewsFetcher, NewsItem
from core.sentiment import CryptoSentimentAnalyzer, NewsSentiment


class SentimentAgent(BaseAgent):
    """
    Fetches crypto news and analyzes market sentiment.

    Provides per-symbol sentiment scores to influence trading signals.
    """

    def __init__(
        self,
        symbols: List[str],
        cryptopanic_key: str = "",
        cache_ttl: int = 0,  # Fresh news every iteration
    ):
        super().__init__("sentiment")
        self.symbols = symbols
        self.fetcher = NewsFetcher(
            symbols=symbols,
            cryptopanic_key=cryptopanic_key,
            cache_ttl=cache_ttl,
        )
        self.analyzer = CryptoSentimentAnalyzer()

        # State
        self._last_news: List[NewsItem] = []
        self._last_sentiments: Dict[str, NewsSentiment] = {}
        self._fear_greed: Optional[dict] = None

    async def execute(self, context: dict) -> Dict[str, NewsSentiment]:
        """
        Fetch news and analyze sentiment for all symbols.

        Returns:
            Dict mapping symbol -> NewsSentiment
        """
        # Fetch news from all sources
        try:
            news_items = await self.fetcher.fetch_all()
        except Exception as e:
            self.log.error("Failed to fetch news: {}", e)
            news_items = []

        self._last_news = news_items
        sentiments = {}

        if not news_items:
            self.log.warning("No news items fetched")
            return sentiments

        self.log.info("Analyzing sentiment for {} news items across {} symbols",
                      len(news_items), len(self.symbols))

        # Analyze per symbol
        for symbol in self.symbols:
            relevant = self.fetcher.get_for_symbol(news_items, symbol)
            if relevant:
                sentiment = self.analyzer.analyze_for_symbol(
                    [item.to_dict() for item in relevant], symbol
                )
                sentiments[symbol] = sentiment
                self.log.info(
                    "Sentiment {}: {} (score={:.3f}, {} news, {}↑ {}↓)",
                    symbol, sentiment.label, sentiment.overall_score,
                    sentiment.news_count, sentiment.positive_count,
                    sentiment.negative_count,
                )
            else:
                sentiments[symbol] = NewsSentiment(
                    symbol=symbol, overall_score=0, label="neutral",
                    news_count=0, positive_count=0, negative_count=0,
                    neutral_count=0, avg_confidence=0,
                )

        self._last_sentiments = sentiments
        return sentiments

    async def shutdown(self) -> None:
        """Clean up HTTP session."""
        await self.fetcher.close()

    # ── Dashboard Data ───────────────────────────────────────────────────

    def get_sentiments(self) -> Dict[str, dict]:
        """Get last sentiment analysis for the dashboard."""
        return {
            symbol: sent.to_dict()
            for symbol, sent in self._last_sentiments.items()
        }

    def get_news_feed(self) -> List[dict]:
        """Get raw news items for the dashboard."""
        return [item.to_dict() for item in self._last_news[:30]]

    def get_sources_info(self) -> dict:
        """Get info about data sources for the dashboard."""
        sources = [
            {
                "name": "CoinGecko",
                "type": "API",
                "url": "https://coingecko.com",
                "description": "Trending coins and global market data",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "Alternative.me",
                "type": "API",
                "url": "https://alternative.me",
                "description": "Crypto Fear & Greed Index",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "CoinTelegraph",
                "type": "RSS",
                "url": "https://cointelegraph.com",
                "description": "Major crypto news outlet",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "CoinDesk",
                "type": "RSS",
                "url": "https://coindesk.com",
                "description": "Leading crypto journalism",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "CryptoNews",
                "type": "RSS",
                "url": "https://cryptonews.com",
                "description": "Crypto industry news",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "Bitcoin Magazine",
                "type": "RSS",
                "url": "https://bitcoinmagazine.com",
                "description": "Bitcoin-focused news and analysis",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "Decrypt",
                "type": "RSS",
                "url": "https://decrypt.co",
                "description": "Crypto news with Web3 focus",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "BeInCrypto",
                "type": "RSS",
                "url": "https://beincrypto.com",
                "description": "Global crypto market analysis",
                "requires_key": False,
                "status": "active",
            },
            {
                "name": "The Block",
                "type": "RSS",
                "url": "https://theblock.co",
                "description": "Institutional crypto research",
                "requires_key": False,
                "status": "active",
            },
        ]

        # CryptoPanic (optional)
        sources.append({
            "name": "CryptoPanic",
            "type": "API",
            "url": "https://cryptopanic.com",
            "description": "Aggregated crypto news with importance filtering",
            "requires_key": True,
            "status": "active" if self.fetcher.cryptopanic_key else "inactive (no key)",
        })

        return {
            "sources": sources,
            "total_active": sum(1 for s in sources if s["status"] == "active"),
            "methodology": (
                "**Sentiment Analysis Methodology**\n\n"
                "Uses a crypto-tuned lexicon-based sentiment analyzer:\n\n"
                "**Scoring:** Each headline is scored using a domain-specific dictionary "
                "of ~80 bullish terms (e.g., 'rally', 'breakout', 'adoption') and "
                "~70 bearish terms (e.g., 'crash', 'hack', 'ban').\n\n"
                "**Modifiers:** Scores are adjusted by intensifiers "
                "(e.g., 'extremely bullish' = 1.5× score) and negations "
                "(e.g., 'not bullish' flips sentiment).\n\n"
                "**Aggregation:** Per-symbol sentiment is the weighted average of "
                "all relevant headlines. Headlines are matched to symbols by keyword.\n\n"
                "**Signal Integration:** Sentiment score modifies the ensemble "
                "strategy signal strength. Bullish sentiment boosts buy signals, "
                "bearish sentiment boosts sell signals.\n\n"
                "**Scale:** -1.0 (extreme bearish) to +1.0 (extreme bullish)"
            ),
        }
