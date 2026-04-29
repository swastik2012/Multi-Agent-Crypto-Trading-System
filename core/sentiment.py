"""
MATIS Sentiment Analysis — Crypto news sentiment scoring.

Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) for
sentiment analysis of crypto news headlines and content.

VADER is specifically tuned for social media text and short-form content,
making it ideal for news headlines.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import re
from loguru import logger

log = logger.bind(name="sentiment")

# ── VADER-inspired sentiment scoring ──────────────────────────────────────
# We implement a lightweight crypto-tuned sentiment scorer to avoid
# heavy NLTK dependencies. Uses domain-specific lexicon.

# Crypto-specific positive terms (scored 1.0 to 3.0)
POSITIVE_LEXICON = {
    # Strong bullish
    "bullish": 2.5, "surge": 2.5, "soar": 2.5, "skyrocket": 3.0,
    "breakout": 2.0, "rally": 2.5, "moon": 2.5, "pump": 2.0,
    "ath": 2.5, "all-time high": 3.0, "parabolic": 2.5,
    # Moderate bullish
    "gain": 1.5, "rise": 1.5, "jump": 1.8, "climb": 1.5,
    "recover": 1.5, "bounce": 1.5, "uptick": 1.2, "uptrend": 1.8,
    "growth": 1.5, "profit": 1.5, "buy": 1.2, "accumulate": 1.5,
    # Adoption / positive fundamentals
    "adoption": 2.0, "partnership": 1.8, "launch": 1.5, "upgrade": 1.5,
    "approval": 2.0, "institutional": 1.8, "etf": 2.0, "mainstream": 1.5,
    "innovation": 1.5, "milestone": 1.8, "record": 1.5,
    "integration": 1.5, "support": 1.2, "accept": 1.5, "invest": 1.5,
    "optimistic": 2.0, "confident": 1.5, "promising": 1.5,
    "halving": 1.5, "defi": 1.2, "breakthrough": 2.0,
    "outperform": 2.0, "stronghold": 1.5,
}

# Crypto-specific negative terms (scored -1.0 to -3.0)
NEGATIVE_LEXICON = {
    # Strong bearish
    "bearish": -2.5, "crash": -3.0, "plunge": -2.5, "collapse": -3.0,
    "dump": -2.5, "panic": -2.5, "liquidation": -2.5, "rekt": -2.5,
    "scam": -3.0, "fraud": -3.0, "hack": -2.5, "exploit": -2.5,
    # Moderate bearish
    "drop": -1.5, "fall": -1.5, "decline": -1.5, "slip": -1.2,
    "dip": -1.0, "correction": -1.2, "pullback": -1.0, "downturn": -1.8,
    "loss": -1.5, "sell": -1.2, "sell-off": -2.0, "selloff": -2.0,
    "red": -1.0, "bleed": -1.8, "tank": -2.0,
    # Regulatory / negative fundamentals
    "ban": -2.5, "regulate": -1.5, "crackdown": -2.0, "lawsuit": -2.0,
    "investigation": -1.5, "sec": -1.2, "fine": -1.5, "penalty": -1.5,
    "warning": -1.5, "risk": -1.0, "bubble": -1.5, "ponzi": -3.0,
    "rug pull": -3.0, "rugpull": -3.0, "delay": -1.2,
    "fear": -1.5, "uncertain": -1.2, "volatile": -1.0,
    "concern": -1.2, "threat": -1.5, "vulnerability": -2.0,
    "bearish": -2.5, "recession": -1.5, "inflation": -1.0,
}

# Intensifiers (multiply score)
INTENSIFIERS = {
    "very": 1.3, "extremely": 1.5, "significantly": 1.3,
    "massively": 1.5, "hugely": 1.4, "strongly": 1.3,
    "slightly": 0.7, "somewhat": 0.8, "barely": 0.6,
    "major": 1.4, "massive": 1.5, "huge": 1.4,
}

# Negation words (flip sentiment)
NEGATIONS = {"not", "no", "never", "neither", "nor", "don't", "doesn't",
             "won't", "can't", "couldn't", "shouldn't", "wouldn't",
             "isn't", "aren't", "wasn't", "weren't", "without", "hardly"}


@dataclass
class SentimentScore:
    """Result from sentiment analysis of a text."""
    text: str
    compound: float     # Overall sentiment: -1.0 to 1.0
    positive: float     # Positive component: 0.0 to 1.0
    negative: float     # Negative component: 0.0 to 1.0
    neutral: float      # Neutral component: 0.0 to 1.0
    label: str          # "bullish", "bearish", "neutral"
    matched_terms: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "compound": round(self.compound, 3),
            "positive": round(self.positive, 3),
            "negative": round(self.negative, 3),
            "neutral": round(self.neutral, 3),
            "label": self.label,
            "matched_terms": self.matched_terms,
        }


@dataclass
class NewsSentiment:
    """Aggregated sentiment for a symbol from multiple news items."""
    symbol: str
    overall_score: float        # -1.0 to 1.0
    label: str                  # "bullish", "bearish", "neutral"
    news_count: int
    positive_count: int
    negative_count: int
    neutral_count: int
    avg_confidence: float       # 0.0 to 1.0
    top_headlines: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "overall_score": round(self.overall_score, 3),
            "label": self.label,
            "news_count": self.news_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "neutral_count": self.neutral_count,
            "avg_confidence": round(self.avg_confidence, 3),
            "top_headlines": self.top_headlines[:5],
        }


class CryptoSentimentAnalyzer:
    """
    Crypto-tuned sentiment analyzer using a domain-specific lexicon.

    Inspired by VADER but tuned for crypto market terminology.
    No external NLP dependencies required.
    """

    def __init__(self):
        self.positive_lexicon = POSITIVE_LEXICON
        self.negative_lexicon = NEGATIVE_LEXICON
        self.intensifiers = INTENSIFIERS
        self.negations = NEGATIONS

    def analyze(self, text: str) -> SentimentScore:
        """Analyze a single text and return sentiment score."""
        if not text or not text.strip():
            return SentimentScore(text="", compound=0, positive=0, negative=0,
                                 neutral=1.0, label="neutral")

        text_lower = text.lower()
        words = re.findall(r'\b\w+(?:-\w+)*\b', text_lower)
        
        pos_score = 0.0
        neg_score = 0.0
        matched = []

        i = 0
        while i < len(words):
            word = words[i]
            
            # Check for multi-word terms
            bigram = f"{words[i]} {words[i+1]}" if i + 1 < len(words) else ""
            
            score = 0.0
            term = ""
            
            if bigram in self.positive_lexicon:
                score = self.positive_lexicon[bigram]
                term = bigram
                i += 1  # skip next word
            elif bigram in self.negative_lexicon:
                score = self.negative_lexicon[bigram]
                term = bigram
                i += 1
            elif word in self.positive_lexicon:
                score = self.positive_lexicon[word]
                term = word
            elif word in self.negative_lexicon:
                score = self.negative_lexicon[word]
                term = word

            if score != 0:
                # Check for intensifiers before the word
                if i > 0 and words[i-1] in self.intensifiers:
                    score *= self.intensifiers[words[i-1]]
                
                # Check for negation in the 3 words before
                negated = False
                for j in range(max(0, i - 3), i):
                    if words[j] in self.negations:
                        negated = True
                        break
                
                if negated:
                    score *= -0.5  # Flip and dampen

                if score > 0:
                    pos_score += score
                else:
                    neg_score += abs(score)
                
                matched.append(f"{term} ({score:+.1f})")

            i += 1

        # Normalize to -1 to 1 range
        total = pos_score + neg_score
        if total == 0:
            compound = 0.0
            pos_norm = 0.0
            neg_norm = 0.0
            neu_norm = 1.0
        else:
            compound = (pos_score - neg_score) / (pos_score + neg_score + 4)  # dampening factor
            # Normalize to proportions
            word_count = max(len(words), 1)
            pos_norm = min(1.0, pos_score / (word_count * 0.5))
            neg_norm = min(1.0, neg_score / (word_count * 0.5))
            neu_norm = max(0.0, 1.0 - pos_norm - neg_norm)

        # Determine label
        if compound >= 0.15:
            label = "bullish"
        elif compound <= -0.15:
            label = "bearish"
        else:
            label = "neutral"

        return SentimentScore(
            text=text[:200],
            compound=max(-1, min(1, compound)),
            positive=pos_norm,
            negative=neg_norm,
            neutral=neu_norm,
            label=label,
            matched_terms=matched,
        )

    def analyze_for_symbol(
        self, headlines: List[dict], symbol: str
    ) -> NewsSentiment:
        """
        Analyze multiple headlines/articles for a specific symbol.
        
        Each headline dict should have: title, source, url, published_at
        """
        scores = []
        top = []
        
        for item in headlines:
            title = item.get("title", "")
            result = self.analyze(title)
            scores.append(result)
            top.append({
                "title": title[:120],
                "source": item.get("source", ""),
                "url": item.get("url", ""),
                "sentiment": result.label,
                "score": round(result.compound, 2),
                "published_at": item.get("published_at", ""),
            })

        if not scores:
            return NewsSentiment(
                symbol=symbol, overall_score=0, label="neutral",
                news_count=0, positive_count=0, negative_count=0,
                neutral_count=0, avg_confidence=0,
            )

        avg_compound = sum(s.compound for s in scores) / len(scores)
        pos_count = sum(1 for s in scores if s.label == "bullish")
        neg_count = sum(1 for s in scores if s.label == "bearish")
        neu_count = sum(1 for s in scores if s.label == "neutral")
        avg_conf = sum(abs(s.compound) for s in scores) / len(scores)

        if avg_compound >= 0.1:
            label = "bullish"
        elif avg_compound <= -0.1:
            label = "bearish"
        else:
            label = "neutral"

        # Sort top headlines by absolute sentiment (most impactful first)
        top.sort(key=lambda x: abs(x["score"]), reverse=True)

        return NewsSentiment(
            symbol=symbol,
            overall_score=max(-1, min(1, avg_compound)),
            label=label,
            news_count=len(scores),
            positive_count=pos_count,
            negative_count=neg_count,
            neutral_count=neu_count,
            avg_confidence=min(1.0, avg_conf),
            top_headlines=top[:10],
        )
