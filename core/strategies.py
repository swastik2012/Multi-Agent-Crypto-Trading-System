"""
MATIS Strategies — Trading strategy definitions.

Each strategy implements a common interface:
- name, description, parameters
- evaluate(df) → TradeSignal

Available strategies:
1. EMA Crossover (Trend Following)
2. RSI Mean Reversion
3. MACD Momentum
4. Bollinger Band Breakout
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd
from loguru import logger

log = logger.bind(name="strategies")


@dataclass
class TradeSignal:
    """Output from a strategy evaluation."""
    strategy_name: str
    symbol: str
    action: str          # "buy", "sell", "hold"
    strength: float      # 0.0 to 1.0
    confidence: float    # 0.0 to 1.0
    reason: str = ""
    indicators_used: List[str] = field(default_factory=list)
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "action": self.action,
            "strength": self.strength,
            "confidence": self.confidence,
            "reason": self.reason,
            "indicators_used": self.indicators_used,
        }


class BaseStrategy(ABC):
    """Abstract base for all trading strategies."""

    def __init__(self):
        self._score: float = 50.0  # default score
        self._trade_count: int = 0
        self._win_count: int = 0

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @property
    @abstractmethod
    def methodology(self) -> str:
        """Detailed explanation of the strategy logic for the dashboard."""
        pass

    @property
    @abstractmethod
    def indicators_used(self) -> List[str]:
        pass

    @property
    @abstractmethod
    def parameters(self) -> Dict:
        pass

    @property
    def score(self) -> float:
        return self._score

    @score.setter
    def score(self, value: float):
        self._score = max(0, min(100, value))

    @property
    def win_rate(self) -> float:
        return (self._win_count / self._trade_count * 100) if self._trade_count > 0 else 0

    def record_trade(self, won: bool):
        self._trade_count += 1
        if won:
            self._win_count += 1

    @abstractmethod
    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        """Evaluate the strategy on current data. Returns a TradeSignal."""
        pass

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "methodology": self.methodology,
            "indicators_used": self.indicators_used,
            "parameters": self.parameters,
            "score": self.score,
            "trade_count": self._trade_count,
            "win_rate": self.win_rate,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy 1: EMA Crossover (Trend Following)
# ═══════════════════════════════════════════════════════════════════════════════

class EMACrossoverStrategy(BaseStrategy):

    def __init__(self, fast_period: int = 9, slow_period: int = 21):
        super().__init__()
        self.fast_period = fast_period
        self.slow_period = slow_period

    @property
    def name(self) -> str:
        return "EMA Crossover"

    @property
    def description(self) -> str:
        return f"Trend following: Buy when EMA({self.fast_period}) crosses above EMA({self.slow_period}), sell on cross below"

    @property
    def methodology(self) -> str:
        return (
            f"**Trend Following Strategy**\n\n"
            f"Uses Exponential Moving Average crossovers to identify trend changes.\n\n"
            f"**Entry Rules:**\n"
            f"- BUY when EMA({self.fast_period}) crosses ABOVE EMA({self.slow_period})\n"
            f"- RSI must be below 70 (not overbought)\n"
            f"- MACD confirmation (optional bonus)\n\n"
            f"**Exit Rules:**\n"
            f"- SELL when EMA({self.fast_period}) crosses BELOW EMA({self.slow_period})\n"
            f"- SELL when RSI exceeds 80 (overbought)\n\n"
            f"**Indicators:** EMA({self.fast_period}), EMA({self.slow_period}), RSI(14), MACD\n\n"
            f"**Best For:** Trending markets with clear directional movement"
        )

    @property
    def indicators_used(self) -> List[str]:
        return [f"EMA_{self.fast_period}", f"EMA_{self.slow_period}", "RSI_14", "MACD"]

    @property
    def parameters(self) -> Dict:
        return {"fast_period": self.fast_period, "slow_period": self.slow_period, "rsi_overbought": 70}

    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        if df is None or len(df) < self.slow_period + 2:
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Insufficient data")

        fast_col = f"EMA_{self.fast_period}"
        slow_col = f"EMA_{self.slow_period}"

        if fast_col not in df.columns or slow_col not in df.columns:
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Missing EMA columns")

        curr_fast = df[fast_col].iloc[-1]
        curr_slow = df[slow_col].iloc[-1]
        prev_fast = df[fast_col].iloc[-2]
        prev_slow = df[slow_col].iloc[-2]

        if pd.isna(curr_fast) or pd.isna(curr_slow) or pd.isna(prev_fast) or pd.isna(prev_slow):
            return TradeSignal(self.name, symbol, "hold", 0, 0, "NaN indicator values")

        rsi = df["RSI_14"].iloc[-1] if "RSI_14" in df.columns and pd.notna(df["RSI_14"].iloc[-1]) else 50
        macd = df["MACD"].iloc[-1] if "MACD" in df.columns and pd.notna(df["MACD"].iloc[-1]) else 0
        macd_sig = df["MACD_signal"].iloc[-1] if "MACD_signal" in df.columns and pd.notna(df["MACD_signal"].iloc[-1]) else 0
        price = df["close"].iloc[-1]

        # BUY: fast crosses above slow
        if prev_fast <= prev_slow and curr_fast > curr_slow and rsi < 70:
            strength = min(1.0, abs(curr_fast - curr_slow) / curr_slow * 100)
            confidence = 0.6
            reason = f"EMA crossover bullish | RSI={rsi:.1f}"
            if macd > macd_sig:
                confidence = 0.8
                reason += " | MACD confirmed"
            return TradeSignal(self.name, symbol, "buy", strength, confidence, reason, self.indicators_used, price)

        # SELL: fast crosses below slow
        if prev_fast >= prev_slow and curr_fast < curr_slow:
            strength = min(1.0, abs(curr_slow - curr_fast) / curr_slow * 100)
            return TradeSignal(self.name, symbol, "sell", strength, 0.6, f"EMA crossover bearish", self.indicators_used, price)

        # SELL: RSI extreme
        if rsi > 80:
            return TradeSignal(self.name, symbol, "sell", 0.7, 0.7, f"RSI overbought: {rsi:.1f}", self.indicators_used, price)

        return TradeSignal(self.name, symbol, "hold", 0, 0, f"No crossover | EMA trend: {'▲' if curr_fast > curr_slow else '▼'}", self.indicators_used)


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy 2: RSI Mean Reversion
# ═══════════════════════════════════════════════════════════════════════════════

class RSIMeanReversionStrategy(BaseStrategy):

    def __init__(self, oversold: int = 30, overbought: int = 70, period: int = 14):
        super().__init__()
        self.oversold = oversold
        self.overbought = overbought
        self.period = period

    @property
    def name(self) -> str:
        return "RSI Mean Reversion"

    @property
    def description(self) -> str:
        return f"Mean reversion: Buy when RSI < {self.oversold} (oversold), sell when RSI > {self.overbought}"

    @property
    def methodology(self) -> str:
        return (
            f"**Mean Reversion Strategy**\n\n"
            f"Exploits the tendency of prices to revert to the mean after extreme moves.\n\n"
            f"**Entry Rules:**\n"
            f"- BUY when RSI({self.period}) drops below {self.oversold} (oversold)\n"
            f"- Stronger signal when RSI < 25 (deeply oversold)\n"
            f"- Price should be near lower Bollinger Band for confirmation\n\n"
            f"**Exit Rules:**\n"
            f"- SELL when RSI({self.period}) exceeds {self.overbought} (overbought)\n"
            f"- SELL when RSI > 75 (strongly overbought)\n\n"
            f"**Indicators:** RSI({self.period}), Bollinger Bands\n\n"
            f"**Best For:** Range-bound/sideways markets with clear support/resistance"
        )

    @property
    def indicators_used(self) -> List[str]:
        return [f"RSI_{self.period}", "BB_lower", "BB_upper", "BB_pct"]

    @property
    def parameters(self) -> Dict:
        return {"period": self.period, "oversold": self.oversold, "overbought": self.overbought}

    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        if df is None or len(df) < self.period + 2:
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Insufficient data")

        rsi_col = f"RSI_{self.period}"
        if rsi_col not in df.columns or pd.isna(df[rsi_col].iloc[-1]):
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Missing RSI data")

        rsi = df[rsi_col].iloc[-1]
        prev_rsi = df[rsi_col].iloc[-2] if pd.notna(df[rsi_col].iloc[-2]) else 50
        price = df["close"].iloc[-1]
        bb_pct = df["BB_pct"].iloc[-1] if "BB_pct" in df.columns and pd.notna(df["BB_pct"].iloc[-1]) else 0.5

        # BUY: RSI oversold
        if rsi < self.oversold:
            strength = min(1.0, (self.oversold - rsi) / self.oversold)
            confidence = 0.5
            reason = f"RSI oversold: {rsi:.1f}"
            if rsi < 25:
                confidence = 0.7
                reason = f"RSI deeply oversold: {rsi:.1f}"
            if bb_pct < 0.1:
                confidence += 0.1
                reason += " | Near lower BB"
            return TradeSignal(self.name, symbol, "buy", strength, confidence, reason, self.indicators_used, price)

        # SELL: RSI overbought
        if rsi > self.overbought:
            strength = min(1.0, (rsi - self.overbought) / (100 - self.overbought))
            confidence = 0.5
            reason = f"RSI overbought: {rsi:.1f}"
            if rsi > 75:
                confidence = 0.7
                reason = f"RSI strongly overbought: {rsi:.1f}"
            return TradeSignal(self.name, symbol, "sell", strength, confidence, reason, self.indicators_used, price)

        return TradeSignal(self.name, symbol, "hold", 0, 0, f"RSI neutral: {rsi:.1f}", self.indicators_used)


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy 3: MACD Momentum
# ═══════════════════════════════════════════════════════════════════════════════

class MACDMomentumStrategy(BaseStrategy):

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__()
        self.fast = fast
        self.slow = slow
        self.signal = signal

    @property
    def name(self) -> str:
        return "MACD Momentum"

    @property
    def description(self) -> str:
        return "Momentum: Buy when MACD crosses above signal line, sell on cross below"

    @property
    def methodology(self) -> str:
        return (
            f"**Momentum Strategy**\n\n"
            f"Captures momentum shifts using MACD line crossovers.\n\n"
            f"**Entry Rules:**\n"
            f"- BUY when MACD line crosses ABOVE signal line\n"
            f"- MACD histogram turns positive (momentum shifting bullish)\n"
            f"- Stronger signal when crossover happens below zero line\n\n"
            f"**Exit Rules:**\n"
            f"- SELL when MACD line crosses BELOW signal line\n"
            f"- MACD histogram turns negative\n\n"
            f"**Indicators:** MACD({self.fast},{self.slow},{self.signal})\n\n"
            f"**Best For:** Trending markets with strong momentum"
        )

    @property
    def indicators_used(self) -> List[str]:
        return ["MACD", "MACD_signal", "MACD_histogram"]

    @property
    def parameters(self) -> Dict:
        return {"fast": self.fast, "slow": self.slow, "signal": self.signal}

    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        if df is None or len(df) < self.slow + self.signal + 2:
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Insufficient data")

        for col in ["MACD", "MACD_signal", "MACD_histogram"]:
            if col not in df.columns or pd.isna(df[col].iloc[-1]):
                return TradeSignal(self.name, symbol, "hold", 0, 0, f"Missing {col}")

        macd = df["MACD"].iloc[-1]
        macd_sig = df["MACD_signal"].iloc[-1]
        histogram = df["MACD_histogram"].iloc[-1]
        prev_macd = df["MACD"].iloc[-2]
        prev_sig = df["MACD_signal"].iloc[-2]
        price = df["close"].iloc[-1]

        if pd.isna(prev_macd) or pd.isna(prev_sig):
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Insufficient history")

        # BUY: MACD crosses above signal
        if prev_macd <= prev_sig and macd > macd_sig:
            strength = min(1.0, abs(histogram) * 10)
            confidence = 0.55
            reason = f"MACD bullish crossover | Hist={histogram:.4f}"
            if macd < 0:
                confidence = 0.7
                reason += " | Below zero (strong reversal)"
            return TradeSignal(self.name, symbol, "buy", strength, confidence, reason, self.indicators_used, price)

        # SELL: MACD crosses below signal
        if prev_macd >= prev_sig and macd < macd_sig:
            strength = min(1.0, abs(histogram) * 10)
            confidence = 0.55
            reason = f"MACD bearish crossover | Hist={histogram:.4f}"
            return TradeSignal(self.name, symbol, "sell", strength, confidence, reason, self.indicators_used, price)

        trend = "bullish" if histogram > 0 else "bearish"
        return TradeSignal(self.name, symbol, "hold", 0, 0, f"MACD {trend} | Hist={histogram:.4f}", self.indicators_used)


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy 4: Bollinger Band Breakout
# ═══════════════════════════════════════════════════════════════════════════════

class BollingerBreakoutStrategy(BaseStrategy):

    def __init__(self, period: int = 20, std: float = 2.0):
        super().__init__()
        self.period = period
        self.std = std

    @property
    def name(self) -> str:
        return "Bollinger Breakout"

    @property
    def description(self) -> str:
        return "Volatility breakout: Buy near lower band + RSI<40, sell near upper band"

    @property
    def methodology(self) -> str:
        return (
            f"**Volatility Breakout Strategy**\n\n"
            f"Uses Bollinger Bands to identify oversold bounces and overbought reversals.\n\n"
            f"**Entry Rules:**\n"
            f"- BUY when price touches/drops below lower BB({self.period},{self.std})\n"
            f"- RSI must be below 40 (confirming weakness)\n"
            f"- BB%B below 0.1 (price at extreme low of bands)\n\n"
            f"**Exit Rules:**\n"
            f"- SELL when price touches/exceeds upper BB\n"
            f"- BB%B above 0.9 (price at extreme high of bands)\n\n"
            f"**Indicators:** BB({self.period},{self.std}), RSI(14), BB%B\n\n"
            f"**Best For:** Markets with regular volatility cycles and mean-reverting behavior"
        )

    @property
    def indicators_used(self) -> List[str]:
        return ["BB_upper", "BB_lower", "BB_middle", "BB_pct", "RSI_14"]

    @property
    def parameters(self) -> Dict:
        return {"period": self.period, "std": self.std}

    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        if df is None or len(df) < self.period + 2:
            return TradeSignal(self.name, symbol, "hold", 0, 0, "Insufficient data")

        for col in ["BB_upper", "BB_lower", "BB_pct"]:
            if col not in df.columns or pd.isna(df[col].iloc[-1]):
                return TradeSignal(self.name, symbol, "hold", 0, 0, f"Missing {col}")

        price = df["close"].iloc[-1]
        bb_lower = df["BB_lower"].iloc[-1]
        bb_upper = df["BB_upper"].iloc[-1]
        bb_pct = df["BB_pct"].iloc[-1]
        rsi = df["RSI_14"].iloc[-1] if "RSI_14" in df.columns and pd.notna(df["RSI_14"].iloc[-1]) else 50

        # BUY: Price near lower band + RSI confirms
        if bb_pct < 0.15 and rsi < 40:
            strength = min(1.0, (0.15 - bb_pct) * 5)
            confidence = 0.6
            reason = f"Price near lower BB | BB%B={bb_pct:.2f} | RSI={rsi:.1f}"
            if bb_pct < 0.05:
                confidence = 0.75
                reason = f"Price below lower BB | BB%B={bb_pct:.2f} | RSI={rsi:.1f}"
            return TradeSignal(self.name, symbol, "buy", strength, confidence, reason, self.indicators_used, price)

        # SELL: Price near upper band
        if bb_pct > 0.9:
            strength = min(1.0, (bb_pct - 0.9) * 10)
            confidence = 0.55
            reason = f"Price near upper BB | BB%B={bb_pct:.2f}"
            if bb_pct > 0.95:
                confidence = 0.7
                reason = f"Price above upper BB | BB%B={bb_pct:.2f}"
            return TradeSignal(self.name, symbol, "sell", strength, confidence, reason, self.indicators_used, price)

        return TradeSignal(self.name, symbol, "hold", 0, 0, f"BB%B={bb_pct:.2f} | Within bands", self.indicators_used)


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy Registry
# ═══════════════════════════════════════════════════════════════════════════════

def get_default_strategies() -> List[BaseStrategy]:
    """Return all default strategies."""
    return [
        EMACrossoverStrategy(fast_period=9, slow_period=21),
        RSIMeanReversionStrategy(oversold=30, overbought=70),
        MACDMomentumStrategy(fast=12, slow=26, signal=9),
        BollingerBreakoutStrategy(period=20, std=2.0),
    ]
