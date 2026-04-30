"""
MATIS ML Strategy — XGBoost-powered meta-strategy for the ensemble.

Wraps the ML predictor as a BaseStrategy so it participates in ensemble voting
alongside the rule-based strategies.
"""

import pandas as pd
from typing import Dict, List, Optional

from core.strategies import BaseStrategy, TradeSignal
from core.ml_predictor import MLPredictor

from loguru import logger

log = logger.bind(name="ml_strategy")


class MLPredictionStrategy(BaseStrategy):
    """
    Machine Learning meta-strategy using XGBoost.

    - Trains on historical OHLCV + indicator data
    - Predicts next-candle direction (buy/sell/hold)
    - Participates in the ensemble alongside rule-based strategies
    - Auto-retrains every N iterations with fresh data
    """

    def __init__(self, model_dir: str = "db/models", retrain_interval: int = 50):
        super().__init__()
        self.predictor = MLPredictor(
            model_dir=model_dir,
            retrain_interval=retrain_interval,
        )
        self._last_predictions: Dict[str, dict] = {}

    @property
    def name(self) -> str:
        return "ML XGBoost"

    @property
    def description(self) -> str:
        return "Machine learning: XGBoost direction prediction on 15+ indicator features"

    @property
    def methodology(self) -> str:
        return (
            "**XGBoost ML Prediction Strategy**\n\n"
            "Uses a gradient-boosted decision tree model trained on live market data.\n\n"
            "**Feature Set (15+ inputs):**\n"
            "RSI, MACD, EMA ratios (9/21, 21/50), Bollinger %B,\n"
            "ATR, Stochastic K/D, ADX/DI+/DI-, Volume ratio,\n"
            "Price returns (1/3/5-candle), RSI momentum, MACD histogram delta\n\n"
            "**Training:**\n"
            "- Auto-trains on 200+ historical candles\n"
            "- Time-series split (no look-ahead bias)\n"
            "- Retrains every 50 iterations with fresh data\n"
            "- Labels: +1 if price rises >0.3%, -1 if falls >0.3%, 0 otherwise\n\n"
            "**Prediction:**\n"
            "- Outputs probability for buy/sell/hold\n"
            "- Only emits signal when confidence > 55%\n"
            "- Combines with rule-based strategies via ensemble voting\n\n"
            "**Best For:** Capturing non-linear patterns across indicator combinations"
        )

    @property
    def indicators_used(self) -> List[str]:
        return ["RSI", "MACD", "EMA_9", "EMA_21", "EMA_50", "BB_pct",
                "ADX", "STOCH_K", "VOL_ratio", "VWAP", "ATR"]

    @property
    def parameters(self) -> Dict:
        return {
            "model": "XGBoost",
            "n_estimators": 100,
            "max_depth": 4,
            "features": 15,
            "retrain_interval": self.predictor.retrain_interval,
        }

    def train_if_needed(self, df: pd.DataFrame, symbol: str, iteration: int) -> Optional[dict]:
        """
        Train or retrain the model if conditions are met.
        Should be called by the orchestrator each iteration.
        """
        needs_initial = symbol not in self.predictor._models
        needs_retrain = self.predictor.should_retrain(iteration)

        if needs_initial or needs_retrain:
            return self.predictor.train(df, symbol)
        return None

    def evaluate(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        """Evaluate using the ML model prediction."""
        if df is None or len(df) < 60:
            return TradeSignal(self.name, symbol, "hold", 0, 0,
                "Insufficient data for ML prediction")

        prediction = self.predictor.predict(df, symbol)

        if prediction is None:
            return TradeSignal(self.name, symbol, "hold", 0, 0,
                "ML model not yet trained — warming up", self.indicators_used)

        self._last_predictions[symbol] = prediction
        action = prediction["action"]
        confidence = prediction["confidence"]
        probs = prediction["probabilities"]

        if action == "hold":
            return TradeSignal(self.name, symbol, "hold", 0, 0,
                f"ML: No strong signal | P(buy)={probs.get('buy', 0):.0%} "
                f"P(sell)={probs.get('sell', 0):.0%}",
                self.indicators_used)

        # Map ML confidence to strategy strength
        strength = min(1.0, confidence)
        meta = self.predictor._metadata.get(symbol, {})
        accuracy = meta.get("accuracy", 0.5)

        # Scale confidence by model accuracy
        adjusted_confidence = min(1.0, confidence * accuracy / 0.5)

        price = df["close"].iloc[-1]
        reason = (
            f"ML predicts {action.upper()} ({confidence:.0%} conf) | "
            f"Model accuracy: {accuracy:.0%} | "
            f"P(buy)={probs.get('buy', 0):.0%} P(sell)={probs.get('sell', 0):.0%}"
        )

        return TradeSignal(
            self.name, symbol, action, strength, adjusted_confidence,
            reason, self.indicators_used, price
        )

    def get_model_info(self) -> dict:
        """Get ML model info for dashboard display."""
        info = self.predictor.get_model_info()
        info["last_predictions"] = self._last_predictions
        return info
