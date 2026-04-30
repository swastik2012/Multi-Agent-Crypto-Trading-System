"""
MATIS ML Predictor — Self-training XGBoost model for crypto price direction.

Trains on historical OHLCV + indicator data to predict next-candle direction.
Auto-retrains periodically with fresh market data.
Operates as a meta-strategy in the ensemble.
"""

import os
import time
import json
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from pathlib import Path

from loguru import logger

log = logger.bind(name="ml_predictor")

# Feature columns used by the model
FEATURE_COLS = [
    "RSI_14", "MACD", "MACD_signal", "MACD_histogram",
    "EMA_9", "EMA_21", "EMA_50",
    "BB_pct", "BB_bandwidth",
    "ATR_14", "STOCH_K", "STOCH_D",
    "ADX", "DI_plus", "DI_minus",
    "VOL_ratio",
    # Derived features (computed at runtime)
    "ema_9_21_ratio", "ema_21_50_ratio",
    "price_to_vwap", "rsi_momentum",
    "macd_hist_delta", "vol_trend",
    "returns_1", "returns_3", "returns_5",
]


class MLPredictor:
    """
    Self-training XGBoost model for crypto direction prediction.

    Features:
    - Trains on 200+ candles of historical indicator data
    - Predicts: BUY (+1), SELL (-1), or HOLD (0)
    - Auto-retrains every N iterations with fresh data
    - Persists model + metadata to disk
    """

    def __init__(
        self,
        model_dir: str = "db/models",
        retrain_interval: int = 50,  # Retrain every N iterations
        min_training_samples: int = 100,
        prediction_threshold: float = 0.55,  # Min confidence to emit signal
    ):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.retrain_interval = retrain_interval
        self.min_training_samples = min_training_samples
        self.prediction_threshold = prediction_threshold

        self._models: Dict[str, object] = {}  # symbol -> trained model
        self._scalers: Dict[str, object] = {}  # symbol -> feature scaler
        self._metadata: Dict[str, dict] = {}   # symbol -> training meta
        self._iteration = 0
        self._ready = False

        # Try to load existing models
        self._load_models()

    def _load_models(self):
        """Load previously saved models from disk."""
        try:
            import joblib
        except ImportError:
            log.warning("joblib not installed — ML models will train from scratch")
            return

        meta_path = self.model_dir / "ml_metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    self._metadata = json.load(f)
            except Exception:
                self._metadata = {}

        for symbol in list(self._metadata.keys()):
            model_path = self.model_dir / f"model_{symbol}.joblib"
            scaler_path = self.model_dir / f"scaler_{symbol}.joblib"
            if model_path.exists() and scaler_path.exists():
                try:
                    self._models[symbol] = joblib.load(model_path)
                    self._scalers[symbol] = joblib.load(scaler_path)
                    self._ready = True
                    log.info("Loaded ML model for {} (accuracy: {:.1f}%)",
                             symbol, self._metadata[symbol].get("accuracy", 0) * 100)
                except Exception as e:
                    log.warning("Failed to load model for {}: {}", symbol, e)

    def _save_models(self):
        """Persist models, scalers, and metadata to disk."""
        try:
            import joblib
        except ImportError:
            return

        for symbol in self._models:
            model_path = self.model_dir / f"model_{symbol}.joblib"
            scaler_path = self.model_dir / f"scaler_{symbol}.joblib"
            joblib.dump(self._models[symbol], model_path)
            joblib.dump(self._scalers[symbol], scaler_path)

        meta_path = self.model_dir / "ml_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(self._metadata, f, indent=2)

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer ML features from raw OHLCV + indicator DataFrame.
        Returns a new DataFrame with feature columns only.
        """
        feat = pd.DataFrame(index=df.index)

        # Raw indicator features
        for col in ["RSI_14", "MACD", "MACD_signal", "MACD_histogram",
                     "EMA_9", "EMA_21", "EMA_50",
                     "BB_pct", "BB_bandwidth", "ATR_14",
                     "STOCH_K", "STOCH_D",
                     "ADX", "DI_plus", "DI_minus", "VOL_ratio"]:
            if col in df.columns:
                feat[col] = df[col]
            else:
                feat[col] = 0

        # Derived ratio features (relative, not absolute)
        price = df["close"]
        feat["ema_9_21_ratio"] = df.get("EMA_9", price) / df.get("EMA_21", price).replace(0, 1)
        feat["ema_21_50_ratio"] = df.get("EMA_21", price) / df.get("EMA_50", price).replace(0, 1)

        vwap = df.get("VWAP", price)
        feat["price_to_vwap"] = price / vwap.replace(0, 1)

        # Momentum features
        rsi = feat["RSI_14"]
        feat["rsi_momentum"] = rsi - rsi.shift(3)

        hist = feat["MACD_histogram"]
        feat["macd_hist_delta"] = hist - hist.shift(1)

        vol = feat["VOL_ratio"]
        feat["vol_trend"] = vol - vol.rolling(5).mean()

        # Price returns
        feat["returns_1"] = price.pct_change(1)
        feat["returns_3"] = price.pct_change(3)
        feat["returns_5"] = price.pct_change(5)

        return feat

    def _create_labels(self, df: pd.DataFrame, horizon: int = 3,
                       threshold: float = 0.003) -> pd.Series:
        """
        Create labels for training: +1 (buy), -1 (sell), 0 (hold).

        Looks forward `horizon` candles and classifies:
        - +1 if price rises > threshold%
        - -1 if price falls > threshold%
        - 0 otherwise (flat / hold)
        """
        future_return = df["close"].shift(-horizon) / df["close"] - 1
        labels = pd.Series(0, index=df.index)
        labels[future_return > threshold] = 1
        labels[future_return < -threshold] = -1
        return labels

    def train(self, df: pd.DataFrame, symbol: str) -> Optional[dict]:
        """
        Train or retrain the model for a given symbol.

        Args:
            df: Historical OHLCV DataFrame with indicators already computed
            symbol: Trading pair (e.g., "BTCUSDT")

        Returns:
            Training metrics dict, or None if training failed.
        """
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import TimeSeriesSplit
            from sklearn.metrics import accuracy_score, classification_report
            import xgboost as xgb
        except ImportError as e:
            log.error("ML dependencies not installed: {}", e)
            return None

        if df is None or len(df) < self.min_training_samples:
            log.warning("Not enough data for {} ({} rows, need {})",
                       symbol, len(df) if df is not None else 0, self.min_training_samples)
            return None

        log.info("Training ML model for {} on {} candles...", symbol, len(df))

        # Engineer features and labels
        features = self._engineer_features(df)
        labels = self._create_labels(df)

        # Drop rows with NaN
        valid_mask = features.notna().all(axis=1) & labels.notna()
        features = features[valid_mask]
        labels = labels[valid_mask]

        if len(features) < self.min_training_samples:
            log.warning("After cleaning, only {} samples for {} (need {})",
                       len(features), symbol, self.min_training_samples)
            return None

        # Time series split (no look-ahead bias)
        X = features.values
        y = labels.values

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Use last 20% as test set (time-ordered)
        split_idx = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Train XGBoost
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        )

        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Feature importance
        importance = dict(zip(features.columns, model.feature_importances_))
        top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]

        metrics = {
            "symbol": symbol,
            "accuracy": float(accuracy),
            "train_samples": int(split_idx),
            "test_samples": int(len(X_test)),
            "total_samples": int(len(X_scaled)),
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "top_features": {k: float(v) for k, v in top_features},
            "class_distribution": {
                "buy": int((y == 1).sum()),
                "sell": int((y == -1).sum()),
                "hold": int((y == 0).sum()),
            },
        }

        # Store
        self._models[symbol] = model
        self._scalers[symbol] = scaler
        self._metadata[symbol] = metrics
        self._ready = True

        log.info("ML model trained for {} | Accuracy: {:.1f}% | Samples: {} | Top: {}",
                 symbol, accuracy * 100, len(X_scaled),
                 ", ".join(f"{k}={v:.3f}" for k, v in top_features[:3]))

        return metrics

    def predict(self, df: pd.DataFrame, symbol: str) -> Optional[dict]:
        """
        Predict direction for the current candle.

        Returns:
            {
                "action": "buy"|"sell"|"hold",
                "confidence": float 0-1,
                "probabilities": {"buy": float, "sell": float, "hold": float},
            }
        """
        if symbol not in self._models or symbol not in self._scalers:
            return None

        try:
            features = self._engineer_features(df)
            latest = features.iloc[[-1]]

            if latest.isna().any().any():
                return None

            X = self._scalers[symbol].transform(latest.values)
            model = self._models[symbol]

            proba = model.predict_proba(X)[0]
            classes = model.classes_

            # Map probabilities to actions
            prob_map = {}
            for cls, prob in zip(classes, proba):
                if cls == 1:
                    prob_map["buy"] = float(prob)
                elif cls == -1:
                    prob_map["sell"] = float(prob)
                else:
                    prob_map["hold"] = float(prob)

            # Determine action
            max_action = max(prob_map, key=prob_map.get)
            max_prob = prob_map[max_action]

            if max_prob < self.prediction_threshold:
                action = "hold"
                confidence = prob_map.get("hold", 0)
            else:
                action = max_action
                confidence = max_prob

            return {
                "action": action,
                "confidence": confidence,
                "probabilities": prob_map,
            }

        except Exception as e:
            log.debug("ML prediction failed for {}: {}", symbol, e)
            return None

    def should_retrain(self, iteration: int) -> bool:
        """Check if model should retrain this iteration."""
        return iteration > 0 and iteration % self.retrain_interval == 0

    def get_model_info(self) -> dict:
        """Get model status info for the dashboard."""
        info = {
            "ready": self._ready,
            "models": {},
        }

        for symbol, meta in self._metadata.items():
            info["models"][symbol] = {
                "accuracy": meta.get("accuracy", 0),
                "trained_at": meta.get("trained_at", ""),
                "samples": meta.get("total_samples", 0),
                "top_features": meta.get("top_features", {}),
                "class_distribution": meta.get("class_distribution", {}),
            }

        return info
