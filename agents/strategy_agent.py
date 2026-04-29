"""
MATIS Strategy Agent — Evaluates multiple strategies and produces consensus signals.

Manages 4 strategies, runs backtests to score them, and uses ensemble voting
to generate final trade signals.
"""

from typing import Dict, List, Optional
import pandas as pd

from agents.base_agent import BaseAgent
from agents.market_data_agent import MarketSnapshot
from core.strategies import (
    BaseStrategy, TradeSignal, get_default_strategies,
)
from core.backtester import Backtester, BacktestResult
from core.indicators import compute_all_indicators


class StrategyAgent(BaseAgent):
    """
    Evaluates multiple trading strategies and produces ensemble signals.
    """

    def __init__(self, strategies: List[BaseStrategy] = None):
        super().__init__("strategy")
        self.strategies = strategies or get_default_strategies()
        self.backtester = Backtester()
        self._backtest_results: Dict[str, Dict[str, BacktestResult]] = {}
        self._last_signals: Dict[str, Dict[str, TradeSignal]] = {}
        self._backtest_done = False

    async def execute(self, context: dict) -> Dict[str, TradeSignal]:
        """
        Evaluate all strategies for all symbols and return ensemble signals.

        Context should contain:
            snapshots: Dict[str, MarketSnapshot]
        """
        snapshots = context.get("snapshots", {})
        if not snapshots:
            return {}

        # Run initial backtest if we haven't yet
        if not self._backtest_done:
            await self._run_backtests(snapshots)

        # Evaluate each strategy for each symbol
        all_signals: Dict[str, Dict[str, TradeSignal]] = {}
        ensemble_signals: Dict[str, TradeSignal] = {}

        for symbol, snap in snapshots.items():
            if snap.ohlcv is None or snap.ohlcv.empty:
                continue

            symbol_signals = {}
            for strategy in self.strategies:
                signal = strategy.evaluate(snap.ohlcv, symbol)
                symbol_signals[strategy.name] = signal

            all_signals[symbol] = symbol_signals

            # Ensemble voting
            ensemble = self._ensemble_vote(symbol, symbol_signals)
            ensemble_signals[symbol] = ensemble

        self._last_signals = all_signals

        # Log strategy activity
        for symbol, signal in ensemble_signals.items():
            if signal.action != "hold":
                self.log.info(
                    "Ensemble signal: {} {} (strength={:.2f}, conf={:.2f}) — {}",
                    signal.action.upper(), symbol,
                    signal.strength, signal.confidence, signal.reason,
                )

        return ensemble_signals

    def _ensemble_vote(
        self, symbol: str, signals: Dict[str, TradeSignal]
    ) -> TradeSignal:
        """
        Combine signals from all strategies using weighted voting.
        Weight = strategy score (from backtest).
        """
        buy_score = 0.0
        sell_score = 0.0
        total_weight = 0.0
        buy_reasons = []
        sell_reasons = []
        buy_indicators = set()

        for strategy in self.strategies:
            sig = signals.get(strategy.name)
            if sig is None:
                continue

            weight = strategy.score / 100.0  # normalize to 0-1
            total_weight += weight

            if sig.action == "buy":
                buy_score += weight * sig.strength * sig.confidence
                buy_reasons.append(f"{strategy.name}: {sig.reason}")
                buy_indicators.update(sig.indicators_used)
            elif sig.action == "sell":
                sell_score += weight * sig.strength * sig.confidence
                sell_reasons.append(f"{strategy.name}: {sig.reason}")

        if total_weight == 0:
            return TradeSignal("ensemble", symbol, "hold", 0, 0, "No strategies evaluated")

        # Normalize
        buy_score /= total_weight
        sell_score /= total_weight

        # Threshold for action
        if buy_score > 0.15 and buy_score > sell_score:
            return TradeSignal(
                strategy_name="ensemble",
                symbol=symbol,
                action="buy",
                strength=min(1.0, buy_score),
                confidence=min(1.0, buy_score * 1.5),
                reason=" | ".join(buy_reasons),
                indicators_used=list(buy_indicators),
            )
        elif sell_score > 0.1 and sell_score > buy_score:
            return TradeSignal(
                strategy_name="ensemble",
                symbol=symbol,
                action="sell",
                strength=min(1.0, sell_score),
                confidence=min(1.0, sell_score * 1.5),
                reason=" | ".join(sell_reasons),
            )

        return TradeSignal("ensemble", symbol, "hold", 0, 0, "No consensus")

    async def _run_backtests(self, snapshots: Dict[str, MarketSnapshot]) -> None:
        """Run backtests for all strategies on available data."""
        self.log.info("Running initial backtests...")

        for symbol, snap in snapshots.items():
            if snap.ohlcv is None or len(snap.ohlcv) < 100:
                continue

            self._backtest_results[symbol] = {}
            for strategy in self.strategies:
                result = self.backtester.run(strategy, snap.ohlcv, symbol)
                self._backtest_results[symbol][strategy.name] = result
                strategy.score = result.score

        self._backtest_done = True
        self.log.info("Backtests complete for {} symbols", len(self._backtest_results))

    # ── Dashboard Data ───────────────────────────────────────────────────

    def get_strategies_info(self) -> List[dict]:
        """Get strategy info for the dashboard."""
        return [s.to_dict() for s in self.strategies]

    def get_last_signals(self) -> Dict[str, Dict[str, dict]]:
        """Get last signals per symbol per strategy for the dashboard."""
        result = {}
        for symbol, signals in self._last_signals.items():
            result[symbol] = {}
            for name, sig in signals.items():
                result[symbol][name] = sig.to_dict()
        return result

    def get_backtest_results(self) -> Dict[str, Dict[str, dict]]:
        """Get backtest results for the dashboard."""
        result = {}
        for symbol, results in self._backtest_results.items():
            result[symbol] = {}
            for name, bt in results.items():
                result[symbol][name] = bt.to_dict()
        return result
