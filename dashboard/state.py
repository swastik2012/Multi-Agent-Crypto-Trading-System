"""
MATIS Dashboard State — Thread-safe shared state between orchestrator and web dashboard.

The orchestrator pushes updates, the FastAPI endpoints read them.
"""

import time
import threading
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field


class DashboardState:
    """Singleton shared state for the dashboard."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._data_lock = threading.Lock()

        # System info
        self.trading_mode: str = "paper"
        self.iteration: int = 0
        self.start_time: float = time.time()
        self.last_update: float = 0
        self.loop_interval: int = 60

        # Market data
        self.market_data: Dict[str, dict] = {}

        # Portfolio
        self.portfolio: dict = {}

        # Strategies
        self.strategies: List[dict] = []
        self.strategy_signals: Dict[str, Dict[str, dict]] = {}
        self.backtest_results: Dict[str, Dict[str, dict]] = {}
        self.ensemble_signals: Dict[str, dict] = {}

        # Agent activity
        self.agent_activity: List[dict] = []
        self._max_activity = 100

        # Trade history
        self.trades: List[dict] = []

        # Risk
        self.risk_summary: dict = {}

        # Sentiment
        self.sentiment: Dict[str, dict] = {}
        self.news_feed: List[dict] = []
        self.news_sources: dict = {}

        # Learning
        self.learning: dict = {}

        # ML Model
        self.ml_model: dict = {}

        # WebSocket subscribers
        self._ws_connections: List = []

    def update(
        self,
        iteration: int = None,
        market_data: Dict = None,
        portfolio: dict = None,
        strategies: List[dict] = None,
        strategy_signals: Dict = None,
        backtest_results: Dict = None,
        ensemble_signals: Dict = None,
        risk_summary: dict = None,
        trades: List[dict] = None,
        sentiment: Dict = None,
        news_feed: List[dict] = None,
        news_sources: dict = None,
        learning: dict = None,
        ml_model: dict = None,
    ) -> None:
        """Update dashboard state (called by orchestrator)."""
        with self._data_lock:
            if iteration is not None:
                self.iteration = iteration
            if market_data is not None:
                self.market_data = market_data
            if portfolio is not None:
                self.portfolio = portfolio
            if strategies is not None:
                self.strategies = strategies
            if strategy_signals is not None:
                self.strategy_signals = strategy_signals
            if backtest_results is not None:
                self.backtest_results = backtest_results
            if ensemble_signals is not None:
                self.ensemble_signals = ensemble_signals
            if risk_summary is not None:
                self.risk_summary = risk_summary
            if trades is not None:
                self.trades = trades
            if sentiment is not None:
                self.sentiment = sentiment
            if news_feed is not None:
                self.news_feed = news_feed
            if news_sources is not None:
                self.news_sources = news_sources
            if learning is not None:
                self.learning = learning
            if ml_model is not None:
                self.ml_model = ml_model
            self.last_update = time.time()

    def add_activity(self, agent: str, action: str, details: str = "") -> None:
        """Add an agent activity entry."""
        with self._data_lock:
            entry = {
                "time": time.strftime("%H:%M:%S"),
                "timestamp": time.time(),
                "agent": agent,
                "action": action,
                "details": details,
            }
            self.agent_activity.insert(0, entry)
            if len(self.agent_activity) > self._max_activity:
                self.agent_activity = self.agent_activity[:self._max_activity]

    def get_full_state(self) -> dict:
        """Get complete state snapshot for WebSocket push."""
        with self._data_lock:
            uptime = time.time() - self.start_time
            return {
                "system": {
                    "mode": self.trading_mode,
                    "iteration": self.iteration,
                    "uptime_seconds": uptime,
                    "uptime_formatted": f"{int(uptime // 3600)}h {int((uptime % 3600) // 60)}m {int(uptime % 60)}s",
                    "last_update": self.last_update,
                    "loop_interval": self.loop_interval,
                },
                "market_data": self.market_data,
                "portfolio": self.portfolio,
                "strategies": self.strategies,
                "strategy_signals": self.strategy_signals,
                "backtest_results": self.backtest_results,
                "ensemble_signals": self.ensemble_signals,
                "risk_summary": self.risk_summary,
                "agent_activity": self.agent_activity[:50],
                "trades": self.trades[:50],
                "sentiment": self.sentiment,
                "news_feed": self.news_feed[:20],
                "news_sources": self.news_sources,
                "learning": self.learning,
                "ml_model": self.ml_model,
            }

    def register_ws(self, ws) -> None:
        self._ws_connections.append(ws)

    def unregister_ws(self, ws) -> None:
        if ws in self._ws_connections:
            self._ws_connections.remove(ws)

    @property
    def ws_connections(self) -> List:
        return list(self._ws_connections)
