"""MATIS Master Orchestrator — The brain that coordinates all agents.

Implements the agentic loop with multi-strategy support,
sentiment analysis, self-learning, and real-time dashboard updates.
"""

import asyncio
import time
from typing import Dict, Optional
from datetime import datetime

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from agents.base_agent import BaseAgent
from agents.market_data_agent import MarketDataAgent, MarketSnapshot
from agents.strategy_agent import StrategyAgent
from agents.sentiment_agent import SentimentAgent
from agents.learning_agent import LearningAgent
from core.paper_trading import PaperTradingEngine
from core.portfolio import Portfolio
from core.risk_manager import RiskManager, RiskAssessment
from core.strategies import TradeSignal
from core.sentiment import NewsSentiment
from core.ml_strategy import MLPredictionStrategy
from data.storage import Storage
from config.settings import Settings
from dashboard.state import DashboardState

log = logger.bind(name="agent.orchestrator")
console = Console()


class MasterOrchestrator:
    """Coordinates all agents and executes the main trading loop."""

    def __init__(
        self,
        settings: Settings,
        market_agent: MarketDataAgent,
        strategy_agent: StrategyAgent,
        sentiment_agent: SentimentAgent,
        learning_agent: LearningAgent,
        paper_engine: PaperTradingEngine,
        portfolio: Portfolio,
        risk_manager: RiskManager,
        storage: Storage,
    ):
        self.settings = settings
        self.market_agent = market_agent
        self.strategy_agent = strategy_agent
        self.sentiment_agent = sentiment_agent
        self.learning_agent = learning_agent
        self.paper_engine = paper_engine
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self.storage = storage
        self.dash = DashboardState()

        self._running = False
        self._iteration = 0
        self._start_time = 0
        self._last_sentiments: Dict[str, NewsSentiment] = {}

        # Configure dashboard
        self.dash.trading_mode = settings.trading_mode
        self.dash.loop_interval = settings.loop_interval_seconds

    async def start(self) -> None:
        """Start the main trading loop."""
        self._running = True
        self._start_time = time.time()
        self.dash.start_time = self._start_time
        self._iteration = 0

        log.info("=" * 60)
        log.info("MATIS — Multi-Agent Trading Intelligence System")
        log.info("Mode: {} | Balance: ${:,.2f} | Pairs: {}",
            self.settings.trading_mode.upper(),
            self.portfolio.total_value,
            ", ".join(self.settings.pair_symbols))
        log.info("Loop interval: {}s | Max risk/trade: {:.0%}",
            self.settings.loop_interval_seconds,
            self.settings.max_risk_per_trade)
        log.info("Strategies: {}", ", ".join(s.name for s in self.strategy_agent.strategies))
        log.info("Dashboard: http://localhost:8000")
        log.info("=" * 60)

        self.dash.add_activity("system", "MATIS started",
            f"Mode: {self.settings.trading_mode} | Pairs: {', '.join(self.settings.pair_symbols)}")

        try:
            while self._running:
                await self._run_iteration()
                if self._running:
                    await asyncio.sleep(self.settings.loop_interval_seconds)
        except asyncio.CancelledError:
            log.info("Trading loop cancelled")
        finally:
            await self._shutdown()

    async def stop(self) -> None:
        self._running = False
        log.info("Stop signal received...")

    async def _run_iteration(self) -> None:
        """Execute one complete iteration of the agentic loop."""
        self._iteration += 1
        iter_start = time.time()

        log.info("─── Iteration {} ───", self._iteration)
        self.dash.add_activity("orchestrator", f"Iteration {self._iteration} started")

        try:
            # ── Step 1: Fetch Market Data ────────────────────────────────
            snapshots = await self.market_agent.safe_execute({})
            if not snapshots:
                log.warning("No market data available, skipping iteration")
                self.dash.add_activity("market_data", "No data available", "Skipping iteration")
                return

            self.dash.add_activity("market_data", f"Fetched data for {len(snapshots)} symbols")

            # ── Step 2: Update position prices ───────────────────────────
            for symbol, snap in snapshots.items():
                self.portfolio.update_position_price(symbol, snap.current_price)

            # ── Step 3: Check stop-loss / take-profit ────────────────────
            await self._check_exit_conditions(snapshots)

            # ── Step 4: Sentiment analysis ────────────────────────────────
            sentiments = await self.sentiment_agent.safe_execute({})
            if sentiments:
                self._last_sentiments = sentiments
                self.dash.add_activity("sentiment",
                    f"Analyzed {sum(s.news_count for s in sentiments.values())} news items")
                for symbol, sent in sentiments.items():
                    if sent.label != "neutral":
                        emoji = "🟢" if sent.label == "bullish" else "🔴"
                        self.dash.add_activity("sentiment",
                            f"{emoji} {symbol}: {sent.label} ({sent.overall_score:+.2f})",
                            f"{sent.positive_count}↑ {sent.negative_count}↓ from {sent.news_count} articles")

            # ── Step 4b: ML model training (auto-retrain) ────────────────
            ml_strategy = None
            for strat in self.strategy_agent.strategies:
                if isinstance(strat, MLPredictionStrategy):
                    ml_strategy = strat
                    break
            if ml_strategy:
                for symbol, snap in snapshots.items():
                    if snap.ohlcv is not None and len(snap.ohlcv) > 60:
                        metrics = ml_strategy.train_if_needed(
                            snap.ohlcv, symbol, self._iteration)
                        if metrics:
                            self.dash.add_activity("ml",
                                f"🤖 ML model trained for {symbol}",
                                f"Accuracy: {metrics['accuracy']:.1%} on {metrics['total_samples']} samples")

            # ── Step 5: Strategy evaluation ──────────────────────────────
            ensemble_signals = await self.strategy_agent.safe_execute({"snapshots": snapshots})
            if ensemble_signals:
                self.dash.add_activity("strategy", f"Evaluated {len(self.strategy_agent.strategies)} strategies")

                # Modify signals based on sentiment
                if sentiments:
                    self._apply_sentiment_modifier(ensemble_signals, sentiments)

                for symbol, sig in ensemble_signals.items():
                    if sig.action != "hold":
                        self.dash.add_activity("strategy",
                            f"Signal: {sig.action.upper()} {symbol}",
                            sig.reason[:80])

            # ── Step 6: Risk assessment + execution ──────────────────────
            if ensemble_signals:
                for symbol, signal in ensemble_signals.items():
                    if signal.action != "hold":
                        await self._process_signal(symbol, signal, snapshots[symbol])

            # ── Step 7: Record portfolio state ───────────────────────────
            snapshot = self.portfolio.record_equity()
            await self.storage.store_portfolio_snapshot(snapshot)

            # ── Step 7b: Learning agent ──────────────────────────────────
            learning_result = await self.learning_agent.safe_execute({
                "iteration": self._iteration,
                "strategies": self.strategy_agent.strategies,
                "trade_history": self.portfolio._trade_history,
                "market_data": {
                    sym: {
                        "price": snap.current_price,
                        "indicators": snap.indicators,
                    } for sym, snap in snapshots.items()
                },
            })
            if learning_result:
                self.dash.add_activity("learning",
                    f"Learning cycle complete — {self.learning_agent._total_trades_analyzed} trades analyzed")
                regime = self.learning_agent._regime
                self.dash.add_activity("learning",
                    f"Market regime: {regime.label} (confidence: {regime.confidence:.0%})")

            # ── Step 8: Push to dashboard ────────────────────────────────
            self._update_dashboard_state(snapshots, ensemble_signals)

            # ── Step 9: Display terminal dashboard ───────────────────────
            self._display_dashboard(snapshots)

            elapsed = time.time() - iter_start
            log.info("Iteration {} completed in {:.1f}s", self._iteration, elapsed)
            self.dash.add_activity("orchestrator", f"Iteration {self._iteration} completed", f"{elapsed:.1f}s")

        except Exception as e:
            log.error("Iteration {} failed: {}", self._iteration, e)
            self.dash.add_activity("orchestrator", f"Iteration {self._iteration} FAILED", str(e))

    def _apply_sentiment_modifier(
        self, signals: Dict[str, TradeSignal],
        sentiments: Dict[str, NewsSentiment],
    ) -> None:
        """Modify strategy signals based on sentiment analysis."""
        for symbol, sig in signals.items():
            sent = sentiments.get(symbol)
            if not sent or sent.news_count == 0:
                continue

            # Boost buy signals if sentiment is bullish
            if sig.action == "buy" and sent.label == "bullish":
                sig.strength = min(1.0, sig.strength * (1 + sent.overall_score * 0.3))
                sig.confidence = min(1.0, sig.confidence + 0.1)
                sig.reason += f" | Sentiment: {sent.label} ({sent.overall_score:+.2f})"

            # Boost sell signals if sentiment is bearish
            elif sig.action == "sell" and sent.label == "bearish":
                sig.strength = min(1.0, sig.strength * (1 + abs(sent.overall_score) * 0.3))
                sig.reason += f" | Sentiment: {sent.label} ({sent.overall_score:+.2f})"

            # Dampen buy signals if sentiment is bearish
            elif sig.action == "buy" and sent.label == "bearish":
                sig.strength *= 0.7
                sig.confidence *= 0.8
                sig.reason += f" | ⚠️ Bearish sentiment ({sent.overall_score:+.2f})"

    def _update_dashboard_state(
        self, snapshots: Dict[str, MarketSnapshot],
        ensemble_signals: Dict[str, TradeSignal] = None,
    ) -> None:
        """Push current state to the dashboard."""
        market_data = {}
        for symbol, snap in snapshots.items():
            signal_action = "hold"
            if symbol in self.portfolio.positions:
                signal_action = "long"
            elif ensemble_signals and symbol in ensemble_signals:
                signal_action = ensemble_signals[symbol].action

            # Add sentiment to market data
            sent = self._last_sentiments.get(symbol)
            sentiment_data = sent.to_dict() if sent else None

            market_data[symbol] = {
                "price": snap.current_price,
                "change_24h": snap.stats_24h.get("price_change_pct", 0) if snap.stats_24h else 0,
                "volume": snap.stats_24h.get("volume", 0) if snap.stats_24h else 0,
                "indicators": snap.indicators,
                "signal": signal_action,
                "sentiment": sentiment_data,
            }

        ensemble_dict = {}
        if ensemble_signals:
            for symbol, sig in ensemble_signals.items():
                ensemble_dict[symbol] = sig.to_dict()

        trades = []
        try:
            trades = [
                {"symbol": t["symbol"], "side": t.get("side", ""),
                 "price": t.get("exit_price", 0), "pnl": t.get("pnl"),
                 "strategy": "ensemble", "created_at": ""}
                for t in self.portfolio._trade_history[-50:]
            ]
        except Exception:
            pass

        # Get ML model info if available
        ml_info = {}
        for strat in self.strategy_agent.strategies:
            if isinstance(strat, MLPredictionStrategy):
                ml_info = strat.get_model_info()
                break

        self.dash.update(
            iteration=self._iteration,
            market_data=market_data,
            portfolio=self.portfolio.get_snapshot(),
            strategies=self.strategy_agent.get_strategies_info(),
            strategy_signals=self.strategy_agent.get_last_signals(),
            backtest_results=self.strategy_agent.get_backtest_results(),
            ensemble_signals=ensemble_dict,
            risk_summary=self.risk_manager.get_risk_summary(self.portfolio.total_value),
            trades=trades,
            sentiment=self.sentiment_agent.get_sentiments(),
            news_feed=self.sentiment_agent.get_news_feed(),
            news_sources=self.sentiment_agent.get_sources_info(),
            learning=self.learning_agent.get_learning_data(),
            ml_model=ml_info,
        )

    # ── Trade Processing ─────────────────────────────────────────────────

    async def _process_signal(
        self, symbol: str, signal: TradeSignal, snapshot: MarketSnapshot
    ) -> None:
        """Process a trade signal through risk management and execution."""
        price = snapshot.current_price
        indicators = snapshot.indicators

        if signal.action == "buy":
            if symbol in self.portfolio.positions:
                return

            self.risk_manager.set_open_positions(self.portfolio.open_position_count)
            atr = indicators.get("ATR")
            assessment = self.risk_manager.assess_trade(
                symbol=symbol, side="buy", current_price=price,
                portfolio_value=self.portfolio.total_value, atr=atr,
            )

            if not assessment.approved:
                log.info("Trade rejected for {}: {}", symbol, assessment.reason)
                self.dash.add_activity("risk", f"Rejected {symbol}", assessment.reason)
                await self.storage.log_agent_action("orchestrator", "trade_rejected", {
                    "symbol": symbol, "reason": assessment.reason})
                return

            order = self.paper_engine.execute_market_order(
                symbol=symbol, side="buy",
                quantity=assessment.position_size,
                current_price=price,
                stop_loss=assessment.stop_loss,
                take_profit=assessment.take_profit,
                strategy=signal.strategy_name,
                reason=signal.reason,
            )

            success = self.portfolio.open_position(
                symbol=symbol, quantity=order.quantity,
                price=order.filled_price, fee=order.fee,
                stop_loss=assessment.stop_loss,
                take_profit=assessment.take_profit,
                trade_id=order.trade_id,
            )

            if success:
                self.risk_manager.record_trade_time(symbol)
                await self.storage.store_trade(self.paper_engine.to_trade_dict(order))
                self.dash.add_activity("trading",
                    f"BUY {symbol} @ ${price:,.2f}",
                    f"Qty: {order.quantity:.6f} | Strategy: {signal.strategy_name}")
                await self.storage.log_agent_action("orchestrator", "buy_executed", {
                    "symbol": symbol, "price": price, "quantity": order.quantity})

        elif signal.action == "sell":
            await self._close_position(symbol, price, signal.reason)

    async def _check_exit_conditions(
        self, snapshots: Dict[str, MarketSnapshot]
    ) -> None:
        positions_to_close = []
        for symbol, pos in list(self.portfolio.positions.items()):
            if symbol not in snapshots:
                continue
            current_price = snapshots[symbol].current_price
            result = self.risk_manager.check_stop_loss_take_profit(
                symbol=symbol, side=pos.side,
                entry_price=pos.entry_price,
                current_price=current_price,
                stop_loss=pos.stop_loss,
                take_profit=pos.take_profit,
            )
            if result:
                positions_to_close.append((symbol, current_price, result))

        for symbol, price, reason in positions_to_close:
            await self._close_position(symbol, price, reason)

    async def _close_position(self, symbol: str, price: float, reason: str) -> None:
        if symbol not in self.portfolio.positions:
            return

        pos = self.portfolio.positions[symbol]
        order = self.paper_engine.execute_market_order(
            symbol=symbol, side="sell",
            quantity=pos.quantity,
            current_price=price,
            strategy="ensemble",
            reason=reason,
            entry_trade_id=pos.entry_trade_id,
        )

        result = self.portfolio.close_position(symbol, order.filled_price, order.fee, reason)
        if result:
            self.risk_manager.update_daily_pnl(result["pnl"])
            self.risk_manager.record_trade_time(symbol)

            trade_dict = self.paper_engine.to_trade_dict(order)
            trade_dict["pnl"] = result["pnl"]
            trade_dict["pnl_pct"] = result["pnl_pct"]
            await self.storage.store_trade(trade_dict)

            pnl_emoji = "🟢" if result["pnl"] >= 0 else "🔴"
            self.dash.add_activity("trading",
                f"{pnl_emoji} SELL {symbol} @ ${price:,.2f}",
                f"PnL: ${result['pnl']:+.2f} ({result['pnl_pct']:+.2f}%) | Reason: {reason}")

    # ── Terminal Dashboard ───────────────────────────────────────────────

    def _display_dashboard(self, snapshots: Dict[str, MarketSnapshot]) -> None:
        console.clear()

        uptime = time.time() - self._start_time
        uptime_str = f"{int(uptime // 3600)}h {int((uptime % 3600) // 60)}m {int(uptime % 60)}s"
        header = Text()
        header.append("⚡ MATIS ", style="bold cyan")
        header.append("Multi-Agent Trading Intelligence System", style="dim")
        header.append(f"  |  Iter: {self._iteration}", style="yellow")
        header.append(f"  |  Uptime: {uptime_str}", style="green")
        header.append(f"  |  Mode: {self.settings.trading_mode.upper()}", style="bold magenta")
        header.append(f"  |  Dashboard: http://localhost:8000", style="dim cyan")
        console.print(Panel(header, border_style="cyan"))

        # Market Data
        market_table = Table(title="📊 Market Data", border_style="blue", show_lines=True)
        market_table.add_column("Symbol", style="bold white", width=10)
        market_table.add_column("Price", style="cyan", justify="right", width=14)
        market_table.add_column("24h %", justify="right", width=10)
        market_table.add_column("RSI", justify="right", width=8)
        market_table.add_column("MACD", justify="right", width=12)
        market_table.add_column("EMA", justify="right", width=6)
        market_table.add_column("Signal", width=10)

        for symbol, snap in snapshots.items():
            ind = snap.indicators
            price = f"${snap.current_price:,.2f}"
            change_24h = ""
            if snap.stats_24h:
                pct = snap.stats_24h.get("price_change_pct", 0)
                color = "green" if pct >= 0 else "red"
                change_24h = f"[{color}]{pct:+.2f}%[/{color}]"

            rsi_val = ind.get("RSI", 0)
            rsi_color = "green" if 30 < rsi_val < 70 else ("red" if rsi_val > 70 else "yellow")
            rsi = f"[{rsi_color}]{rsi_val:.1f}[/{rsi_color}]"

            macd_val = ind.get("MACD", 0)
            macd_color = "green" if macd_val > 0 else "red"
            macd = f"[{macd_color}]{macd_val:.4f}[/{macd_color}]"

            ema9 = ind.get("EMA_9", 0)
            ema21 = ind.get("EMA_21", 0)
            ema_color = "green" if ema9 > ema21 else "red"
            ema_str = f"[{ema_color}]{'▲' if ema9 > ema21 else '▼'}[/{ema_color}]"

            signal = "[dim]HOLD[/dim]"
            if symbol in self.portfolio.positions:
                pos = self.portfolio.positions[symbol]
                pnl_color = "green" if pos.unrealized_pnl >= 0 else "red"
                signal = f"[{pnl_color}]LONG[/{pnl_color}]"

            market_table.add_row(symbol, price, change_24h, rsi, macd, ema_str, signal)
        console.print(market_table)

        # Portfolio summary
        portfolio = self.portfolio.get_snapshot()
        pnl_color = "green" if portfolio["total_pnl"] >= 0 else "red"
        port_text = Text()
        port_text.append("💰 Portfolio: ", style="bold")
        port_text.append(f"${portfolio['total_value']:,.2f}", style="cyan")
        port_text.append(f"  |  P&L: ", style="dim")
        port_text.append(f"${portfolio['total_pnl']:+,.2f} ({portfolio['total_pnl_pct']:+.2f}%)", style=pnl_color)
        port_text.append(f"  |  Positions: {portfolio['open_positions']}/{self.settings.max_open_positions}", style="yellow")
        console.print(port_text)

        risk = self.risk_manager.get_risk_summary(self.portfolio.total_value)
        risk_text = Text()
        risk_text.append("🛡️  Risk: ", style="bold")
        risk_text.append(f"Daily P&L: ${risk['daily_pnl']:+.2f}", style="cyan")
        risk_text.append(f"  |  Limit: ${risk['daily_loss_limit']:.2f}", style="dim")
        console.print(risk_text)

        # Sentiment summary
        if self._last_sentiments:
            sent_text = Text()
            sent_text.append("📰 Sentiment: ", style="bold")
            for sym, sent in self._last_sentiments.items():
                color = "green" if sent.label == "bullish" else ("red" if sent.label == "bearish" else "dim")
                sent_text.append(f"{sym.replace('USDT','')}: ", style="dim")
                sent_text.append(f"{sent.label} ({sent.overall_score:+.2f})", style=color)
                sent_text.append("  ", style="dim")
            console.print(sent_text)

        # Learning / Regime
        regime = self.learning_agent._regime
        if regime.label != "unknown":
            learn_text = Text()
            learn_text.append("🧠 Learning: ", style="bold")
            regime_color = {
                "trending_up": "green", "trending_down": "red",
                "ranging": "yellow", "volatile": "magenta",
            }.get(regime.label, "dim")
            learn_text.append(f"Regime: {regime.label}", style=regime_color)
            learn_text.append(f"  |  Trades analyzed: {self.learning_agent._total_trades_analyzed}", style="dim")
            console.print(learn_text)

        console.print(
            f"\n[dim]Dashboard: http://localhost:8000 | Next in {self.settings.loop_interval_seconds}s | Ctrl+C to stop[/dim]"
        )

    async def _shutdown(self) -> None:
        log.info("Shutting down orchestrator...")
        snapshot = self.portfolio.record_equity()
        await self.storage.store_portfolio_snapshot(snapshot)

        perf = self.portfolio.get_performance_metrics()
        log.info("=" * 60)
        log.info("FINAL SUMMARY")
        log.info("Total Value: ${:,.2f} | P&L: ${:+,.2f} ({:+.2f}%)",
            self.portfolio.total_value, self.portfolio.total_pnl, self.portfolio.total_pnl_pct)
        log.info("Trades: {} | Win Rate: {:.1f}% | Profit Factor: {:.2f}",
            perf["total_trades"], perf["win_rate"], perf["profit_factor"])
        log.info("=" * 60)

        self.dash.add_activity("system", "MATIS shutdown",
            f"Final value: ${self.portfolio.total_value:,.2f}")

        # Save learning state
        self.learning_agent._save_state()

        await self.market_agent.shutdown()
        await self.sentiment_agent.shutdown()
        log.info("Orchestrator shutdown complete")
