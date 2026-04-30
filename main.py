#!/usr/bin/env python3
"""
MATIS — Multi-Agent Trading Intelligence System

Entry point: starts the trading loop + web dashboard concurrently.

Usage:
    ./venv/bin/python main.py              # Start trading + dashboard
    ./venv/bin/python main.py --status     # Show portfolio status
    ./venv/bin/python main.py --interval 30  # Override loop interval
    ./venv/bin/python main.py --no-dashboard # Disable web dashboard
"""

import sys
import os
import signal
import asyncio
import argparse
import threading
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import settings, LOGS_DIR
from utils.logger import setup_logging
from exchange.binance_client import BinanceClient
from data.storage import Storage
from agents.market_data_agent import MarketDataAgent
from agents.strategy_agent import StrategyAgent
from agents.sentiment_agent import SentimentAgent
from agents.learning_agent import LearningAgent
from agents.orchestrator import MasterOrchestrator
from core.ml_strategy import MLPredictionStrategy
from core.paper_trading import PaperTradingEngine
from core.portfolio import Portfolio
from core.risk_manager import RiskManager
from core.strategies import get_default_strategies
from loguru import logger


def start_dashboard_server(port: int) -> None:
    """Start the FastAPI dashboard in a background thread."""
    import uvicorn
    from dashboard.app import app

    config = uvicorn.Config(
        app, host="0.0.0.0", port=port,
        log_level="warning",  # Suppress uvicorn logs
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.run()


async def run_trading(args) -> None:
    """Initialize all components and start the trading loop."""
    setup_logging(LOGS_DIR, settings.log_level)
    log = logger.bind(name="main")

    log.info("Starting MATIS v0.5.0 — Phase 5: Fresh News + 8 Strategies + ML XGBoost")

    # Override settings from args
    if args.interval:
        settings.loop_interval_seconds = args.interval

    port = args.port or 8000

    # Start dashboard server in background thread
    if not args.no_dashboard:
        dash_thread = threading.Thread(
            target=start_dashboard_server,
            args=(port,),
            daemon=True,
        )
        dash_thread.start()
        log.info("📊 Dashboard started at http://localhost:{}", port)

    # Initialize storage
    storage = Storage(settings.db_path)
    await storage.initialize()

    # Initialize exchange client
    binance = BinanceClient(settings.binance_base_url)

    # Initialize market data agent
    market_agent = MarketDataAgent(
        binance_client=binance,
        storage=storage,
        symbols=settings.pair_symbols,
        interval=settings.ohlcv_interval,
        limit=settings.ohlcv_limit,
    )
    await market_agent.initialize()

    # Initialize strategy agent
    strategies = get_default_strategies()
    # Add ML meta-strategy
    ml_strategy = MLPredictionStrategy(
        model_dir=str(settings.db_path.parent / "models"),
        retrain_interval=50,
    )
    strategies.append(ml_strategy)
    strategy_agent = StrategyAgent(strategies=strategies)
    await strategy_agent.initialize()

    # Initialize sentiment agent
    sentiment_agent = SentimentAgent(
        symbols=settings.pair_symbols,
        cryptopanic_key=os.environ.get("CRYPTOPANIC_API_KEY", ""),
    )
    await sentiment_agent.initialize()

    # Initialize trading components
    paper_engine = PaperTradingEngine(
        slippage_pct=settings.slippage_pct,
        fee_pct=settings.trading_fee_pct,
    )

    portfolio = Portfolio(initial_balance=settings.initial_balance)

    risk_manager = RiskManager(
        max_risk_per_trade=settings.max_risk_per_trade,
        daily_loss_limit=settings.daily_loss_limit,
        max_open_positions=settings.max_open_positions,
        default_stop_loss_pct=settings.default_stop_loss_pct,
        default_take_profit_pct=settings.default_take_profit_pct,
        trade_cooldown_seconds=settings.trade_cooldown_seconds,
    )

    # Initialize learning agent
    learning_agent = LearningAgent(
        strategies=strategies,
        storage=storage,
        state_file=str(settings.db_path.parent / "learning_state.json"),
    )
    await learning_agent.initialize()

    # Initialize orchestrator
    orchestrator = MasterOrchestrator(
        settings=settings,
        market_agent=market_agent,
        strategy_agent=strategy_agent,
        sentiment_agent=sentiment_agent,
        learning_agent=learning_agent,
        paper_engine=paper_engine,
        portfolio=portfolio,
        risk_manager=risk_manager,
        storage=storage,
    )

    # Handle graceful shutdown
    loop = asyncio.get_event_loop()

    def signal_handler():
        log.info("Received shutdown signal...")
        asyncio.ensure_future(orchestrator.stop())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    # Start the trading loop
    try:
        await orchestrator.start()
    finally:
        await storage.close()
        await binance.close()
        log.info("MATIS shutdown complete. Goodbye! 👋")


async def show_status() -> None:
    """Show current portfolio status from database."""
    setup_logging(LOGS_DIR, "WARNING")

    storage = Storage(settings.db_path)
    await storage.initialize()

    from rich.console import Console
    from rich.table import Table
    console = Console()

    trades = await storage.get_trades(limit=20)
    if trades:
        table = Table(title="📜 Recent Trades", border_style="blue")
        table.add_column("Time", width=19)
        table.add_column("Symbol", width=10)
        table.add_column("Side", width=6)
        table.add_column("Qty", justify="right", width=12)
        table.add_column("Price", justify="right", width=12)
        table.add_column("P&L", justify="right", width=14)
        table.add_column("Strategy", width=14)

        for t in trades[:20]:
            pnl = t.get("pnl")
            pnl_str = ""
            if pnl is not None:
                color = "green" if pnl >= 0 else "red"
                pnl_str = f"[{color}]${pnl:+,.2f}[/{color}]"
            table.add_row(
                str(t.get("created_at", ""))[:19],
                t["symbol"], t["side"].upper(),
                f"{t['quantity']:.6f}", f"${t['price']:,.2f}",
                pnl_str, t.get("strategy", ""),
            )
        console.print(table)
    else:
        console.print("[dim]No trades recorded yet.[/dim]")

    history = await storage.get_portfolio_history(limit=5)
    if history:
        table = Table(title="📊 Portfolio History", border_style="green")
        table.add_column("Time", width=19)
        table.add_column("Total Value", justify="right", width=14)
        table.add_column("Cash", justify="right", width=14)
        table.add_column("P&L", justify="right", width=14)
        table.add_column("P&L %", justify="right", width=10)

        for h in history[-5:]:
            pnl_color = "green" if h["total_pnl"] >= 0 else "red"
            table.add_row(
                str(h.get("created_at", ""))[:19],
                f"${h['total_value']:,.2f}",
                f"${h['cash_balance']:,.2f}",
                f"[{pnl_color}]${h['total_pnl']:+,.2f}[/{pnl_color}]",
                f"[{pnl_color}]{h['total_pnl_pct']:+.2f}%[/{pnl_color}]",
            )
        console.print(table)

    await storage.close()


def main():
    parser = argparse.ArgumentParser(
        description="MATIS — Multi-Agent Trading Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ./venv/bin/python main.py                 Start trading + dashboard
  ./venv/bin/python main.py --interval 30   30-second loop interval
  ./venv/bin/python main.py --port 3000     Dashboard on port 3000
  ./venv/bin/python main.py --no-dashboard  Terminal only
  ./venv/bin/python main.py --status        Show portfolio status
        """,
    )
    parser.add_argument("--status", action="store_true", help="Show portfolio status")
    parser.add_argument("--interval", type=int, default=None, help="Loop interval in seconds")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port (default: 8000)")
    parser.add_argument("--pairs", type=str, default=None, help="Comma-separated pairs")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable web dashboard")

    args = parser.parse_args()

    if args.pairs:
        pair_list = [p.strip().upper() for p in args.pairs.split(",")]
        settings.pairs = [p for p in settings.pairs if p.symbol in pair_list]

    if args.status:
        asyncio.run(show_status())
    else:
        asyncio.run(run_trading(args))


if __name__ == "__main__":
    main()
