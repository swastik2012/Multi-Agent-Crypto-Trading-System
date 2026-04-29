"""
MATIS Storage — SQLite persistence layer for market data, trades, and portfolio snapshots.

Uses aiosqlite for async database operations.
"""

import json
import aiosqlite
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any

from loguru import logger

log = logger.bind(name="storage")


class Storage:
    """Async SQLite storage for MATIS."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        """Open DB connection and create tables."""
        self._db = await aiosqlite.connect(str(self.db_path))
        self._db.row_factory = aiosqlite.Row
        await self._create_tables()
        log.info("💾 Storage initialized at {}", self.db_path)

    async def close(self) -> None:
        """Close DB connection."""
        if self._db:
            await self._db.close()
            self._db = None
            log.info("💾 Storage closed")

    async def _create_tables(self) -> None:
        """Create all required tables."""
        await self._db.executescript("""
            CREATE TABLE IF NOT EXISTS market_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                interval TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(symbol, timestamp, interval)
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT UNIQUE NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                quantity REAL NOT NULL,
                price REAL NOT NULL,
                fee REAL NOT NULL DEFAULT 0,
                slippage REAL NOT NULL DEFAULT 0,
                total_cost REAL NOT NULL,
                pnl REAL DEFAULT NULL,
                pnl_pct REAL DEFAULT NULL,
                stop_loss REAL DEFAULT NULL,
                take_profit REAL DEFAULT NULL,
                status TEXT NOT NULL DEFAULT 'filled',
                strategy TEXT DEFAULT 'ema_crossover',
                reason TEXT DEFAULT '',
                entry_trade_id TEXT DEFAULT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_value REAL NOT NULL,
                cash_balance REAL NOT NULL,
                positions_value REAL NOT NULL,
                total_pnl REAL NOT NULL,
                total_pnl_pct REAL NOT NULL,
                open_positions INTEGER NOT NULL DEFAULT 0,
                snapshot_data TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS agent_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_market_data_symbol_ts
                ON market_data(symbol, timestamp);
            CREATE INDEX IF NOT EXISTS idx_trades_symbol
                ON trades(symbol);
            CREATE INDEX IF NOT EXISTS idx_trades_created
                ON trades(created_at);
        """)
        await self._db.commit()

    # ── Market Data ──────────────────────────────────────────────────────

    async def store_candles(
        self, symbol: str, interval: str, candles: List[Dict]
    ) -> int:
        """Store OHLCV candle data. Returns number of rows inserted."""
        if not candles:
            return 0

        inserted = 0
        for c in candles:
            try:
                await self._db.execute(
                    """INSERT OR IGNORE INTO market_data
                       (symbol, timestamp, open, high, low, close, volume, interval)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        symbol,
                        c["timestamp"],
                        c["open"],
                        c["high"],
                        c["low"],
                        c["close"],
                        c["volume"],
                        interval,
                    ),
                )
                inserted += 1
            except Exception as e:
                log.warning("Failed to insert candle for {}: {}", symbol, e)

        await self._db.commit()
        return inserted

    async def get_latest_candles(
        self, symbol: str, interval: str, limit: int = 200
    ) -> List[Dict]:
        """Get latest candles for a symbol."""
        cursor = await self._db.execute(
            """SELECT timestamp, open, high, low, close, volume
               FROM market_data
               WHERE symbol = ? AND interval = ?
               ORDER BY timestamp DESC
               LIMIT ?""",
            (symbol, interval, limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    # ── Trades ───────────────────────────────────────────────────────────

    async def store_trade(self, trade: Dict) -> None:
        """Store a completed trade."""
        await self._db.execute(
            """INSERT INTO trades
               (trade_id, symbol, side, order_type, quantity, price, fee,
                slippage, total_cost, pnl, pnl_pct, stop_loss, take_profit,
                status, strategy, reason, entry_trade_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trade["trade_id"],
                trade["symbol"],
                trade["side"],
                trade["order_type"],
                trade["quantity"],
                trade["price"],
                trade.get("fee", 0),
                trade.get("slippage", 0),
                trade["total_cost"],
                trade.get("pnl"),
                trade.get("pnl_pct"),
                trade.get("stop_loss"),
                trade.get("take_profit"),
                trade.get("status", "filled"),
                trade.get("strategy", "ema_crossover"),
                trade.get("reason", ""),
                trade.get("entry_trade_id"),
            ),
        )
        await self._db.commit()

    async def get_trades(
        self, symbol: Optional[str] = None, limit: int = 100
    ) -> List[Dict]:
        """Get recent trades, optionally filtered by symbol."""
        if symbol:
            cursor = await self._db.execute(
                """SELECT * FROM trades WHERE symbol = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (symbol, limit),
            )
        else:
            cursor = await self._db.execute(
                "SELECT * FROM trades ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_today_trades(self) -> List[Dict]:
        """Get all trades from today."""
        cursor = await self._db.execute(
            """SELECT * FROM trades
               WHERE date(created_at) = date('now')
               ORDER BY created_at DESC"""
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    # ── Portfolio Snapshots ──────────────────────────────────────────────

    async def store_portfolio_snapshot(self, snapshot: Dict) -> None:
        """Store a portfolio snapshot."""
        await self._db.execute(
            """INSERT INTO portfolio_snapshots
               (total_value, cash_balance, positions_value,
                total_pnl, total_pnl_pct, open_positions, snapshot_data)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                snapshot["total_value"],
                snapshot["cash_balance"],
                snapshot["positions_value"],
                snapshot["total_pnl"],
                snapshot["total_pnl_pct"],
                snapshot.get("open_positions", 0),
                json.dumps(snapshot.get("details", {})),
            ),
        )
        await self._db.commit()

    async def get_portfolio_history(self, limit: int = 1000) -> List[Dict]:
        """Get portfolio snapshot history."""
        cursor = await self._db.execute(
            """SELECT * FROM portfolio_snapshots
               ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    # ── Agent Logs ───────────────────────────────────────────────────────

    async def log_agent_action(
        self, agent_name: str, action: str, details: Dict = None
    ) -> None:
        """Log an agent decision or action."""
        await self._db.execute(
            """INSERT INTO agent_logs (agent_name, action, details)
               VALUES (?, ?, ?)""",
            (agent_name, action, json.dumps(details or {})),
        )
        await self._db.commit()
