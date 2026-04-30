"""
MATIS Portfolio — Tracks balances, positions, and performance metrics.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from loguru import logger

log = logger.bind(name="portfolio")


@dataclass
class Position:
    symbol: str
    side: str  # "long"
    quantity: float
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    entry_trade_id: str
    entry_time: float = field(default_factory=time.time)

    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.entry_price) * self.quantity

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0
        return ((self.current_price - self.entry_price) / self.entry_price) * 100

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "side": self.side,
            "quantity": self.quantity, "entry_price": self.entry_price,
            "current_price": self.current_price, "stop_loss": self.stop_loss,
            "take_profit": self.take_profit, "unrealized_pnl": self.unrealized_pnl,
            "unrealized_pnl_pct": self.unrealized_pnl_pct,
            "market_value": self.market_value,
            "entry_trade_id": self.entry_trade_id,
        }


class Portfolio:
    """Tracks cash, positions, and performance."""

    def __init__(self, initial_balance: float = 10_000.0):
        self.initial_balance = initial_balance
        self.cash_balance = initial_balance
        self.positions: Dict[str, Position] = {}  # symbol -> Position
        self._trade_history: List[dict] = []
        self._equity_curve: List[dict] = []

    # ── Position Management ──────────────────────────────────────────────

    def open_position(
        self, symbol: str, quantity: float, price: float,
        fee: float, stop_loss: float, take_profit: float,
        trade_id: str,
    ) -> bool:
        if symbol in self.positions:
            log.warning("Position already open for {}", symbol)
            return False

        total_cost = (quantity * price) + fee
        if total_cost > self.cash_balance:
            log.warning("Insufficient cash for {}: need ${:.2f}, have ${:.2f}",
                symbol, total_cost, self.cash_balance)
            return False

        self.cash_balance -= total_cost
        self.positions[symbol] = Position(
            symbol=symbol, side="long", quantity=quantity,
            entry_price=price, current_price=price,
            stop_loss=stop_loss, take_profit=take_profit,
            entry_trade_id=trade_id,
        )

        log.info("Opened {} position: {:.6f} @ ${:.2f} | Cost: ${:.2f} | Cash: ${:.2f}",
            symbol, quantity, price, total_cost, self.cash_balance)
        return True

    def close_position(
        self, symbol: str, price: float, fee: float, reason: str = ""
    ) -> Optional[dict]:
        if symbol not in self.positions:
            log.warning("No open position for {}", symbol)
            return None

        pos = self.positions[symbol]
        gross_value = pos.quantity * price
        net_value = gross_value - fee
        pnl = net_value - (pos.quantity * pos.entry_price)
        pnl_pct = ((price - pos.entry_price) / pos.entry_price) * 100

        self.cash_balance += net_value

        trade_result = {
            "symbol": symbol, "side": "sell", "quantity": pos.quantity,
            "entry_price": pos.entry_price, "exit_price": price,
            "fee": fee, "pnl": pnl, "pnl_pct": pnl_pct,
            "reason": reason, "entry_trade_id": pos.entry_trade_id,
            "hold_time": time.time() - pos.entry_time,
        }
        self._trade_history.append(trade_result)

        del self.positions[symbol]

        emoji = "🟢" if pnl >= 0 else "🔴"
        log.info("{} Closed {} | PnL: ${:.2f} ({:.2f}%) | Reason: {} | Cash: ${:.2f}",
            emoji, symbol, pnl, pnl_pct, reason, self.cash_balance)
        return trade_result

    def update_position_price(self, symbol: str, price: float) -> None:
        if symbol in self.positions:
            self.positions[symbol].current_price = price

    # ── Portfolio Metrics ────────────────────────────────────────────────

    @property
    def positions_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def total_value(self) -> float:
        return self.cash_balance + self.positions_value

    @property
    def total_pnl(self) -> float:
        return self.total_value - self.initial_balance

    @property
    def total_pnl_pct(self) -> float:
        return (self.total_pnl / self.initial_balance) * 100 if self.initial_balance > 0 else 0

    @property
    def open_position_count(self) -> int:
        return len(self.positions)

    def get_performance_metrics(self) -> dict:
        trades = self._trade_history
        if not trades:
            return {
                "total_trades": 0, "win_rate": 0, "avg_pnl": 0,
                "avg_pnl_pct": 0, "total_realized_pnl": 0,
                "max_drawdown_pct": 0, "profit_factor": 0,
                "avg_hold_time": 0,
            }

        wins = [t for t in trades if t["pnl"] >= 0]
        losses = [t for t in trades if t["pnl"] < 0]
        total_wins = sum(t["pnl"] for t in wins)
        total_losses = abs(sum(t["pnl"] for t in losses))

        return {
            "total_trades": len(trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / len(trades) * 100 if trades else 0,
            "avg_pnl": sum(t["pnl"] for t in trades) / len(trades) if trades else 0,
            "avg_pnl_pct": sum(t["pnl_pct"] for t in trades) / len(trades) if trades else 0,
            "total_realized_pnl": sum(t["pnl"] for t in trades),
            "best_trade": max((t["pnl"] for t in trades), default=0),
            "worst_trade": min((t["pnl"] for t in trades), default=0),
            "profit_factor": total_wins / total_losses if total_losses > 0 else (999.0 if total_wins > 0 else 0.0),
            "avg_hold_time": sum(t.get("hold_time", 0) for t in trades) / len(trades) if trades else 0,
            "max_drawdown_pct": self._calc_max_drawdown(),
        }

    def _calc_max_drawdown(self) -> float:
        if not self._equity_curve:
            return 0
        values = [e["total_value"] for e in self._equity_curve]
        peak = values[0]
        max_dd = 0
        for v in values:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100 if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def record_equity(self) -> dict:
        snapshot = {
            "total_value": self.total_value,
            "cash_balance": self.cash_balance,
            "positions_value": self.positions_value,
            "total_pnl": self.total_pnl,
            "total_pnl_pct": self.total_pnl_pct,
            "open_positions": self.open_position_count,
            "timestamp": time.time(),
            "details": {s: p.to_dict() for s, p in self.positions.items()},
        }
        self._equity_curve.append(snapshot)
        return snapshot

    def get_snapshot(self) -> dict:
        return {
            "total_value": self.total_value,
            "cash_balance": self.cash_balance,
            "positions_value": self.positions_value,
            "total_pnl": self.total_pnl,
            "total_pnl_pct": self.total_pnl_pct,
            "open_positions": self.open_position_count,
            "positions": {s: p.to_dict() for s, p in self.positions.items()},
            "performance": self.get_performance_metrics(),
        }
