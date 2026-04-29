"""
MATIS Paper Trading Engine — Simulated trade execution.
Applies realistic slippage, fees, and fills orders against the paper portfolio.
"""

import uuid
from dataclasses import dataclass
from typing import Optional
from loguru import logger

log = logger.bind(name="paper_trading")


@dataclass
class TradeOrder:
    trade_id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    requested_price: float
    filled_price: float = 0.0
    fee: float = 0.0
    slippage: float = 0.0
    total_cost: float = 0.0
    status: str = "pending"
    stop_loss: float = 0.0
    take_profit: float = 0.0
    strategy: str = "ema_crossover"
    reason: str = ""
    entry_trade_id: str = ""


class PaperTradingEngine:
    """Simulates trade execution with realistic slippage and fees."""

    def __init__(self, slippage_pct: float = 0.001, fee_pct: float = 0.001):
        self.slippage_pct = slippage_pct
        self.fee_pct = fee_pct
        self._order_log: list = []

    def execute_market_order(
        self, symbol: str, side: str, quantity: float,
        current_price: float, stop_loss: float = 0.0,
        take_profit: float = 0.0, strategy: str = "ema_crossover",
        reason: str = "", entry_trade_id: str = "",
    ) -> TradeOrder:
        """Execute a simulated market order with slippage and fees."""
        trade_id = f"PT-{uuid.uuid4().hex[:8].upper()}"

        # Apply slippage
        slippage = current_price * self.slippage_pct
        if side == "buy":
            filled_price = current_price + slippage
        else:
            filled_price = current_price - slippage

        # Calculate fee
        fee = quantity * filled_price * self.fee_pct

        # Total cost
        if side == "buy":
            total_cost = (quantity * filled_price) + fee
        else:
            total_cost = (quantity * filled_price) - fee

        order = TradeOrder(
            trade_id=trade_id, symbol=symbol, side=side,
            order_type="market", quantity=quantity,
            requested_price=current_price, filled_price=filled_price,
            fee=fee, slippage=slippage, total_cost=total_cost,
            status="filled", stop_loss=stop_loss,
            take_profit=take_profit, strategy=strategy,
            reason=reason, entry_trade_id=entry_trade_id,
        )

        self._order_log.append(order)

        log.info(
            "Paper {} {:.6f} {} @ ${:.2f} (req ${:.2f}) | Fee: ${:.4f}",
            side.upper(), quantity, symbol, filled_price,
            current_price, fee,
        )
        return order

    def to_trade_dict(self, order: TradeOrder) -> dict:
        """Convert TradeOrder to dict for storage."""
        return {
            "trade_id": order.trade_id, "symbol": order.symbol,
            "side": order.side, "order_type": order.order_type,
            "quantity": order.quantity, "price": order.filled_price,
            "fee": order.fee, "slippage": order.slippage,
            "total_cost": order.total_cost, "status": order.status,
            "stop_loss": order.stop_loss, "take_profit": order.take_profit,
            "strategy": order.strategy, "reason": order.reason,
            "entry_trade_id": order.entry_trade_id,
        }

    @property
    def order_count(self) -> int:
        return len(self._order_log)
