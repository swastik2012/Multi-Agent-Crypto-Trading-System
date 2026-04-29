"""
MATIS Risk Manager — Enforces risk management rules for all trades.
"""

import time
from dataclasses import dataclass
from typing import Dict, Optional
from loguru import logger

log = logger.bind(name="risk_manager")


@dataclass
class RiskAssessment:
    approved: bool
    position_size: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk_amount: float = 0.0
    reason: str = ""


class RiskManager:
    def __init__(
        self,
        max_risk_per_trade: float = 0.02,
        daily_loss_limit: float = 0.05,
        max_open_positions: int = 3,
        default_stop_loss_pct: float = 0.02,
        default_take_profit_pct: float = 0.04,
        trade_cooldown_seconds: int = 300,
    ):
        self.max_risk_per_trade = max_risk_per_trade
        self.daily_loss_limit = daily_loss_limit
        self.max_open_positions = max_open_positions
        self.default_stop_loss_pct = default_stop_loss_pct
        self.default_take_profit_pct = default_take_profit_pct
        self.trade_cooldown_seconds = trade_cooldown_seconds
        self._daily_pnl: float = 0.0
        self._daily_reset_time: float = 0.0
        self._last_trade_time: Dict[str, float] = {}
        self._open_position_count: int = 0

    def _check_daily_reset(self) -> None:
        current_day = time.time() // 86400
        if current_day != self._daily_reset_time:
            self._daily_pnl = 0.0
            self._daily_reset_time = current_day
            log.info("Daily risk counters reset")

    def update_daily_pnl(self, pnl: float) -> None:
        self._check_daily_reset()
        self._daily_pnl += pnl

    def set_open_positions(self, count: int) -> None:
        self._open_position_count = count

    def record_trade_time(self, symbol: str) -> None:
        self._last_trade_time[symbol] = time.time()

    def assess_trade(
        self, symbol: str, side: str, current_price: float,
        portfolio_value: float, atr: Optional[float] = None,
        custom_stop_loss: Optional[float] = None,
        custom_take_profit: Optional[float] = None,
    ) -> RiskAssessment:
        self._check_daily_reset()

        # Check daily loss limit
        max_daily_loss = portfolio_value * self.daily_loss_limit
        if self._daily_pnl < 0 and abs(self._daily_pnl) >= max_daily_loss:
            return RiskAssessment(approved=False,
                reason=f"Daily loss limit reached: ${abs(self._daily_pnl):.2f} >= ${max_daily_loss:.2f}")

        # Check max positions
        if side == "buy" and self._open_position_count >= self.max_open_positions:
            return RiskAssessment(approved=False,
                reason=f"Max open positions reached: {self._open_position_count}/{self.max_open_positions}")

        # Check cooldown
        last_trade = self._last_trade_time.get(symbol, 0)
        cooldown_remaining = self.trade_cooldown_seconds - (time.time() - last_trade)
        if cooldown_remaining > 0:
            return RiskAssessment(approved=False,
                reason=f"Trade cooldown for {symbol}: {cooldown_remaining:.0f}s remaining")

        # Compute stop-loss
        if custom_stop_loss:
            stop_loss = custom_stop_loss
        elif atr and atr > 0:
            stop_loss = current_price - (2 * atr) if side == "buy" else current_price + (2 * atr)
        else:
            if side == "buy":
                stop_loss = current_price * (1 - self.default_stop_loss_pct)
            else:
                stop_loss = current_price * (1 + self.default_stop_loss_pct)

        # Compute take-profit
        if custom_take_profit:
            take_profit = custom_take_profit
        else:
            if side == "buy":
                take_profit = current_price * (1 + self.default_take_profit_pct)
            else:
                take_profit = current_price * (1 - self.default_take_profit_pct)

        # Position sizing (risk-based)
        risk_amount = portfolio_value * self.max_risk_per_trade
        risk_per_unit = abs(current_price - stop_loss)
        if risk_per_unit <= 0:
            return RiskAssessment(approved=False, reason="Invalid stop-loss: risk per unit is zero")

        position_size = risk_amount / risk_per_unit
        position_value = position_size * current_price

        # Cap at 30% of portfolio
        max_position_value = portfolio_value * 0.30
        if position_value > max_position_value:
            position_size = max_position_value / current_price

        # Minimum order value
        if position_size * current_price < 10:
            return RiskAssessment(approved=False,
                reason=f"Position too small: ${position_size * current_price:.2f} < $10 minimum")

        log.info("Risk approved: {} {} {:.6f} @ ${:.2f} | SL: ${:.2f} | TP: ${:.2f}",
            side.upper(), symbol, position_size, current_price, stop_loss, take_profit)

        return RiskAssessment(
            approved=True, position_size=position_size,
            stop_loss=stop_loss, take_profit=take_profit,
            risk_amount=risk_amount, reason="Trade approved")

    def check_stop_loss_take_profit(
        self, symbol: str, side: str, entry_price: float,
        current_price: float, stop_loss: float, take_profit: float,
    ) -> Optional[str]:
        if side == "buy":
            if current_price <= stop_loss:
                log.warning("Stop-loss hit for {} | Entry: ${:.2f} -> Current: ${:.2f}",
                    symbol, entry_price, current_price)
                return "stop_loss"
            if current_price >= take_profit:
                log.info("Take-profit hit for {} | Entry: ${:.2f} -> Current: ${:.2f}",
                    symbol, entry_price, current_price)
                return "take_profit"
        return None

    def get_risk_summary(self, portfolio_value: float) -> Dict:
        self._check_daily_reset()
        max_daily_loss = portfolio_value * self.daily_loss_limit
        return {
            "daily_pnl": self._daily_pnl,
            "daily_loss_limit": max_daily_loss,
            "daily_loss_used_pct": (
                abs(self._daily_pnl) / max_daily_loss * 100
                if max_daily_loss > 0 and self._daily_pnl < 0 else 0),
            "open_positions": self._open_position_count,
            "max_positions": self.max_open_positions,
            "cooldowns": {
                symbol: max(0, self.trade_cooldown_seconds - (time.time() - t))
                for symbol, t in self._last_trade_time.items()},
        }
