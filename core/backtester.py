"""
MATIS Backtester — Test strategies against historical data.

Returns performance metrics: P&L, win rate, max drawdown, Sharpe ratio.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from core.strategies import BaseStrategy, TradeSignal
from loguru import logger

log = logger.bind(name="backtester")


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    win_rate: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    profit_factor: float = 0.0
    avg_trade_pnl: float = 0.0
    score: float = 0.0
    trades: List[Dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "total_pnl": self.total_pnl,
            "total_pnl_pct": self.total_pnl_pct,
            "win_rate": self.win_rate,
            "max_drawdown_pct": self.max_drawdown_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "profit_factor": self.profit_factor,
            "score": self.score,
        }


class Backtester:
    """Backtest strategies against historical OHLCV data with indicators."""

    def __init__(self, fee_pct: float = 0.001, slippage_pct: float = 0.001):
        self.fee_pct = fee_pct
        self.slippage_pct = slippage_pct

    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str,
        initial_balance: float = 10000.0,
    ) -> BacktestResult:
        """
        Run a backtest of a strategy against historical data.

        Args:
            strategy: Strategy to test
            df: DataFrame with OHLCV + indicator columns
            symbol: Trading pair symbol
            initial_balance: Starting balance

        Returns:
            BacktestResult with performance metrics
        """
        if df is None or len(df) < 50:
            return BacktestResult(strategy.name, symbol)

        balance = initial_balance
        position = None  # {"qty", "entry_price", "entry_idx"}
        trades = []
        equity_curve = [balance]

        # Walk through the data bar by bar
        for i in range(50, len(df)):
            window = df.iloc[:i + 1].copy()
            price = float(window["close"].iloc[-1])

            signal = strategy.evaluate(window, symbol)

            # Process signal
            if signal.action == "buy" and position is None:
                # Calculate position size (use 30% of balance)
                position_value = balance * 0.3
                slippage = price * self.slippage_pct
                entry_price = price + slippage
                fee = position_value * self.fee_pct
                qty = (position_value - fee) / entry_price

                position = {
                    "qty": qty,
                    "entry_price": entry_price,
                    "entry_idx": i,
                    "fee_in": fee,
                }
                balance -= position_value

            elif signal.action == "sell" and position is not None:
                slippage = price * self.slippage_pct
                exit_price = price - slippage
                gross = position["qty"] * exit_price
                fee = gross * self.fee_pct
                net = gross - fee

                pnl = net - (position["qty"] * position["entry_price"]) - position["fee_in"]
                pnl_pct = (exit_price - position["entry_price"]) / position["entry_price"] * 100

                trades.append({
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "qty": position["qty"],
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "bars_held": i - position["entry_idx"],
                })

                balance += net
                position = None

            # Track equity
            pos_value = position["qty"] * price if position else 0
            equity_curve.append(balance + pos_value)

        # Close any remaining position at last price
        if position is not None:
            price = float(df["close"].iloc[-1])
            gross = position["qty"] * price
            fee = gross * self.fee_pct
            net = gross - fee
            pnl = net - (position["qty"] * position["entry_price"]) - position["fee_in"]
            pnl_pct = (price - position["entry_price"]) / position["entry_price"] * 100
            trades.append({
                "entry_price": position["entry_price"],
                "exit_price": price,
                "qty": position["qty"],
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "bars_held": len(df) - position["entry_idx"],
            })
            balance += net

        # Calculate metrics
        result = BacktestResult(strategy.name, symbol)
        result.total_trades = len(trades)
        result.trades = trades

        if trades:
            wins = [t for t in trades if t["pnl"] >= 0]
            losses = [t for t in trades if t["pnl"] < 0]
            result.winning_trades = len(wins)
            result.losing_trades = len(losses)
            result.total_pnl = sum(t["pnl"] for t in trades)
            result.total_pnl_pct = (balance - initial_balance) / initial_balance * 100
            result.win_rate = len(wins) / len(trades) * 100 if trades else 0
            result.avg_trade_pnl = result.total_pnl / len(trades)

            total_wins = sum(t["pnl"] for t in wins) if wins else 0
            total_losses = abs(sum(t["pnl"] for t in losses)) if losses else 0
            result.profit_factor = total_wins / total_losses if total_losses > 0 else (999.0 if total_wins > 0 else 0.0)

            # Max drawdown
            peak = equity_curve[0]
            max_dd = 0
            for val in equity_curve:
                if val > peak:
                    peak = val
                dd = (peak - val) / peak * 100 if peak > 0 else 0
                max_dd = max(max_dd, dd)
            result.max_drawdown_pct = max_dd

            # Sharpe ratio (annualized, assume 1-min bars)
            returns = pd.Series(equity_curve).pct_change().dropna()
            if len(returns) > 1 and returns.std() > 0:
                result.sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(525600)  # minutes in year
            else:
                result.sharpe_ratio = 0

            # Composite score (0-100)
            score = 0
            score += min(30, result.win_rate * 0.4)          # Up to 30 pts for win rate
            score += min(25, result.profit_factor * 5)        # Up to 25 pts for profit factor
            score += max(0, 25 - result.max_drawdown_pct)     # Up to 25 pts for low drawdown
            score += min(20, max(0, result.sharpe_ratio * 5)) # Up to 20 pts for Sharpe
            result.score = min(100, max(0, score))

        log.info(
            "Backtest {} on {} | Trades: {} | Win: {:.0f}% | PnL: ${:.2f} | Score: {:.1f}",
            strategy.name, symbol, result.total_trades,
            result.win_rate, result.total_pnl, result.score,
        )

        return result
