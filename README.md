# ⚡ MATIS — Multi-Agent Trading Intelligence System

A fully autonomous crypto trading system with multi-agent architecture, real-time market data, paper trading, and self-learning capabilities.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                 Master Orchestrator                   │
│   ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│   │ Market   │ │ Strategy │ │Sentiment │            │
│   │ Data     │ │ Agent    │ │ Agent    │            │
│   │ Agent    │ │(Phase 2) │ │(Phase 3) │            │
│   └────┬─────┘ └──────────┘ └──────────┘            │
│        │                                              │
│   ┌────▼─────┐ ┌──────────┐ ┌──────────┐            │
│   │ Paper    │ │  Risk    │ │ Learning │            │
│   │ Trading  │ │ Manager  │ │ Agent    │            │
│   │ Engine   │ │          │ │(Phase 5) │            │
│   └──────────┘ └──────────┘ └──────────┘            │
│                                                       │
│   ┌──────────────────────────────────────┐           │
│   │         SQLite Database              │           │
│   │  Market Data │ Trades │ Portfolio    │           │
│   └──────────────────────────────────────┘           │
└─────────────────────────────────────────────────────┘
```

## Features (Phase 1)

- **Real-time market data** from Binance (BTC, ETH, XRP)
- **Technical indicators**: RSI, MACD, EMA, VWAP, Bollinger Bands, ATR, Stochastic
- **Paper trading engine** with realistic slippage & fees
- **Risk management**: Position sizing, stop-loss, take-profit, daily limits
- **EMA crossover strategy** with RSI filter
- **Rich terminal dashboard** with live updates
- **SQLite persistence** for trades, portfolio, and market data
- **Structured logging** with separate files for trading, errors, and agents

## Quick Start

```bash
# 1. Clone and enter the project
cd "Trade Agent"

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure (edit .env if needed)
cp .env.example .env

# 5. Start trading (paper mode)
python main.py

# 6. Check status
python main.py --status
```

## Usage

```bash
# Start with default settings (60s interval)
python main.py

# Use faster interval
python main.py --interval 30

# Trade specific pairs only
python main.py --pairs BTCUSDT,ETHUSDT

# View trade history and portfolio
python main.py --status
```

## Configuration

Edit `.env` to customize:

| Variable | Default | Description |
|----------|---------|-------------|
| `TRADING_MODE` | `paper` | `paper` or `live` |
| `INITIAL_BALANCE` | `10000` | Starting USDT balance |
| `MAX_RISK_PER_TRADE` | `0.02` | Max 2% risk per trade |
| `DAILY_LOSS_LIMIT` | `0.05` | 5% daily loss limit |
| `LOOP_INTERVAL_SECONDS` | `60` | Main loop interval |
| `MAX_OPEN_POSITIONS` | `3` | Max concurrent positions |
| `OHLCV_INTERVAL` | `1m` | Candle interval |

## Project Structure

```
Trade Agent/
├── config/
│   ├── settings.py         # Central configuration
│   └── pairs.json          # Trading pair definitions
├── agents/
│   ├── base_agent.py       # Abstract base agent
│   ├── market_data_agent.py # Real-time price + indicators
│   ├── orchestrator.py     # Master orchestrator (agentic loop)
│   ├── strategy_agent.py   # Strategy execution (Phase 2)
│   ├── sentiment_agent.py  # News/sentiment (Phase 3)
│   └── learning_agent.py   # Self-learning (Phase 5)
├── core/
│   ├── indicators.py       # Technical indicators (pandas-ta)
│   ├── paper_trading.py    # Paper trading engine
│   ├── portfolio.py        # Portfolio tracking
│   └── risk_manager.py     # Risk management
├── exchange/
│   ├── binance_client.py   # Binance public API
│   └── coindcx_client.py   # CoinDCX API (Phase 2+)
├── data/
│   └── storage.py          # SQLite persistence
├── utils/
│   └── logger.py           # Logging configuration
├── main.py                 # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

## Tech Stack

- **Python 3.10+**
- **pandas + pandas-ta** — Data processing & indicators
- **aiohttp** — Async HTTP for API calls
- **aiosqlite** — Async SQLite database
- **Rich** — Terminal dashboard
- **Loguru** — Structured logging

## Development Phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | ✅ Active | Market Data Agent + Paper Trading |
| 2 | 🔜 Next | Strategy Execution + Backtesting |
| 3 | 📋 Planned | Sentiment + News Integration |
| 4 | 📋 Planned | Multi-Agent Orchestration |
| 5 | 📋 Planned | Self-Learning + Optimization |

## License

Private — All rights reserved.
