# PROJECT_MEMORY.md — MATIS v0.5.0
> **Single source of truth for AI agents.** Read this FIRST before scanning code.
> 
> ⚠️ **MANDATORY**: Any AI agent making code changes MUST update the "Changelog" section
> at the bottom of this file with what was changed, why, and the date. This keeps all
> future agents in sync without re-reading the entire codebase.

---

## 1. What Is This Project?

**MATIS** (Multi-Agent Trading Intelligence System) is a fully autonomous crypto trading
bot that uses multiple AI agents to make trading decisions in real-time.

- **Mode**: Paper trading (simulated) — no real money at risk
- **Exchange**: Binance public API (market data), CoinDCX (stubbed for live)
- **Symbols**: BTC/USDT, ETH/USDT, XRP/USDT
- **Dashboard**: FastAPI + WebSocket at `http://localhost:8000`
- **Entry point**: `python main.py` (or `./run.sh`)
- **Python**: 3.13 (venv at `./venv/`)

---

## 2. Architecture Overview

```
main.py                         ← Entry point, initializes all agents
├── agents/
│   ├── orchestrator.py         ← Master loop (30s interval), coordinates all agents
│   ├── market_data_agent.py    ← Fetches OHLCV from Binance, computes indicators
│   ├── sentiment_agent.py      ← News fetching + sentiment scoring
│   ├── strategy_agent.py       ← Runs 9 strategies, ensemble voting
│   └── learning_agent.py       ← Regime detection, strategy weight optimization
├── core/
│   ├── indicators.py           ← Technical indicators (RSI, MACD, EMA, BB, ADX, Ichimoku, etc.)
│   ├── strategies.py           ← 8 rule-based strategies (EMA, RSI, MACD, BB, Ichimoku, ADX, Vol, Stoch)
│   ├── ml_predictor.py         ← XGBoost self-training model
│   ├── ml_strategy.py          ← ML strategy wrapper for ensemble
│   ├── backtester.py           ← Historical strategy testing
│   ├── news_fetcher.py         ← 7 RSS feeds + CoinGecko + Fear&Greed
│   ├── sentiment.py            ← Lexicon-based crypto sentiment analyzer
│   ├── portfolio.py            ← Position tracking, P&L calculation
│   ├── risk_manager.py         ← Daily loss limits, position sizing
│   └── paper_trading.py        ← Simulated order execution
├── dashboard/
│   ├── app.py                  ← FastAPI server + WebSocket
│   ├── state.py                ← Thread-safe shared state bridge
│   └── static/                 ← index.html, style.css, app.js
├── data/
│   └── storage.py              ← SQLite persistence (aiosqlite)
├── exchange/
│   ├── binance_client.py       ← Public API for market data
│   └── coindcx_client.py       ← Stubbed for live trading
├── config/
│   ├── settings.py             ← Pydantic settings from .env
│   └── pairs.json              ← Trading pair configuration
├── db/                         ← Runtime data (SQLite, ML models, learning state)
├── logs/                       ← Loguru log files
└── utils/
    └── logger.py               ← Logging configuration
```

---

## 3. Agent Pipeline (per iteration)

```
1. Market Data Agent   → Fetch 200 candles per symbol, compute 20+ indicators
2. Sentiment Agent     → Fetch fresh news (7 RSS + APIs), score sentiment
3. ML Training         → Auto-train/retrain XGBoost if needed (every 50 iters)
4. Strategy Agent      → Run 9 strategies, weighted ensemble vote → BUY/SELL/HOLD
5. Sentiment Modifier  → Adjust signal strength based on news sentiment
6. Risk Manager        → Check position limits, daily loss caps
7. Paper Engine        → Execute simulated trades
8. Portfolio           → Update positions, P&L
9. Learning Agent      → (every 5 iters) Detect regime, adjust strategy weights
10. Dashboard          → Push all state to WebSocket → web UI
```

---

## 4. The 9 Strategies

| # | Name | Type | Key Indicators | Best Regime |
|---|------|------|----------------|-------------|
| 1 | EMA Crossover | Trend | EMA 9/21 cross | Trending |
| 2 | RSI Mean Reversion | Mean-rev | RSI 14 (30/70) | Ranging |
| 3 | MACD Momentum | Momentum | MACD/Signal cross | Trending |
| 4 | Bollinger Breakout | Volatility | BB %B, bandwidth | Volatile |
| 5 | Ichimoku Cloud | Trend | Tenkan/Kijun + cloud | Strong trends |
| 6 | ADX Trend Strength | Trend filter | ADX > 25, DI+/DI- | Trending |
| 7 | Volume Spike | Breakout | Vol 2x avg + RSI/VWAP | Breakouts |
| 8 | Stochastic Cross | Mean-rev | %K/%D in extremes | Range-bound |
| 9 | ML XGBoost | ML meta | 15+ indicator features | All (adaptive) |

---

## 5. Key Technical Details

### Indicators Computed (core/indicators.py)
RSI(14), MACD(12,26,9), EMA(9,21,50,200), SMA(20,50,200), VWAP, Bollinger Bands(20,2),
ATR(14), Stochastic(14,3), ADX/DI+(14), Ichimoku(9,26,52), Volume SMA(20) + ratio

### ML Model (core/ml_predictor.py + ml_strategy.py)
- **Library**: XGBoost + scikit-learn
- **Features**: RSI, MACD, EMA ratios, BB %B, ATR, Stoch, ADX, DI, volume ratio, returns
- **Labels**: +1 (price up >0.3%), -1 (down >0.3%), 0 (flat) over 3 candles
- **Training**: 200 candle history, 80/20 time-series split
- **Persistence**: `db/models/model_{symbol}.joblib`, `db/models/ml_metadata.json`
- **Retrain**: Every 50 iterations automatically

### News Sources (core/news_fetcher.py)
CoinGecko Trending, Fear & Greed Index, CoinTelegraph, CoinDesk, CryptoNews,
Bitcoin Magazine, Decrypt, BeInCrypto, The Block (+ CryptoPanic if API key set)

### Sentiment (core/sentiment.py)
Crypto-tuned lexicon: ~80 bullish terms, ~70 bearish terms, negation handling,
intensifiers. Per-symbol aggregation. Scale: -1.0 to +1.0.

### Learning Agent (agents/learning_agent.py)
- **Regime Detection**: trending_up, trending_down, ranging, volatile (EMA alignment)
- **Strategy Weights**: EMA-smoothed scores, regime-strategy affinity table
- **Persistence**: `db/learning_state.json`

### Dashboard (dashboard/)
- FastAPI + WebSocket (port 8000)
- Real-time: prices, indicators, strategies, sentiment, news, ML predictions, regime
- No external JS frameworks — vanilla JS

### Risk Management (core/risk_manager.py)
- Max 2% portfolio per trade
- Daily loss limit: $500
- Max 3 concurrent positions
- ATR-based stop losses

---

## 6. Config & Environment

### .env (required)
```
BINANCE_API_KEY=         # Optional — public API works without
BINANCE_SECRET=          # Optional
COINDCX_API_KEY=         # Required for live trading only
COINDCX_SECRET_KEY=      # Required for live trading only
CRYPTOPANIC_API_KEY=     # Optional — adds more news
```

### Key Settings (config/settings.py)
- `TRADING_MODE=paper` (or `live`)
- `LOOP_INTERVAL=30` (seconds between iterations)
- `INITIAL_BALANCE=10000`
- `SYMBOLS=BTCUSDT,ETHUSDT,XRPUSDT`
- `LOG_LEVEL=INFO`

---

## 7. How to Run

```bash
cd /Users/mac/Documents/AI\ Agent/Trade\ Agent
source venv/bin/activate
python main.py                    # Default: 60s interval
python main.py --interval 30      # Faster loop
python main.py --mode live        # Live trading (needs API keys)
# Or simply:
./run.sh
```

Dashboard at: **http://localhost:8000**

---

## 8. Dependencies (requirements.txt)

```
pandas, numpy, pandas-ta          # Data + indicators
aiohttp, aiosqlite                # Async HTTP + DB
python-dotenv                     # Config
loguru, rich                      # Logging + terminal UI
requests                          # Sync HTTP fallback
fastapi, uvicorn                  # Dashboard
scikit-learn, xgboost, joblib     # ML model
```

---

## 9. File Quick Reference

**"Where do I change X?"**

| Want to... | File |
|------------|------|
| Add a new trading strategy | `core/strategies.py` → add class + register in `get_default_strategies()` |
| Add a new indicator | `core/indicators.py` → add function + call in `compute_all_indicators()` |
| Change trading pairs | `config/pairs.json` and `.env` (SYMBOLS) |
| Modify risk limits | `core/risk_manager.py` or `.env` |
| Add a news source | `core/news_fetcher.py` → add to RSS feeds list |
| Change ML model params | `core/ml_predictor.py` (XGBoost hyperparams) |
| Modify dashboard UI | `dashboard/static/index.html`, `style.css`, `app.js` |
| Add API endpoint | `dashboard/app.py` |
| Change loop interval | `.env` (LOOP_INTERVAL) or `--interval` flag |
| Add a new agent | Create in `agents/`, register in `orchestrator.py` and `main.py` |

---

## 10. Known Limitations & Next Steps

- **Paper trading only** — CoinDCX client is stubbed (`exchange/coindcx_client.py`)
- **ML accuracy inflated** — 100% on small sample; will normalize with more data
- **No GPU needed** — XGBoost runs on CPU, <1s training
- **Sentiment is lexicon-based** — No LLM/NLP; could upgrade to transformer model
- **Next Phase**: Live trading integration with CoinDCX API

---

## Changelog

> **RULE**: Every AI agent that modifies code MUST add an entry here.
> Format: `[YYYY-MM-DD] vX.Y.Z — Summary of changes`

### [2026-04-30] v0.5.0 — Fresh News + 8 Strategies + ML XGBoost
- Set news cache TTL to 0 (fresh every iteration)
- Added 3 RSS feeds: Decrypt, BeInCrypto, The Block (7 total)
- Added 4 strategies: Ichimoku Cloud, ADX Trend, Volume Spike, Stochastic Cross
- Added self-training XGBoost ML model as 9th strategy
- New files: `core/ml_predictor.py`, `core/ml_strategy.py`
- Dependencies: scikit-learn, xgboost, joblib
- Dashboard: ML predictions panel + strategy ensemble info

### [2026-04-29] v0.4.0 — Self-Learning + Regime Detection
- Added `agents/learning_agent.py` with trade analysis + regime detection
- Market regimes: trending_up, trending_down, ranging, volatile
- Strategy weight optimization via EMA-smoothed scoring
- Dashboard: AI Learning Engine + Insights panels
- State persistence: `db/learning_state.json`

### [2026-04-29] v0.3.0 — News Sentiment + Dashboard
- Added `core/news_fetcher.py` (4 RSS feeds + CoinGecko + Fear&Greed)
- Added `core/sentiment.py` (lexicon-based crypto sentiment analyzer)
- Added `agents/sentiment_agent.py`
- Full web dashboard: FastAPI + WebSocket + real-time UI
- Signal modification based on sentiment scores

### [2026-04-29] v0.2.0 — Strategy Engine + Risk Management
- 4 base strategies: EMA Crossover, RSI, MACD, Bollinger
- Ensemble voting with backtest-weighted scores
- Risk manager: position limits, daily loss caps, ATR stops
- Paper trading engine with simulated fills
- SQLite storage for trade history

### [2026-04-29] v0.1.0 — Foundation
- Market data agent (Binance public API)
- OHLCV fetching + technical indicators (pandas-ta)
- Portfolio tracking + P&L calculation
- Configuration system (pydantic + .env)
- Terminal dashboard (Rich)
