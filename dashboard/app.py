"""
MATIS Dashboard — FastAPI web server with WebSocket for real-time updates.
"""

import json
import asyncio
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from loguru import logger

from dashboard.state import DashboardState

log = logger.bind(name="dashboard")

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="MATIS Dashboard", version="0.2.0")
state = DashboardState()

# Serve static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the dashboard HTML."""
    index_path = STATIC_DIR / "index.html"
    return FileResponse(str(index_path))


@app.get("/api/state")
async def get_state():
    """Get full dashboard state."""
    return state.get_full_state()


@app.get("/api/market")
async def get_market():
    return {"market_data": state.market_data}


@app.get("/api/portfolio")
async def get_portfolio():
    return {"portfolio": state.portfolio}


@app.get("/api/trades")
async def get_trades():
    return {"trades": state.trades}


@app.get("/api/strategies")
async def get_strategies():
    return {
        "strategies": state.strategies,
        "signals": state.strategy_signals,
        "backtest_results": state.backtest_results,
        "ensemble_signals": state.ensemble_signals,
    }


@app.get("/api/agents")
async def get_agents():
    return {"activity": state.agent_activity}


@app.get("/api/risk")
async def get_risk():
    return {"risk": state.risk_summary}


@app.get("/api/sentiment")
async def get_sentiment():
    return {
        "sentiment": state.sentiment,
        "news_feed": state.news_feed,
        "sources": state.news_sources,
    }


@app.get("/api/learning")
async def get_learning():
    return {"learning": state.learning}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket endpoint for real-time updates."""
    await ws.accept()
    state.register_ws(ws)
    log.info("WebSocket client connected")

    try:
        # Send initial state
        await ws.send_json(state.get_full_state())

        # Keep connection alive and push updates
        last_iteration = state.iteration
        while True:
            await asyncio.sleep(1)
            if state.iteration != last_iteration:
                last_iteration = state.iteration
                try:
                    await ws.send_json(state.get_full_state())
                except Exception:
                    break
    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
    except Exception as e:
        log.warning("WebSocket error: {}", e)
    finally:
        state.unregister_ws(ws)
