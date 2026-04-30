# AI Agent Instructions — MATIS Project

## FIRST STEP (MANDATORY)
**Read `PROJECT_MEMORY.md` before doing ANYTHING.** It contains the full architecture,
file map, and changelog. This saves you from scanning 5,400+ lines of code.

## LAST STEP (MANDATORY)
**After making ANY code changes, update the Changelog section in `PROJECT_MEMORY.md`.**
Format: `[YYYY-MM-DD] vX.Y.Z — Summary of changes`

## Quick Rules
- Python 3.13, venv at `./venv/`
- Run with: `./venv/bin/python main.py`
- Dashboard: FastAPI on port 8000
- All agents inherit from `agents/base_agent.py`
- Strategies inherit from `core/strategies.py:BaseStrategy`
- New strategies must be registered in `get_default_strategies()`
- Use `loguru` for logging (not stdlib logging)
- Use `aiohttp` for async HTTP (not requests)
- Config via `python-dotenv` + pydantic in `config/settings.py`
- No external ML frameworks beyond scikit-learn + xgboost
- Dashboard is vanilla JS — no React/Vue/Angular
