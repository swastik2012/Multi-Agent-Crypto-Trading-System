"""
MATIS Configuration — Central settings loaded from environment variables.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict
from dotenv import load_dotenv

# ─── Resolve Paths ───────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
PAIRS_PATH = PROJECT_ROOT / "config" / "pairs.json"
DB_DIR = PROJECT_ROOT / "db"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create dirs if missing
DB_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Load .env
load_dotenv(ENV_PATH)


# ─── Trading Pair Definition ─────────────────────────────────────────────────

@dataclass
class TradingPair:
    symbol: str
    base: str
    quote: str
    min_qty: float
    price_precision: int
    qty_precision: int
    coindcx_market: str
    enabled: bool = True


def load_pairs() -> List[TradingPair]:
    """Load trading pairs from pairs.json."""
    if not PAIRS_PATH.exists():
        raise FileNotFoundError(f"Pairs config not found: {PAIRS_PATH}")
    with open(PAIRS_PATH, "r") as f:
        raw = json.load(f)
    return [TradingPair(**p) for p in raw if p.get("enabled", True)]


# ─── Settings Dataclass ──────────────────────────────────────────────────────

@dataclass
class Settings:
    # Trading Mode
    trading_mode: str = "paper"  # paper | live

    # CoinDCX API
    coindcx_api_key: str = ""
    coindcx_api_secret: str = ""

    # Paper Trading
    initial_balance: float = 10_000.0
    max_risk_per_trade: float = 0.02       # 2%
    daily_loss_limit: float = 0.05          # 5%
    max_open_positions: int = 3

    # Data
    binance_base_url: str = "https://api.binance.com"
    ohlcv_interval: str = "1m"
    ohlcv_limit: int = 200

    # Loop
    loop_interval_seconds: int = 60

    # Logging
    log_level: str = "INFO"

    # Paths
    db_path: Path = field(default_factory=lambda: DB_DIR / "matis.db")
    logs_dir: Path = field(default_factory=lambda: LOGS_DIR)

    # Trading Pairs
    pairs: List[TradingPair] = field(default_factory=list)

    # Risk Management
    default_stop_loss_pct: float = 0.02     # 2% stop loss
    default_take_profit_pct: float = 0.04   # 4% take profit (2:1 RR)
    trade_cooldown_seconds: int = 300       # 5 min between trades per pair
    slippage_pct: float = 0.001             # 0.1% simulated slippage
    trading_fee_pct: float = 0.001          # 0.1% fee per side

    # Strategy (EMA Crossover defaults for Phase 1)
    ema_fast_period: int = 9
    ema_slow_period: int = 21

    @classmethod
    def from_env(cls) -> "Settings":
        """Create Settings from environment variables."""
        settings = cls(
            trading_mode=os.getenv("TRADING_MODE", "paper"),
            coindcx_api_key=os.getenv("COINDCX_API_KEY", ""),
            coindcx_api_secret=os.getenv("COINDCX_API_SECRET", ""),
            initial_balance=float(os.getenv("INITIAL_BALANCE", "10000")),
            max_risk_per_trade=float(os.getenv("MAX_RISK_PER_TRADE", "0.02")),
            daily_loss_limit=float(os.getenv("DAILY_LOSS_LIMIT", "0.05")),
            max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", "3")),
            binance_base_url=os.getenv("BINANCE_BASE_URL", "https://api.binance.com"),
            ohlcv_interval=os.getenv("OHLCV_INTERVAL", "1m"),
            ohlcv_limit=int(os.getenv("OHLCV_LIMIT", "200")),
            loop_interval_seconds=int(os.getenv("LOOP_INTERVAL_SECONDS", "60")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
        # Load trading pairs
        try:
            settings.pairs = load_pairs()
        except FileNotFoundError:
            settings.pairs = []
        return settings

    @property
    def pair_symbols(self) -> List[str]:
        """Get list of enabled pair symbols."""
        return [p.symbol for p in self.pairs]

    def get_pair(self, symbol: str) -> TradingPair:
        """Get pair config by symbol."""
        for p in self.pairs:
            if p.symbol == symbol:
                return p
        raise ValueError(f"Unknown pair: {symbol}")


# ─── Global Settings Instance ────────────────────────────────────────────────

settings = Settings.from_env()
