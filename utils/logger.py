"""
MATIS Logger — Structured logging with loguru.

Provides separate log files for trading activity, errors, and agent decisions.
Console output uses rich formatting for readability.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(log_dir: Path, log_level: str = "INFO") -> None:
    """
    Configure loguru with:
    - Colored console output
    - trading.log — all trading activity
    - errors.log — ERROR+ only
    - agents.log — agent decisions and reasoning
    """
    # Remove default handler
    logger.remove()

    # ── Console Handler ──────────────────────────────────────────────────
    logger.add(
        sys.stderr,
        level=log_level,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # ── Trading Log ──────────────────────────────────────────────────────
    logger.add(
        str(log_dir / "trading.log"),
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        filter=lambda record: "agent" not in record["name"],
    )

    # ── Error Log ────────────────────────────────────────────────────────
    logger.add(
        str(log_dir / "errors.log"),
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}\n{exception}",
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        backtrace=True,
        diagnose=True,
    )

    # ── Agent Decision Log ───────────────────────────────────────────────
    logger.add(
        str(log_dir / "agents.log"),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function} | {message}",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        filter=lambda record: "agent" in record["name"],
    )

    logger.info("📋 Logging initialized | level={} | dir={}", log_level, log_dir)


def get_logger(name: str):
    """Get a named logger instance."""
    return logger.bind(name=name)
