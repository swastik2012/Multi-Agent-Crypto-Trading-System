"""
MATIS Base Agent — Abstract base class for all agents.
"""

import time
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Optional
from loguru import logger


class BaseAgent(ABC):
    """Abstract base class for MATIS agents."""

    def __init__(self, name: str):
        self.name = name
        self.log = logger.bind(name=f"agent.{name}")
        self._is_initialized = False
        self._last_execution_time: float = 0
        self._execution_count: int = 0
        self._error_count: int = 0

    async def initialize(self) -> None:
        """Setup resources. Override in subclasses."""
        self._is_initialized = True
        self.log.info("Agent '{}' initialized", self.name)

    @abstractmethod
    async def execute(self, context: dict) -> Any:
        """Main agent logic. Must be implemented by subclasses."""
        pass

    async def shutdown(self) -> None:
        """Cleanup resources. Override in subclasses."""
        self._is_initialized = False
        self.log.info("Agent '{}' shut down (executed {} times, {} errors)",
            self.name, self._execution_count, self._error_count)

    async def safe_execute(self, context: dict) -> Optional[Any]:
        """Execute with error handling and timing."""
        start = time.time()
        try:
            result = await self.execute(context)
            self._execution_count += 1
            self._last_execution_time = time.time() - start
            return result
        except Exception as e:
            self._error_count += 1
            self._last_execution_time = time.time() - start
            self.log.error("Agent '{}' execution failed: {}", self.name, e)
            return None

    @property
    def status(self) -> dict:
        return {
            "name": self.name,
            "initialized": self._is_initialized,
            "executions": self._execution_count,
            "errors": self._error_count,
            "last_execution_ms": round(self._last_execution_time * 1000, 1),
        }
