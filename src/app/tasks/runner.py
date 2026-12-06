"""Bounded background ingestion runner with inline mode for tests."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)


class TaskRunner:
    def __init__(self, *, inline: bool = False, concurrency: int = 2) -> None:
        self._inline = inline
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    async def start(self) -> None:
        self._closed = False

    async def submit(self, coro: Coroutine[Any, Any, Any]) -> None:
        if self._closed:
            coro.close()
            raise RuntimeError("task runner is closed")
        if self._inline:
            await coro
            return
        task = asyncio.create_task(self._run(coro))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, coro: Coroutine[Any, Any, Any]) -> None:
        try:
            async with self._semaphore:
                await coro
        except Exception as exc:
            logger.error("background task failed", extra={"error_type": type(exc).__name__})

    async def wait_idle(self, timeout_s: float = 30.0) -> bool:
        if not self._tasks:
            return True
        try:
            await asyncio.wait_for(
                asyncio.gather(*self._tasks, return_exceptions=True), timeout=timeout_s
            )
        except TimeoutError:
            return False
        return True

    async def shutdown(self) -> None:
        self._closed = True
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
