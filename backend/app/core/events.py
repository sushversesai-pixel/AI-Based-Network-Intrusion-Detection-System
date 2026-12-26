"""In-process pub/sub event bus used by SSE and background workers."""
from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any


class EventBus:
    def __init__(self, queue_size: int = 200) -> None:
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._lock = threading.Lock()
        self._queue_size = queue_size

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        event = {"type": event_type, "ts": datetime.now(timezone.utc).isoformat(), "data": data}
        with self._lock:
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            try:
                loop.call_soon_threadsafe(self._put, queue, event)
            except RuntimeError:
                # Event loop already closed; subscriber will be cleaned up.
                continue

    @staticmethod
    def _put(queue: asyncio.Queue, event: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:  # pragma: no cover
            pass

    async def subscribe(self, heartbeat_seconds: float = 15.0) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        entry = (loop, queue)
        with self._lock:
            self._subscribers.add(entry)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    yield event
                except asyncio.TimeoutError:
                    yield {"type": "heartbeat", "ts": datetime.now(timezone.utc).isoformat(), "data": {}}
        finally:
            with self._lock:
                self._subscribers.discard(entry)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)


bus = EventBus()
