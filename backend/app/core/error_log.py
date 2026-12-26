"""Bounded in-memory ring buffer of recent application errors for the health panel."""
from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone

_lock = threading.Lock()
_errors: deque[dict] = deque(maxlen=50)


def record_error(source: str, message: str) -> None:
    with _lock:
        _errors.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "message": message[:500],
            }
        )


def recent_errors(limit: int = 10) -> list[dict]:
    with _lock:
        return list(_errors)[:limit]
