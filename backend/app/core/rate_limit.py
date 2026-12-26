"""In-memory sliding-window rate limiter for sensitive endpoints.

Suitable for a single-process local deployment. For multi-worker deployments a
shared store (e.g. Redis) would be required and is intentionally out of scope.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from ..config import get_settings


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window_seconds: float) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= now - window_seconds:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def _client_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    ip = request.client.host if request.client else "unknown"
    # Token-scoped so one user cannot exhaust another user's budget.
    return f"{ip}:{hash(auth) & 0xFFFFFFFF:08x}"


def rate_limit(name: str, limit: int, window_seconds: float = 60.0):
    """FastAPI dependency factory enforcing ``limit`` requests per window."""

    def dependency(request: Request) -> None:
        if not get_settings().rate_limit_enabled:
            return
        allowed, retry_after = limiter.hit(f"{name}:{_client_key(request)}", limit, window_seconds)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {name}. Retry in about {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

    return dependency
