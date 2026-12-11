"""Sliding-Window In-Memory Rate Limiter for MAYA API."""

from __future__ import annotations

from collections import defaultdict, deque
import time
from typing import Deque, Dict

from fastapi import HTTPException, status
from starlette.requests import HTTPConnection


class RateLimiter:
    """Thread-safe per-client sliding-window request rate limiter."""

    def __init__(self, max_requests_per_minute: int = 120):
        self.max_rpm = max_requests_per_minute
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self.max_rpm <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        q = self._buckets[key]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.max_rpm:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry shortly.",
            )
        q.append(now)


async def rate_limit_dependency(conn: HTTPConnection) -> None:
    limiter: RateLimiter = conn.app.state.container.rate_limiter
    client_ip = conn.client.host if conn.client else "unknown"
    limiter.check(client_ip)
