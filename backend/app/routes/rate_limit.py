"""Per-client rate limiting for /api/translate.

Sliding window: a client may make RATE_LIMIT_REQUESTS requests in any
RATE_LIMIT_WINDOW_SECONDS period. State lives in this process's memory.

Clients are identified by `request.client.host`:
- Behind a reverse proxy that host is the proxy's IP, so every user would
  share one limit. Uvicorn fixes this when it trusts the proxy: it then
  replaces the client address with the one in X-Forwarded-For. It trusts
  127.0.0.1 by default; for a proxy elsewhere set FORWARDED_ALLOW_IPS (or
  --forwarded-allow-ips) to the proxy's IP. Never trust it from "*" when
  the app is reachable directly, because clients can forge the header.
- With several worker processes (uvicorn --workers N) or replicas, each has
  its own counters, so a client effectively gets N times the limit. An exact
  shared limit needs a shared store such as Redis.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

from app.config import get_settings


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: int):
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"Rate limit exceeded; retry after {retry_after_seconds}s")


class SlidingWindowRateLimiter:
    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ):
        self._max_requests = max_requests
        self._window = window_seconds
        self._clock = clock
        self._max_clients = max_clients
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, client: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds until retry."""
        with self._lock:
            now = self._clock()
            window_start = now - self._window
            hits = self._hits.setdefault(client, deque())
            while hits and hits[0] <= window_start:
                hits.popleft()
            if len(hits) >= self._max_requests:
                return hits[0] + self._window - now
            hits.append(now)
            if len(self._hits) > self._max_clients:
                self._forget_idle_clients(window_start)
            return None

    def _forget_idle_clients(self, window_start: float) -> None:
        # Bounds memory when many different clients have been seen.
        for client in [c for c, h in self._hits.items() if not h or h[-1] <= window_start]:
            del self._hits[client]


_limiter: SlidingWindowRateLimiter | None = None
_limiter_lock = threading.Lock()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _limiter
    with _limiter_lock:
        if _limiter is None:
            settings = get_settings()
            _limiter = SlidingWindowRateLimiter(settings.rate_limit_requests, settings.rate_limit_window_seconds)
        return _limiter


def reset_rate_limiter() -> None:
    global _limiter
    with _limiter_lock:
        _limiter = None


async def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency for rate-limited routes."""
    if not get_settings().rate_limit_enabled:
        return
    client = request.client.host if request.client else "unknown"
    retry_after = get_rate_limiter().hit(client)
    if retry_after is not None:
        raise RateLimitExceeded(max(1, math.ceil(retry_after)))
