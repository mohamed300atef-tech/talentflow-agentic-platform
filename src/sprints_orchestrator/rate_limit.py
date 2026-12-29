"""Thread-safe Sliding-Window Rate Limiter for FastAPI Endpoints.

Protects LLM-backed endpoints (`/chat`, `/hitl/resume`) from abuse and runaway Groq API
costs while exposing standard `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and
`Retry-After` HTTP headers.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException, Request, Response, status


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """In-process sliding-window rate limiter keyed by user identity or client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, *, limit_override: int | None = None) -> RateLimitDecision:
        limit = max(1, limit_override or self.max_requests)
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )
            bucket.append(now)
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=max(0, limit - len(bucket)),
                retry_after_seconds=0,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def _configured_rate_limit() -> int:
    raw = os.getenv("TALENTFLOW_RATE_LIMIT_PER_MIN", "60").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 60


GLOBAL_RATE_LIMITER = SlidingWindowRateLimiter(max_requests=_configured_rate_limit(), window_seconds=60)


def enforce_rate_limit(request: Request, response: Response, *, identity: str | None = None) -> None:
    """FastAPI helper that enforces sliding-window rate limiting and attaches headers."""
    if os.getenv("TALENTFLOW_RATE_LIMIT_DISABLED", "false").strip().lower() in ("1", "true", "yes"):
        return
    client_host = request.client.host if request.client else "unknown"
    bucket_key = f"{identity or client_host}:{request.url.path}"
    decision = GLOBAL_RATE_LIMITER.check(bucket_key, limit_override=_configured_rate_limit())
    response.headers["X-RateLimit-Limit"] = str(decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({decision.limit} requests/min). Retry after {decision.retry_after_seconds}s.",
            headers={
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
