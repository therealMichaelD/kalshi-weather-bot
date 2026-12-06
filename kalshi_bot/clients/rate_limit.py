from __future__ import annotations

import asyncio
import time


class TokenBucket:
    def __init__(self, refill_rate: int, capacity: int | None = None) -> None:
        self.refill_rate = max(refill_rate, 1)
        self.capacity = capacity or refill_rate
        self.tokens = float(self.capacity)
        self.updated_at = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.updated_at
        self.updated_at = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)

    async def acquire(self, cost: int = 1) -> None:
        cost = max(cost, 1)
        while True:
            async with self._lock:
                self._refill()
                if self.tokens >= cost:
                    self.tokens -= cost
                    return
                missing = cost - self.tokens
                sleep_seconds = missing / self.refill_rate
            await asyncio.sleep(sleep_seconds)
