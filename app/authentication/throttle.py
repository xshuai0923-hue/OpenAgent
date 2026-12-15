"""Bounded process-global Local Operator proof throttling."""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable

__all__: tuple[str, ...] = ()


class _ProofThrottle:
    """Apply the fixed single-operator brute-force policy."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        failure_limit: int = 5,
        window_seconds: float = 60.0,
        suppression_seconds: float = 300.0,
        minimum_failure_seconds: float = 0.25,
        maximum_concurrent_attempts: int = 4,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._failure_limit = failure_limit
        self._window_seconds = window_seconds
        self._suppression_seconds = suppression_seconds
        self._minimum_failure_seconds = minimum_failure_seconds
        self._maximum_concurrent_attempts = maximum_concurrent_attempts
        self._failures: deque[float] = deque(maxlen=failure_limit)
        self._suppressed_until = 0.0
        self._in_flight = 0
        self._lock = asyncio.Lock()

    def _expire_state(self, now: float) -> None:
        while self._failures and now - self._failures[0] > self._window_seconds:
            self._failures.popleft()
        if self._suppressed_until and now >= self._suppressed_until:
            self._suppressed_until = 0.0
            self._failures.clear()

    async def verify(
        self,
        operation: Callable[[], bool],
        *,
        count_failure: bool = True,
    ) -> bool:
        started = self._clock()
        permitted = False
        async with self._lock:
            self._expire_state(started)
            if (
                started >= self._suppressed_until
                and self._in_flight < self._maximum_concurrent_attempts
            ):
                self._in_flight += 1
                permitted = True

        success = permitted and operation()
        if permitted:
            async with self._lock:
                now = self._clock()
                if success:
                    self._failures.clear()
                    self._suppressed_until = 0.0
                elif count_failure:
                    self._failures.append(now)
                    if len(self._failures) >= self._failure_limit:
                        self._suppressed_until = now + self._suppression_seconds

        try:
            if not success:
                remaining = self._minimum_failure_seconds - (self._clock() - started)
                if remaining > 0:
                    await self._sleep(remaining)
            return success
        finally:
            if permitted:
                async with self._lock:
                    self._in_flight -= 1

    async def clear(self) -> None:
        async with self._lock:
            self._failures.clear()
            self._suppressed_until = 0.0
            self._in_flight = 0
