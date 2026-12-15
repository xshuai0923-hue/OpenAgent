"""Tests for the bounded proof throttle."""

import asyncio

import pytest

from app.authentication.throttle import _ProofThrottle


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.anyio
async def test_five_failures_suppress_and_success_resets() -> None:
    clock = _Clock()
    sleeps: list[float] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)
        clock.now += delay

    throttle = _ProofThrottle(clock=clock, sleep=sleep)
    calls = 0

    def fail() -> bool:
        nonlocal calls
        calls += 1
        return False

    for _ in range(5):
        assert not await throttle.verify(fail)

    assert calls == 5
    assert not await throttle.verify(fail)
    assert calls == 5
    assert all(delay == pytest.approx(0.25) for delay in sleeps)

    clock.now += 300
    assert await throttle.verify(lambda: True)
    assert not await throttle.verify(fail)
    assert calls == 6


@pytest.mark.anyio
async def test_failures_outside_window_do_not_trigger_suppression() -> None:
    clock = _Clock()

    async def sleep(delay: float) -> None:
        clock.now += delay

    throttle = _ProofThrottle(clock=clock, sleep=sleep)
    calls = 0

    def fail() -> bool:
        nonlocal calls
        calls += 1
        return False

    for _ in range(6):
        assert not await throttle.verify(fail)
        clock.now += 61

    assert calls == 6


@pytest.mark.anyio
async def test_only_four_concurrent_proofs_reach_verification() -> None:
    release = asyncio.Event()
    sleep_started = asyncio.Event()
    sleeping = 0

    async def sleep(delay: float) -> None:
        nonlocal sleeping
        sleeping += 1
        if sleeping == 4:
            sleep_started.set()
        await release.wait()

    throttle = _ProofThrottle(sleep=sleep)
    calls = 0

    def fail() -> bool:
        nonlocal calls
        calls += 1
        return False

    first_four = [asyncio.create_task(throttle.verify(fail)) for _ in range(4)]
    await sleep_started.wait()
    rejected = asyncio.create_task(throttle.verify(fail))
    await asyncio.sleep(0)

    assert calls == 4

    release.set()
    assert await asyncio.gather(*first_four, rejected) == [False] * 5
    assert calls == 4


@pytest.mark.anyio
async def test_uncomparable_proof_does_not_advance_failure_threshold() -> None:
    clock = _Clock()

    async def sleep(delay: float) -> None:
        clock.now += delay

    throttle = _ProofThrottle(clock=clock, sleep=sleep)
    calls = 0

    def reject() -> bool:
        nonlocal calls
        calls += 1
        return False

    for _ in range(6):
        assert not await throttle.verify(reject, count_failure=False)

    assert calls == 6
