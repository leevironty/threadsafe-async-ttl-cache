import asyncio
import threading
from typing import TYPE_CHECKING

from async_ttl_cache import AsyncTTLCacheThreadsafe

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


class CallCounter:
    def __init__(self) -> None:
        self.call_count: int = 0
        self.lock = threading.Lock()

    def get_callable(self, delay: float) -> Callable[[], Coroutine]:
        async def wrapped() -> int:
            if delay > 0:
                await asyncio.sleep(delay)
            with self.lock:
                self.call_count += 1
                return self.call_count

        return wrapped


async def test_sequential() -> None:
    """Sequential calls should be cached."""
    cache = AsyncTTLCacheThreadsafe(ttl=0.1)
    counter = CallCounter()

    res1 = await cache.call_cached("1", counter.get_callable(0))
    res2 = await cache.call_cached("1", counter.get_callable(0))
    res3 = await cache.call_cached("2", counter.get_callable(0))
    assert res1 == 1
    assert res2 == 1
    assert res3 == 2
    assert counter.call_count == 2


async def test_concurrent() -> None:
    """Concurrent calls should be cached."""
    cache = AsyncTTLCacheThreadsafe(ttl=0.1)
    counter = CallCounter()

    res = await asyncio.gather(
        cache.call_cached("2", counter.get_callable(0.1)),
        cache.call_cached("2", counter.get_callable(0.2)),
        cache.call_cached("1", counter.get_callable(0)),
        cache.call_cached("1", counter.get_callable(0.1)),
    )
    assert res == [2, 2, 1, 1]
    assert counter.call_count == 2


async def test_ttl() -> None:
    """Cached values should expire."""
    cache = AsyncTTLCacheThreadsafe(ttl=0.1)
    counter = CallCounter()

    res1 = await asyncio.gather(
        cache.call_cached("1", counter.get_callable(0)),
        cache.call_cached("1", counter.get_callable(0.1)),
    )
    assert res1 == [1, 1]
    assert counter.call_count == 1
    await asyncio.sleep(0.11)
    res2 = await asyncio.gather(
        cache.call_cached("1", counter.get_callable(0)),
        cache.call_cached("1", counter.get_callable(0.1)),
    )
    assert res2 == [2, 2]
    assert counter.call_count == 2


async def test_thread_safety() -> None:
    """Caching should work across event loops / threads."""
    cache = AsyncTTLCacheThreadsafe(ttl=1)
    counter = CallCounter()

    other_runner = asyncio.Runner()
    other_loop = other_runner.get_loop()
    other_loop_ready = threading.Event()
    stop_other_loop_event = asyncio.Event()

    def run_other_loop() -> None:
        with other_runner as runner:
            other_loop_ready.set()
            runner.run(stop_other_loop_event.wait())

    # as a daemon so that we won't accidentally prevent tests
    # from finishing
    thread = threading.Thread(target=run_other_loop, daemon=True)
    thread.start()

    other_loop_ready.wait()

    def call_this(key: str, delay: float) -> Coroutine:
        return cache.call_cached(key, counter.get_callable(delay))

    def call_other(key: str, delay: float) -> asyncio.Future:
        return asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(
                cache.call_cached(key, counter.get_callable(delay)), other_loop
            )
        )

    res = await asyncio.gather(
        call_other("1", 0.1),
        call_this("1", 0.1),
    )
    assert res == [1, 1]
    res = await asyncio.gather(
        call_this("2", 0.1),
        call_other("2", 0.1),
        call_other("1", 0),
        call_this("1", 0),
    )
    assert res == [2, 2, 1, 1]

    assert counter.call_count == 2

    other_loop.call_soon_threadsafe(stop_other_loop_event.set)
    thread.join(timeout=0.1)

    res = await call_this("1", 0)
    assert res == 1


if __name__ == "__main__":
    asyncio.run(test_thread_safety())
