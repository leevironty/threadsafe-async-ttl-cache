import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


class CachedValue(NamedTuple):
    task: asyncio.Task
    start_time: float


class AsyncTTLCache:
    def __init__(self, ttl: float) -> None:
        self._cache: dict[str, CachedValue] = {}
        self.ttl = ttl

    async def call_cached(self, key: str, func: Callable[[], Coroutine]) -> Any:  # noqa: ANN401
        if self._is_key_stale(key):
            # True from is_key_stale guarantees that key exists
            del self._cache[key]
        if key not in self._cache:
            task = asyncio.create_task(func())
            self._cache[key] = CachedValue(task, time.monotonic())
        else:
            task = self._cache[key].task
        return await task

    def _is_key_stale(self, key: str) -> bool:
        return (
            key in self._cache
            and self._cache[key].start_time + self.ttl < time.monotonic()
        )

# Note: not implementing with inheritance, as a single class is easier to steal
# to other repos without adding a dependency.
class AsyncTTLCacheThreadsafe:
    def __init__(self, ttl: float) -> None:
        self._cache: dict[str, CachedValue] = {}
        self._lock = threading.Lock()
        self.ttl = ttl

    async def call_cached(self, cache_key: str, func: Callable[[], Coroutine]) -> Any:  # noqa: ANN401
        with self._lock:
            # only quick operations here -> lock is held for a short time
            if self._is_key_stale(cache_key):
                # True from is_key_stale guarantees that key exists
                del self._cache[cache_key]
            if cache_key not in self._cache:
                task = asyncio.create_task(func())
                self._cache[cache_key] = CachedValue(
                    task=task, start_time=time.monotonic()
                )
            else:
                task = self._cache[cache_key].task
        task_loop = task.get_loop()
        if task_loop is asyncio.get_running_loop():
            return await task
        # task is not from same event loop -> we need to ask the other loop nicely

        async def _await_task() -> Any:  # noqa: ANN401
            return await task

        coro = _await_task()
        try:
            concurrent_future = asyncio.run_coroutine_threadsafe(coro, task_loop)
        except RuntimeError as exc:
            coro.close()
            if exc.args != ("Event loop is closed",):
                raise
            # Task should be done, unless the other event loop was closed prematurely
            return task.result()
        # turn concurrent future to a future that can be awaited without blocking
        return await asyncio.wrap_future(concurrent_future)

    def _is_key_stale(self, key: str) -> bool:
        return (
            key in self._cache
            and self._cache[key].start_time + self.ttl < time.monotonic()
        )
