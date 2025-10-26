import asyncio
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Any, NamedTuple


class CachedValue(NamedTuple):
    task: asyncio.Task
    start_time: float


class AsyncTTLCache:
    def __init__(self, ttl: float) -> None:
        self.cache: dict[str, CachedValue] = {}
        self.caching_duration = ttl

    async def call_cached(self, cache_key: str, func: Callable[[], Coroutine]) -> Any:
        if self.is_key_stale(cache_key):
            # True from is_key_stale guarantees that key exists
            del self.cache[cache_key]
        if cache_key not in self.cache:
            task = asyncio.create_task(func())
            self.cache[cache_key] = CachedValue(task, time.monotonic())
        else:
            task = self.cache[cache_key].task
        return await task

    def is_key_stale(self, key: str) -> bool:
        return (
            key in self.cache
            and self.cache[key].start_time + self.caching_duration < time.monotonic()
        )


class AsyncTTLCacheThreadsafe:
    def __init__(self, caching_duration: float) -> None:
        self.cache: dict[str, CachedValue] = {}
        self.lock = threading.Lock()
        self.caching_duration = caching_duration

    async def call_cached(self, cache_key: str, func: Callable[[], Coroutine]) -> Any:
        with self.lock:
            # only quick operations here -> lock is held for a short time
            if self.is_key_stale(cache_key):
                # True from is_key_stale guarantees that key exists
                del self.cache[cache_key]
            if cache_key not in self.cache:
                task = asyncio.create_task(func())
                self.cache[cache_key] = CachedValue(
                    task=task, start_time=time.monotonic()
                )
            else:
                task = self.cache[cache_key].task
        task_loop = task.get_loop()
        if task_loop is asyncio.get_running_loop():
            return await task
        # task is not from same event loop -> we need to ask the other loop nicely

        async def _await_task() -> Any:
            return await task

        try:
            concurrent_future = asyncio.run_coroutine_threadsafe(
                _await_task(), task_loop
            )
        except RuntimeError as exc:
            if exc.args != ["Event loop is closed"]:
                raise
            # Task should be done, unless the other event loop was closed prematurely
            return task.result()
        # turn concurrent future to a future that can be awaited without blocking
        return await asyncio.wrap_future(concurrent_future)

    def is_key_stale(self, key: str) -> bool:
        return (
            key in self.cache
            and self.cache[key].start_time + self.caching_duration < time.monotonic()
        )
