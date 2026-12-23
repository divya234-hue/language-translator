"""Translation cache.

`TranslationCache` is the interface the translator depends on. The in-memory
LRU+TTL implementation below is the only one today; a Redis implementation
would provide the same four methods and be returned by `get_cache()`.
"""

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Protocol

from app.config import get_settings


class TranslationCache(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def clear(self) -> None: ...
    def __len__(self) -> int: ...


def make_cache_key(text: str, source_lang: str, target_lang: str) -> str:
    """Hash text + language pair, so keys have a fixed size and no raw text."""
    raw_key = f"{source_lang}:{target_lang}:{text}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class InMemoryTTLCache:
    """Thread-safe LRU cache whose entries also expire after `ttl_seconds`.

    - LRU: when full, the least recently *used* entry is evicted (not everything).
    - TTL: an entry older than ttl_seconds is treated as missing and removed.
    - A lock guards the OrderedDict because cache calls can come from several
      threads at once.
    """

    def __init__(self, max_entries: int, ttl_seconds: float, clock: Callable[[], float] = time.monotonic):
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._data[key]
                return None
            self._data.move_to_end(key)  # mark as most recently used
            return value

    def set(self, key: str, value: str) -> None:
        if self._max_entries <= 0:
            return
        with self._lock:
            self._data[key] = (self._clock() + self._ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)  # evict least recently used

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


_cache: TranslationCache | None = None
_cache_lock = threading.Lock()


def get_cache() -> TranslationCache:
    global _cache
    with _cache_lock:
        if _cache is None:
            settings = get_settings()
            _cache = InMemoryTTLCache(settings.cache_max_entries, settings.cache_ttl_seconds)
        return _cache


def reset_cache() -> None:
    """Drop the cache instance so the next get_cache() rebuilds it from settings."""
    global _cache
    with _cache_lock:
        _cache = None
