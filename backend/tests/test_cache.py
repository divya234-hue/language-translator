import threading

import pytest

from app.services import translator
from app.services.cache import InMemoryTTLCache, get_cache, make_cache_key


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_hit_and_miss():
    cache = InMemoryTTLCache(max_entries=10, ttl_seconds=60)
    assert cache.get("k") is None
    cache.set("k", "v")
    assert cache.get("k") == "v"


def test_entry_expires_after_ttl():
    clock = FakeClock()
    cache = InMemoryTTLCache(max_entries=10, ttl_seconds=60, clock=clock)
    cache.set("k", "v")
    clock.now += 59.9
    assert cache.get("k") == "v"
    clock.now += 0.1
    assert cache.get("k") is None
    assert len(cache) == 0  # expired entry was removed


def test_lru_evicts_only_the_least_recently_used():
    cache = InMemoryTTLCache(max_entries=2, ttl_seconds=60)
    cache.set("a", "1")
    cache.set("b", "2")
    cache.get("a")  # "a" is now most recently used
    cache.set("c", "3")  # evicts "b", not everything
    assert cache.get("a") == "1"
    assert cache.get("b") is None
    assert cache.get("c") == "3"
    assert len(cache) == 2


def test_zero_size_disables_cache():
    cache = InMemoryTTLCache(max_entries=0, ttl_seconds=60)
    cache.set("k", "v")
    assert cache.get("k") is None


def test_concurrent_access_is_safe():
    cache = InMemoryTTLCache(max_entries=50, ttl_seconds=60)
    errors = []

    def worker(n):
        try:
            for i in range(500):
                cache.set(f"{n}-{i}", "v")
                cache.get(f"{n}-{i - 1}")
        except Exception as e:  # pragma: no cover - only on failure
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(cache) == 50


def test_cache_key_does_not_contain_text():
    key = make_cache_key("secret text", "en", "fr")
    assert "secret" not in key and len(key) == 64


def test_cache_is_built_from_settings(configure):
    configure(cache_max_entries=1)
    cache = get_cache()
    cache.set("a", "1")
    cache.set("b", "2")
    assert len(cache) == 1


@pytest.mark.anyio
async def test_translate_text_uses_cache_and_respects_ttl(monkeypatch):
    calls = []

    def fake_run_model(pair, sentences):
        calls.append(pair)
        return ["Bonjour"]

    clock = FakeClock()
    cache = InMemoryTTLCache(max_entries=10, ttl_seconds=60, clock=clock)
    monkeypatch.setattr(translator, "get_cache", lambda: cache)
    monkeypatch.setattr(translator, "_run_model", fake_run_model)

    assert await translator.translate_text("Hello", "en", "fr") == "Bonjour"
    assert await translator.translate_text("Hello", "en", "fr") == "Bonjour"
    assert calls == ["en-fr"]  # second call was a cache hit

    clock.now += 61
    await translator.translate_text("Hello", "en", "fr")
    assert calls == ["en-fr", "en-fr"]  # expired, so translated again


@pytest.mark.anyio
async def test_same_text_for_different_targets_is_cached_separately(fake_models):
    assert await translator.translate_text("Hello", "en", "fr") == "[en-fr]Hello"
    assert await translator.translate_text("Hello", "en", "de") == "[en-de]Hello"
    assert await translator.translate_text("Hello", "en", "fr") == "[en-fr]Hello"
    assert len(get_cache()) == 2
