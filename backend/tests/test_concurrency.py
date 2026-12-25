"""Proves that inference does not block the event loop and that models load once."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import anyio
import anyio.to_thread
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services import translator


@pytest.mark.anyio
async def test_health_responds_while_translation_is_running(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_run_model(pair_key, sentences):
        started.set()
        release.wait(timeout=10)  # simulates a long model.generate()
        return ["Bonjour"]

    monkeypatch.setattr(translator, "_run_model", slow_run_model)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        translate_task = asyncio.create_task(
            client.post(
                "/api/translate",
                json={
                    "text": "Hello",
                    "source_language": "en",
                    "target_language": "fr",
                },
            )
        )
        try:
            await anyio.to_thread.run_sync(started.wait, 5)
            assert started.is_set(), "translation never started"

            # If inference blocked the event loop, this request could not be
            # served until the translation finished.
            with anyio.fail_after(2):
                health = await client.get("/health")
            assert health.status_code == 200
            assert not translate_task.done(), "translation should still be running"
        finally:
            release.set()

        response = await translate_task
        assert response.status_code == 200
        assert response.json()["translated_text"] == "Bonjour"


def test_model_is_loaded_once_under_concurrent_first_requests(fake_models, monkeypatch):
    load_calls = []

    fake_model = MagicMock()

    def slow_model_load(pair):
        load_calls.append(pair)
        time.sleep(0.2)  # widen the race window
        return fake_model, MagicMock()

    monkeypatch.setattr(fake_models.engine, "load", slow_model_load)

    workers = 8
    barrier = threading.Barrier(workers)

    def first_request():
        barrier.wait()  # all threads start loading at the same moment
        return translator._load_model("en-fr")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: first_request(), range(workers)))

    assert load_calls == ["en-fr"]
    # Every caller got the same model instance.
    assert all(model is fake_model for model, _tokenizer in results)


@pytest.mark.anyio
@pytest.mark.parametrize("limit", [1, 2])
async def test_concurrent_inference_is_limited_by_setting(configure, monkeypatch, limit):
    configure(max_concurrent_translations=limit)

    active = 0
    max_active = 0
    lock = threading.Lock()

    def counting_run_model(pair_key, sentences):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.1)
        with lock:
            active -= 1
        return [s.upper() for s in sentences]

    monkeypatch.setattr(translator, "_run_model", counting_run_model)

    results = await asyncio.gather(*[translator.translate_text(f"text {i}", "en", "fr") for i in range(6)])

    assert results == [f"TEXT {i}" for i in range(6)]
    assert max_active == limit
