import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app

SECRET = "C:/secret/path/model.bin"


def wait_until_ready(client, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get("/ready")
        if response.status_code == 200 or "loading models" not in str(response.json().get("reasons")):
            return response
        time.sleep(0.02)
    raise AssertionError("preload did not finish")


def test_not_ready_before_startup():
    # Without the lifespan (no "with"), startup has not run.
    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_ready_after_startup_without_preloading():
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["engine"] == "ctranslate2"
    assert body["loaded_models"] == []


def test_ready_lists_loaded_models(fake_models):
    with TestClient(app) as client:
        client.post("/api/translate", json={"text": "Hi", "source_language": "en", "target_language": "fr"})
        body = client.get("/ready").json()
    assert body["loaded_models"] == ["en-fr"]


def test_runtime_problem_is_alive_but_not_ready(fake_models):
    fake_models.engine.runtime_problems = ["torch 2.4.1+cpu is too old: torch >= 2.6 is required"]
    with TestClient(app) as client:
        ready = client.get("/ready")
        health = client.get("/health")
    assert health.status_code == 200
    assert ready.status_code == 503
    assert "torch 2.4.1+cpu is too old" in ready.json()["reasons"][0]


def test_any_missing_converted_model_makes_the_app_not_ready(real_get_engine, configure, tmp_path, caplog):
    # Strict readiness: with CTranslate2, all 8 converted models must exist.
    configure(models_dir=tmp_path / "empty")
    with TestClient(app) as client:
        ready = client.get("/ready")
        health = client.get("/health")
    assert health.status_code == 200
    assert ready.status_code == 503
    reasons = ready.json()["reasons"]
    assert "converted model missing for en-fr: run python -m app.convert_models" in reasons
    assert sum("converted model missing" in r for r in reasons) == 8
    assert str(tmp_path) not in str(reasons)  # no server paths in the response
    record = next(r for r in caplog.records if r.getMessage() == "startup checks failed; not ready")
    assert len(record.problems) == 8


def test_cuda_requested_without_gpu_is_not_ready(real_get_engine, configure, monkeypatch):
    import ctranslate2

    configure(model_device="cuda")
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    with TestClient(app) as client:
        ready = client.get("/ready")
    assert ready.status_code == 503
    assert "MODEL_DEVICE=cuda" in ready.json()["reasons"][0]


# --- PRELOAD_MODELS ----------------------------------------------------------


def test_ready_stays_503_until_preloaded_models_have_loaded(fake_models, configure, monkeypatch):
    configure(preload_models="en-fr,hi-en")
    release = threading.Event()
    real_load = fake_models.engine.load

    def slow_load(pair):
        assert release.wait(5)
        return real_load(pair)

    monkeypatch.setattr(fake_models.engine, "load", slow_load)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200  # alive while loading
        loading = client.get("/ready")
        assert loading.status_code == 503
        assert loading.json()["reasons"] == ["loading models: en-fr, hi-en"]
        release.set()
        ready = wait_until_ready(client)
    assert ready.status_code == 200
    assert ready.json()["loaded_models"] == ["en-fr", "hi-en"]


def test_failed_preload_names_the_pair_hides_details_and_keeps_serving(fake_models, configure, monkeypatch, caplog):
    configure(preload_models="hi-en,en-fr")
    real_load = fake_models.engine.load

    def load(pair):
        if pair == "hi-en":
            raise OSError(f"cannot read {SECRET}")
        return real_load(pair)

    monkeypatch.setattr(fake_models.engine, "load", load)
    with TestClient(app) as client:
        ready = wait_until_ready(client)
        health = client.get("/health")
        direct = client.post("/api/translate", json={"text": "Hi", "source_language": "en", "target_language": "fr"})

    assert ready.status_code == 503
    assert ready.json()["reasons"] == ["model failed to load: hi-en"]
    assert "secret" not in ready.text
    assert health.status_code == 200  # the process stays alive
    assert direct.status_code == 200  # the other model still serves
    # The details are in the server log, with the traceback.
    failure = next(r for r in caplog.records if r.getMessage() == "model load failed")
    assert failure.exc_info is not None
    finished = next(r for r in caplog.records if r.getMessage() == "preload finished")
    assert finished.failed == ["hi-en"]


def test_no_preload_when_startup_checks_fail(fake_models, configure):
    configure(preload_models="all")
    fake_models.engine.runtime_problems = ["ctranslate2 is not installed"]
    with TestClient(app) as client:
        reasons = client.get("/ready").json()["reasons"]
    assert reasons == ["ctranslate2 is not installed"]
    assert fake_models.loads == []


@pytest.mark.parametrize(
    "value,expected",
    [
        ("none", []),
        ("", []),
        ("ALL", ["en-fr", "fr-en", "en-de", "de-en", "en-es", "es-en", "en-hi", "hi-en"]),
        (" en-fr , hi-en,en-fr", ["en-fr", "hi-en"]),
    ],
)
def test_preload_models_setting(configure, value, expected):
    settings = configure(preload_models=value)
    assert sorted(settings.preload_models) == sorted(expected)
    assert len(settings.preload_models) == len(set(settings.preload_models))


def test_preload_models_rejects_unknown_pairs(monkeypatch):
    from pydantic import ValidationError

    from app.config import Settings

    monkeypatch.setenv("PRELOAD_MODELS", "en-fr,fr-hi")
    with pytest.raises(ValidationError, match="fr-hi"):
        Settings()
