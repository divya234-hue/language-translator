import torch
from fastapi.testclient import TestClient

from app.main import app
from app.services import translator


def test_installed_torch_can_load_bin_weights():
    # Guards the lock file: transformers refuses .bin weights on torch < 2.6.
    assert translator.torch_can_load_bin_weights(torch.__version__)


def test_torch_version_check():
    assert not translator.torch_can_load_bin_weights("2.4.1+cpu")
    assert not translator.torch_can_load_bin_weights("2.5.1")
    assert translator.torch_can_load_bin_weights("2.6.0")
    assert translator.torch_can_load_bin_weights("2.16.0+cpu")


def test_not_ready_before_startup():
    # Without the lifespan (no "with"), startup has not run.
    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_ready_after_startup_even_though_models_load_lazily():
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["loaded_models"] == []


def test_ready_lists_loaded_models(fake_models):
    with TestClient(app) as client:
        client.post("/api/translate", json={"text": "Hi", "source_language": "en", "target_language": "fr"})
        body = client.get("/ready").json()
    assert body["loaded_models"] == ["en-fr"]


def test_old_torch_is_alive_but_not_ready(monkeypatch):
    monkeypatch.setattr(translator.torch, "__version__", "2.4.1+cpu")
    with TestClient(app) as client:
        ready = client.get("/ready")
        health = client.get("/health")
    assert health.status_code == 200
    assert ready.status_code == 503
    assert "torch 2.4.1+cpu is too old" in ready.json()["reasons"][0]


def test_cuda_requested_without_gpu_is_not_ready(configure, monkeypatch):
    configure(model_device="cuda")
    monkeypatch.setattr(translator.torch.cuda, "is_available", lambda: False)
    with TestClient(app) as client:
        ready = client.get("/ready")
    assert ready.status_code == 503
    assert "MODEL_DEVICE=cuda" in ready.json()["reasons"][0]
