from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import app
from app.services import translator

client = TestClient(app)
ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def _env_example_keys() -> set[str]:
    keys = set()
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(line.split("=", 1)[0].strip())
    return keys


def test_env_example_matches_settings_exactly():
    expected = {name.upper() for name in Settings.model_fields}
    assert _env_example_keys() == expected


def test_env_example_values_are_valid(monkeypatch):
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split("=", 1)
            monkeypatch.setenv(key.strip(), value.strip())
    Settings()  # raises if any example value is invalid


def test_defaults():
    s = Settings()
    assert s.cors_origins == ["http://localhost:5173"]
    assert s.model_device == "auto"
    assert s.max_text_length == 1000


def test_env_overrides_and_comma_separated_origins(configure):
    s = configure(
        cors_origins="http://a.example, http://b.example",
        model_device="cpu",
        max_text_length=50,
        cache_max_entries=7,
        cache_ttl_seconds=2.5,
        rate_limit_requests=3,
        rate_limit_window_seconds=10,
    )
    assert s.cors_origins == ["http://a.example", "http://b.example"]
    assert s.model_device == "cpu"
    assert (s.max_text_length, s.cache_max_entries, s.cache_ttl_seconds) == (50, 7, 2.5)
    assert (s.rate_limit_requests, s.rate_limit_window_seconds) == (3, 10)


@pytest.mark.parametrize(
    "key,value",
    [
        ("MODEL_DEVICE", "tpu"),
        ("MAX_TEXT_LENGTH", "0"),
        ("CACHE_TTL_SECONDS", "-1"),
        ("RATE_LIMIT_REQUESTS", "0"),
    ],
)
def test_invalid_values_are_rejected(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


def test_frontend_reads_text_limit_from_api(configure):
    configure(max_text_length=10)
    body = client.get("/api/languages").json()
    assert body["max_text_length"] == 10


def test_text_limit_follows_setting(configure, monkeypatch):
    configure(max_text_length=10)
    monkeypatch.setattr(translator, "_run_model", lambda pair, sentences: ["ok" for _ in sentences])

    ok = client.post("/api/translate", json={"text": "a" * 10, "source_language": "en", "target_language": "fr"})
    too_long = client.post("/api/translate", json={"text": "a" * 11, "source_language": "en", "target_language": "fr"})

    assert ok.status_code == 200
    assert too_long.status_code == 422
    assert "limit is 10" in too_long.json()["detail"][0]["msg"]


def test_device_auto_falls_back_to_cpu(configure, monkeypatch, real_get_engine):
    import ctranslate2

    configure(model_device="auto")
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    assert translator.resolve_device() == "cpu"


def test_inference_defaults():
    s = Settings()
    assert s.inference_engine == "ctranslate2"
    assert s.preload_models == []
    assert s.models_dir.name == "models"


@pytest.mark.parametrize(
    "key,value",
    [
        ("INFERENCE_ENGINE", "onnx"),
        ("INFERENCE_THREADS", "-1"),
        ("MAX_CONCURRENT_TRANSLATIONS", "0"),
        ("PRELOAD_MODELS", "xx-yy"),
    ],
)
def test_invalid_inference_values_are_rejected(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


def test_measured_concurrency_defaults():
    s = Settings()
    assert (s.inference_threads, s.max_concurrent_translations) == (4, 2)
