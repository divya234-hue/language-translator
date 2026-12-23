from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.exceptions import (
    IncompatibleRuntimeError,
    InferenceError,
    InvalidLanguagePairError,
    ModelUnavailableError,
    SameLanguageError,
)
from app.main import app
from app.routes.errors import status_for
from app.services import translator

client = TestClient(app)
PAYLOAD = {"text": "Hello", "source_language": "en", "target_language": "fr"}
SECRET = r"C:\internal\path secret-token-123"


def test_services_do_not_import_http_exceptions():
    services = Path(__file__).resolve().parents[1] / "app" / "services"
    for path in services.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "HTTPException" not in source, path.name
        assert "fastapi" not in source, path.name


@pytest.mark.parametrize(
    "exc,status",
    [
        (SameLanguageError(), 400),
        (InvalidLanguagePairError(), 400),
        (ModelUnavailableError(), 503),
        (IncompatibleRuntimeError(), 503),
        (InferenceError(), 500),
    ],
)
def test_status_mapping(exc, status):
    assert status_for(exc) == status


def test_model_load_failure_returns_503_without_internal_details(monkeypatch):
    def broken_load(name, **kwargs):
        raise OSError(f"cannot read {SECRET}")

    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", broken_load)
    monkeypatch.setattr(translator.MarianTokenizer, "from_pretrained", lambda name, **kwargs: object())

    response = client.post("/api/translate", json=PAYLOAD)

    assert response.status_code == 503
    assert response.json() == {"detail": ModelUnavailableError.public_message}
    assert "secret" not in response.text
    assert translator.loaded_models() == []  # a failed load is not cached


def test_inference_failure_returns_500_without_internal_details(fake_models, monkeypatch):
    def broken_generate(model, tokenizer, texts):
        raise RuntimeError(f"CUDA error at {SECRET}")

    monkeypatch.setattr(translator, "_generate", broken_generate)

    response = client.post("/api/translate", json=PAYLOAD)

    assert response.status_code == 500
    assert response.json() == {"detail": InferenceError.public_message}
    assert "secret" not in response.text


def test_unhandled_exception_returns_generic_500_with_request_id(monkeypatch):
    async def explode(*args, **kwargs):
        raise ValueError(SECRET)

    monkeypatch.setattr("app.routes.translation.translate_text", explode)

    response = client.post("/api/translate", json=PAYLOAD)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert response.headers["X-Request-ID"]
    assert "secret" not in response.text


def test_validation_error_does_not_echo_the_text():
    response = client.post("/api/translate", json={**PAYLOAD, "text": "x" * 1001})
    assert response.status_code == 422
    assert "x" * 50 not in response.text
    assert set(response.json()["detail"][0]) == {"loc", "msg", "type"}


def test_old_torch_cannot_load_models(monkeypatch, fake_models):
    monkeypatch.setattr(translator.torch, "__version__", "2.4.1+cpu")
    response = client.post("/api/translate", json=PAYLOAD)
    assert response.status_code == 503
    assert response.json() == {"detail": IncompatibleRuntimeError.public_message}


def test_failed_model_load_is_retried_on_the_next_request(fake_models, monkeypatch):
    working_load = translator.MarianMTModel.from_pretrained
    attempts = []

    def flaky_load(name, **kwargs):
        attempts.append(name)
        if len(attempts) == 1:
            raise OSError("network down")
        return working_load(name, **kwargs)

    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", flaky_load)

    assert client.post("/api/translate", json=PAYLOAD).status_code == 503
    second = client.post("/api/translate", json=PAYLOAD)
    assert second.status_code == 200
    assert second.json()["translated_text"] == "[en-fr]Hello"
    assert len(attempts) == 2


def test_model_returning_wrong_number_of_outputs_is_an_inference_error(fake_models, monkeypatch):
    monkeypatch.setattr(translator, "_generate", lambda model, tokenizer, texts: [])
    response = client.post("/api/translate", json=PAYLOAD)
    assert response.status_code == 500
    assert response.json() == {"detail": InferenceError.public_message}


def test_failed_translation_is_not_cached(fake_models, monkeypatch):
    real_generate = translator._generate

    def broken_generate(model, tokenizer, texts):
        raise RuntimeError("boom")

    monkeypatch.setattr(translator, "_generate", broken_generate)
    assert client.post("/api/translate", json=PAYLOAD).status_code == 500

    monkeypatch.setattr(translator, "_generate", real_generate)
    response = client.post("/api/translate", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json()["translated_text"] == "[en-fr]Hello"
