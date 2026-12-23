import json
import logging

from fastapi.testclient import TestClient

from app.logging_config import JsonFormatter
from app.main import app

client = TestClient(app)
SECRET_TEXT = "My bank PIN is 4321. Please translate."


def _json_lines(caplog):
    formatter = JsonFormatter()
    return [json.loads(formatter.format(r)) for r in caplog.records]


def test_request_id_is_generated_and_returned():
    response = client.get("/health")
    assert len(response.headers["X-Request-ID"]) == 32


def test_valid_incoming_request_id_is_reused():
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"


def test_unsafe_incoming_request_id_is_replaced():
    response = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert response.headers["X-Request-ID"] != "bad id\nwith newline"
    assert len(response.headers["X-Request-ID"]) == 32


def test_translation_logs_are_json_with_context_and_never_contain_text(fake_models, caplog):
    caplog.set_level(logging.INFO)
    payload = {"text": SECRET_TEXT, "source_language": "en", "target_language": "fr"}

    first = client.post("/api/translate", json=payload, headers={"X-Request-ID": "req-1"})
    second = client.post("/api/translate", json=payload, headers={"X-Request-ID": "req-2"})
    assert first.status_code == second.status_code == 200

    lines = _json_lines(caplog)
    completed = [line for line in lines if line["message"] == "translation completed"]
    assert [(c["request_id"], c["cache"]) for c in completed] == [("req-1", "miss"), ("req-2", "hit")]
    for entry in completed:
        assert entry["pair"] == "en-fr"
        assert isinstance(entry["latency_ms"], float)
        assert entry["chars"] == len(SECRET_TEXT)

    # Logs written inside the worker thread carry the request ID too.
    load = next(line for line in lines if line["message"] == "model loaded")
    assert load["request_id"] == "req-1"

    request_lines = [line for line in lines if line["message"] == "request completed"]
    assert {(r["path"], r["status_code"]) for r in request_lines} == {("/api/translate", 200)}

    everything = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
    assert "PIN" not in everything and "4321" not in everything
    assert "translate." not in everything.replace("translation", "")


def test_formatter_outputs_one_json_object_per_line():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    record.pair = "en-fr"
    line = JsonFormatter().format(record)
    assert "\n" not in line
    data = json.loads(line)
    assert data["message"] == "hello world"
    assert data["pair"] == "en-fr"
    assert data["level"] == "INFO"


def test_model_load_failure_logs_type_and_traceback_but_client_sees_generic_message(monkeypatch, caplog):
    import pickle

    from app.exceptions import ModelUnavailableError
    from app.services import translator

    def failing_load(name, **kwargs):
        raise pickle.UnpicklingError("Cannot use weights_only=True with a checkpoint that is not in the zipfile format")

    monkeypatch.setattr(translator.MarianTokenizer, "from_pretrained", lambda name, **kwargs: object())
    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", failing_load)
    caplog.set_level(logging.INFO)

    response = client.post(
        "/api/translate",
        json={"text": SECRET_TEXT, "source_language": "en", "target_language": "fr"},
        headers={"X-Request-ID": "load-fail-1"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": ModelUnavailableError.public_message}
    assert "zipfile" not in response.text

    lines = _json_lines(caplog)
    failure = next(line for line in lines if line["message"] == "model load failed")
    assert failure["level"] == "ERROR"
    assert failure["request_id"] == "load-fail-1"
    assert failure["model"] == "Helsinki-NLP/opus-mt-en-fr"
    assert failure["revision"] == translator.MODEL_REVISIONS["en-fr"]
    assert failure["exc_type"] == "UnpicklingError"
    assert failure["exc_info"].startswith("Traceback (most recent call last):")
    assert "not in the zipfile format" in failure["exc_info"]

    everything = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
    assert "PIN" not in everything and "4321" not in everything
