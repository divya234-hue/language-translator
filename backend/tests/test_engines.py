"""The two inference engines, with their model libraries replaced by fakes."""

import json
import logging
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.exceptions import ModelUnavailableError
from app.main import app
from app.services import engines, model_store, translator
from app.services.languages import MODEL_REVISIONS
from tests.model_helpers import make_converted_model

PAYLOAD = {"text": "Hello", "source_language": "en", "target_language": "fr"}


class CharTokenizer:
    """Tokenizes characters; decodes upper-case so the round trip is visible."""

    def __call__(self, texts):
        return {"input_ids": [[ord(c) for c in t] for t in texts]}

    def convert_ids_to_tokens(self, ids):
        return [chr(i) for i in ids]

    def convert_tokens_to_ids(self, tokens):
        return [ord(t) for t in tokens]

    def batch_decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return ["".join(chr(i) for i in seq).upper() for seq in ids]


class RecordingTranslator:
    """Stands in for ctranslate2.Translator."""

    instances: list = []

    def __init__(self, path, **kwargs):
        self.path, self.kwargs, self.calls = path, kwargs, []
        RecordingTranslator.instances.append(self)

    def translate_batch(self, source, beam_size, max_decoding_length):
        self.calls.append({"source": source, "beam_size": beam_size, "max_decoding_length": max_decoding_length})
        return [SimpleNamespace(hypotheses=[tokens]) for tokens in source]


@pytest.fixture
def fake_ct2(monkeypatch):
    import ctranslate2
    import transformers

    RecordingTranslator.instances = []
    tokenizer_paths = []

    def tokenizer_from_pretrained(path, **kwargs):
        tokenizer_paths.append(path)
        return CharTokenizer()

    monkeypatch.setattr(ctranslate2, "Translator", RecordingTranslator)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", tokenizer_from_pretrained)
    return SimpleNamespace(translators=RecordingTranslator.instances, tokenizer_paths=tokenizer_paths)


# --- choosing the engine -----------------------------------------------------


def test_ctranslate2_is_the_default_engine(real_get_engine):
    assert Settings().inference_engine == "ctranslate2"
    assert isinstance(engines.get_engine(), engines.Ct2Engine)
    assert engines.get_engine() is engines.get_engine()  # one per process


def test_pytorch_engine_is_selectable(real_get_engine, configure):
    configure(inference_engine="pytorch")
    assert isinstance(engines.get_engine(), engines.TorchEngine)


def test_unknown_engine_is_rejected(monkeypatch):
    monkeypatch.setenv("INFERENCE_ENGINE", "onnx")
    with pytest.raises(ValidationError):
        Settings()


# --- CTranslate2 engine ------------------------------------------------------


def test_ct2_load_verifies_weights_and_passes_threads_and_beam(configure, real_get_engine, fake_ct2, tmp_path, caplog):
    models_dir = tmp_path / "models"
    folder = make_converted_model(models_dir, "hi-en", num_beams=6)
    configure(models_dir=models_dir, inference_threads=3, max_concurrent_translations=2, model_device="cpu")
    caplog.set_level(logging.INFO)

    model, tokenizer = engines.get_engine().load("hi-en")

    (translator_,) = fake_ct2.translators
    assert translator_.path == str(folder)
    assert translator_.kwargs == {"device": "cpu", "compute_type": "int8", "intra_threads": 3, "inter_threads": 2}
    assert fake_ct2.tokenizer_paths == [str(folder)]  # tokenizer from the model folder, not Hugging Face
    assert model.beam_size == 6
    verified = [r for r in caplog.records if r.getMessage() == "model weights verified"]
    assert verified and verified[0].pair == "hi-en" and verified[0].verify_ms >= 0


def test_ct2_load_refuses_corrupted_weights_before_loading(configure, real_get_engine, fake_ct2, tmp_path):
    models_dir = tmp_path / "models"
    folder = make_converted_model(models_dir, "en-fr")
    (folder / model_store.WEIGHTS).write_bytes(b"truncated")
    configure(models_dir=models_dir)

    with pytest.raises(model_store.InvalidModel, match="checksum mismatch"):
        engines.get_engine().load("en-fr")
    assert fake_ct2.translators == []


def test_ct2_generate_uses_the_models_beam_and_output_cap():
    model = engines.Ct2Model(RecordingTranslator("x"), beam_size=6)
    engine = engines.Ct2Engine(Settings())
    assert engine.generate(model, CharTokenizer(), ["ab", "c"]) == ["AB", "C"]
    assert model.translator.calls == [
        {"source": [["a", "b"], ["c"]], "beam_size": 6, "max_decoding_length": engines.MAX_OUTPUT_TOKENS}
    ]


def test_ct2_translation_end_to_end_through_the_app(configure, real_get_engine, fake_ct2, tmp_path):
    models_dir = tmp_path / "models"
    make_converted_model(models_dir, "en-fr")
    configure(models_dir=models_dir)
    response = TestClient(app).post("/api/translate", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json()["translated_text"] == "HELLO"


def test_missing_converted_model_is_503_and_logged_but_never_converted(
    configure, real_get_engine, fake_ct2, tmp_path, caplog, monkeypatch
):
    import app.convert_models as convert_models

    monkeypatch.setattr(convert_models, "convert", lambda *a: pytest.fail("a request must never convert a model"))
    configure(models_dir=tmp_path / "empty")
    caplog.set_level(logging.INFO)

    response = TestClient(app).post("/api/translate", json=PAYLOAD)

    assert response.status_code == 503
    assert response.json() == {"detail": ModelUnavailableError.public_message}
    record = next(r for r in caplog.records if r.getMessage() == "model unavailable")
    assert record.levelname == "ERROR" and record.pair == "en-fr"
    assert "converted model missing for en-fr" in record.reason
    assert translator.loaded_models() == []


def test_ct2_problems_when_library_missing_or_cuda_unavailable(monkeypatch, fake_ct2):
    assert engines.Ct2Engine(Settings()).problems() == []
    monkeypatch.setenv("MODEL_DEVICE", "cuda")
    assert engines.Ct2Engine(Settings()).problems() == ["MODEL_DEVICE=cuda but no CUDA device is available."]
    monkeypatch.setitem(sys.modules, "ctranslate2", None)  # import now fails
    assert "ctranslate2 is not installed" in engines.Ct2Engine(Settings()).problems()[0]
    monkeypatch.setenv("MODEL_DEVICE", "auto")
    assert engines.Ct2Engine(Settings()).device() == "cpu"


# --- PyTorch engine ----------------------------------------------------------


def test_torch_version_check():
    assert not engines.torch_is_supported("2.4.1+cpu")
    assert not engines.torch_is_supported("2.5.1")
    assert engines.torch_is_supported("2.6.0")
    assert engines.torch_is_supported("2.16.0+cpu")


def test_pytorch_engine_without_torch_explains_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    engine = engines.TorchEngine(Settings())
    assert "torch is not installed" in engine.problems()[0]
    assert engine.device() == "cpu"
    assert engine.model_problems() == []


def test_installed_torch_is_supported():
    # Guards the convert/dev locks: torch < 2.6 has an unsafe torch.load (CVE-2025-32434).
    torch = pytest.importorskip("torch")
    assert engines.torch_is_supported(torch.__version__)


def test_old_torch_or_missing_cuda_are_runtime_problems(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "__version__", "2.4.1+cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("MODEL_DEVICE", "cuda")
    problems = engines.TorchEngine(Settings()).problems()
    assert "torch 2.4.1+cpu is too old" in problems[0]
    assert problems[1] == "MODEL_DEVICE=cuda but no CUDA device is available."


def test_pytorch_engine_loads_pinned_safetensors_and_sets_threads(monkeypatch):
    # The opus-mt pytorch_model.bin files are legacy pickles; loading must use
    # the pinned safetensors revision.
    torch = pytest.importorskip("torch")
    import transformers

    calls = {}

    class FakeModel:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True

    def model_from_pretrained(name, **kwargs):
        calls["model"] = (name, kwargs)
        return FakeModel()

    def tokenizer_from_pretrained(name, **kwargs):
        calls["tokenizer"] = (name, kwargs)
        return object()

    threads = []
    monkeypatch.setattr(transformers.MarianMTModel, "from_pretrained", model_from_pretrained)
    monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", tokenizer_from_pretrained)
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    monkeypatch.setenv("INFERENCE_THREADS", "3")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")

    engine = engines.TorchEngine(Settings())
    engine.load("hi-en")
    engine.load("en-fr")

    name = "Helsinki-NLP/opus-mt-en-fr"
    assert calls["model"] == (name, {"revision": MODEL_REVISIONS["en-fr"], "use_safetensors": True})
    assert calls["tokenizer"] == (name, {"revision": MODEL_REVISIONS["en-fr"]})
    assert calls["device"] == "cpu" and calls["eval"]
    assert threads == [3]  # process-wide setting, applied once


def test_inference_threads_zero_keeps_the_library_default(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            pass

    threads = []
    monkeypatch.setattr(transformers.MarianMTModel, "from_pretrained", lambda *a, **k: FakeModel())
    monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    monkeypatch.setenv("INFERENCE_THREADS", "0")
    engines.TorchEngine(Settings()).load("en-fr")
    assert threads == []


def test_manifest_written_by_helper_matches_what_the_store_expects(tmp_path):
    folder = make_converted_model(tmp_path, "en-fr")
    manifest = json.loads((folder / model_store.MANIFEST).read_text(encoding="utf-8"))
    assert model_store.read_manifest(tmp_path, "en-fr") == manifest


def test_pytorch_generate_pads_the_batch_and_caps_the_output_length():
    pytest.importorskip("torch")
    calls = {}

    class Inputs(dict):
        def to(self, device):
            calls["device"] = device
            return self

    class Tokenizer:
        def __call__(self, texts, return_tensors, padding):
            calls["tokenize"] = (texts, return_tensors, padding)
            return Inputs(input_ids=texts)

        def batch_decode(self, ids, skip_special_tokens):
            assert skip_special_tokens
            return [t.upper() for t in ids]

    class Model:
        def generate(self, input_ids, max_length):
            calls["max_length"] = max_length
            return input_ids

    engine = engines.TorchEngine(Settings(model_device="cpu"))
    assert engine.generate(Model(), Tokenizer(), ["ab", "c"]) == ["AB", "C"]
    assert calls == {"tokenize": (["ab", "c"], "pt", True), "device": "cpu", "max_length": engines.MAX_OUTPUT_TOKENS}


@pytest.mark.parametrize("cublas_loads,expected", [(True, "cuda"), (False, "cpu")])
def test_auto_device_uses_cuda_only_if_cublas_loads(monkeypatch, fake_ct2, cublas_loads, expected):
    # A GPU with a driver but without the CUDA 12 libraries must not be chosen:
    # every translation would fail with "cublas64_12.dll is not found".
    import ctranslate2

    def cdll(name):
        assert name == engines.CUBLAS_LIBRARY
        if not cublas_loads:
            raise OSError("not found")

    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(engines.ctypes, "CDLL", cdll)
    assert engines.Ct2Engine(Settings(model_device="auto")).device() == expected
    problems = engines.Ct2Engine(Settings(model_device="cuda")).problems()
    if cublas_loads:
        assert problems == []
    else:
        assert problems == [f"MODEL_DEVICE=cuda but the CUDA 12 library {engines.CUBLAS_LIBRARY} cannot be loaded."]
