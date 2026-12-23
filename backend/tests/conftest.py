import os

# Belt and braces: even if something slips past the fixtures below,
# huggingface_hub will refuse to hit the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest  # noqa: E402

from app.services import cache, translator  # noqa: E402


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolate_translator(monkeypatch):
    """Reset shared state and make any un-mocked model load fail loudly."""
    cache.clear_cache()
    translator._model_cache.clear()
    translator._model_locks.clear()
    monkeypatch.setattr(translator, "_limiter", None)
    monkeypatch.setattr(translator, "_limiter_loop", None)

    def _no_download(*args, **kwargs):
        raise RuntimeError("Tests must mock the model; real loading is forbidden.")

    monkeypatch.setattr(translator.MarianTokenizer, "from_pretrained", _no_download)
    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", _no_download)
    yield
    cache.clear_cache()
    translator._model_cache.clear()
    translator._model_locks.clear()
