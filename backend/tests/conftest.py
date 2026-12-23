import os

# Belt and braces: even if something slips past the fixtures below,
# huggingface_hub will refuse to hit the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collections.abc import Callable  # noqa: E402

import pytest  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.routes.rate_limit import reset_rate_limiter  # noqa: E402
from app.services import cache, translator  # noqa: E402

# A developer's backend/.env must not change test results.
Settings.model_config["env_file"] = None


def reset_app_state() -> None:
    get_settings.cache_clear()
    cache.reset_cache()
    reset_rate_limiter()
    translator._model_cache.clear()
    translator._model_locks.clear()
    translator._limiter = None
    translator._limiter_loop = None


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolate_app(monkeypatch):
    """Reset shared state, default settings, and forbid real model loading."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    # Most tests send many requests; rate-limit tests turn this back on.
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    reset_app_state()

    def _no_download(*args, **kwargs):
        raise RuntimeError("Tests must mock the model; real loading is forbidden.")

    monkeypatch.setattr(translator.MarianTokenizer, "from_pretrained", _no_download)
    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", _no_download)
    yield
    reset_app_state()


@pytest.fixture
def configure(monkeypatch) -> Callable[..., Settings]:
    """configure(max_text_length=10) sets env vars and rebuilds settings."""

    def _configure(**values) -> Settings:
        for key, value in values.items():
            monkeypatch.setenv(key.upper(), str(value))
        reset_app_state()
        return get_settings()

    return _configure


# --- Fake Marian model/tokenizer: same call shapes as the real ones ----------


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """Counts one token per word plus one end-of-sentence token."""

    def __call__(self, texts, return_tensors=None, padding=False, **kwargs):
        assert "truncation" not in kwargs, "input must never be truncated"
        if isinstance(texts, str):
            return {"input_ids": list(range(len(texts.split()) + 1))}
        return FakeBatch(texts=list(texts))

    def batch_decode(self, outputs, skip_special_tokens=True):
        return list(outputs)


class FakeModel:
    def __init__(self, model_name: str, transform: Callable[[str, str], str]):
        self.model_name = model_name
        self.transform = transform
        self.batches: list[list[str]] = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, texts, max_length):
        self.batches.append(list(texts))
        return [self.transform(self.model_name, t) for t in texts]


@pytest.fixture
def fake_models(monkeypatch):
    """Replace from_pretrained with fakes. Default output: "[en-fr]text".

    Returns a dict model_name -> FakeModel to inspect the batches it received.
    Set fake_models.transform = f(model_name, text) to change the output.
    """

    def default_transform(model_name: str, text: str) -> str:
        pair = model_name.removeprefix("Helsinki-NLP/opus-mt-")
        return f"[{pair}]{text}"

    class Registry(dict):
        transform = staticmethod(default_transform)

    registry = Registry()
    registry.loads = []  # every from_pretrained call, in order

    def load_model(name):
        model = FakeModel(name, lambda n, t: registry.transform(n, t))
        registry[name] = model
        registry.loads.append(name)
        return model

    monkeypatch.setattr(translator.MarianTokenizer, "from_pretrained", lambda name: FakeTokenizer())
    monkeypatch.setattr(translator.MarianMTModel, "from_pretrained", load_model)
    return registry
