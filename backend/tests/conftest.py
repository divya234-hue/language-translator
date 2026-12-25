import os

# Tests marked "slow" download and run the real models. They only run when
# RUN_SLOW_TESTS=1; otherwise (and always in CI) they are skipped.
RUN_SLOW_TESTS = os.environ.get("RUN_SLOW_TESTS") == "1"

if not RUN_SLOW_TESTS:
    # Belt and braces: even if something slips past the fixtures below,
    # huggingface_hub will refuse to hit the network.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collections.abc import Callable  # noqa: E402

import pytest  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.routes.rate_limit import reset_rate_limiter  # noqa: E402
from app.services import cache, engines, translator  # noqa: E402
from app.services.languages import MODEL_NAMES  # noqa: E402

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
    engines.reset_engine()


# The real engine factory, for tests that check engine selection or the real
# engine classes (with their model libraries patched). See real_get_engine.
REAL_GET_ENGINE = engines.get_engine


def pytest_collection_modifyitems(config, items):
    if RUN_SLOW_TESTS:
        return
    skip_slow = pytest.mark.skip(reason="real-model test: set RUN_SLOW_TESTS=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolate_app(monkeypatch, request, tmp_path):
    """Reset shared state, default settings, and forbid real model loading."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    # Most tests send many requests; rate-limit tests turn this back on.
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    reset_app_state()
    if request.node.get_closest_marker("slow"):
        yield  # real models allowed
        reset_app_state()
        return

    # Never read a developer's backend/models folder.
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    # Default engine: loading any model fails loudly. fake_models replaces it.
    monkeypatch.setattr(engines, "get_engine", lambda: FORBIDDEN_ENGINE)
    _forbid_model_libraries(monkeypatch)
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


def _forbid_model_libraries(monkeypatch) -> None:
    """Even a real engine class cannot load a real model in a mocked test."""

    def _no_download(*args, **kwargs):
        raise RuntimeError("Tests must mock the model; real loading is forbidden.")

    try:
        import transformers

        monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", _no_download)
        monkeypatch.setattr(transformers.MarianMTModel, "from_pretrained", _no_download)
    except ImportError:
        pass
    try:
        import ctranslate2

        monkeypatch.setattr(ctranslate2, "Translator", _no_download)
    except ImportError:
        pass


@pytest.fixture
def real_get_engine(monkeypatch):
    """Use the real engine factory (engine chosen by INFERENCE_ENGINE)."""
    monkeypatch.setattr(engines, "get_engine", REAL_GET_ENGINE)
    engines.reset_engine()
    return REAL_GET_ENGINE


# --- Fake engine, tokenizer and model: same call shapes as the real ones ------


class FakeTokenizer:
    """Counts one token per word plus one end-of-sentence token."""

    def __call__(self, texts, **kwargs):
        assert "truncation" not in kwargs, "input must never be truncated"
        assert isinstance(texts, str), "the translator only tokenizes single pieces to count tokens"
        return {"input_ids": list(range(len(texts.split()) + 1))}


class FakeModel:
    def __init__(self, model_name: str, transform: Callable[[str, str], str]):
        self.model_name = model_name
        self.transform = transform
        self.batches: list[list[str]] = []


class FakeEngine:
    """Implements engines.InferenceEngine without any model library."""

    name = "fake"

    def __init__(self, registry=None):
        self.registry = registry
        self.runtime_problems: list[str] = []
        self.missing: list[str] = []

    def device(self) -> str:
        return "cpu"

    def problems(self) -> list[str]:
        return list(self.runtime_problems)

    def model_problems(self) -> list[str]:
        return list(self.missing)

    def load(self, pair: str):
        if self.registry is None:
            raise RuntimeError("Tests must mock the model; real loading is forbidden.")
        name = MODEL_NAMES[pair]
        model = FakeModel(name, lambda n, t: self.registry.transform(n, t))
        self.registry[name] = model
        self.registry.loads.append(name)
        return model, FakeTokenizer()

    def generate(self, model: FakeModel, tokenizer, texts: list[str]) -> list[str]:
        model.batches.append(list(texts))
        return [model.transform(model.model_name, t) for t in texts]


FORBIDDEN_ENGINE = FakeEngine()


@pytest.fixture
def fake_models(monkeypatch):
    """Install a fake engine. Default output: "[en-fr]text".

    Returns a dict model_name -> FakeModel to inspect the batches it received.
    Set fake_models.transform = f(model_name, text) to change the output.
    fake_models.engine is the FakeEngine (runtime_problems, missing, load).
    """

    def default_transform(model_name: str, text: str) -> str:
        pair = model_name.removeprefix("Helsinki-NLP/opus-mt-")
        return f"[{pair}]{text}"

    class Registry(dict):
        transform = staticmethod(default_transform)

    registry = Registry()
    registry.loads = []  # every model load, in order (model names)
    registry.engine = FakeEngine(registry)
    monkeypatch.setattr(engines, "get_engine", lambda: registry.engine)
    return registry
