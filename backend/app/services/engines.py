"""Inference engines: the only code that touches a model library.

translator.py does routing, pivoting, splitting, chunking, caching, locking
and error handling; it calls an engine only to load a model and to run one
batch. Two engines:

- Ct2Engine (default): CTranslate2 int8 models from MODELS_DIR, converted
  ahead of time by `python -m app.convert_models`. Needs no torch.
- TorchEngine: the Hugging Face PyTorch models at their pinned revisions.
  Needs the optional torch dependencies (requirements-convert.txt).

Both decode with each model's own beam size and the same output-length cap.
"""

import ctypes
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from app.config import Settings, get_settings
from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

logger = logging.getLogger("translator")

# Marian models accept 512 tokens; outputs are capped there (see translator.py).
MAX_OUTPUT_TOKENS = 512

# Minimum torch for the PyTorch engine: older versions have an unsafe
# torch.load() (CVE-2025-32434). Models are loaded from safetensors anyway.
MIN_TORCH_VERSION = (2, 6)


class InferenceEngine(Protocol):
    name: str

    def device(self) -> str: ...
    def problems(self) -> list[str]: ...  # library/device: checked before every load
    def model_problems(self) -> list[str]: ...  # models not ready: checked for /ready
    def load(self, pair: str) -> tuple[object, object]: ...
    def generate(self, model: object, tokenizer: object, texts: list[str]) -> list[str]: ...


# CTranslate2 4.x runs on CUDA 12 and loads cuBLAS only when a GPU model
# first translates. Its device count only needs the NVIDIA driver, so a
# laptop with a GPU but no CUDA libraries reports a device it cannot use.
CUBLAS_LIBRARY = "cublas64_12.dll" if os.name == "nt" else "libcublas.so.12"


def ct2_cuda_problem(ctranslate2) -> str | None:
    """Why CTranslate2 cannot run on CUDA here (None = it can)."""
    if ctranslate2.get_cuda_device_count() == 0:
        return "no CUDA device is available"
    try:
        ctypes.CDLL(CUBLAS_LIBRARY)
    except OSError:
        return f"the CUDA 12 library {CUBLAS_LIBRARY} cannot be loaded"
    return None


@dataclass
class Ct2Model:
    translator: object  # ctranslate2.Translator
    beam_size: int


class Ct2Engine:
    name = "ctranslate2"

    def __init__(self, settings: Settings):
        self.settings = settings

    def device(self) -> str:
        requested = self.settings.model_device
        if requested != "auto":
            return requested
        try:
            import ctranslate2
        except ImportError:
            return "cpu"
        return "cuda" if ct2_cuda_problem(ctranslate2) is None else "cpu"

    def problems(self) -> list[str]:
        try:
            import ctranslate2
        except ImportError:
            return ["ctranslate2 is not installed (pip install -r requirements.txt)."]
        problems = []
        if self.settings.model_device == "cuda":
            cuda_problem = ct2_cuda_problem(ctranslate2)
            if cuda_problem:
                problems.append(f"MODEL_DEVICE=cuda but {cuda_problem}.")
        return problems

    def model_problems(self) -> list[str]:
        return model_store.missing_models(self.settings.models_dir)

    def load(self, pair: str) -> tuple[Ct2Model, object]:
        import ctranslate2
        from transformers import MarianTokenizer

        models_dir = self.settings.models_dir
        manifest = model_store.read_manifest(models_dir, pair)
        start = time.perf_counter()
        model_store.verify_weights(models_dir, pair, manifest)
        logger.info(
            "model weights verified",
            extra={"pair": pair, "verify_ms": round((time.perf_counter() - start) * 1000, 1)},
        )
        folder = model_store.model_dir(models_dir, pair)
        translator = ctranslate2.Translator(
            str(folder),
            device=self.device(),
            compute_type=model_store.QUANTIZATION,
            intra_threads=self.settings.inference_threads,
            # One replica per concurrent translation; replicas share the weights.
            inter_threads=self.settings.max_concurrent_translations,
        )
        tokenizer = MarianTokenizer.from_pretrained(str(folder))
        return Ct2Model(translator, model_store.beam_size(models_dir, pair)), tokenizer

    def generate(self, model: Ct2Model, tokenizer, texts: list[str]) -> list[str]:
        source = [tokenizer.convert_ids_to_tokens(ids) for ids in tokenizer(texts)["input_ids"]]
        results = model.translator.translate_batch(
            source, beam_size=model.beam_size, max_decoding_length=MAX_OUTPUT_TOKENS
        )
        ids = [tokenizer.convert_tokens_to_ids(r.hypotheses[0]) for r in results]
        return tokenizer.batch_decode(ids, skip_special_tokens=True)


def torch_is_supported(version: str) -> bool:
    from packaging.version import Version

    return Version(version).release[:2] >= MIN_TORCH_VERSION


class TorchEngine:
    name = "pytorch"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._threads_set = False

    def device(self) -> str:
        requested = self.settings.model_device
        if requested != "auto":
            return requested
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def problems(self) -> list[str]:
        try:
            import torch
        except ImportError:
            return [
                "INFERENCE_ENGINE=pytorch but torch is not installed "
                "(pip install -r requirements-convert.txt, or use INFERENCE_ENGINE=ctranslate2)."
            ]
        problems = []
        if not torch_is_supported(torch.__version__):
            problems.append(
                f"torch {torch.__version__} is too old: torch >= 2.6 is required (CVE-2025-32434 in torch.load)."
            )
        if self.settings.model_device == "cuda" and not torch.cuda.is_available():
            problems.append("MODEL_DEVICE=cuda but no CUDA device is available.")
        return problems

    def model_problems(self) -> list[str]:
        return []  # downloaded from Hugging Face on first use

    def load(self, pair: str):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        if not self._threads_set and self.settings.inference_threads > 0:
            torch.set_num_threads(self.settings.inference_threads)
            self._threads_set = True
        name, revision = MODEL_NAMES[pair], MODEL_REVISIONS[pair]
        tokenizer = MarianTokenizer.from_pretrained(name, revision=revision)
        # use_safetensors=True: never fall back to the pickle .bin file.
        model = MarianMTModel.from_pretrained(name, revision=revision, use_safetensors=True).to(self.device())
        model.eval()
        return model, tokenizer

    def generate(self, model, tokenizer, texts: list[str]) -> list[str]:
        import torch

        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(self.device())
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_length=MAX_OUTPUT_TOKENS)
        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)


_engine: InferenceEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> InferenceEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            settings = get_settings()
            _engine = Ct2Engine(settings) if settings.inference_engine == "ctranslate2" else TorchEngine(settings)
        return _engine


def reset_engine() -> None:
    global _engine
    with _engine_lock:
        _engine = None
