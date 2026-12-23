import asyncio
import logging
import threading
import time
import unicodedata

import anyio
import anyio.to_thread
import torch
from torch.torch_version import TorchVersion
from transformers import MarianMTModel, MarianTokenizer

from app.config import get_settings
from app.exceptions import (
    IncompatibleRuntimeError,
    InferenceError,
    InvalidLanguagePairError,
    ModelUnavailableError,
    SameLanguageError,
)
from app.services.cache import get_cache, make_cache_key
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS, get_translation_route, is_supported
from app.services.text_splitter import chunk_by_token_limit, render, split_document

logger = logging.getLogger("translator")

# How many translations may run model code at the same time. Each generate()
# call already uses several CPU threads, so running many in parallel only
# adds memory pressure and contention.
MAX_CONCURRENT_INFERENCES = 1

# Marian models accept 512 tokens. Inputs are kept well below that so the
# output (often longer than the input, e.g. en->hi) also fits in 512 tokens.
MAX_INPUT_TOKENS = 256
MAX_OUTPUT_TOKENS = 512
BATCH_SIZE = 8

# Minimum supported torch: older versions have an unsafe torch.load()
# (CVE-2025-32434). Models are loaded from safetensors (see MODEL_REVISIONS),
# but the floor keeps a vulnerable torch from being installed at all.
MIN_TORCH_VERSION = (2, 6)

_model_cache: dict[str, tuple[MarianMTModel, MarianTokenizer]] = {}
_model_locks: dict[str, threading.Lock] = {}
_model_locks_guard = threading.Lock()

# The limiter is bound to an event loop, so it is created lazily inside one.
_limiter: anyio.CapacityLimiter | None = None
_limiter_loop: asyncio.AbstractEventLoop | None = None


def resolve_device() -> str:
    requested = get_settings().model_device
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def torch_is_supported(version: str) -> bool:
    return TorchVersion(version) >= MIN_TORCH_VERSION


def runtime_problems() -> list[str]:
    """Reasons this process cannot run the models (empty list = OK)."""
    problems = []
    if not torch_is_supported(torch.__version__):
        problems.append(
            f"torch {torch.__version__} is too old: torch >= 2.6 is required (CVE-2025-32434 in torch.load)."
        )
    if get_settings().model_device == "cuda" and not torch.cuda.is_available():
        problems.append("MODEL_DEVICE=cuda but no CUDA device is available.")
    return problems


def loaded_models() -> list[str]:
    return sorted(_model_cache)


def _get_inference_limiter() -> anyio.CapacityLimiter:
    global _limiter, _limiter_loop
    loop = asyncio.get_running_loop()
    if _limiter is None or _limiter_loop is not loop:
        _limiter = anyio.CapacityLimiter(MAX_CONCURRENT_INFERENCES)
        _limiter_loop = loop
    return _limiter


def _get_model_lock(pair_key: str) -> threading.Lock:
    with _model_locks_guard:
        return _model_locks.setdefault(pair_key, threading.Lock())


def _load_model(pair_key: str) -> tuple[MarianMTModel, MarianTokenizer]:
    """Load a model once, even if several threads ask for it at the same time.

    Blocking: must run in a worker thread, never on the event loop.
    """
    cached = _model_cache.get(pair_key)
    if cached is not None:
        return cached

    with _get_model_lock(pair_key):
        # Another thread may have finished loading while we waited for the lock.
        cached = _model_cache.get(pair_key)
        if cached is not None:
            return cached

        model_name = MODEL_NAMES[pair_key]
        revision = MODEL_REVISIONS[pair_key]
        device = resolve_device()
        problems = runtime_problems()
        if problems:
            logger.error("runtime cannot load models", extra={"problems": problems})
            raise IncompatibleRuntimeError()

        logger.info("loading model", extra={"model": model_name, "revision": revision, "device": device})
        start = time.perf_counter()
        try:
            tokenizer = MarianTokenizer.from_pretrained(model_name, revision=revision)
            # use_safetensors=True: never fall back to the pickle .bin file.
            model = MarianMTModel.from_pretrained(model_name, revision=revision, use_safetensors=True).to(device)
            model.eval()
        except Exception as e:
            # logger.exception adds exc_type and the full traceback (exc_info)
            # to the JSON line. No user text is in scope here.
            logger.exception("model load failed", extra={"model": model_name, "revision": revision})
            raise ModelUnavailableError() from e

        _model_cache[pair_key] = (model, tokenizer)
        logger.info(
            "model loaded",
            extra={
                "model": model_name,
                "device": device,
                "load_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )
        return model, tokenizer


def _generate(model: MarianMTModel, tokenizer: MarianTokenizer, texts: list[str]) -> list[str]:
    """One batched model call. No truncation: inputs were already chunked."""
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(resolve_device())
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_length=MAX_OUTPUT_TOKENS)
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)


def _run_model(pair_key: str, sentences: list[str]) -> list[str]:
    """Translate a list of sentences with one direct model. Blocking.

    A sentence longer than MAX_INPUT_TOKENS is split into pieces, translated,
    and the pieces are joined again, so output[i] is always the translation
    of sentences[i].
    """
    model, tokenizer = _load_model(pair_key)

    def count_tokens(text: str) -> int:
        return len(tokenizer(text)["input_ids"])

    pieces: list[str] = []
    owners: list[int] = []
    for index, sentence in enumerate(sentences):
        for piece in chunk_by_token_limit(sentence, count_tokens, MAX_INPUT_TOKENS):
            pieces.append(piece)
            owners.append(index)

    outputs: list[str] = []
    try:
        for start in range(0, len(pieces), BATCH_SIZE):
            outputs.extend(_generate(model, tokenizer, pieces[start : start + BATCH_SIZE]))
    except Exception as e:
        logger.exception("inference failed", extra={"pair": pair_key, "pieces": len(pieces)})
        raise InferenceError() from e

    if len(outputs) != len(pieces):
        logger.error(
            "model returned wrong number of outputs",
            extra={"pair": pair_key, "expected": len(pieces), "got": len(outputs)},
        )
        raise InferenceError()

    joined: list[list[str]] = [[] for _ in sentences]
    # Lengths were checked above; strict=True turns any future mismatch into an error.
    for owner, output in zip(owners, outputs, strict=True):
        joined[owner].append(output.strip())
    return [" ".join(parts) for parts in joined]


def has_translatable_text(piece: str) -> bool:
    """True if the piece contains a letter or digit in any script.

    str.isalnum() is Unicode-aware: Devanagari letters and digits count, and
    so do Latin, accented and other scripts. Combining marks (e.g. Hindi
    vowel signs) are checked too, so a piece made only of them still counts.
    Pieces without any of these (".", "...", "?!", emoji) are not sent to the
    model: Marian models answer them with hallucinated text and can run beam
    search to the 512-token limit, which takes 5-25 s on CPU.
    """
    return any(ch.isalnum() or unicodedata.category(ch).startswith("M") for ch in piece)


def _translate_blocking(text: str, route: list[str]) -> tuple[str, int]:
    """Split, run every model of the route (one, or two when pivoting), rebuild.

    Pieces with no letters or digits are copied through unchanged.
    """
    segments = split_document(text)
    sentences = [s.text for s in segments if s.translate]
    positions = [i for i, sentence in enumerate(sentences) if has_translatable_text(sentence)]
    translated = [sentences[i] for i in positions]
    for pair_key in route:
        if translated:
            translated = _run_model(pair_key, translated)
    output = list(sentences)
    for i, result in zip(positions, translated, strict=True):
        output[i] = result
    return render(segments, output), len(positions)


async def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        raise SameLanguageError()
    if not (is_supported(source_lang) and is_supported(target_lang)):
        raise InvalidLanguagePairError(f"Unsupported language pair: '{source_lang}' to '{target_lang}'.")

    pair_key = f"{source_lang}-{target_lang}"
    route = get_translation_route(source_lang, target_lang)
    cache = get_cache()
    cache_key = make_cache_key(text, source_lang, target_lang)
    start = time.perf_counter()

    cached = cache.get(cache_key)
    if cached is not None:
        logger.info(
            "translation completed",
            extra={
                "pair": pair_key,
                "cache": "hit",
                "chars": len(text),
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )
        return cached

    # Model loading and generate() are blocking CPU work. Running them in a
    # worker thread keeps the event loop free for other requests (e.g. /health),
    # and the limiter caps how many run at once.
    translated, sentence_count = await anyio.to_thread.run_sync(
        _translate_blocking, text, route, limiter=_get_inference_limiter()
    )
    cache.set(cache_key, translated)

    logger.info(
        "translation completed",
        extra={
            "pair": pair_key,
            "route": route,
            "cache": "miss",
            "chars": len(text),
            "sentences": sentence_count,
            "device": resolve_device(),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        },
    )
    return translated
