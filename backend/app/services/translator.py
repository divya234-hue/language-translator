import asyncio
import logging
import threading
import time
from typing import Dict, List, Optional, Tuple

import anyio
import anyio.to_thread
import torch
from fastapi import HTTPException
from transformers import MarianMTModel, MarianTokenizer

from app.services.cache import get_cached_translation, set_cached_translation
from app.services.languages import MODEL_NAMES, get_translation_route, is_supported

logger = logging.getLogger("translator")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# How many translations may run model code at the same time. Each generate()
# call already uses several CPU threads, so running many in parallel only
# adds memory pressure and contention.
MAX_CONCURRENT_INFERENCES = 1

_model_cache: Dict[str, Tuple[MarianMTModel, MarianTokenizer]] = {}
_model_locks: Dict[str, threading.Lock] = {}
_model_locks_guard = threading.Lock()

# The limiter is bound to an event loop, so it is created lazily inside one.
_limiter: Optional[anyio.CapacityLimiter] = None
_limiter_loop: Optional[asyncio.AbstractEventLoop] = None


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


def _load_model(pair_key: str) -> Tuple[MarianMTModel, MarianTokenizer]:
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
        logger.info(f"Loading model '{model_name}' on device '{DEVICE}' (first time only)...")
        try:
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name).to(DEVICE)
            model.eval()
        except Exception as e:
            logger.error(f"Failed to load model '{model_name}': {e}")
            raise HTTPException(status_code=500, detail=f"Could not load translation model for '{pair_key}'.")

        _model_cache[pair_key] = (model, tokenizer)
        logger.info(f"Model '{model_name}' loaded successfully.")
        return model, tokenizer


def _run_model(pair_key: str, text: str) -> str:
    """Translate text with a single direct model. Blocking."""
    model, tokenizer = _load_model(pair_key)
    try:
        inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        with torch.inference_mode():
            translated_tokens = model.generate(**inputs, max_length=512)
        return tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    except Exception as e:
        logger.error(f"Inference failed for pair '{pair_key}': {e}")
        raise HTTPException(status_code=500, detail="Translation failed during model inference.")


def _translate_blocking(text: str, route: List[str]) -> str:
    """Run every step of the route in order (one step, or two when pivoting)."""
    for pair_key in route:
        text = _run_model(pair_key, text)
    return text


async def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        raise HTTPException(status_code=400, detail="Source and target languages cannot be the same.")

    if not (is_supported(source_lang) and is_supported(target_lang)):
        raise HTTPException(status_code=400, detail=f"Unsupported language pair: '{source_lang}' to '{target_lang}'.")

    pair_key = f"{source_lang}-{target_lang}"
    route = get_translation_route(source_lang, target_lang)

    cached = get_cached_translation(text, source_lang, target_lang)
    if cached is not None:
        logger.info(f"Cache HIT for pair '{pair_key}'")
        return cached

    logger.info(f"Cache MISS for pair '{pair_key}' - running inference via {' -> '.join(route)}")

    # Model loading and generate() are blocking CPU work. Running them in a
    # worker thread keeps the event loop free for other requests (e.g. /health),
    # and the limiter caps how many run at once.
    start = time.perf_counter()
    translated_text = await anyio.to_thread.run_sync(
        _translate_blocking, text, route, limiter=_get_inference_limiter()
    )
    latency = time.perf_counter() - start
    logger.info(f"Translated '{pair_key}' in {latency:.3f}s on {DEVICE}")

    set_cached_translation(text, source_lang, target_lang, translated_text)
    return translated_text
