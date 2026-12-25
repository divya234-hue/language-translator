"""Evaluate one engine on one language pair, in a fresh process.

Started by run_eval.py, one at a time. A separate process per run gives a
clean peak-memory figure and keeps one engine's threads and caches from
affecting the other.

Usage: python -m evaluation.worker <job.json> <result.json>
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Before any app import: no translation cache (every sentence runs the model),
# no rate limiting, CPU only. The rate limiter lives in the HTTP layer, which
# is not used here at all; it is switched off for clarity.
os.environ["CACHE_MAX_ENTRIES"] = "0"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["MODEL_DEVICE"] = "cpu"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


async def _translate_all(texts: list[str], source: str, target: str) -> tuple[list[str], list[float]]:
    from app.services.translator import translate_text

    outputs, latencies = [], []
    for text in texts:
        start = time.perf_counter()
        outputs.append(await translate_text(text, source, target))
        latencies.append(time.perf_counter() - start)
    return outputs, latencies


def run(job: dict) -> dict:
    from evaluation import engines

    data_dir = Path(job["data_dir"])
    threads = job["threads"]
    # The app's own engine, chosen and configured through its settings.
    os.environ["INFERENCE_ENGINE"] = engines.APP_ENGINE[job["engine"]]
    os.environ["MODELS_DIR"] = str(engines.ct2_models_dir(data_dir))
    os.environ["INFERENCE_THREADS"] = str(threads)
    os.environ["MAX_CONCURRENT_TRANSLATIONS"] = "1"

    from app.services import translator
    from app.services.cache import get_cache
    from app.services.languages import get_translation_route
    from evaluation import dataset, system

    baseline_rss = system.rss_bytes()
    source, target = job["pair"].split("-")
    route = get_translation_route(source, target)
    # Each model decodes with its own beam size (hi-en 6, the others 4).
    beam_sizes = {pair: engines.beam_size(job["engine"], pair, data_dir) for pair in route}

    load_start = time.perf_counter()
    for pair in route:
        translator._load_model(pair)
    load_s = time.perf_counter() - load_start

    root = data_dir / dataset.EXTRACTED_DIR
    warmup = dataset.load_split(root, source, "dev")[: job["warmup"]]
    asyncio.run(_translate_all(warmup, source, target))

    sources = dataset.load_split(root, source, "devtest")
    texts = [sources[i] for i in job["indices"]]
    hypotheses, latencies = asyncio.run(_translate_all(texts, source, target))

    if len(get_cache()) != 0:
        raise RuntimeError("the translation cache was used; results would not measure the model")

    return {
        "route": route,
        "beam_sizes": beam_sizes,
        "batch_size": translator.BATCH_SIZE,
        "threads": threads,
        "model_load_s": round(load_s, 2),
        "baseline_rss_bytes": baseline_rss,
        "peak_rss_bytes": system.peak_rss_bytes(),
        "hypotheses": hypotheses,
        "latencies_s": latencies,
    }


def main() -> None:
    job_path, result_path = Path(sys.argv[1]), Path(sys.argv[2])
    result = run(json.loads(job_path.read_text(encoding="utf-8")))
    result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
