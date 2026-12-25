"""Check that the app serves exactly what the evaluation measured.

Translates the first N devtest sentences of each direct pair through the
app's translate_text (CTranslate2 engine, cache off) and compares them with
the CT2 outputs saved by the full evaluation run. Exits 1 if any differ.

    evaluation\\.venv\\Scripts\\python.exe -m evaluation.check_app_outputs
    evaluation\\.venv\\Scripts\\python.exe -m evaluation.check_app_outputs --threads 4 -n 50
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from evaluation.run_eval import DEFAULT_DATA_DIR

DIRECT_PAIRS = ["en-fr", "en-de", "en-es", "en-hi", "fr-en", "de-en", "es-en", "hi-en"]


def compare(saved: list[str], served: list[str]) -> list[int]:
    """Positions where the served translation differs from the saved one."""
    if len(saved) != len(served):
        raise ValueError("different numbers of sentences")
    return [i for i, (a, b) in enumerate(zip(saved, served, strict=True)) if a != b]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", type=int, default=50, help="sentences per pair, from the start of devtest")
    p.add_argument("--threads", type=int, default=8, help="INFERENCE_THREADS (the full run used 8)")
    p.add_argument("--run", default="flores200-devtest", help="results file name of the saved outputs")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVAL_DATA_DIR", DEFAULT_DATA_DIR)))
    args = p.parse_args(argv)

    os.environ.update(
        {
            "INFERENCE_ENGINE": "ctranslate2",
            "INFERENCE_THREADS": str(args.threads),
            "MAX_CONCURRENT_TRANSLATIONS": "1",
            "CACHE_MAX_ENTRIES": "0",
            "MODEL_DEVICE": "cpu",
        }
    )
    from app.services.translator import translate_text
    from evaluation import dataset

    root = args.data_dir / dataset.EXTRACTED_DIR
    total = same = 0
    differences = []

    async def run_pair(pair: str) -> list[str]:
        source, target = pair.split("-")
        sources = dataset.load_split(root, source)[: args.n]
        return [await translate_text(text, source, target) for text in sources]

    for pair in DIRECT_PAIRS:
        path = args.data_dir / "outputs" / args.run / "ct2-int8" / f"{pair}.jsonl"
        with open(path, encoding="utf-8") as f:
            rows = {row["index"]: row["hypothesis"] for row in map(json.loads, f)}
        saved = [rows[i] for i in range(args.n)]
        served = asyncio.run(run_pair(pair))
        diff = compare(saved, served)
        total += len(saved)
        same += len(saved) - len(diff)
        differences += [(pair, i, saved[i], served[i]) for i in diff]
        print(f"{pair}: {len(saved) - len(diff)}/{len(saved)} identical", flush=True)

    print(f"TOTAL: {same}/{total} identical")
    for pair, i, saved_text, served_text in differences:
        print(f"--- {pair} sentence {i}\n  saved : {saved_text}\n  served: {served_text}")
    return 0 if same == total else 1


if __name__ == "__main__":
    sys.exit(main())
