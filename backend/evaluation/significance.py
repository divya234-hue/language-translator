"""Paired bootstrap 95% confidence intervals for CT2 int8 minus PyTorch.

Run after the full evaluation:

    evaluation\\.venv\\Scripts\\python.exe -m evaluation.significance
    evaluation\\.venv\\Scripts\\python.exe -m evaluation.make_table

For each pair, both engines' saved outputs are scored on the same resampled
sets of sentences (drawn with replacement, same draws for both engines).
The 2.5th and 97.5th percentiles of the differences give the 95% interval.
This is the paired bootstrap of Koehn (2004), done the way sacrebleu's own
paired_bs test does it: per-sentence statistics are extracted once and
summed for each resample. An interval that contains 0 means the difference
is not distinguishable from noise on this test set.

Before anything is computed, the saved outputs are re-scored and must match
the scores in the results file exactly, so outputs from another run (for
example the pilot) can never be used by mistake.
"""

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from evaluation.run_eval import DEFAULT_DATA_DIR, FULL_RESULTS

BASELINE = "pytorch"
CANDIDATE = "ct2-int8"
DEFAULT_SAMPLES = 1000
DEFAULT_SEED = 12345


class OutputsMismatch(Exception):
    pass


def paired_bootstrap(
    baseline_stats: Sequence,
    candidate_stats: Sequence,
    compute: Callable[[np.ndarray], float],
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Difference candidate - baseline, with its 95% interval."""
    base, cand = np.asarray(baseline_stats), np.asarray(candidate_stats)
    if len(base) != len(cand) or len(base) == 0:
        raise ValueError("both engines need the same, non-empty set of sentences")
    draws = np.random.default_rng(seed).integers(0, len(base), size=(samples, len(base)))
    deltas = np.array([compute(cand[d].sum(0)) - compute(base[d].sum(0)) for d in draws])
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": round(compute(cand.sum(0)) - compute(base.sum(0)), 2),
        "ci95_low": round(float(low), 2),
        "ci95_high": round(float(high), 2),
    }


def _load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def compare_pair(results: dict, pair: str, outputs_dir: Path, references: list[str], samples: int, seed: int) -> dict:
    from sacrebleu.metrics import BLEU, CHRF

    from evaluation import metrics

    indices = results["fingerprint"]["indices"]
    refs = [references[i] for i in indices]
    stats = {}
    for engine in (BASELINE, CANDIDATE):
        rows = _load(outputs_dir / engine / f"{pair}.jsonl")
        if [r["index"] for r in rows] != indices:
            raise OutputsMismatch(f"{pair} {engine}: saved outputs are for different sentences")
        hyps = [r["hypothesis"] for r in rows]
        stored = results["pairs"][pair]["engines"][engine]
        rescored = metrics.corpus_scores(hyps, refs)
        if (rescored["spbleu"], rescored["chrf"]) != (stored["spbleu"], stored["chrf"]):
            raise OutputsMismatch(f"{pair} {engine}: saved outputs do not reproduce the stored scores")
        stats[engine] = {"bleu": BLEU(tokenize=metrics.BLEU_TOKENIZER), "chrf": CHRF(), "hyps": hyps}

    result = {}
    for name in ("bleu", "chrf"):
        metric = stats[BASELINE][name]
        base = metric._extract_corpus_statistics(stats[BASELINE]["hyps"], [refs])
        cand = metric._extract_corpus_statistics(stats[CANDIDATE]["hyps"], [refs])
        result["spbleu" if name == "bleu" else "chrf"] = paired_bootstrap(
            base, cand, lambda s, m=metric: m._compute_score_from_stats(list(s)).score, samples, seed
        )
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", type=Path, default=FULL_RESULTS)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVAL_DATA_DIR", DEFAULT_DATA_DIR)))
    args = p.parse_args(argv)
    os.environ.setdefault("SACREBLEU", str(args.data_dir / "sacrebleu"))

    from evaluation import dataset, results

    store = json.loads(args.results.read_text(encoding="utf-8"))
    root = args.data_dir / dataset.EXTRACTED_DIR
    outputs_dir = args.data_dir / "outputs" / args.results.stem
    for pair, slot in store["pairs"].items():
        if not {BASELINE, CANDIDATE} <= set(slot["engines"]):
            continue
        target = pair.split("-")[1]
        slot["comparison"] = compare_pair(
            store, pair, outputs_dir, dataset.load_split(root, target), args.samples, args.seed
        )
        b, f = slot["comparison"]["spbleu"], slot["comparison"]["chrf"]
        print(
            f"{pair:5}  spBLEU {b['delta']:+5.1f} [{b['ci95_low']:+5.1f}, {b['ci95_high']:+5.1f}]"
            f"  chrF {f['delta']:+5.1f} [{f['ci95_low']:+5.1f}, {f['ci95_high']:+5.1f}]"
        )
    store["comparison_settings"] = {
        "method": "paired bootstrap, 95% percentile interval",
        "baseline": BASELINE,
        "candidate": CANDIDATE,
        "samples": args.samples,
        "seed": args.seed,
    }
    results.save(args.results, store)
    print(f"[saved] {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
