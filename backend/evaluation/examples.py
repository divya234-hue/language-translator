"""Show the lowest-scoring sentences of a pair, to explain weak results.

    evaluation\\.venv\\Scripts\\python.exe -m evaluation.examples hi-fr --run pilot -n 3

For a pivoted pair it also prints the English step. The pivot uses the same
model on the same input as the direct X->en run, so that run's output is the
English the second model received.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from evaluation.run_eval import DEFAULT_DATA_DIR


def load_outputs(path: Path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return {row["index"]: row["hypothesis"] for row in map(json.loads, f)}


def worst(hypotheses: dict[int, str], references: list[str], n: int, score) -> list[tuple[float, int]]:
    scored = sorted((score(hyp, references[i]), i) for i, hyp in hypotheses.items())
    return scored[:n]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pair")
    p.add_argument("--engine", default="pytorch")
    p.add_argument("--run", default="flores200-devtest", help="results file name without .json (pilot for the pilot)")
    p.add_argument("-n", type=int, default=3)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVAL_DATA_DIR", DEFAULT_DATA_DIR)))
    args = p.parse_args(argv)
    os.environ.setdefault("SACREBLEU", str(args.data_dir / "sacrebleu"))

    from evaluation import dataset, metrics

    root = args.data_dir / dataset.EXTRACTED_DIR
    source, target = args.pair.split("-")
    outputs = args.data_dir / "outputs" / args.run / args.engine
    hyps = load_outputs(outputs / f"{args.pair}.jsonl")
    srcs = dataset.load_split(root, source)
    refs = dataset.load_split(root, target)
    english = {}
    if "en" not in (source, target) and (outputs / f"{source}-en.jsonl").exists():
        english = load_outputs(outputs / f"{source}-en.jsonl")

    for score, i in worst(hyps, refs, args.n, metrics.sentence_chrf):
        print(f"--- {args.pair} [{args.engine}] sentence {i}, chrF {score:.1f}")
        print(f"source    : {srcs[i]}")
        if i in english:
            print(f"via en    : {english[i]}")
        print(f"output    : {hyps[i]}")
        print(f"reference : {refs[i]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
