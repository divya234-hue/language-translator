"""Evaluate all 20 language pairs on FLORES-200 devtest with both engines.

Run from backend/ with the evaluation venv:

    evaluation\\.venv\\Scripts\\python.exe -m evaluation.run_eval --pilot   # 20 sentences/pair
    evaluation\\.venv\\Scripts\\python.exe -m evaluation.run_eval           # full devtest (1012)

The results file is saved after every (pair, engine) run. Run the same
command again after an interruption and it continues where it stopped.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / ".data"
FULL_RESULTS = Path(__file__).resolve().parent / "results" / "flores200-devtest.json"
PILOT_SIZE = 20
DEFAULT_SEED = 20261223
DEFAULT_WARMUP = 3

LANGS = ("en", "fr", "de", "es", "hi")
# Direct pairs (one model) first, then the 12 pivoted through English.
ALL_PAIRS = [f"{s}-{t}" for s in LANGS for t in LANGS if s != t and "en" in (s, t)] + [
    f"{s}-{t}" for s in LANGS for t in LANGS if s != t and "en" not in (s, t)
]

FLORES_CITATION = (
    "NLLB Team et al. (2022), No Language Left Behind: Scaling Human-Centered Machine Translation; "
    "Goyal et al. (2022), The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation."
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", action="store_true", help=f"{PILOT_SIZE} sentences per pair; never used for the README")
    p.add_argument("--sentences", type=int, default=None, help="sample size per pair (default: all 1012)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for the sentence sample")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for both engines (default: physical cores)")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="warm-up sentences per run (from the dev split)")
    p.add_argument("--pairs", default=",".join(ALL_PAIRS), help="comma-separated pairs, e.g. en-fr,hi-fr")
    p.add_argument("--engines", default="pytorch,ct2-int8", help="comma-separated: pytorch, ct2-int8")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVAL_DATA_DIR", DEFAULT_DATA_DIR)))
    p.add_argument("--output", type=Path, default=None, help="results JSON path")
    p.add_argument("--fresh", action="store_true", help="discard an existing results file and start over")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    # sacrebleu downloads the flores200 SentencePiece model into $SACREBLEU.
    os.environ.setdefault("SACREBLEU", str(data_dir / "sacrebleu"))

    import psutil

    from app.services.languages import MODEL_REVISIONS, get_translation_route
    from evaluation import dataset, engines, metrics, results, system

    kind = "pilot" if args.pilot else "full"
    size = PILOT_SIZE if args.pilot else args.sentences
    output = args.output or (data_dir / "results" / "pilot.json" if args.pilot else FULL_RESULTS)
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    engine_names = [e.strip() for e in args.engines.split(",") if e.strip()]
    for pair in pairs:
        if pair not in ALL_PAIRS:
            raise SystemExit(f"unknown pair {pair!r}")
    for engine in engine_names:
        if engine not in engines.ENGINES:
            raise SystemExit(f"unknown engine {engine!r}")
    threads = args.threads or psutil.cpu_count(logical=False) or 1

    print(f"[data] FLORES-200 -> {data_dir}", flush=True)
    root = dataset.ensure_dataset(data_dir)
    indices = dataset.sample_indices(dataset.SPLIT_SIZES["devtest"], size, args.seed)
    references = {lang: dataset.load_split(root, lang, "devtest") for lang in LANGS}
    spm_sha256 = metrics.prepare_bleu_tokenizer(Path(os.environ["SACREBLEU"]))

    env = system.environment()
    print("[load] measuring CPU use before start (3 s)...", flush=True)
    busy = psutil.cpu_percent(interval=3)
    if busy > 20:
        print(f"[warn] CPU already {busy:.0f}% busy: latency numbers will be slower and noisier.", flush=True)

    fingerprint = {
        "kind": kind,
        "indices": indices,
        "seed": args.seed,
        "threads": threads,
        "warmup": args.warmup,
        "dataset_sha256": dataset.FLORES_SHA256,
        "bleu_tokenizer": metrics.BLEU_TOKENIZER,
        "bleu_tokenizer_sha256": spm_sha256,
        "packages": env["packages"],
        "model_revisions": MODEL_REVISIONS,
        "cpu": env["cpu"],
        # The app's translation code and this evaluation's code: a change to
        # either (e.g. a bug fix) makes older results unusable for resuming.
        "app_code_sha256": system.source_digest(BACKEND_DIR / "app"),
        "evaluation_code_sha256": system.source_digest(BACKEND_DIR / "evaluation"),
    }
    run_info = {
        "kind": kind,
        "sample_size": len(indices),
        "seed": args.seed,
        "dataset": {
            "name": "FLORES-200",
            "split": "devtest",
            "url": dataset.FLORES_URL,
            "sha256": dataset.FLORES_SHA256,
            "license": dataset.FLORES_LICENSE,
            "citation": FLORES_CITATION,
        },
        "bleu_tokenizer": {"name": metrics.BLEU_TOKENIZER, "sha256": spm_sha256},
        "settings": {"threads": threads, "warmup_sentences": args.warmup, "device": "cpu"},
        "environment": env,
        "cpu_percent_before_start": busy,
        "model_revisions": MODEL_REVISIONS,
        "app_code_sha256": fingerprint["app_code_sha256"],
    }
    try:
        store = results.load_or_create(output, run_info, fingerprint, fresh=args.fresh)
    except results.ResumeMismatch as e:
        raise SystemExit(str(e)) from e

    # One outputs folder per results file, so a second run never overwrites another run's sentences.
    outputs_dir = data_dir / "outputs" / output.stem
    jobs = [(pair, engine) for pair in pairs for engine in engine_names]
    pending = [j for j in jobs if not results.is_done(store, *j)]
    print(
        f"[plan] {len(jobs)} runs, {len(jobs) - len(pending)} already done, {len(indices)} sentences each", flush=True
    )
    started = time.perf_counter()
    count = {"n": 0}

    def run_one(pair: str, engine: str):
        source, target = pair.split("-")
        route = get_translation_route(source, target)
        if engine == engines.CT2_INT8:
            for model_pair in route:
                engines.ensure_ct2_model(data_dir, model_pair)
        job = {
            "engine": engine,
            "pair": pair,
            "indices": indices,
            "threads": threads,
            "warmup": args.warmup,
            "data_dir": str(data_dir),
        }
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            job_path, result_path = Path(tmp) / "job.json", Path(tmp) / "result.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run(
                [sys.executable, "-m", "evaluation.worker", str(job_path), str(result_path)],
                cwd=BACKEND_DIR,
                check=True,
            )
            raw = json.loads(result_path.read_text(encoding="utf-8"))
        refs = [references[target][i] for i in indices]
        scores = metrics.corpus_scores(raw["hypotheses"], refs)

        out_file = outputs_dir / engine / f"{pair}.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            for i, hyp, lat in zip(indices, raw["hypotheses"], raw["latencies_s"], strict=True):
                f.write(json.dumps({"index": i, "hypothesis": hyp, "latency_s": lat}, ensure_ascii=False) + "\n")

        entry = {
            **scores,
            "latency": metrics.latency_summary(raw["latencies_s"]),
            "model_size_mb": round(sum(engines.weights_size_bytes(engine, p, data_dir) for p in route) / 1024**2, 1),
            "peak_rss_mb": round(raw["peak_rss_bytes"] / 1024**2, 1),
            "baseline_rss_mb": round(raw["baseline_rss_bytes"] / 1024**2, 1),
            "model_load_s": raw["model_load_s"],
            "beam_sizes": raw["beam_sizes"],
            "batch_size": raw["batch_size"],
            "threads": raw["threads"],
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        count["n"] += 1
        elapsed = time.perf_counter() - started
        eta = elapsed / count["n"] * (len(pending) - count["n"])
        print(
            f"[done] {pair:5} {engine:8} spBLEU {entry['spbleu']:5.1f} chrF {entry['chrf']:5.1f} "
            f"p50 {entry['latency']['p50_ms']:7.1f} ms  ({entry['wall_s']:.0f} s; ~{eta / 60:.0f} min left)",
            flush=True,
        )
        return "en" in (source, target), route, entry

    try:
        results.run_pending(store, jobs, run_one, on_saved=lambda r: results.save(output, r))
    except KeyboardInterrupt:
        print(f"\n[stop] interrupted. Finished runs are saved in {output}; run the same command to resume.")
        return 130
    results.save(output, store)
    print(f"[saved] {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
