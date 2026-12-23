"""Generate the README results table from the results JSON. No number is typed by hand.

    evaluation\\.venv\\Scripts\\python.exe -m evaluation.make_table            # writes README.md
    evaluation\\.venv\\Scripts\\python.exe -m evaluation.make_table --print    # prints only

Pilot results are refused for the README: they may only be printed, labelled PILOT.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from evaluation.run_eval import ALL_PAIRS, FULL_RESULTS

README = Path(__file__).resolve().parents[2] / "README.md"
START = "<!-- EVAL-RESULTS:START -->"
END = "<!-- EVAL-RESULTS:END -->"
ENGINE_LABELS = {"pytorch": "PyTorch fp32", "ct2-int8": "CTranslate2 int8"}


class TableError(Exception):
    pass


def _fmt(value: float) -> str:
    return f"{value:.1f}"


def _beam_text(pairs: dict) -> str:
    """e.g. "4; hi-en: 6": the most common beam size, then the exceptions."""
    beams: dict[str, int] = {}
    for slot in pairs.values():
        for entry in slot["engines"].values():
            beams.update(entry["beam_sizes"])
    common = statistics.mode(beams.values())
    exceptions = [f"{pair}: {beam}" for pair, beam in sorted(beams.items()) if beam != common]
    return "; ".join([str(common), *exceptions])


def render(results: dict) -> str:
    run = results["run"]
    pairs = results["pairs"]
    if not pairs:
        raise TableError("the results file has no finished runs")
    engines = [e for e in ENGINE_LABELS if any(e in p["engines"] for p in pairs.values())]
    lines = []
    if run["kind"] != "full":
        lines += [f"**PILOT ({run['sample_size']} sentences per pair): not for publication.**", ""]

    done = sum(len(p["engines"]) for p in pairs.values())
    expected = len(ALL_PAIRS) * len(engines)
    if done < expected:
        lines += [f"_Incomplete: {done} of {expected} runs finished._", ""]

    lines += [
        "| Pair | Type | Engine | spBLEU | chrF | p50 ms | p95 ms | Weights MB | Peak RSS MB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in [p for p in ALL_PAIRS if p in pairs]:
        slot = pairs[pair]
        kind = "direct" if slot["direct"] else "pivot (" + " → ".join(slot["route"]) + ")"
        for engine in engines:
            e = slot["engines"].get(engine)
            if e is None:
                continue
            lines.append(
                f"| {pair} | {kind} | {ENGINE_LABELS[engine]} | {_fmt(e['spbleu'])} | {_fmt(e['chrf'])} | "
                f"{_fmt(e['latency']['p50_ms'])} | {_fmt(e['latency']['p95_ms'])} | "
                f"{_fmt(e['model_size_mb'])} | {_fmt(e['peak_rss_mb'])} |"
            )

    lines += [
        "",
        "Means over pairs (p50 = median of the per-pair p50 values):",
        "",
        "| Pairs | Engine | Count | spBLEU | chrF | p50 ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, direct in (("direct", True), ("pivot", False)):
        for engine in engines:
            group = [p["engines"][engine] for p in pairs.values() if p["direct"] == direct and engine in p["engines"]]
            if not group:
                continue
            lines.append(
                f"| {label} | {ENGINE_LABELS[engine]} | {len(group)} | "
                f"{_fmt(statistics.mean(g['spbleu'] for g in group))} | "
                f"{_fmt(statistics.mean(g['chrf'] for g in group))} | "
                f"{_fmt(statistics.median(g['latency']['p50_ms'] for g in group))} |"
            )

    compared = [p for p in ALL_PAIRS if "comparison" in pairs.get(p, {})]
    if compared:
        settings = results["comparison_settings"]
        lines += [
            "",
            f"CTranslate2 int8 minus PyTorch fp32, with paired bootstrap 95% intervals "
            f"({settings['samples']} resamples, seed {settings['seed']}). "
            "An interval containing 0 means no measurable difference.",
            "",
            "| Pair | Δ spBLEU | 95% CI | Δ chrF | 95% CI |",
            "|---|---:|---:|---:|---:|",
        ]
        for pair in compared:
            c = pairs[pair]["comparison"]
            b, f = c["spbleu"], c["chrf"]
            lines.append(
                f"| {pair} | {b['delta']:+.1f} | [{b['ci95_low']:+.1f}, {b['ci95_high']:+.1f}] | "
                f"{f['delta']:+.1f} | [{f['ci95_low']:+.1f}, {f['ci95_high']:+.1f}] |"
            )

    first = next(e for p in pairs.values() for e in p["engines"].values())
    env = run["environment"]
    pkgs = env["packages"]
    lines += [
        "",
        f"- **Data:** FLORES-200 devtest, {run['sample_size']} sentences per pair (seed {run['seed']}), "
        f"SHA-256 `{run['dataset']['sha256'][:12]}…`.",
        f"- **Run:** {run['started'][:10]}, {env['cpu']}, {env['physical_cores']} cores / "
        f"{env['logical_cores']} threads, {env['ram_gb']} GB RAM, {env['os']}, Python {env['python']}.",
        f"- **Settings, both engines:** {first['threads']} CPU threads, beam size per model "
        f"({_beam_text(pairs)}), "
        f"app batch size {first['batch_size']}, one sentence per request, "
        f"{run['settings']['warmup_sentences']} warm-up sentences, translation cache off.",
        f"- **Versions:** torch {pkgs['torch']}, transformers {pkgs['transformers']}, "
        f"ctranslate2 {pkgs['ctranslate2']}, sacrebleu {pkgs['sacrebleu']}.",
        f"- **spBLEU signature:** `{first['bleu_signature']}`",
        f"- **chrF signature:** `{first['chrf_signature']}`",
        "- **Weights MB:** weight files of every model on the route (two for a pivot). "
        "**Peak RSS:** whole evaluation process, including Python and library imports.",
    ]
    return "\n".join(lines)


def replace_section(readme_text: str, table: str) -> str:
    if readme_text.count(START) != 1 or readme_text.count(END) != 1:
        raise TableError(f"README must contain {START} and {END} exactly once")
    head, rest = readme_text.split(START)
    _, tail = rest.split(END)
    return f"{head}{START}\n{table}\n{END}{tail}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", type=Path, default=FULL_RESULTS)
    p.add_argument("--print", dest="print_only", action="store_true", help="print instead of writing README.md")
    p.add_argument("--readme", type=Path, default=README)
    args = p.parse_args(argv)

    results = json.loads(args.results.read_text(encoding="utf-8"))
    table = render(results)
    if args.print_only:
        print(table)
        return 0
    if results["run"]["kind"] != "full":
        raise SystemExit("refusing to put pilot results in the README (use --print to view them)")
    original = args.readme.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in original else "\n"  # keep the file's line endings
    updated = replace_section(original.replace("\r\n", "\n"), table).replace("\n", newline)
    args.readme.write_bytes(updated.encode("utf-8"))
    print(f"updated {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
