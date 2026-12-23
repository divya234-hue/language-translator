"""The results file: saved after every (pair, engine) run, resumable.

A run is resumable only with the same settings. The "fingerprint" holds
everything that changes the numbers (sentences, threads, versions, model
revisions, CPU); if it differs, the old file is never mixed with new results.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1


class ResumeMismatch(Exception):
    pass


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_results(run: dict, fingerprint: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run": {**run, "started": now_iso(), "updated": None},
        "fingerprint": fingerprint,
        "pairs": {},
    }


def load_or_create(path: Path, run: dict, fingerprint: dict, fresh: bool = False) -> dict:
    if fresh or not path.exists():
        return new_results(run, fingerprint)
    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing.get("schema_version") != SCHEMA_VERSION:
        raise ResumeMismatch(f"{path} uses schema {existing.get('schema_version')}, expected {SCHEMA_VERSION}")
    old = existing.get("fingerprint", {})
    changed = sorted(k for k in set(old) | set(fingerprint) if old.get(k) != fingerprint.get(k))
    if changed:
        raise ResumeMismatch(
            f"{path} was produced with different settings ({', '.join(changed)}). "
            "Use --fresh to start over, or --output for a new file."
        )
    return existing


def is_done(results: dict, pair: str, engine: str) -> bool:
    return engine in results["pairs"].get(pair, {}).get("engines", {})


def record(results: dict, pair: str, direct: bool, route: list[str], engine: str, entry: dict) -> None:
    slot = results["pairs"].setdefault(pair, {"direct": direct, "route": route, "engines": {}})
    slot["engines"][engine] = entry
    results["run"]["updated"] = now_iso()


def save(path: Path, results: dict) -> None:
    """Write to a temporary file, then rename: an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_pending(results: dict, jobs: list[tuple[str, str]], run_one, on_saved=None) -> list[tuple[str, str]]:
    """Run every (pair, engine) not already in results, saving after each.

    run_one(pair, engine) -> (direct, route, entry). on_saved(results) persists.
    Returns the jobs that were run (skipped ones are not included).
    """
    ran = []
    for pair, engine in jobs:
        if is_done(results, pair, engine):
            continue
        direct, route, entry = run_one(pair, engine)
        record(results, pair, direct, route, engine, entry)
        if on_saved is not None:
            on_saved(results)
        ran.append((pair, engine))
    return ran
