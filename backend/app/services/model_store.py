"""Where converted CTranslate2 models live, and how a valid one is recognised.

Layout: MODELS_DIR/<pair>-<first 12 chars of revision>-int8/
    model.bin, config.json, shared_vocabulary.json   CTranslate2 model
    source.spm, target.spm, vocab.json, ...          tokenizer files
    generation_config.json                           decoding settings (beam size)
    manifest.json                                    written last, see below

A folder counts as a model only if manifest.json exists and matches the
pinned revision. The converter writes the manifest as the very last step,
inside a temporary folder, and then renames the folder into place, so an
interrupted conversion can never leave a folder that looks valid.
"""

import hashlib
import json
from pathlib import Path

from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

QUANTIZATION = "int8"
MANIFEST = "manifest.json"
WEIGHTS = "model.bin"
TEMP_PREFIX = ".tmp-"
CONVERT_COMMAND = "python -m app.convert_models"


class InvalidModel(Exception):
    """A converted model is missing, incomplete, or does not match its manifest."""


def model_dir(models_dir: Path, pair: str) -> Path:
    return models_dir / f"{pair}-{MODEL_REVISIONS[pair][:12]}-{QUANTIZATION}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(models_dir: Path, pair: str) -> dict:
    """The manifest of a converted model, if it matches the pinned revision.

    Cheap: does not hash the weights (see verify_weights).
    """
    folder = model_dir(models_dir, pair)
    path = folder / MANIFEST
    if not path.exists():
        raise InvalidModel(f"converted model missing for {pair}: run {CONVERT_COMMAND}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise InvalidModel(f"converted model for {pair} has an unreadable manifest: run {CONVERT_COMMAND}") from e
    expected = {"model": MODEL_NAMES[pair], "revision": MODEL_REVISIONS[pair], "quantization": QUANTIZATION}
    if any(manifest.get(k) != v for k, v in expected.items()) or not manifest.get("model_bin_sha256"):
        raise InvalidModel(f"converted model for {pair} does not match the pinned revision: run {CONVERT_COMMAND}")
    if not (folder / WEIGHTS).exists():
        raise InvalidModel(f"converted model for {pair} has no {WEIGHTS}: run {CONVERT_COMMAND} --force")
    return manifest


def verify_weights(models_dir: Path, pair: str, manifest: dict) -> None:
    """Hash model.bin and compare it with the manifest (detects corruption or tampering)."""
    actual = sha256_file(model_dir(models_dir, pair) / WEIGHTS)
    if actual != manifest["model_bin_sha256"]:
        raise InvalidModel(
            f"converted model for {pair} is corrupted (checksum mismatch): run {CONVERT_COMMAND} --force"
        )


def missing_models(models_dir: Path) -> list[str]:
    """Human-readable problems, one per model that is not ready to load."""
    problems = []
    for pair in MODEL_NAMES:
        try:
            read_manifest(models_dir, pair)
        except InvalidModel as e:
            problems.append(str(e))
    return problems


def beam_size(models_dir: Path, pair: str) -> int:
    """The model's own beam size, from the generation_config.json saved with it."""
    config = json.loads((model_dir(models_dir, pair) / "generation_config.json").read_text(encoding="utf-8"))
    return int(config.get("num_beams", 1))
