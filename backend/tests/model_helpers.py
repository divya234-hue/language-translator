"""Builds fake converted-model folders, the same layout the converter writes."""

import hashlib
import json
from pathlib import Path

from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS


def make_converted_model(models_dir: Path, pair: str, *, weights: bytes = b"int8 weights", num_beams: int = 4) -> Path:
    folder = model_store.model_dir(models_dir, pair)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / model_store.WEIGHTS).write_bytes(weights)
    (folder / "generation_config.json").write_text(json.dumps({"num_beams": num_beams}), encoding="utf-8")
    manifest = {
        "model": MODEL_NAMES[pair],
        "revision": MODEL_REVISIONS[pair],
        "quantization": model_store.QUANTIZATION,
        "ctranslate2_version": "test",
        "model_bin_sha256": hashlib.sha256(weights).hexdigest(),
        "created": "2026-01-01T00:00:00+00:00",
    }
    (folder / model_store.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return folder
