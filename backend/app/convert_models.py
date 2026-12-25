"""Convert the pinned Hugging Face models to CTranslate2 int8 for the app.

Run from backend/ with the conversion dependencies installed
(pip install -r requirements-convert.txt):

    python -m app.convert_models                 # all 8 models; valid ones are skipped
    python -m app.convert_models en-fr hi-en     # only these
    python -m app.convert_models --force         # convert again even if valid
    python -m app.convert_models --models-dir D:\\models

Safe to rerun and to interrupt: each model is converted into a temporary
folder, test-loaded, given a manifest (revision, quantization, SHA-256 of
model.bin) as the very last file, and only then renamed into place. A model
that is already valid (manifest matches and the weights hash matches) is
skipped. Never run by the app itself: requests never trigger a conversion.
"""

import argparse
import json
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

# Downloaded from the pinned revision (never the pickle pytorch_model.bin).
DOWNLOAD_PATTERNS = ["*.json", "*.spm", "model.safetensors"]
# Copied next to the converted weights, so the app tokenizes from the model
# folder and never needs Hugging Face at runtime.
TOKENIZER_FILES = ["source.spm", "target.spm", "vocab.json", "tokenizer_config.json", "generation_config.json"]
# A sentence in each source language, used to test-load a converted model.
CHECK_SENTENCES = {"en": "Hello.", "fr": "Bonjour.", "de": "Guten Morgen.", "es": "Buenos días.", "hi": "नमस्ते।"}


class ConversionError(Exception):
    pass


def is_valid(models_dir: Path, pair: str) -> bool:
    try:
        manifest = model_store.read_manifest(models_dir, pair)
        model_store.verify_weights(models_dir, pair, manifest)
    except model_store.InvalidModel:
        return False
    return True


def remove_leftovers(models_dir: Path) -> None:
    """Delete temporary folders left by an interrupted conversion."""
    for leftover in models_dir.glob(f"{model_store.TEMP_PREFIX}*"):
        shutil.rmtree(leftover, ignore_errors=True)


def _check_model(folder: Path, pair: str) -> None:
    import ctranslate2
    from transformers import MarianTokenizer

    tokenizer = MarianTokenizer.from_pretrained(str(folder))
    translator = ctranslate2.Translator(str(folder), device="cpu", compute_type=model_store.QUANTIZATION)
    tokens = [tokenizer.convert_ids_to_tokens(ids) for ids in tokenizer([CHECK_SENTENCES[pair[:2]]])["input_ids"]]
    hypothesis = translator.translate_batch(tokens, beam_size=1, max_decoding_length=32)[0].hypotheses[0]
    text = tokenizer.decode(tokenizer.convert_tokens_to_ids(hypothesis), skip_special_tokens=True)
    if not text.strip():
        raise ConversionError(f"{pair}: the converted model produced no output")


def convert(models_dir: Path, pair: str) -> Path:
    """Convert one model and move it into place. Returns its folder."""
    import ctranslate2
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download

    final = model_store.model_dir(models_dir, pair)
    tmp = models_dir / f"{model_store.TEMP_PREFIX}{final.name}-{uuid.uuid4().hex[:8]}"
    try:
        source = snapshot_download(MODEL_NAMES[pair], revision=MODEL_REVISIONS[pair], allow_patterns=DOWNLOAD_PATTERNS)
        TransformersConverter(source, copy_files=TOKENIZER_FILES).convert(
            str(tmp), quantization=model_store.QUANTIZATION, force=True
        )
        _check_model(tmp, pair)
        manifest = {
            "model": MODEL_NAMES[pair],
            "revision": MODEL_REVISIONS[pair],
            "quantization": model_store.QUANTIZATION,
            "ctranslate2_version": ctranslate2.__version__,
            "model_bin_sha256": model_store.sha256_file(tmp / model_store.WEIGHTS),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        # The manifest is written last: before this line the folder is not a model.
        (tmp / model_store.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if final.exists():
            old = models_dir / f"{model_store.TEMP_PREFIX}old-{final.name}-{uuid.uuid4().hex[:8]}"
            final.rename(old)
            tmp.rename(final)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp.rename(final)
        return final
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs", nargs="*", help=f"model pairs (default: all of {', '.join(MODEL_NAMES)})")
    p.add_argument("--models-dir", type=Path, default=None, help="default: the MODELS_DIR setting")
    p.add_argument("--force", action="store_true", help="convert again even if the model is valid")
    args = p.parse_args(argv)

    models_dir = (args.models_dir or get_settings().models_dir).resolve()
    pairs = args.pairs or list(MODEL_NAMES)
    unknown = [pair for pair in pairs if pair not in MODEL_NAMES]
    if unknown:
        print(f"ERROR: unknown model pair(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    models_dir.mkdir(parents=True, exist_ok=True)
    remove_leftovers(models_dir)
    failed = []
    for pair in pairs:
        if not args.force and is_valid(models_dir, pair):
            print(f"[skip] {pair}: already converted and verified", flush=True)
            continue
        print(f"[convert] {pair}: {MODEL_NAMES[pair]}@{MODEL_REVISIONS[pair][:12]} -> int8", flush=True)
        try:
            folder = convert(models_dir, pair)
        except Exception as e:  # report every model, then fail
            failed.append(pair)
            print(f"ERROR: conversion failed for {pair}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        size_mb = (folder / model_store.WEIGHTS).stat().st_size / 1024**2
        print(f"[done] {pair}: {folder.name} ({size_mb:.1f} MB)", flush=True)

    if failed:
        print(
            f"ERROR: {len(failed)} of {len(pairs)} model(s) failed to convert: {', '.join(failed)}. "
            "Nothing half-written was left behind; fix the cause and run the command again.",
            file=sys.stderr,
        )
        return 1
    print(f"[ok] {len(pairs)} model(s) ready in {models_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
