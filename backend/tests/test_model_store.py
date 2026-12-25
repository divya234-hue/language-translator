"""How a converted model is recognised as valid (no model library needed)."""

import json

import pytest

from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS
from tests.model_helpers import make_converted_model


def test_valid_model_passes_both_checks(tmp_path):
    make_converted_model(tmp_path, "en-fr")
    manifest = model_store.read_manifest(tmp_path, "en-fr")
    model_store.verify_weights(tmp_path, "en-fr", manifest)  # does not raise


def test_folder_name_contains_pair_pinned_revision_and_quantization(tmp_path):
    folder = model_store.model_dir(tmp_path, "hi-en")
    assert folder.name == f"hi-en-{MODEL_REVISIONS['hi-en'][:12]}-int8"


def test_missing_model_says_how_to_fix_it(tmp_path):
    with pytest.raises(
        model_store.InvalidModel, match="converted model missing for en-fr: run python -m app.convert_models"
    ):
        model_store.read_manifest(tmp_path, "en-fr")


def test_folder_without_manifest_is_not_a_model(tmp_path):
    # What an interrupted conversion would look like if it were renamed early.
    folder = make_converted_model(tmp_path, "en-fr")
    (folder / model_store.MANIFEST).unlink()
    with pytest.raises(model_store.InvalidModel, match="missing"):
        model_store.read_manifest(tmp_path, "en-fr")


def test_unreadable_manifest(tmp_path):
    folder = make_converted_model(tmp_path, "en-fr")
    (folder / model_store.MANIFEST).write_text("{not json", encoding="utf-8")
    with pytest.raises(model_store.InvalidModel, match="unreadable manifest"):
        model_store.read_manifest(tmp_path, "en-fr")


@pytest.mark.parametrize(
    "field,value",
    [("revision", "0" * 40), ("model", "Helsinki-NLP/other"), ("quantization", "float16"), ("model_bin_sha256", "")],
)
def test_manifest_that_does_not_match_the_pin_is_rejected(tmp_path, field, value):
    folder = make_converted_model(tmp_path, "en-fr")
    manifest = json.loads((folder / model_store.MANIFEST).read_text(encoding="utf-8"))
    manifest[field] = value
    (folder / model_store.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(model_store.InvalidModel, match="does not match the pinned revision"):
        model_store.read_manifest(tmp_path, "en-fr")


def test_manifest_without_weights(tmp_path):
    folder = make_converted_model(tmp_path, "en-fr")
    (folder / model_store.WEIGHTS).unlink()
    with pytest.raises(model_store.InvalidModel, match="has no model.bin"):
        model_store.read_manifest(tmp_path, "en-fr")


def test_changed_weights_fail_the_checksum(tmp_path):
    folder = make_converted_model(tmp_path, "en-fr", weights=b"original")
    manifest = model_store.read_manifest(tmp_path, "en-fr")
    (folder / model_store.WEIGHTS).write_bytes(b"tampered")
    # read_manifest is cheap and does not hash; verify_weights catches it.
    with pytest.raises(model_store.InvalidModel, match="corrupted \\(checksum mismatch\\).*--force"):
        model_store.verify_weights(tmp_path, "en-fr", manifest)


def test_missing_models_lists_every_model_that_is_not_ready(tmp_path):
    assert len(model_store.missing_models(tmp_path)) == len(MODEL_NAMES) == 8
    for pair in MODEL_NAMES:
        if pair != "hi-en":
            make_converted_model(tmp_path, pair)
    assert model_store.missing_models(tmp_path) == [
        "converted model missing for hi-en: run python -m app.convert_models"
    ]


def test_beam_size_comes_from_the_saved_generation_config(tmp_path):
    make_converted_model(tmp_path, "hi-en", num_beams=6)
    assert model_store.beam_size(tmp_path, "hi-en") == 6
    folder = make_converted_model(tmp_path, "en-fr")
    (folder / "generation_config.json").write_text("{}", encoding="utf-8")
    assert model_store.beam_size(tmp_path, "en-fr") == 1  # transformers' default
