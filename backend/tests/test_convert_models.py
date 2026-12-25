"""The conversion command, with download, converter and test-load mocked."""

import json
import sys
from types import SimpleNamespace

import pytest

from app import convert_models
from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS
from tests.model_helpers import make_converted_model


class Fake:
    """Records conversions; fail_on / interrupt_on make one pair misbehave."""

    def __init__(self):
        self.converted: list[str] = []
        self.fail_on: set[str] = set()
        self.interrupt_on: set[str] = set()
        self.weights = b"int8 weights v1"


@pytest.fixture
def fake(monkeypatch):
    import ctranslate2.converters
    import huggingface_hub

    state = Fake()

    def snapshot_download(repo_id, revision, allow_patterns):
        assert revision == MODEL_REVISIONS[_pair(repo_id)]
        assert "pytorch_model.bin" not in allow_patterns  # never the pickle weights
        return f"/hf/{repo_id}"

    class FakeConverter:
        def __init__(self, source, copy_files):
            self.pair = _pair(source.removeprefix("/hf/"))
            assert copy_files == convert_models.TOKENIZER_FILES

        def convert(self, output_dir, quantization, force):
            assert quantization == "int8"
            out = model_store.Path(output_dir)
            out.mkdir(parents=True)
            (out / "model.bin").write_bytes(state.weights[:4])  # a partial write first
            if self.pair in state.interrupt_on:
                raise KeyboardInterrupt
            if self.pair in state.fail_on:
                raise OSError("disk full")
            (out / "model.bin").write_bytes(state.weights)
            (out / "generation_config.json").write_text('{"num_beams": 4}', encoding="utf-8")
            state.converted.append(self.pair)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(ctranslate2.converters, "TransformersConverter", FakeConverter)
    monkeypatch.setattr(convert_models, "_check_model", lambda folder, pair: None)
    return state


def _pair(repo_id: str) -> str:
    return next(pair for pair, name in MODEL_NAMES.items() if name == repo_id)


def _leftovers(models_dir):
    return [p.name for p in models_dir.iterdir() if p.name.startswith(model_store.TEMP_PREFIX)]


def test_converts_all_models_with_a_manifest(fake, tmp_path, capsys):
    assert convert_models.main(["--models-dir", str(tmp_path)]) == 0

    assert sorted(fake.converted) == sorted(MODEL_NAMES)
    assert model_store.missing_models(tmp_path) == []
    assert all(convert_models.is_valid(tmp_path, pair) for pair in MODEL_NAMES)
    manifest = json.loads((model_store.model_dir(tmp_path, "en-fr") / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["revision"] == MODEL_REVISIONS["en-fr"] and manifest["quantization"] == "int8"
    assert _leftovers(tmp_path) == []
    assert "[ok] 8 model(s) ready" in capsys.readouterr().out


def test_rerun_skips_valid_models(fake, tmp_path, capsys):
    convert_models.main(["--models-dir", str(tmp_path)])
    fake.converted.clear()
    assert convert_models.main(["--models-dir", str(tmp_path)]) == 0
    assert fake.converted == []
    assert capsys.readouterr().out.count("[skip]") == 8


def test_force_replaces_a_valid_model(fake, tmp_path):
    convert_models.main(["en-fr", "--models-dir", str(tmp_path)])
    fake.weights = b"int8 weights v2"
    assert convert_models.main(["en-fr", "--force", "--models-dir", str(tmp_path)]) == 0
    assert (model_store.model_dir(tmp_path, "en-fr") / "model.bin").read_bytes() == b"int8 weights v2"
    assert convert_models.is_valid(tmp_path, "en-fr")
    assert _leftovers(tmp_path) == []


def test_corrupted_model_is_converted_again_without_force(fake, tmp_path):
    folder = make_converted_model(tmp_path, "en-fr", weights=b"good")
    (folder / "model.bin").write_bytes(b"bad")
    assert convert_models.main(["en-fr", "--models-dir", str(tmp_path)]) == 0
    assert fake.converted == ["en-fr"]
    assert convert_models.is_valid(tmp_path, "en-fr")


def test_one_failure_is_reported_others_still_convert_and_nothing_half_written_remains(fake, tmp_path, capsys):
    fake.fail_on = {"hi-en"}
    assert convert_models.main(["--models-dir", str(tmp_path)]) == 1

    err = capsys.readouterr().err
    assert "ERROR: conversion failed for hi-en: OSError: disk full" in err
    assert "ERROR: 1 of 8 model(s) failed to convert: hi-en" in err
    assert not model_store.model_dir(tmp_path, "hi-en").exists()
    assert model_store.missing_models(tmp_path) == [
        "converted model missing for hi-en: run python -m app.convert_models"
    ]
    assert _leftovers(tmp_path) == []


def test_interrupted_conversion_leaves_no_folder_that_looks_valid(fake, tmp_path):
    fake.interrupt_on = {"en-fr"}
    with pytest.raises(KeyboardInterrupt):
        convert_models.convert(tmp_path, "en-fr")
    assert not model_store.model_dir(tmp_path, "en-fr").exists()
    assert _leftovers(tmp_path) == []


def test_failed_test_load_keeps_the_previous_valid_model(fake, tmp_path, monkeypatch):
    convert_models.main(["en-fr", "--models-dir", str(tmp_path)])
    before = (model_store.model_dir(tmp_path, "en-fr") / "model.bin").read_bytes()

    def broken_check(folder, pair):
        raise convert_models.ConversionError("produced no output")

    monkeypatch.setattr(convert_models, "_check_model", broken_check)
    fake.weights = b"broken new weights"
    assert convert_models.main(["en-fr", "--force", "--models-dir", str(tmp_path)]) == 1
    assert (model_store.model_dir(tmp_path, "en-fr") / "model.bin").read_bytes() == before
    assert convert_models.is_valid(tmp_path, "en-fr")
    assert _leftovers(tmp_path) == []


def test_leftovers_from_a_killed_run_are_removed(fake, tmp_path):
    (tmp_path / ".tmp-en-fr-abc").mkdir()
    (tmp_path / ".tmp-en-fr-abc" / "model.bin").write_bytes(b"partial")
    convert_models.main(["en-fr", "--models-dir", str(tmp_path)])
    assert _leftovers(tmp_path) == []


def test_unknown_pair_exits_2_without_converting(fake, tmp_path, capsys):
    assert convert_models.main(["en-xx", "--models-dir", str(tmp_path)]) == 2
    assert "unknown model pair(s): en-xx" in capsys.readouterr().err
    assert fake.converted == []


def test_default_models_dir_comes_from_the_setting(fake, tmp_path, configure):
    configure(models_dir=tmp_path / "from-setting")
    assert convert_models.main(["en-fr"]) == 0
    assert convert_models.is_valid(tmp_path / "from-setting", "en-fr")


@pytest.mark.parametrize("output,ok", [("Bonjour.", True), ("  ", False)])
def test_check_model_test_translates_one_sentence(monkeypatch, tmp_path, output, ok):
    import ctranslate2
    import transformers

    calls = {}

    class Tokenizer:
        def __call__(self, texts):
            calls["source"] = texts
            return {"input_ids": [[1, 2]]}

        def convert_ids_to_tokens(self, ids):
            return ["▁He", "llo"]

        def convert_tokens_to_ids(self, tokens):
            return [3]

        def decode(self, ids, skip_special_tokens):
            return output

    class Translator:
        def __init__(self, path, device, compute_type):
            calls["translator"] = (path, device, compute_type)

        def translate_batch(self, tokens, beam_size, max_decoding_length):
            return [SimpleNamespace(hypotheses=[["▁Bon", "jour"]])]

    monkeypatch.setattr(transformers.MarianTokenizer, "from_pretrained", lambda path: Tokenizer())
    monkeypatch.setattr(ctranslate2, "Translator", Translator)
    if ok:
        convert_models._check_model(tmp_path, "en-fr")
    else:
        with pytest.raises(convert_models.ConversionError, match="no output"):
            convert_models._check_model(tmp_path, "en-fr")
    assert calls["source"] == ["Hello."]
    assert calls["translator"] == (str(tmp_path), "cpu", "int8")


def test_cli_entry_point_exits_with_mains_code():
    # A real process: proves `python -m app.convert_models` runs. An unknown
    # pair exits before anything is downloaded.
    import subprocess
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "app.convert_models", "xx-yy"], cwd=backend, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 2
    assert "unknown model pair(s): xx-yy" in result.stderr
