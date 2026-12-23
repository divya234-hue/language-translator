"""Tests for backend/evaluation: metrics, dataset handling, resume and the README table.

No data, model or tokenizer is downloaded: the dataset is a small fake archive
built here, BLEU's default tokenizer is replaced by a stub where it would
download, and real scoring uses sacrebleu's offline "13a" tokenizer.
"""

import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.languages import MODEL_REVISIONS, get_translation_route
from evaluation import dataset, engines, make_table, metrics, results, significance, system
from evaluation.run_eval import ALL_PAIRS

# --- metrics -----------------------------------------------------------------


def test_bleu_uses_the_flores200_tokenizer_by_default(monkeypatch):
    seen = {}

    class FakeBLEU:
        def __init__(self, tokenize):
            seen["tokenize"] = tokenize

        def corpus_score(self, hyps, refs):
            return SimpleNamespace(score=12.345)

        def get_signature(self):
            return "nrefs:1|tok:flores200"

    monkeypatch.setattr(metrics, "BLEU", FakeBLEU)
    scores = metrics.corpus_scores(["a b c"], ["a b c"])
    assert seen["tokenize"] == "flores200"
    assert scores["spbleu"] == 12.35
    assert scores["bleu_signature"] == "nrefs:1|tok:flores200"


def test_bleu_tokenizer_file_is_verified_against_its_pinned_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "BLEU", lambda tokenize: None)  # stands in for the download
    spm = tmp_path / metrics.FLORES200_SPM_FILE
    spm.parent.mkdir(parents=True)
    spm.write_bytes(b"tokenizer model")
    monkeypatch.setattr(metrics, "FLORES200_SPM_SHA256", dataset.sha256_file(spm))
    assert metrics.prepare_bleu_tokenizer(tmp_path) == metrics.FLORES200_SPM_SHA256

    spm.write_bytes(b"a different tokenizer")
    with pytest.raises(RuntimeError, match="SHA-256"):
        metrics.prepare_bleu_tokenizer(tmp_path)


def test_identical_output_scores_100():
    refs = ["The cat sits on the mat.", "It is raining today."]
    scores = metrics.corpus_scores(refs, refs, tokenize="13a")
    assert scores["spbleu"] == 100.0
    assert scores["chrf"] == 100.0


def test_wrong_output_scores_lower():
    refs = ["The cat sits on the mat."]
    good = metrics.corpus_scores(["The cat sits on the mat."], refs, tokenize="13a")
    bad = metrics.corpus_scores(["A dog runs in the park."], refs, tokenize="13a")
    assert bad["spbleu"] < good["spbleu"]
    assert bad["chrf"] < good["chrf"]


def test_signatures_describe_the_metric():
    scores = metrics.corpus_scores(["x y"], ["x y"], tokenize="13a")
    assert "tok:13a" in scores["bleu_signature"]
    assert "nc:6" in scores["chrf_signature"]  # chrF: character n-grams up to 6


@pytest.mark.parametrize("hyps, refs", [(["a"], ["a", "b"]), ([], [])])
def test_corpus_scores_rejects_bad_input(hyps, refs):
    with pytest.raises(ValueError):
        metrics.corpus_scores(hyps, refs, tokenize="13a")


def test_sentence_chrf_ranks_closer_output_higher():
    ref = "Bonjour tout le monde"
    assert metrics.sentence_chrf("Bonjour tout le monde", ref) > metrics.sentence_chrf("Au revoir", ref)


def test_percentile_interpolates_like_numpy():
    values = [4.0, 1.0, 3.0, 2.0]
    assert metrics.percentile(values, 50) == 2.5
    assert metrics.percentile(values, 95) == pytest.approx(3.85)
    assert metrics.percentile(values, 0) == 1.0
    assert metrics.percentile(values, 100) == 4.0
    assert metrics.percentile([7.0], 95) == 7.0


@pytest.mark.parametrize("values, q", [([], 50), ([1.0], 101)])
def test_percentile_rejects_bad_input(values, q):
    with pytest.raises(ValueError):
        metrics.percentile(values, q)


def test_latency_summary_reports_milliseconds():
    summary = metrics.latency_summary([0.1, 0.2, 0.3, 0.4])
    assert summary == {"n": 4, "p50_ms": 250.0, "p95_ms": 385.0, "mean_ms": 250.0}


# --- dataset -----------------------------------------------------------------


def test_sample_is_seeded_sorted_and_reproducible():
    a = dataset.sample_indices(1012, 20, seed=1)
    assert a == dataset.sample_indices(1012, 20, seed=1)
    assert a != dataset.sample_indices(1012, 20, seed=2)
    assert a == sorted(a) and len(set(a)) == 20 and all(0 <= i < 1012 for i in a)


def test_full_sample_is_every_sentence_in_order():
    assert dataset.sample_indices(5, None, seed=1) == [0, 1, 2, 3, 4]
    assert dataset.sample_indices(5, 99, seed=1) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        dataset.sample_indices(5, 0, seed=1)


def _fake_archive(path: Path, sizes: dict[str, int], skip: str | None = None, extra: str | None = None) -> None:
    with tarfile.open(path, "w:gz") as tar:
        names = [
            f"./flores200_dataset/{split}/{code}.{split}" for code in dataset.FLORES_CODES.values() for split in sizes
        ]
        if extra:
            names.append(extra)
        for name in names:
            if skip and name.endswith(skip):
                continue
            split = name.rsplit(".", 1)[1] if name.endswith(tuple(sizes)) else "dev"
            data = "".join(f"{name} line {i}\n" for i in range(sizes.get(split, 1))).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def fake_flores(tmp_path, monkeypatch):
    sizes = {"dev": 3, "devtest": 4}
    monkeypatch.setattr(dataset, "SPLIT_SIZES", sizes)
    source = tmp_path / "upstream.tar.gz"
    _fake_archive(source, sizes, extra="./flores200_dataset/devtest/zul_Latn.devtest")
    monkeypatch.setattr(dataset, "FLORES_SHA256", dataset.sha256_file(source))
    calls = []

    def download(url, dest):
        calls.append(url)
        dest.write_bytes(source.read_bytes())

    return SimpleNamespace(data_dir=tmp_path / "data", download=download, calls=calls)


def test_dataset_is_downloaded_once_verified_and_only_needed_files_extracted(fake_flores):
    root = dataset.ensure_dataset(fake_flores.data_dir, download=fake_flores.download)
    assert fake_flores.calls == [dataset.FLORES_URL]
    assert dataset.load_split(root, "hi", "devtest")[3].endswith("hin_Deva.devtest line 3")
    assert len(dataset.load_split(root, "en", "dev")) == 3
    assert not (root / "devtest" / "zul_Latn.devtest").exists()

    dataset.ensure_dataset(fake_flores.data_dir, download=fake_flores.download)
    assert len(fake_flores.calls) == 1


def test_checksum_mismatch_is_refused_before_extracting(fake_flores, monkeypatch):
    monkeypatch.setattr(dataset, "FLORES_SHA256", "0" * 64)
    with pytest.raises(dataset.DatasetError, match="SHA-256"):
        dataset.ensure_dataset(fake_flores.data_dir, download=fake_flores.download)
    assert not (fake_flores.data_dir / dataset.EXTRACTED_DIR).exists()


def test_archive_missing_a_language_is_refused(tmp_path, monkeypatch):
    sizes = {"dev": 1, "devtest": 1}
    monkeypatch.setattr(dataset, "SPLIT_SIZES", sizes)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    archive = data_dir / dataset.ARCHIVE_NAME
    _fake_archive(archive, sizes, skip="hin_Deva.devtest")
    monkeypatch.setattr(dataset, "FLORES_SHA256", dataset.sha256_file(archive))
    with pytest.raises(dataset.DatasetError, match="missing"):
        dataset.ensure_dataset(data_dir, download=lambda url, dest: None)


def test_split_with_wrong_line_count_is_refused(tmp_path):
    (tmp_path / "devtest").mkdir()
    (tmp_path / "devtest" / "eng_Latn.devtest").write_text("only one line\n", encoding="utf-8")
    with pytest.raises(dataset.DatasetError, match="expected 1012"):
        dataset.load_split(tmp_path, "en", "devtest")


# --- resume ------------------------------------------------------------------

FINGERPRINT = {"kind": "full", "indices": [0, 1], "threads": 4}
RUN = {"kind": "full", "sample_size": 2}


def _entry(score: float) -> dict:
    return {"spbleu": score}


def test_new_results_file_is_created_when_missing(tmp_path):
    store = results.load_or_create(tmp_path / "r.json", RUN, FINGERPRINT)
    assert store["pairs"] == {} and store["fingerprint"] == FINGERPRINT


def test_results_are_saved_after_every_run_and_resume_skips_finished_ones(tmp_path):
    path = tmp_path / "r.json"
    jobs = [("en-fr", "pytorch"), ("en-fr", "ct2-int8"), ("hi-fr", "pytorch")]
    seen = []

    def interrupted(pair, engine):
        if len(seen) == 2:
            raise KeyboardInterrupt
        seen.append((pair, engine))
        return pair == "en-fr", get_translation_route(*pair.split("-")), _entry(1.0)

    store = results.load_or_create(path, RUN, FINGERPRINT)
    with pytest.raises(KeyboardInterrupt):
        results.run_pending(store, jobs, interrupted, on_saved=lambda r: results.save(path, r))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved["pairs"]["en-fr"]["engines"]) == {"pytorch", "ct2-int8"}
    assert "hi-fr" not in saved["pairs"]

    rerun = []

    def run_one(pair, engine):
        rerun.append((pair, engine))
        return False, ["hi-en", "en-fr"], _entry(2.0)

    resumed = results.load_or_create(path, RUN, FINGERPRINT)
    ran = results.run_pending(resumed, jobs, run_one, on_saved=lambda r: results.save(path, r))
    assert ran == rerun == [("hi-fr", "pytorch")]
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final["pairs"]["hi-fr"]["route"] == ["hi-en", "en-fr"]
    assert final["pairs"]["en-fr"]["engines"]["pytorch"] == _entry(1.0)


def test_resume_with_different_settings_is_refused(tmp_path):
    path = tmp_path / "r.json"
    results.save(path, results.new_results(RUN, FINGERPRINT))
    with pytest.raises(results.ResumeMismatch, match="threads"):
        results.load_or_create(path, RUN, {**FINGERPRINT, "threads": 8})


def test_fresh_ignores_an_existing_file(tmp_path):
    path = tmp_path / "r.json"
    old = results.new_results(RUN, FINGERPRINT)
    results.record(old, "en-fr", True, ["en-fr"], "pytorch", _entry(1.0))
    results.save(path, old)
    assert results.load_or_create(path, RUN, {**FINGERPRINT, "threads": 8}, fresh=True)["pairs"] == {}


def test_save_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "sub" / "r.json"
    results.save(path, {"a": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert [p.name for p in path.parent.iterdir()] == ["r.json"]


# --- pairs and engines -------------------------------------------------------


def test_all_twenty_pairs_with_the_eight_direct_ones_first():
    assert len(ALL_PAIRS) == len(set(ALL_PAIRS)) == 20
    assert all(len(get_translation_route(*p.split("-"))) == 1 for p in ALL_PAIRS[:8])
    assert all(len(get_translation_route(*p.split("-"))) == 2 for p in ALL_PAIRS[8:])


def test_ct2_generate_uses_the_same_tokenizer_the_models_beam_and_length():
    class FakeTokenizer:
        def __call__(self, texts):
            return {"input_ids": [[ord(c) for c in t] for t in texts]}

        def convert_ids_to_tokens(self, ids):
            return [chr(i) for i in ids]

        def convert_tokens_to_ids(self, tokens):
            return [ord(t) for t in tokens]

        def batch_decode(self, ids, skip_special_tokens):
            assert skip_special_tokens
            return ["".join(chr(i) for i in seq).upper() for seq in ids]

    calls = {}

    class FakeTranslator:
        def translate_batch(self, source, beam_size, max_decoding_length):
            calls.update(source=source, beam_size=beam_size, max_decoding_length=max_decoding_length)
            return [SimpleNamespace(hypotheses=[tokens]) for tokens in source]

    generate = engines.make_ct2_generate(max_decoding_length=512)
    model = engines.Ct2Model(FakeTranslator(), beam_size=6)
    assert generate(model, FakeTokenizer(), ["ab", "c"]) == ["AB", "C"]
    assert calls == {"source": [["a", "b"], ["c"]], "beam_size": 6, "max_decoding_length": 512}


def test_converted_model_directory_names_the_pinned_revision(tmp_path):
    path = engines.ct2_model_dir(tmp_path, "hi-en")
    assert MODEL_REVISIONS["hi-en"][:12] in path.name and path.name.endswith("int8")


# --- README table ------------------------------------------------------------


def _engine_result(spbleu: float, chrf: float, p50: float, beam_sizes: dict | None = None) -> dict:
    return {
        "spbleu": spbleu,
        "chrf": chrf,
        "bleu_signature": "nrefs:1|case:mixed|eff:no|tok:flores200|smooth:exp|version:2.6.0",
        "chrf_signature": "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0",
        "latency": {"n": 2, "p50_ms": p50, "p95_ms": p50 * 2, "mean_ms": p50},
        "model_size_mb": 285.0,
        "peak_rss_mb": 1234.5,
        "baseline_rss_mb": 500.0,
        "model_load_s": 1.0,
        "beam_sizes": beam_sizes or {"en-fr": 4},
        "batch_size": 8,
        "threads": 4,
        "wall_s": 3.0,
    }


def _results(kind: str = "full") -> dict:
    return {
        "schema_version": 1,
        "run": {
            "kind": kind,
            "sample_size": 2,
            "seed": 7,
            "started": "2026-12-23T10:00:00+00:00",
            "dataset": {"sha256": "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"},
            "settings": {"warmup_sentences": 3},
            "environment": {
                "cpu": "Test CPU",
                "physical_cores": 4,
                "logical_cores": 8,
                "ram_gb": 16.0,
                "os": "TestOS",
                "python": "3.12.10",
                "packages": {
                    "torch": "2.16.0+cpu",
                    "transformers": "5.27.1",
                    "ctranslate2": "4.9.4",
                    "sacrebleu": "2.6.0",
                },
            },
        },
        "fingerprint": {},
        "pairs": {
            "en-fr": {
                "direct": True,
                "route": ["en-fr"],
                "engines": {
                    "pytorch": _engine_result(41.26, 64.0, 100.0),
                    "ct2-int8": _engine_result(40.0, 63.0, 30.0),
                },
            },
            "hi-fr": {
                "direct": False,
                "route": ["hi-en", "en-fr"],
                "engines": {
                    "pytorch": _engine_result(20.0, 45.0, 200.0, {"hi-en": 6, "en-fr": 4}),
                    "ct2-int8": _engine_result(19.0, 44.0, 60.0, {"hi-en": 6, "en-fr": 4}),
                },
            },
        },
    }


def test_table_is_built_from_the_json_values():
    table = make_table.render(_results())
    assert "| en-fr | direct | PyTorch fp32 | 41.3 | 64.0 | 100.0 | 200.0 | 285.0 | 1234.5 |" in table
    assert "| hi-fr | pivot (hi-en → en-fr) | CTranslate2 int8 | 19.0 | 44.0 | 60.0 | 120.0 |" in table
    assert "| direct | PyTorch fp32 | 1 | 41.3 | 64.0 | 100.0 |" in table
    assert "tok:flores200" in table and "nc:6" in table
    assert "beam size per model (4; hi-en: 6)" in table
    assert "_Incomplete: 4 of 40 runs finished._" in table
    assert "PILOT" not in table


def test_pilot_table_is_labelled_and_never_written_to_the_readme(tmp_path):
    data = _results("pilot")
    assert make_table.render(data).startswith("**PILOT")
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(f"x\n{make_table.START}\nold\n{make_table.END}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="pilot"):
        make_table.main([str(path), "--readme", str(readme)])
    assert "old" in readme.read_text(encoding="utf-8")
    assert make_table.main([str(path), "--print"]) == 0


def test_only_the_marked_section_of_the_readme_changes_and_line_endings_are_kept(tmp_path):
    path = tmp_path / "full.json"
    path.write_text(json.dumps(_results()), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_bytes(f"# Title\r\n\r\n{make_table.START}\r\nold\r\n{make_table.END}\r\nafter\r\n".encode())
    make_table.main([str(path), "--readme", str(readme)])
    text = readme.read_bytes().decode()
    assert text.startswith("# Title\r\n") and text.endswith(f"{make_table.END}\r\nafter\r\n")
    assert "old" not in text and "| en-fr | direct |" in text
    assert "\n" not in text.replace("\r\n", "")


def test_readme_markers_must_exist_exactly_once():
    with pytest.raises(make_table.TableError):
        make_table.replace_section("no markers here", "table")
    with pytest.raises(make_table.TableError):
        make_table.render({**_results(), "pairs": {}})


def test_the_real_readme_has_the_results_markers():
    text = make_table.README.read_text(encoding="utf-8")
    assert text.count(make_table.START) == 1 and text.count(make_table.END) == 1


# --- mixing old results ------------------------------------------------------


def test_source_digest_changes_with_the_code_and_ignores_venv_and_line_endings(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_bytes(b"x = 1\n")
    first = system.source_digest(tmp_path)
    (tmp_path / "pkg" / "a.py").write_bytes(b"x = 1\r\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("anything", encoding="utf-8")
    assert system.source_digest(tmp_path) == first
    (tmp_path / "pkg" / "a.py").write_bytes(b"x = 2\n")
    assert system.source_digest(tmp_path) != first


def test_results_from_older_app_code_cannot_be_resumed(tmp_path):
    path = tmp_path / "r.json"
    old = {**FINGERPRINT, "app_code_sha256": "before-the-fix"}
    results.save(path, results.new_results(RUN, old))
    with pytest.raises(results.ResumeMismatch, match="app_code_sha256"):
        results.load_or_create(path, RUN, {**FINGERPRINT, "app_code_sha256": "after-the-fix"})


def test_pilot_results_can_never_be_resumed_as_a_full_run(tmp_path):
    path = tmp_path / "r.json"
    results.save(path, results.new_results(RUN, {**FINGERPRINT, "kind": "pilot"}))
    with pytest.raises(results.ResumeMismatch, match="kind"):
        results.load_or_create(path, RUN, {**FINGERPRINT, "kind": "full"})


# --- paired bootstrap --------------------------------------------------------


def _mean(stats):
    return float(stats[0]) / float(stats[1])


def _stats(values):
    return [[v, 1] for v in values]


def test_bootstrap_of_identical_systems_is_exactly_zero():
    stats = _stats([0.1, 0.5, 0.9, 0.3])
    assert significance.paired_bootstrap(stats, stats, _mean, samples=200) == {
        "delta": 0.0,
        "ci95_low": 0.0,
        "ci95_high": 0.0,
    }


def test_bootstrap_interval_excludes_zero_for_a_consistently_better_system():
    base = _stats([0.2, 0.4, 0.3, 0.5, 0.1, 0.6] * 10)
    better = _stats([v + 0.1 for v in [0.2, 0.4, 0.3, 0.5, 0.1, 0.6] * 10])
    r = significance.paired_bootstrap(base, better, _mean, samples=300)
    assert r["delta"] == pytest.approx(0.1, abs=0.01)
    assert r["ci95_low"] > 0


def test_bootstrap_interval_contains_zero_for_noise_and_is_reproducible():
    base = _stats([0.2, 0.9, 0.1, 0.8, 0.5, 0.4])
    other = _stats([0.9, 0.2, 0.8, 0.1, 0.4, 0.5])  # same values, shuffled
    r = significance.paired_bootstrap(base, other, _mean, samples=300, seed=1)
    assert r["ci95_low"] < 0 < r["ci95_high"]
    assert r == significance.paired_bootstrap(base, other, _mean, samples=300, seed=1)


def test_bootstrap_needs_the_same_sentences_for_both_engines():
    with pytest.raises(ValueError):
        significance.paired_bootstrap(_stats([0.1]), _stats([0.1, 0.2]), _mean)


@pytest.fixture
def offline_scoring(monkeypatch):
    """Score with sacrebleu's offline 13a tokenizer instead of downloading flores200."""
    real = metrics.corpus_scores
    monkeypatch.setattr(metrics, "BLEU_TOKENIZER", "13a")
    monkeypatch.setattr(metrics, "corpus_scores", lambda h, r: real(h, r, tokenize="13a"))
    return real


def _write_outputs(outputs_dir: Path, engine: str, pair: str, rows: list[tuple[int, str]]) -> None:
    (outputs_dir / engine).mkdir(parents=True, exist_ok=True)
    with open(outputs_dir / engine / f"{pair}.jsonl", "w", encoding="utf-8") as f:
        for index, hyp in rows:
            f.write(json.dumps({"index": index, "hypothesis": hyp, "latency_s": 0.1}) + "\n")


def _comparison_case(tmp_path, offline_scoring):
    refs = ["the cat sat on the mat", "a dog ran in the park", "it rained all day long", "we ate fish for dinner"]
    indices = [0, 1, 2, 3]
    base = ["the cat sat on a mat", "a dog runs in a park", "it rains all day", "we ate fish at dinner"]
    cand = ["the cat sat on the mat", "a dog ran in the park", "it rained all day", "we ate fish for dinner"]
    outputs = tmp_path / "outputs"
    _write_outputs(outputs, "pytorch", "en-fr", list(zip(indices, base, strict=True)))
    _write_outputs(outputs, "ct2-int8", "en-fr", list(zip(indices, cand, strict=True)))
    store = {
        "fingerprint": {"indices": indices},
        "pairs": {
            "en-fr": {
                "engines": {
                    "pytorch": offline_scoring(base, refs, tokenize="13a"),
                    "ct2-int8": offline_scoring(cand, refs, tokenize="13a"),
                }
            }
        },
    }
    return store, outputs, refs


def test_comparison_is_computed_from_the_saved_outputs(tmp_path, offline_scoring):
    store, outputs, refs = _comparison_case(tmp_path, offline_scoring)
    result = significance.compare_pair(store, "en-fr", outputs, refs, samples=200, seed=3)
    assert result["spbleu"]["delta"] > 0 and result["chrf"]["delta"] > 0
    assert result["spbleu"]["ci95_low"] <= result["spbleu"]["delta"] <= result["spbleu"]["ci95_high"]


def test_outputs_that_do_not_reproduce_the_stored_scores_are_refused(tmp_path, offline_scoring):
    store, outputs, refs = _comparison_case(tmp_path, offline_scoring)
    store["pairs"]["en-fr"]["engines"]["pytorch"]["spbleu"] += 1.0  # e.g. outputs of another run
    with pytest.raises(significance.OutputsMismatch, match="reproduce"):
        significance.compare_pair(store, "en-fr", outputs, refs, samples=10, seed=3)


def test_outputs_for_other_sentences_are_refused(tmp_path, offline_scoring):
    store, outputs, refs = _comparison_case(tmp_path, offline_scoring)
    store["fingerprint"]["indices"] = [0, 1, 2, 5]
    with pytest.raises(significance.OutputsMismatch, match="different sentences"):
        significance.compare_pair(store, "en-fr", outputs, refs + ["x", "y"], samples=10, seed=3)


def test_table_shows_the_confidence_intervals_when_computed():
    data = _results()
    data["comparison_settings"] = {"samples": 1000, "seed": 12345}
    data["pairs"]["en-fr"]["comparison"] = {
        "spbleu": {"delta": -1.26, "ci95_low": -2.5, "ci95_high": 0.04},
        "chrf": {"delta": -1.0, "ci95_low": -1.8, "ci95_high": -0.2},
    }
    table = make_table.render(data)
    assert "| en-fr | -1.3 | [-2.5, +0.0] | -1.0 | [-1.8, -0.2] |" in table
    assert "1000 resamples, seed 12345" in table
    assert "| Pair | Δ spBLEU |" not in make_table.render(_results())
