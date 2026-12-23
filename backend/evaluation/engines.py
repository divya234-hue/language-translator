"""Inference engines for the evaluation.

Both engines run the app's own translation path, app.services.translator
.translate_text (sentence splitting, token-limit chunking, batching, pivot
routes). The "pytorch" engine is the app exactly as deployed. The "ct2-int8"
engine replaces only the two functions that touch the model, _load_model and
_generate, so everything else is the same code.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from app.services import translator
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

PYTORCH = "pytorch"
CT2_INT8 = "ct2-int8"
ENGINES = (PYTORCH, CT2_INT8)

# Files needed to convert a model (the .bin pickle is never downloaded).
_CONVERT_PATTERNS = ["*.json", "*.spm", "model.safetensors"]


def ct2_model_dir(data_dir: Path, pair: str) -> Path:
    return data_dir / "ct2" / f"{pair}-{MODEL_REVISIONS[pair][:12]}-int8"


def ensure_ct2_model(data_dir: Path, pair: str) -> Path:
    """Convert the pinned Hugging Face revision to CTranslate2 int8 (once)."""
    out = ct2_model_dir(data_dir, pair)
    marker = out / "source.json"
    if marker.exists() and (out / "model.bin").exists():
        return out
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download

    local = snapshot_download(MODEL_NAMES[pair], revision=MODEL_REVISIONS[pair], allow_patterns=_CONVERT_PATTERNS)
    TransformersConverter(local).convert(str(out), quantization="int8", force=True)
    marker.write_text(
        json.dumps({"model": MODEL_NAMES[pair], "revision": MODEL_REVISIONS[pair], "quantization": "int8"}),
        encoding="utf-8",
    )
    return out


def weights_size_bytes(engine: str, pair: str, data_dir: Path) -> int:
    """Size of the weights file one direct model needs on disk."""
    if engine == PYTORCH:
        from huggingface_hub import hf_hub_download

        return (
            Path(hf_hub_download(MODEL_NAMES[pair], "model.safetensors", revision=MODEL_REVISIONS[pair])).stat().st_size
        )
    return (ct2_model_dir(data_dir, pair) / "model.bin").stat().st_size


def pytorch_beam_size(pair: str) -> int:
    """The beam size the app uses: each model's own generation_config."""
    from transformers import GenerationConfig

    return GenerationConfig.from_pretrained(MODEL_NAMES[pair], revision=MODEL_REVISIONS[pair]).num_beams


@dataclass
class Ct2Model:
    """A CTranslate2 translator plus the beam size of the model it came from."""

    translator: object
    beam_size: int


def make_ct2_generate(max_decoding_length: int):
    """A drop-in for translator._generate that runs a CTranslate2 Translator.

    Same tokenizer (the pinned MarianTokenizer), same batch it is given, the
    model's own beam size and the same output-length cap as the PyTorch path.
    """

    def generate(model: Ct2Model, tokenizer, texts: list[str]) -> list[str]:
        source = [tokenizer.convert_ids_to_tokens(ids) for ids in tokenizer(texts)["input_ids"]]
        results = model.translator.translate_batch(
            source, beam_size=model.beam_size, max_decoding_length=max_decoding_length
        )
        ids = [tokenizer.convert_tokens_to_ids(r.hypotheses[0]) for r in results]
        return tokenizer.batch_decode(ids, skip_special_tokens=True)

    return generate


def install_ct2(data_dir: Path, threads: int, beam_sizes: dict[str, int]) -> None:
    """Point the app's translator at CTranslate2 int8 models (this process only)."""
    import ctranslate2
    from transformers import MarianTokenizer

    loaded: dict = {}

    def load_model(pair_key: str):
        if pair_key not in loaded:
            model = ctranslate2.Translator(
                str(ct2_model_dir(data_dir, pair_key)),
                device="cpu",
                compute_type="int8",
                intra_threads=threads,
                inter_threads=1,
            )
            tokenizer = MarianTokenizer.from_pretrained(MODEL_NAMES[pair_key], revision=MODEL_REVISIONS[pair_key])
            loaded[pair_key] = (Ct2Model(model, beam_sizes[pair_key]), tokenizer)
        return loaded[pair_key]

    translator._load_model = load_model
    translator._generate = make_ct2_generate(translator.MAX_OUTPUT_TOKENS)
