"""Inference engines for the evaluation.

Both engines run the app's own translation path, app.services.translator
.translate_text (sentence splitting, token-limit chunking, batching, pivot
routes), with the app's engine chosen by the INFERENCE_ENGINE setting:

- "pytorch"  -> INFERENCE_ENGINE=pytorch: the Hugging Face models (fp32).
- "ct2-int8" -> INFERENCE_ENGINE=ctranslate2: the int8 models made by the
  app's converter (app/convert_models.py), stored under the data directory.
"""

from pathlib import Path

from app.services import model_store
from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

PYTORCH = "pytorch"
CT2_INT8 = "ct2-int8"
ENGINES = (PYTORCH, CT2_INT8)
APP_ENGINE = {PYTORCH: "pytorch", CT2_INT8: "ctranslate2"}


def ct2_models_dir(data_dir: Path) -> Path:
    return data_dir / "ct2"


def ensure_ct2_model(data_dir: Path, pair: str) -> Path:
    """Convert with the app's converter, unless a valid conversion exists."""
    from app.convert_models import convert, is_valid

    models_dir = ct2_models_dir(data_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    if not is_valid(models_dir, pair):
        convert(models_dir, pair)
    return model_store.model_dir(models_dir, pair)


def weights_size_bytes(engine: str, pair: str, data_dir: Path) -> int:
    """Size of the weights file one direct model needs on disk."""
    if engine == PYTORCH:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MODEL_NAMES[pair], "model.safetensors", revision=MODEL_REVISIONS[pair])
        return Path(path).stat().st_size
    return (model_store.model_dir(ct2_models_dir(data_dir), pair) / model_store.WEIGHTS).stat().st_size


def beam_size(engine: str, pair: str, data_dir: Path) -> int:
    """The beam size the app uses for this model with this engine."""
    if engine == CT2_INT8:
        return model_store.beam_size(ct2_models_dir(data_dir), pair)
    from transformers import GenerationConfig

    return GenerationConfig.from_pretrained(MODEL_NAMES[pair], revision=MODEL_REVISIONS[pair]).num_beams
