"""Quality and latency metrics.

BLEU uses sacrebleu's "flores200" tokenizer (spBLEU): a SentencePiece model
trained for FLORES-200 splits every language, Devanagari included, into
subword pieces before n-grams are counted. The default "13a" tokenizer only
splits on ASCII punctuation, so in Hindi "है।" (word + danda) would be one
token, and a correct word next to a danda would not match. One tokenizer for
every target keeps the pairs comparable.

spBLEU is not the same metric as the 13a BLEU on model cards (e.g. the OPUS-MT
cards): never compare the two.

chrF is computed on characters and needs no tokenizer.
"""

import math
from collections.abc import Sequence
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

BLEU_TOKENIZER = "flores200"
# The SentencePiece model sacrebleu downloads for "flores200" (4,852,054 bytes,
# from dl.fbaipublicfiles.com). Pinned so a changed tokenizer cannot silently
# change the scores.
FLORES200_SPM_SHA256 = "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a"
FLORES200_SPM_FILE = "models/flores200sacrebleuspm"


def prepare_bleu_tokenizer(sacrebleu_dir: Path) -> str:
    """Download the flores200 tokenizer (once) and verify it. Returns its SHA-256."""
    from evaluation.dataset import sha256_file

    BLEU(tokenize=BLEU_TOKENIZER)  # downloads into $SACREBLEU on first use
    path = sacrebleu_dir / FLORES200_SPM_FILE
    actual = sha256_file(path)
    if actual != FLORES200_SPM_SHA256:
        raise RuntimeError(f"{path} has SHA-256 {actual}, expected {FLORES200_SPM_SHA256}")
    return actual


def corpus_scores(hypotheses: Sequence[str], references: Sequence[str], tokenize: str = BLEU_TOKENIZER) -> dict:
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")
    if not hypotheses:
        raise ValueError("no sentences to score")
    bleu = BLEU(tokenize=tokenize)
    chrf = CHRF()
    refs = [list(references)]
    return {
        "spbleu": round(bleu.corpus_score(list(hypotheses), refs).score, 2),
        "chrf": round(chrf.corpus_score(list(hypotheses), refs).score, 2),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }


def sentence_chrf(hypothesis: str, reference: str) -> float:
    return CHRF().sentence_score(hypothesis, [reference]).score


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def latency_summary(latencies_s: Sequence[float]) -> dict:
    ms = [s * 1000 for s in latencies_s]
    return {
        "n": len(ms),
        "p50_ms": round(percentile(ms, 50), 1),
        "p95_ms": round(percentile(ms, 95), 1),
        "mean_ms": round(sum(ms) / len(ms), 1),
    }
