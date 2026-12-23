"""FLORES-200, downloaded from Meta's original release and pinned by SHA-256.

Source:  https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
Licence: CC-BY-SA 4.0 (stated in the "Licenses" section of
         https://github.com/facebookresearch/flores/blob/main/README.md; the
         tarball itself contains no licence file).
The data is never committed: it lives in the evaluation data directory,
which is git-ignored.
"""

import hashlib
import random
import tarfile
import urllib.request
from pathlib import Path

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
FLORES_LICENSE = "CC-BY-SA-4.0"
ARCHIVE_NAME = "flores200_dataset.tar.gz"
EXTRACTED_DIR = "flores200_dataset"

# App language code -> FLORES-200 code.
FLORES_CODES = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "hi": "hin_Deva",
}
SPLIT_SIZES = {"dev": 997, "devtest": 1012}


class DatasetError(Exception):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    tmp.replace(dest)


def _member_path(lang: str, split: str) -> str:
    return f"{EXTRACTED_DIR}/{split}/{FLORES_CODES[lang]}.{split}"


def ensure_dataset(data_dir: Path, download=_download) -> Path:
    """Download (once), verify the checksum, extract only the files we use.

    Returns the extracted flores200_dataset directory.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / ARCHIVE_NAME
    if not archive.exists():
        download(FLORES_URL, archive)
    actual = sha256_file(archive)
    if actual != FLORES_SHA256:
        raise DatasetError(
            f"{archive} has SHA-256 {actual}, expected {FLORES_SHA256}. "
            "Delete it to download again; if the checksum still differs, the upstream file changed."
        )

    wanted = {_member_path(lang, split) for lang in FLORES_CODES for split in SPLIT_SIZES}
    root = data_dir / EXTRACTED_DIR
    if all((data_dir / name).exists() for name in wanted):
        return root
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.removeprefix("./") in wanted]
        found = {m.name.removeprefix("./") for m in members}
        if found != wanted:
            raise DatasetError(f"archive is missing {sorted(wanted - found)}")
        for member in members:
            member.name = member.name.removeprefix("./")
        # filter="data" rejects absolute paths, "..", links and special files.
        tar.extractall(data_dir, members=members, filter="data")
    return root


def load_split(root: Path, lang: str, split: str = "devtest") -> list[str]:
    path = root / split / f"{FLORES_CODES[lang]}.{split}"
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != SPLIT_SIZES[split]:
        raise DatasetError(f"{path} has {len(lines)} lines, expected {SPLIT_SIZES[split]}")
    return lines


def sample_indices(total: int, size: int | None, seed: int) -> list[int]:
    """The sentence indices to evaluate: all of them, or a seeded random sample.

    Sorted, and identical for every pair and engine, so all results describe
    the same sentences (FLORES is sentence-aligned across languages).
    """
    if size is None or size >= total:
        return list(range(total))
    if size <= 0:
        raise ValueError("sample size must be positive")
    return sorted(random.Random(seed).sample(range(total), size))
