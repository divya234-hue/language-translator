"""Single source of truth for supported languages and translation routes.

Only English-centric MarianMT models are used (en<->xx). Any other pair is
translated by pivoting through English, e.g. hi -> en -> fr.
"""

PIVOT_LANGUAGE = "en"

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "hi": "Hindi",
}

# One model per direct pair: English to/from every other supported language.
MODEL_NAMES: dict[str, str] = {}
for _code in SUPPORTED_LANGUAGES:
    if _code != PIVOT_LANGUAGE:
        MODEL_NAMES[f"{PIVOT_LANGUAGE}-{_code}"] = f"Helsinki-NLP/opus-mt-{PIVOT_LANGUAGE}-{_code}"
        MODEL_NAMES[f"{_code}-{PIVOT_LANGUAGE}"] = f"Helsinki-NLP/opus-mt-{_code}-{PIVOT_LANGUAGE}"


# Every model is loaded from a pinned commit that contains model.safetensors.
#
# Why: the pytorch_model.bin files on the main branch of these repos are
# legacy (pre-PyTorch 1.6) pickles. torch >= 2.6 only loads .bin files with
# weights_only=True, which cannot read that format, so loading from main fails
# with UnpicklingError. Loading those pickles unsafely could run arbitrary
# code, so instead we use safetensors (a plain tensor format, no code).
#
# The commits are Hugging Face's official conversion PRs (author: SFconvertbot,
# "Adding `safetensors` variant of this model"). Apart from README.md and
# .gitattributes, every file in them is identical to the repo's main branch.
# fr-en already has safetensors merged into main. Pinning a full SHA also
# makes downloads reproducible.
MODEL_REVISIONS: dict[str, str] = {
    "en-fr": "c96fcd7f38a4c0d1ac9b61e255b47f3f7ff55e5e",  # refs/pr/9
    "fr-en": "c4aed37b318c763fd177aa449b44e3b783cc6c02",  # main
    "en-de": "0012d6d6ff4b4dd06bee042d3294295f0e587abd",  # refs/pr/5
    "de-en": "6f6b23ef5ef8a586414ad9d2b7dda64ca5352935",  # refs/pr/6
    "en-es": "fdaddf76f50fcc1583ba42f95965862a7ab30f97",  # refs/pr/4
    "es-en": "725b7965a8cac11ebe80ea671e72e0b7e8b28a9f",  # refs/pr/6
    "en-hi": "43211ff5af2aad1a5da49a7017bf790346dc0eef",  # refs/pr/3
    "hi-en": "338f1e1226738d9095c1e8b6f8931c46c0de85a4",  # refs/pr/2
}


def is_supported(code: str) -> bool:
    return code in SUPPORTED_LANGUAGES


def get_translation_route(source_lang: str, target_lang: str) -> list[str]:
    """Return the ordered list of model pair keys needed for a translation.

    Assumes both languages are supported and different.
    """
    direct = f"{source_lang}-{target_lang}"
    if direct in MODEL_NAMES:
        return [direct]
    return [f"{source_lang}-{PIVOT_LANGUAGE}", f"{PIVOT_LANGUAGE}-{target_lang}"]
