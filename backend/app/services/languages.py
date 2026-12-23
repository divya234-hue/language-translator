"""Single source of truth for supported languages and translation routes.

Only English-centric MarianMT models are used (en<->xx). Any other pair is
translated by pivoting through English, e.g. hi -> en -> fr.
"""
from typing import Dict, List

PIVOT_LANGUAGE = "en"

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "hi": "Hindi",
}

# One model per direct pair: English to/from every other supported language.
MODEL_NAMES: Dict[str, str] = {}
for _code in SUPPORTED_LANGUAGES:
    if _code != PIVOT_LANGUAGE:
        MODEL_NAMES[f"{PIVOT_LANGUAGE}-{_code}"] = f"Helsinki-NLP/opus-mt-{PIVOT_LANGUAGE}-{_code}"
        MODEL_NAMES[f"{_code}-{PIVOT_LANGUAGE}"] = f"Helsinki-NLP/opus-mt-{_code}-{PIVOT_LANGUAGE}"


def is_supported(code: str) -> bool:
    return code in SUPPORTED_LANGUAGES


def get_translation_route(source_lang: str, target_lang: str) -> List[str]:
    """Return the ordered list of model pair keys needed for a translation.

    Assumes both languages are supported and different.
    """
    direct = f"{source_lang}-{target_lang}"
    if direct in MODEL_NAMES:
        return [direct]
    return [f"{source_lang}-{PIVOT_LANGUAGE}", f"{PIVOT_LANGUAGE}-{target_lang}"]
