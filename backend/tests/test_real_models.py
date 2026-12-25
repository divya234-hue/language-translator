"""Opt-in end-to-end tests with the real models (no mocks).

Skipped by default and in CI. They use the configured engine: with the
default (CTranslate2) the converted int8 models must exist first:

    python -m app.convert_models
    $env:RUN_SLOW_TESTS = "1"; pytest -m slow -s; Remove-Item Env:RUN_SLOW_TESTS

With INFERENCE_ENGINE=pytorch they download opus-mt-en-fr and opus-mt-hi-en
(about 300 MB each) into the Hugging Face cache instead.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

pytestmark = pytest.mark.slow

HINDI = "मेरा नाम राम है। आप कैसे हैं?"


def translate(client, text, source, target):
    response = client.post("/api/translate", json={"text": text, "source_language": source, "target_language": target})
    assert response.status_code == 200, response.text
    translated = response.json()["translated_text"]
    print(f"\n[{source}->{target}] {text!r}\n  -> {translated!r}")
    return translated


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:  # runs startup checks, like the real server
        yield test_client


def test_real_direct_en_to_fr(client):
    result = translate(client, "Hello, how are you?", "en", "fr")
    assert "bonjour" in result.lower()


def test_real_pivot_hi_to_fr(client):
    result = translate(client, HINDI, "hi", "fr")
    # hi -> en -> fr: the name survives both steps; the text is French, not Hindi.
    assert "Ram" in result
    assert not any("\u0900" <= ch <= "\u097f" for ch in result)


def test_real_two_paragraphs_keep_their_break(client):
    result = translate(client, "Good morning, my friend.\n\nThank you very much for your help.", "en", "fr")
    first, second = result.split("\n\n")
    assert "bonjour" in first.lower()
    assert "merci" in second.lower()
