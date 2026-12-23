from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import translator
from app.services.languages import get_translation_route

client = TestClient(app)


def test_empty_text_rejected():
    response = client.post(
        "/api/translate",
        json={
            "text": "",
            "source_language": "en",
            "target_language": "fr",
        },
    )
    assert response.status_code == 422


def test_whitespace_only_text_rejected():
    response = client.post(
        "/api/translate",
        json={
            "text": "   ",
            "source_language": "en",
            "target_language": "fr",
        },
    )
    assert response.status_code == 422


def test_text_exceeding_max_length_rejected():
    long_text = "a" * 1001
    response = client.post(
        "/api/translate",
        json={
            "text": long_text,
            "source_language": "en",
            "target_language": "fr",
        },
    )
    assert response.status_code == 422
    # FastAPI validation errors return "detail" as a list of objects.
    assert isinstance(response.json()["detail"], list)


def test_same_source_and_target_language_rejected():
    response = client.post(
        "/api/translate",
        json={
            "text": "Hello",
            "source_language": "en",
            "target_language": "en",
        },
    )
    assert response.status_code == 400


def test_unsupported_language_pair_rejected():
    response = client.post(
        "/api/translate",
        json={
            "text": "Hello",
            "source_language": "en",
            "target_language": "zz",
        },
    )
    assert response.status_code == 400


def test_language_removed_from_ui_is_rejected():
    # Japanese used to be offered by the UI but never had a model.
    response = client.post(
        "/api/translate",
        json={
            "text": "Hello",
            "source_language": "en",
            "target_language": "ja",
        },
    )
    assert response.status_code == 400


@patch("app.routes.translation.translate_text")
def test_valid_translation_request_mocked(mock_translate):
    async def fake_translate(text, source_lang, target_lang):
        return "Bonjour"

    mock_translate.side_effect = fake_translate

    response = client.post(
        "/api/translate",
        json={
            "text": "Hello",
            "source_language": "en",
            "target_language": "fr",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["translated_text"] == "Bonjour"
    assert data["source_language"] == "en"
    assert data["target_language"] == "fr"


def test_languages_endpoint_lists_supported_languages():
    response = client.get("/api/languages")
    assert response.status_code == 200
    codes = [lang["code"] for lang in response.json()["languages"]]
    assert codes == ["en", "fr", "de", "es", "hi"]


def test_route_is_direct_when_english_is_involved():
    assert get_translation_route("en", "hi") == ["en-hi"]
    assert get_translation_route("fr", "en") == ["fr-en"]


def test_route_pivots_through_english_otherwise():
    assert get_translation_route("hi", "fr") == ["hi-en", "en-fr"]


def test_every_pair_of_supported_languages_translates(monkeypatch):
    monkeypatch.setattr(translator, "_run_model", lambda pair, sentences: [f"{s}>{pair}" for s in sentences])
    codes = [lang["code"] for lang in client.get("/api/languages").json()["languages"]]
    for src in codes:
        for tgt in codes:
            if src == tgt:
                continue
            response = client.post(
                "/api/translate",
                json={
                    "text": "x",
                    "source_language": src,
                    "target_language": tgt,
                },
            )
            assert response.status_code == 200, (src, tgt, response.text)


def test_pivot_translation_chains_both_models(monkeypatch):
    calls = []

    def fake_run_model(pair_key, sentences):
        calls.append((pair_key, sentences))
        return [{"hi-en": "Hello", "en-fr": "Bonjour"}[pair_key]]

    monkeypatch.setattr(translator, "_run_model", fake_run_model)

    response = client.post(
        "/api/translate",
        json={
            "text": "नमस्ते",
            "source_language": "hi",
            "target_language": "fr",
        },
    )

    assert response.status_code == 200
    assert response.json()["translated_text"] == "Bonjour"
    # The English output of the first model is the input of the second.
    assert calls == [("hi-en", ["नमस्ते"]), ("en-fr", ["Hello"])]


def test_success_path_reuses_loaded_model_across_requests(fake_models):
    for text in ("Hello", "Good morning", "Thank you"):
        response = client.post(
            "/api/translate",
            json={
                "text": text,
                "source_language": "en",
                "target_language": "fr",
            },
        )
        assert response.status_code == 200
        assert response.json()["translated_text"] == f"[en-fr]{text}"
    assert fake_models.loads == ["Helsinki-NLP/opus-mt-en-fr"]


def test_every_model_is_pinned_to_a_full_commit_sha():
    from app.services.languages import MODEL_NAMES, MODEL_REVISIONS

    assert set(MODEL_REVISIONS) == set(MODEL_NAMES)
    for pair, revision in MODEL_REVISIONS.items():
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), pair


def test_models_load_from_pinned_safetensors_never_pickle(fake_models):
    # The opus-mt pytorch_model.bin files are legacy pickles that torch >= 2.6
    # cannot load safely; loading must use the pinned safetensors revision.
    from app.services.languages import MODEL_REVISIONS

    response = client.post("/api/translate", json={"text": "नमस्ते", "source_language": "hi", "target_language": "fr"})
    assert response.status_code == 200
    for pair in ("hi-en", "en-fr"):
        kwargs = fake_models.load_kwargs[f"Helsinki-NLP/opus-mt-{pair}"]
        assert kwargs["model"] == {"revision": MODEL_REVISIONS[pair], "use_safetensors": True}
        assert kwargs["tokenizer"] == {"revision": MODEL_REVISIONS[pair]}


# --- pieces with no letters or digits ----------------------------------------


@pytest.mark.parametrize("piece", [".", "...", "?!", "\U0001f44d", "—", "।", "॥", "!!!", "  "])
def test_punctuation_and_emoji_are_not_translatable_text(piece):
    assert not translator.has_translatable_text(piece)


@pytest.mark.parametrize(
    "piece",
    ["a", "1.", "OK", "नमस्ते", "मेरा नाम राम है।", "१२३", "\u093e", "é", "Straße", "中文"],
)
def test_any_letter_or_digit_in_any_script_is_translatable_text(piece):
    # "\u093e" is the Hindi vowel sign "ा" on its own: a combining mark, not isalnum().
    assert translator.has_translatable_text(piece)


def test_lone_punctuation_is_copied_through_without_calling_the_model(fake_models):
    response = client.post(
        "/api/translate", json={"text": ". Hello.", "source_language": "en", "target_language": "fr"}
    )
    assert response.status_code == 200
    assert response.json()["translated_text"] == ". [en-fr]Hello."
    assert fake_models["Helsinki-NLP/opus-mt-en-fr"].batches == [["Hello."]]


@pytest.mark.parametrize("text", ["?!", "...", "\U0001f44d"])
def test_input_with_nothing_to_translate_never_loads_a_model(fake_models, text):
    response = client.post("/api/translate", json={"text": text, "source_language": "en", "target_language": "de"})
    assert response.status_code == 200
    assert response.json()["translated_text"] == text
    assert fake_models.loads == []


def test_hindi_sentences_are_still_translated_through_the_pivot(fake_models):
    response = client.post(
        "/api/translate", json={"text": "मेरा नाम राम है। ।", "source_language": "hi", "target_language": "fr"}
    )
    assert response.status_code == 200
    assert fake_models["Helsinki-NLP/opus-mt-hi-en"].batches == [["मेरा नाम राम है।"]]
    assert fake_models["Helsinki-NLP/opus-mt-en-fr"].batches == [["[hi-en]मेरा नाम राम है।"]]
    assert response.json()["translated_text"] == "[en-fr][hi-en]मेरा नाम राम है। ।"
