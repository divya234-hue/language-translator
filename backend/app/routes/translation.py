from fastapi import APIRouter

from app.models.translation import (
    Language,
    LanguagesResponse,
    TranslationRequest,
    TranslationResponse,
)
from app.services.languages import SUPPORTED_LANGUAGES
from app.services.translator import translate_text

router = APIRouter(prefix="/api", tags=["Translation"])


@router.get(
    "/languages",
    response_model=LanguagesResponse,
    summary="List supported languages (any two different ones can be paired)",
)
def list_languages():
    return LanguagesResponse(
        languages=[Language(code=code, name=name) for code, name in SUPPORTED_LANGUAGES.items()]
    )


@router.post(
    "/translate",
    response_model=TranslationResponse,
    summary="Translate text between supported languages",
)
async def translate(request: TranslationRequest):
    translated = await translate_text(
        text=request.text,
        source_lang=request.source_language,
        target_lang=request.target_language,
    )
    return TranslationResponse(
        translated_text=translated,
        source_language=request.source_language,
        target_language=request.target_language,
    )
