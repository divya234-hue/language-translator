from fastapi import APIRouter, Depends

from app.config import get_settings
from app.models.translation import (
    Language,
    LanguagesResponse,
    TranslationRequest,
    TranslationResponse,
)
from app.routes.rate_limit import enforce_rate_limit
from app.services.languages import SUPPORTED_LANGUAGES
from app.services.translator import translate_text

router = APIRouter(prefix="/api", tags=["Translation"])


@router.get(
    "/languages",
    response_model=LanguagesResponse,
    summary="List supported languages (any two different ones can be paired) and the text limit",
)
def list_languages():
    return LanguagesResponse(
        languages=[Language(code=code, name=name) for code, name in SUPPORTED_LANGUAGES.items()],
        max_text_length=get_settings().max_text_length,
    )


@router.post(
    "/translate",
    response_model=TranslationResponse,
    summary="Translate text between supported languages",
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        400: {"description": "Unsupported or identical language pair"},
        422: {"description": "Invalid request body (e.g. empty or too long text)"},
        429: {"description": "Rate limit exceeded; see the Retry-After header"},
        503: {"description": "Translation model unavailable"},
    },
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
