from pydantic import BaseModel, Field, field_validator

from app.config import get_settings


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to translate (limit: MAX_TEXT_LENGTH characters)")
    source_language: str = Field(..., min_length=2, max_length=5, description="Source language code, e.g. 'en'")
    target_language: str = Field(..., min_length=2, max_length=5, description="Target language code, e.g. 'fr'")

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty or just whitespace.")
        # Read at request time so the limit follows the MAX_TEXT_LENGTH setting.
        limit = get_settings().max_text_length
        if len(v) > limit:
            raise ValueError(f"Text is too long: {len(v)} characters (limit is {limit}).")
        return v


class TranslationResponse(BaseModel):
    translated_text: str
    source_language: str
    target_language: str


class Language(BaseModel):
    code: str
    name: str


class LanguagesResponse(BaseModel):
    languages: list[Language]
    max_text_length: int
