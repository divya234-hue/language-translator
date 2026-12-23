export interface TranslationRequest {
  text: string;
  source_language: string;
  target_language: string;
}

export interface TranslationResponse {
  translated_text: string;
  source_language: string;
  target_language: string;
}

export interface Language {
  code: string;
  name: string;
}

export interface LanguagesResponse {
  languages: Language[];
  max_text_length: number;
}
