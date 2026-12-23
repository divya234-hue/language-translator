import type {
  Language,
  LanguagesResponse,
  TranslationRequest,
  TranslationResponse,
} from "../types/translation";

// Set at build time from VITE_API_URL (see frontend/.env.example).
const API_BASE_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

interface ValidationErrorItem {
  msg?: unknown;
  loc?: unknown;
}

/**
 * FastAPI returns `detail` as a string for HTTPException and as an array of
 * {loc, msg, type} objects for 422 validation errors. Turn either into text.
 */
export function extractErrorMessage(body: unknown, status: number): string {
  const fallback = `Request failed with status ${status}`;
  if (!body || typeof body !== "object" || !("detail" in body)) return fallback;

  const detail = (body as { detail: unknown }).detail;
  if (typeof detail === "string" && detail.trim()) return detail;

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item: ValidationErrorItem) => {
        if (typeof item === "string") return item;
        if (item && typeof item.msg === "string") {
          const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : undefined;
          return field && field !== "body" ? `${String(field)}: ${item.msg}` : item.msg;
        }
        return null;
      })
      .filter((m): m is string => Boolean(m));
    if (messages.length > 0) return messages.join("; ");
  }

  return fallback;
}

export function rateLimitMessage(retryAfterHeader: string | null): string {
  const seconds = Number(retryAfterHeader);
  if (Number.isFinite(seconds) && seconds > 0) {
    const unit = seconds === 1 ? "second" : "seconds";
    return `Too many requests. Please wait ${Math.ceil(seconds)} ${unit} and try again.`;
  }
  return "Too many requests. Please wait a moment and try again.";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error("Could not reach the translation server. Is it running?");
  }
  if (response.status === 429) {
    throw new Error(rateLimitMessage(response.headers.get("Retry-After")));
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(extractErrorMessage(body, response.status));
  }
  return response.json() as Promise<T>;
}

export interface TranslatorConfig {
  languages: Language[];
  maxTextLength: number;
}

export async function fetchLanguages(): Promise<TranslatorConfig> {
  const data = await request<LanguagesResponse>("/api/languages");
  return { languages: data.languages, maxTextLength: data.max_text_length };
}

export async function translateText(
  payload: TranslationRequest
): Promise<TranslationResponse> {
  return request<TranslationResponse>("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
