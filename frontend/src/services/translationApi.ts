import type {
  Language,
  LanguagesResponse,
  TranslationRequest,
  TranslationResponse,
} from "../types/translation";

const API_BASE_URL = "http://localhost:8000";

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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(extractErrorMessage(body, response.status));
  }
  return response.json() as Promise<T>;
}

export async function fetchLanguages(): Promise<Language[]> {
  const data = await request<LanguagesResponse>("/api/languages");
  return data.languages;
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
