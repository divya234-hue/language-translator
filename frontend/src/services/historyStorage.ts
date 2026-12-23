import type { TranslationHistoryItem } from "../types/history";

const STORAGE_KEY = "translation_history";
const MAX_HISTORY_ITEMS = 20;

function isHistoryItem(value: unknown): value is TranslationHistoryItem {
  if (!value || typeof value !== "object") return false;
  const item = value as Record<string, unknown>;
  return (
    typeof item.id === "string" &&
    typeof item.sourceText === "string" &&
    typeof item.translatedText === "string" &&
    typeof item.sourceLanguage === "string" &&
    typeof item.targetLanguage === "string" &&
    typeof item.timestamp === "number"
  );
}

/**
 * localStorage is outside our control (old app versions, manual edits,
 * extensions), so anything that is not a list of valid items is ignored
 * instead of crashing the app.
 */
export function getHistory(): TranslationHistoryItem[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isHistoryItem) : [];
  } catch {
    return [];
  }
}

export function addToHistory(item: Omit<TranslationHistoryItem, "id" | "timestamp">): TranslationHistoryItem[] {
  const history = getHistory();
  const newItem: TranslationHistoryItem = {
    ...item,
    id: crypto.randomUUID(),
    timestamp: Date.now(),
  };
  const updated = [newItem, ...history].slice(0, MAX_HISTORY_ITEMS);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  return updated;
}

export function clearHistory(): void {
  localStorage.removeItem(STORAGE_KEY);
}
