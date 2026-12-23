import { describe, expect, it } from "vitest";
import { addToHistory, clearHistory, getHistory } from "./historyStorage";

const STORAGE_KEY = "translation_history";

const entry = {
  sourceText: "Hello",
  translatedText: "Bonjour",
  sourceLanguage: "en",
  targetLanguage: "fr",
};

describe("historyStorage", () => {
  it("adds the newest item first and persists it", () => {
    addToHistory(entry);
    const updated = addToHistory({ ...entry, sourceText: "Bye", translatedText: "Salut" });

    expect(updated.map((i) => i.sourceText)).toEqual(["Bye", "Hello"]);
    expect(getHistory()).toEqual(updated);
    expect(updated[0].id).toEqual(expect.any(String));
    expect(updated[0].timestamp).toEqual(expect.any(Number));
  });

  it("keeps at most 20 items", () => {
    for (let i = 0; i < 25; i++) addToHistory({ ...entry, sourceText: `text ${i}` });
    const history = getHistory();
    expect(history).toHaveLength(20);
    expect(history[0].sourceText).toBe("text 24");
  });

  it("clears the stored history", () => {
    addToHistory(entry);
    clearHistory();
    expect(getHistory()).toEqual([]);
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it.each([
    ["invalid JSON", "{not json"],
    ["JSON null", "null"],
    ["a JSON object", '{"a": 1}'],
    ["a JSON string", '"hello"'],
  ])("returns an empty history for corrupted storage: %s", (_label, raw) => {
    localStorage.setItem(STORAGE_KEY, raw);
    expect(getHistory()).toEqual([]);
  });

  it("drops entries that do not have the expected shape", () => {
    const valid = { ...entry, id: "1", timestamp: 1 };
    localStorage.setItem(STORAGE_KEY, JSON.stringify([valid, { id: 2 }, null, "x"]));
    expect(getHistory()).toEqual([valid]);
  });
});
