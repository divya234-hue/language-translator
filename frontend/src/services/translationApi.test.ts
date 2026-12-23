import { describe, expect, it, vi } from "vitest";
import { extractErrorMessage, fetchLanguages, rateLimitMessage, translateText } from "./translationApi";

const jsonResponse = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });

describe("extractErrorMessage", () => {
  it("returns a string detail as-is", () => {
    expect(extractErrorMessage({ detail: "Unsupported language pair." }, 400)).toBe("Unsupported language pair.");
  });

  it("joins FastAPI validation errors and names the field", () => {
    const body = {
      detail: [
        { loc: ["body", "text"], msg: "Value error, Text is too long", type: "value_error" },
        { loc: ["body"], msg: "Field required", type: "missing" },
      ],
    };
    expect(extractErrorMessage(body, 422)).toBe("text: Value error, Text is too long; Field required");
  });

  it.each([
    ["no body", null],
    ["no detail", { error: "x" }],
    ["empty string detail", { detail: "  " }],
    ["array without messages", { detail: [{ foo: 1 }] }],
  ])("falls back to the status code: %s", (_label, body) => {
    expect(extractErrorMessage(body, 503)).toBe("Request failed with status 503");
  });
});

describe("rateLimitMessage", () => {
  it.each([
    ["42", "Too many requests. Please wait 42 seconds and try again."],
    ["1", "Too many requests. Please wait 1 second and try again."],
    [null, "Too many requests. Please wait a moment and try again."],
    ["soon", "Too many requests. Please wait a moment and try again."],
  ])("Retry-After %s", (header, expected) => {
    expect(rateLimitMessage(header)).toBe(expected);
  });
});

describe("request handling", () => {
  it("parses the languages response", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ languages: [{ code: "en", name: "English" }], max_text_length: 1000 })));
    await expect(fetchLanguages()).resolves.toEqual({
      languages: [{ code: "en", name: "English" }],
      maxTextLength: 1000,
    });
  });

  it("explains a network failure", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(fetchLanguages()).rejects.toThrow("Could not reach the translation server. Is it running?");
  });

  it("turns 429 into a readable message using Retry-After", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ detail: "x" }, 429, { "Retry-After": "7" })));
    await expect(
      translateText({ text: "Hi", source_language: "en", target_language: "fr" })
    ).rejects.toThrow("Too many requests. Please wait 7 seconds and try again.");
  });

  it("falls back to the status when the error body is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>Bad gateway</html>", { status: 502 })));
    await expect(fetchLanguages()).rejects.toThrow("Request failed with status 502");
  });
});
