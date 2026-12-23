import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "./App";

const LANGUAGES = [
  { code: "en", name: "English" },
  { code: "fr", name: "French" },
  { code: "de", name: "German" },
  { code: "es", name: "Spanish" },
  { code: "hi", name: "Hindi" },
];

const jsonResponse = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });

type Handler = (init?: RequestInit) => Response | Promise<Response>;

/** Routes fetch calls by path; returns the mock to inspect calls. */
function mockApi({
  languages = () => jsonResponse({ languages: LANGUAGES, max_text_length: 1000 }),
  translate = () => jsonResponse({ translated_text: "Bonjour", source_language: "en", target_language: "fr" }),
}: { languages?: Handler; translate?: Handler } = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/languages")) return languages(init);
    if (url.endsWith("/api/translate")) return translate(init);
    throw new Error(`Unexpected request: ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const translateCalls = (fetchMock: ReturnType<typeof mockApi>) =>
  fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/api/translate"));

// Controls are found by their visible labels, which also proves each
// <label> is linked to its input (htmlFor/id).
function getControls() {
  return {
    source: screen.getByLabelText("Source Language") as HTMLSelectElement,
    target: screen.getByLabelText("Target Language") as HTMLSelectElement,
    input: screen.getByLabelText("Enter your text") as HTMLTextAreaElement,
    output: screen.getByLabelText("Translation") as HTMLTextAreaElement,
    translateButton: screen.getByRole("button", { name: "Translate" }),
  };
}

async function renderReady() {
  const user = userEvent.setup();
  render(<App />);
  await waitFor(() => expect(getControls().source).toBeEnabled());
  return user;
}

async function translate(user: ReturnType<typeof userEvent.setup>, text = "Hello") {
  await user.type(getControls().input, text);
  await user.click(getControls().translateButton);
}

describe("language loading", () => {
  it("shows a loading state, then fills both dropdowns from the API", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    mockApi({
      languages: async () => {
        await gate;
        return jsonResponse({ languages: LANGUAGES, max_text_length: 1000 });
      },
    });
    render(<App />);

    expect(screen.getByRole("status")).toHaveTextContent("Loading languages…");
    expect(getControls().source).toBeDisabled();
    expect(getControls().translateButton).toBeDisabled();

    release();
    await waitFor(() => expect(getControls().source).toBeEnabled());
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    for (const select of [getControls().source, getControls().target]) {
      expect(within(select).getAllByRole("option").map((o) => o.textContent)).toEqual(
        LANGUAGES.map((l) => l.name)
      );
    }
  });

  it("shows an error with a Retry button when languages fail to load", async () => {
    let attempt = 0;
    const fetchMock = mockApi({
      languages: () =>
        ++attempt === 1
          ? jsonResponse({ detail: "Service unavailable" }, 503)
          : jsonResponse({ languages: LANGUAGES, max_text_length: 1000 }),
    });
    const user = userEvent.setup();
    render(<App />);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not load languages: Service unavailable");
    expect(getControls().translateButton).toBeDisabled();

    await user.click(within(alert).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(getControls().source).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("translation", () => {
  it("translates, shows the result and sends the right request", async () => {
    const fetchMock = mockApi();
    const user = await renderReady();

    await translate(user, "Hello");

    await waitFor(() => expect(getControls().output).toHaveValue("Bonjour"));
    const [, init] = translateCalls(fetchMock)[0];
    expect(JSON.parse(String(init?.body))).toEqual({ text: "Hello", source_language: "en", target_language: "fr" });
  });

  it("shows a string error detail", async () => {
    mockApi({ translate: () => jsonResponse({ detail: "Source and target languages cannot be the same." }, 400) });
    const user = await renderReady();
    await translate(user);
    expect(await screen.findByText("Source and target languages cannot be the same.")).toBeInTheDocument();
  });

  it("shows an array (validation) error detail as text, not [object Object]", async () => {
    mockApi({
      translate: () =>
        jsonResponse({ detail: [{ loc: ["body", "text"], msg: "Value error, Text is too long", type: "value_error" }] }, 422),
    });
    const user = await renderReady();
    await translate(user);
    expect(await screen.findByText("text: Value error, Text is too long")).toBeInTheDocument();
    expect(screen.queryByText(/object Object/)).not.toBeInTheDocument();
  });

  it("shows a readable rate-limit message", async () => {
    mockApi({ translate: () => jsonResponse({ detail: "x" }, 429, { "Retry-After": "42" }) });
    const user = await renderReady();
    await translate(user);
    expect(await screen.findByText("Too many requests. Please wait 42 seconds and try again.")).toBeInTheDocument();
  });

  it("blocks over-limit input using the limit from the API", async () => {
    const fetchMock = mockApi({ languages: () => jsonResponse({ languages: LANGUAGES, max_text_length: 10 }) });
    const user = await renderReady();

    await user.type(getControls().input, "a".repeat(10));
    expect(screen.getByText("10 / 10 characters")).toBeInTheDocument();
    expect(getControls().translateButton).toBeEnabled();

    await user.type(getControls().input, "b");
    expect(screen.getByText("11 / 10 characters (1 over the limit)")).toBeInTheDocument();
    expect(getControls().input).toHaveAttribute("aria-invalid", "true");
    expect(getControls().translateButton).toBeDisabled();
    // The text is kept (not silently cut), so the user can edit it.
    expect(getControls().input).toHaveValue("aaaaaaaaaab");
    expect(translateCalls(fetchMock)).toHaveLength(0);
  });

  it("swaps languages and texts", async () => {
    mockApi();
    const user = await renderReady();
    await translate(user, "Hello");
    await waitFor(() => expect(getControls().output).toHaveValue("Bonjour"));

    await user.click(screen.getByRole("button", { name: "Swap source and target languages" }));

    const { source, target, input, output } = getControls();
    expect(source).toHaveValue("fr");
    expect(target).toHaveValue("en");
    expect(input).toHaveValue("Bonjour");
    expect(output).toHaveValue("Hello");
  });

  it("copies the translation to the clipboard", async () => {
    mockApi();
    const user = await renderReady();
    expect(screen.getByRole("button", { name: "Copy Translation" })).toBeDisabled();

    await translate(user, "Hello");
    await waitFor(() => expect(getControls().output).toHaveValue("Bonjour"));
    await user.click(screen.getByRole("button", { name: "Copy Translation" }));

    expect(await navigator.clipboard.readText()).toBe("Bonjour");
    expect(screen.getByRole("button", { name: "Copied!" })).toBeInTheDocument();
  });
});

describe("history", () => {
  it("adds a successful translation to the history and persists it", async () => {
    mockApi();
    const user = await renderReady();
    await translate(user, "Hello");

    const heading = await screen.findByText("Recent Translations");
    const list = within(heading.closest("div")!.parentElement!).getByRole("list");
    expect(within(list).getAllByRole("listitem")[0]).toHaveTextContent("Hello→Bonjour");
    expect(JSON.parse(localStorage.getItem("translation_history")!)[0]).toMatchObject({
      sourceText: "Hello",
      translatedText: "Bonjour",
      sourceLanguage: "en",
      targetLanguage: "fr",
    });
  });

  it("does not add failed translations to the history", async () => {
    mockApi({ translate: () => jsonResponse({ detail: "Translation failed during model inference." }, 500) });
    const user = await renderReady();
    await translate(user);
    await screen.findByText("Translation failed during model inference.");
    expect(screen.queryByText("Recent Translations")).not.toBeInTheDocument();
  });

  it("loads saved history on start and clears it", async () => {
    localStorage.setItem(
      "translation_history",
      JSON.stringify([
        { id: "1", sourceText: "Thanks", translatedText: "Merci", sourceLanguage: "en", targetLanguage: "fr", timestamp: 1 },
      ])
    );
    mockApi();
    const user = await renderReady();

    expect(screen.getByText("Merci")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear History" }));

    expect(screen.queryByText("Recent Translations")).not.toBeInTheDocument();
    expect(localStorage.getItem("translation_history")).toBeNull();
  });

  it.each([["invalid JSON", "{oops"], ["JSON null", "null"], ["a JSON object", '{"items": []}']])(
    "starts normally with corrupted saved history: %s",
    async (_label, raw) => {
      localStorage.setItem("translation_history", raw);
      mockApi();
      await renderReady();
      expect(screen.getByRole("heading", { name: /AI Language Translator/ })).toBeInTheDocument();
      expect(screen.queryByText("Recent Translations")).not.toBeInTheDocument();
    }
  );
});
