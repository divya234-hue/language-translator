import { useCallback, useEffect, useState } from "react";
import { fetchLanguages } from "../services/translationApi";
import type { Language } from "../types/translation";

interface UseLanguagesResult {
  languages: Language[];
  loading: boolean;
  error: string;
  retry: () => void;
}

export function useLanguages(): UseLanguagesResult {
  const [languages, setLanguages] = useState<Language[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    fetchLanguages()
      .then((langs) => {
        if (!cancelled) setLanguages(langs);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not load languages.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const retry = useCallback(() => {
    setLoading(true);
    setError("");
    setAttempt((n) => n + 1);
  }, []);

  return { languages, loading, error, retry };
}
