import { useId } from "react";
import type { Language } from "../types/translation";

interface LanguageSelectorProps {
  value: string;
  onChange: (code: string) => void;
  label: string;
  languages: Language[];
  disabled?: boolean;
}

function LanguageSelector({ value, onChange, label, languages, disabled = false }: LanguageSelectorProps) {
  const id = useId(); // unique per instance, so two selectors never clash
  return (
    <div className="flex flex-col gap-1 w-full">
      <label htmlFor={id} className="text-sm font-medium text-gray-600">
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100 disabled:text-gray-400"
      >
        {languages.length === 0 && <option value={value}>Loading…</option>}
        {languages.map((lang) => (
          <option key={lang.code} value={lang.code}>
            {lang.name}
          </option>
        ))}
      </select>
    </div>
  );
}

export default LanguageSelector;
