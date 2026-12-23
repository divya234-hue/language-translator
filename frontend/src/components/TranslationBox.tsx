import { useId } from "react";
import { countCharacters } from "../utils/text";

interface TranslationBoxProps {
  label: string;
  value: string;
  onChange?: (value: string) => void;
  placeholder?: string;
  readOnly?: boolean;
  maxLength?: number;
}

function TranslationBox({
  label,
  value,
  onChange,
  placeholder,
  readOnly = false,
  maxLength,
}: TranslationBoxProps) {
  const id = useId();
  const counterId = `${id}-count`;
  const length = countCharacters(value);
  const overLimit = maxLength !== undefined && length > maxLength;

  return (
    <div className="flex flex-col gap-1 w-full">
      <label htmlFor={id} className="text-sm font-medium text-gray-600">
        {label}
      </label>
      <textarea
        id={id}
        aria-describedby={maxLength !== undefined ? counterId : undefined}
        value={value}
        onChange={(e) => onChange?.(e.target.value)}
        placeholder={placeholder}
        readOnly={readOnly}
        rows={6}
        aria-invalid={overLimit || undefined}
        className={`border rounded-lg px-3 py-2 resize-none focus:outline-none focus:ring-2 ${
          overLimit ? "border-red-400 focus:ring-red-500" : "border-gray-300 focus:ring-blue-500"
        } ${readOnly ? "bg-gray-50" : "bg-white"}`}
      />
      {maxLength !== undefined && (
        <span
          id={counterId}
          aria-live="polite"
          className={`text-xs self-end ${overLimit ? "text-red-600 font-medium" : "text-gray-400"}`}
        >
          {length} / {maxLength} characters
          {overLimit && ` (${length - maxLength} over the limit)`}
        </span>
      )}
    </div>
  );
}

export default TranslationBox;
