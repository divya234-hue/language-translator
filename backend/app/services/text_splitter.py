"""Split text into translatable sentences while keeping its layout.

MarianMT models are trained on single sentences and accept at most 512 tokens,
so long input is translated sentence by sentence. The text is split into
segments: sentences (translated) and the whitespace between them, including
line and paragraph breaks (kept exactly as written). After translation the
segments are joined back in the same order.

Common abbreviations (Dr., Mr., Mrs., Ms., Prof., e.g., i.e.) do not end a
sentence. Other abbreviations still do; that only affects how text is grouped
for the model, never what is kept.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

# Any run of whitespace that contains a line break separates lines/paragraphs.
_LINE_BREAK = re.compile(r"(\s*\n\s*)")

# A sentence ends with . ! ? or … followed by whitespace (so "3.14" is not
# split), or with the Devanagari danda । / double danda ॥, which may be
# followed directly by the next sentence. Closing quotes/brackets stay with
# the sentence. Group 1 is the whitespace after the sentence.
_SENTENCE_END = re.compile(r"""(?:[.!?…]+["'”’»)\]]*(?=\s)|[।॥]+["'”’»)\]]*)(\s*)""")

# A "." right after one of these whole words is not a sentence end.
_ABBREVIATIONS = frozenset({"dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e."})
_OPENING_PUNCTUATION = "([{\"'“‘«"

# Fallback split points for one sentence that is too long for the model.
_CLAUSE_BREAK = re.compile(r"(?<=[,;:،])\s+")
_WORD_BREAK = re.compile(r"\s+")


@dataclass(frozen=True)
class Segment:
    text: str
    translate: bool  # False for whitespace/line breaks, which are kept as-is


def split_document(text: str) -> list[Segment]:
    segments: list[Segment] = []
    for index, part in enumerate(_LINE_BREAK.split(text)):
        if index % 2 == 1:  # captured line-break group
            segments.append(Segment(part, translate=False))
        else:
            _split_line(part, segments)
    return [s for s in segments if s.text]


def _split_line(line: str, out: list[Segment]) -> None:
    stripped = line.strip()
    leading = line[: len(line) - len(line.lstrip())]
    trailing = line[len(line.rstrip()) :] if stripped else ""
    if leading:
        out.append(Segment(leading, translate=False))
    if not stripped:
        return

    start = 0
    for match in _SENTENCE_END.finditer(stripped):
        sentence = stripped[start : match.start(1)]
        if _ends_with_abbreviation(sentence):
            continue  # keep reading: the sentence goes on after "Dr."
        if sentence:
            out.append(Segment(sentence, translate=True))
        start = match.end()
        if start < len(stripped):
            # "वाक्य।दूसरा" has no space after the danda; add one so the
            # translated sentences do not run together.
            out.append(Segment(match.group(1) or " ", translate=False))
    rest = stripped[start:]
    if rest:
        out.append(Segment(rest, translate=True))
    if trailing:
        out.append(Segment(trailing, translate=False))


def _ends_with_abbreviation(text: str) -> bool:
    words = text.rsplit(None, 1)
    if not words:
        return False
    return words[-1].lstrip(_OPENING_PUNCTUATION).lower() in _ABBREVIATIONS


def render(segments: list[Segment], translations: list[str]) -> str:
    """Rebuild the text, replacing translatable segments in order."""
    replacements = iter(translations)
    return "".join(next(replacements) if s.translate else s.text for s in segments)


def chunk_by_token_limit(
    text: str,
    count_tokens: Callable[[str], int],
    max_tokens: int,
    _level: int = 0,
) -> list[str]:
    """Split one sentence into pieces of at most `max_tokens` tokens.

    Tries clause boundaries (, ; :) first, then word boundaries, and as a last
    resort cuts between characters (e.g. a very long string with no spaces).
    Nothing is dropped: the pieces together contain every word of the input.
    """
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [text]

    splitters = (_CLAUSE_BREAK, _WORD_BREAK)
    if _level >= len(splitters):
        return _split_characters(text, count_tokens, max_tokens)

    parts = [p for p in splitters[_level].split(text) if p]
    if len(parts) == 1:
        return chunk_by_token_limit(text, count_tokens, max_tokens, _level + 1)

    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current} {part}" if current else part
        if count_tokens(candidate) <= max_tokens:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if count_tokens(part) <= max_tokens:
            current = part
        else:
            chunks.extend(chunk_by_token_limit(part, count_tokens, max_tokens, _level + 1))
    if current:
        chunks.append(current)
    return chunks


def _split_characters(text: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        # Binary search for the longest prefix that fits; always take >= 1 char.
        low, high = start + 1, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if count_tokens(text[start:mid]) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        chunks.append(text[start:low])
        start = low
    return chunks
