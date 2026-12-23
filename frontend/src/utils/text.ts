// Count Unicode code points, the way the backend (Python len) does.
// "😀".length is 2 in JavaScript but 1 in Python.
export function countCharacters(text: string): number {
  return [...text].length;
}
