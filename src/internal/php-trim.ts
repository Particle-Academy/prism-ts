/**
 * The characters PHP's trim() removes by default: space, tab, newline,
 * carriage return, NUL and vertical tab. Nothing else, so not a form feed and
 * no Unicode space, which a language's own trim() would also remove.
 */
const PHP_TRIM_SET: ReadonlySet<string> = new Set([' ', '\t', '\n', '\r', '\0', '\v']);

/**
 * `value` as PHP's trim() returns it, in time linear in its length.
 *
 * Index loops from each end rather than a regex: /^[set]+|[set]+$/g rescans a
 * run of trim characters from every start position in it, so a long run that a
 * non-trim character follows costs quadratic time (CodeQL
 * js/polynomial-redos). Every member of the set is one UTF-16 unit, so
 * comparing units is comparing characters.
 */
export function phpTrim(value: string): string {
  let start = 0;
  let end = value.length;
  while (start < end && PHP_TRIM_SET.has(value[start]!)) start += 1;
  while (end > start && PHP_TRIM_SET.has(value[end - 1]!)) end -= 1;

  return value.slice(start, end);
}
