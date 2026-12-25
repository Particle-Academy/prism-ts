import { PrismError } from '../errors.js';

/** Space, tab, CR and LF, that set and no other, so that every language of the ecosystem sends the same bytes. */
function trimmed(value: string): string {
  return value.replace(/^[ \t\r\n]+/, '').replace(/(?<![ \t\r\n])[ \t\r\n]+$/, '');
}

/**
 * A provider setting as it is sent in a header. `fetch` puts a value it refuses
 * into its error's message, and the value may be a key: it is refused here
 * instead, by an error that names the setting and never holds the value. What
 * `fetch` can send is accepted: tab, printable ASCII and U+0080 to U+00FF,
 * which go out as one byte each.
 */
export function headerSetting(value: string, provider: string, setting: string): string {
  const sent = trimmed(value);
  if (/[^\t\x20-\x7E\x80-\xFF]/.test(sent)) throw PrismError.invalidRequestHeader(`${provider} ${setting}`);

  return sent;
}

/**
 * A provider's key as it is sent in a header. An empty key is no key, which a
 * server of your own may need none of. One that only white space makes up was
 * meant to be a key, so it is refused rather than left out.
 */
export function headerKey(value: string, provider: string): string {
  const sent = headerSetting(value, provider, 'API key');
  if (sent === '' && value !== '') throw PrismError.emptyApiKey(provider);

  return sent;
}

/**
 * The headers of a request, those an application's own transport added
 * included. What `fetch` refuses is refused here, and nothing more, by an
 * error that holds no value.
 */
export function checkedHeaders(headers: Readonly<Record<string, string>>): Record<string, string> {
  const checked: Record<string, string> = {};
  for (const [name, given] of Object.entries(headers)) {
    // A name that is no header name is not repeated either.
    if (!/^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/.test(name)) throw PrismError.invalidRequestHeader(null);
    const value = trimmed(String(given));
    if (/[\0\r\n]|[^\0-\xFF]/.test(value)) throw PrismError.invalidRequestHeader(`${name} header`);
    checked[name] = value;
  }

  return checked;
}
