import { createPrivateKey, generateKeyPairSync, randomBytes, sign } from 'node:crypto';
import { isIPv4 } from 'node:net';

/**
 * A certificate for a server of a test, made when the test runs, so that no
 * key is stored in this repository.
 */
const { publicKey, privateKey } = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

export interface TestCertificate {
  key: string;
  cert: string;
}

function der(tag: number, ...parts: readonly Uint8Array[]): Buffer {
  const body = Buffer.concat(parts);
  const length = body.length < 0x80 ? [body.length] : body.length < 0x100 ? [0x81, body.length] : [0x82, body.length >> 8, body.length & 0xff];

  return Buffer.concat([Buffer.from([tag, ...length]), body]);
}
const hex = (text: string): Buffer => Buffer.from(text, 'hex');
const sequence = (...parts: readonly Uint8Array[]): Buffer => der(0x30, ...parts);
const time = (at: Date): Buffer => der(0x18, Buffer.from(`${at.toISOString().slice(0, 19).replace(/[-:T]/g, '')}Z`));

/** The bytes of an IPv4 or IPv6 address, as the canonical url host spells it. */
function addressBytes(address: string): Buffer {
  if (isIPv4(address)) return Buffer.from(address.split('.').map(Number));
  const [head = '', tail] = new URL(`http://[${address}]`).hostname.slice(1, -1).split('::');
  const left = head === '' ? [] : head.split(':');
  const right = tail === undefined || tail === '' ? [] : tail.split(':');
  const groups = [...left, ...Array<string>(8 - left.length - right.length).fill('0'), ...right];

  return Buffer.from(groups.flatMap((group) => [parseInt(group, 16) >> 8, parseInt(group, 16) & 0xff]));
}

/** A self-signed certificate that is good for these names and addresses. */
export function certificateFor(names: readonly string[], addresses: readonly string[] = []): TestCertificate {
  const ecdsaWithSha256 = sequence(hex('06082a8648ce3d040302'));
  const issuer = sequence(der(0x31, sequence(hex('0603550403'), der(0x0c, Buffer.from(`prism test ${randomBytes(4).toString('hex')}`)))));
  const alternatives = sequence(...names.map((name) => der(0x82, Buffer.from(name))), ...addresses.map((address) => der(0x87, addressBytes(address))));
  const extensions = der(0xa3, sequence(
    sequence(hex('0603551d13'), hex('0101ff'), der(0x04, sequence(hex('0101ff')))),
    sequence(hex('0603551d11'), der(0x04, alternatives)),
  ));
  const day = 86_400_000;
  const body = sequence(
    hex('a003020102'), der(0x02, Buffer.concat([Buffer.from([1]), randomBytes(8)])), ecdsaWithSha256, issuer,
    sequence(time(new Date(Date.now() - day)), time(new Date(Date.now() + day))), issuer,
    publicKey.export({ type: 'spki', format: 'der' }), extensions,
  );
  const whole = sequence(body, ecdsaWithSha256, der(0x03, Buffer.from([0]), sign('sha256', body, createPrivateKey(privateKey.export({ type: 'pkcs8', format: 'pem' })))));

  return {
    key: privateKey.export({ type: 'pkcs8', format: 'pem' }) as string,
    cert: `-----BEGIN CERTIFICATE-----\n${whole.toString('base64').replace(/(.{64})/g, '$1\n').trimEnd()}\n-----END CERTIFICATE-----\n`,
  };
}
