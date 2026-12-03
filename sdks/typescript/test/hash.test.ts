import { createHash, randomBytes } from 'node:crypto';
import { afterEach, describe, expect, it } from 'vitest';
import { canonicalJson, sha256Hex } from '../src/index.js';
import { _setWebCrypto, sha256Portable, utf8Length } from '../src/hash.js';

const nodeSha = (data: Uint8Array | string): string => createHash('sha256').update(data).digest('hex');
const hex = (bytes: Uint8Array): string => Buffer.from(bytes).toString('hex');

afterEach(() => {
  _setWebCrypto(true);
});

describe('sha256', () => {
  it('the portable implementation matches node:crypto at every padding boundary', () => {
    for (let n = 0; n <= 200; n++) {
      const data = new Uint8Array(randomBytes(n));
      expect(hex(sha256Portable(data)), `length ${n}`).toBe(nodeSha(data));
    }
    const big = new Uint8Array(randomBytes(1 << 20));
    expect(hex(sha256Portable(big))).toBe(nodeSha(big));
  });

  it('known vectors (FIPS 180-4)', () => {
    expect(hex(sha256Portable(new TextEncoder().encode('abc')))).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
    expect(hex(sha256Portable(new Uint8Array(0)))).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  });

  it.each([
    ['Web Crypto', true],
    ['portable', false],
  ] as const)('sha256Hex hashes UTF-8 (%s)', async (_name, webCrypto) => {
    _setWebCrypto(webCrypto);
    for (const text of ['', 'abc', 'héllo \u{1F44B} wörld', 'x'.repeat(100_000)]) {
      expect(await sha256Hex(text)).toBe(nodeSha(text));
    }
  });
});

describe('canonicalJson', () => {
  it('sorts object keys at every depth and keeps array order', () => {
    const a = { b: 1, a: { d: [3, { z: 1, y: 2 }], c: null }, é: 'x', A: true };
    expect(canonicalJson(a)).toBe('{"A":true,"a":{"c":null,"d":[3,{"y":2,"z":1}]},"b":1,"é":"x"}');
    expect(canonicalJson({ a: 1, b: 2 })).toBe(canonicalJson({ b: 2, a: 1 }));
    expect(canonicalJson([2, 1])).not.toBe(canonicalJson([1, 2]));
  });

  it('drops undefined like JSON.stringify and serializes numbers the ECMAScript way', () => {
    expect(canonicalJson({ a: undefined, b: 1 })).toBe('{"b":1}');
    expect(canonicalJson({ n: [1e21, 0.1, -0, 1.5e-7] })).toBe('{"n":[1e+21,0.1,0,1.5e-7]}');
  });
});

describe('utf8Length', () => {
  it('matches Buffer.byteLength, lone surrogates included', () => {
    const samples = ['', 'abc', 'é', '€', '\u{1F44B}', 'a\uD800b', '\uDC00', 'x\uD83D', 'mixed é€\u{1F44B} text'];
    for (let i = 0; i < 500; i++) {
      let s = '';
      for (let j = 0; j < 20; j++) s += String.fromCharCode(Math.floor(Math.random() * 0x10000));
      samples.push(s);
    }
    for (const s of samples) expect(utf8Length(s), JSON.stringify(s)).toBe(Buffer.byteLength(s, 'utf8'));
  });
});
