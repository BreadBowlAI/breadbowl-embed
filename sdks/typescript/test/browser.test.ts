// Browser use: an account key is refused in a page unless explicitly allowed, and the SDK runs
// from a browser bundle with only web globals (no process, Buffer or require), with and without
// Web Crypto and the native Float16Array.
import { createHash, webcrypto } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';
import { build } from 'esbuild';
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { BreadBowl, BreadBowlError, canonicalJson, encodeTensor } from '../src/index.js';
import { MockServer, example } from './helpers.js';
import { completedOperation } from './samples.js';

const g = globalThis as { window?: unknown; document?: unknown };
const ENTRY = resolve(dirname(fileURLToPath(import.meta.url)), '../src/index.ts');

describe('in a browser', () => {
  beforeEach(() => {
    g.window = globalThis;
    g.document = {};
  });
  afterEach(() => {
    delete g.window;
    delete g.document;
  });

  it('refuses an API key by default', () => {
    expect(() => new BreadBowl({ apiKey: 'k', fetch: new MockServer().fetch })).toThrow(BreadBowlError);
    expect(() => new BreadBowl({ apiKey: 'k', fetch: new MockServer().fetch })).toThrow(/browser/);
  });

  it('never reads the key or base URL from the environment', () => {
    process.env.BREADBOWL_API_KEY = 'leaked';
    process.env.BREADBOWL_BASE_URL = 'https://leaked.example';
    try {
      expect(() => new BreadBowl({ fetch: new MockServer().fetch })).toThrow(/No API key/);
      expect(new BreadBowl({ apiKey: null, fetch: new MockServer().fetch }).baseURL).toBe('https://embed.breadbowl.ai');
    } finally {
      delete process.env.BREADBOWL_API_KEY;
      delete process.env.BREADBOWL_BASE_URL;
    }
  });

  it('works through a proxy with apiKey: null and sends no Authorization or User-Agent', async () => {
    const server = new MockServer().add(example('getUsage'));
    const c = new BreadBowl({ apiKey: null, baseURL: 'https://my-app.example/bb', fetch: server.fetch });
    await c.usage.summary();
    expect(server.last.headers.get('authorization')).toBeNull();
    expect(server.last.headers.get('user-agent')).toBeNull();
    expect(server.last.url.pathname).toBe('/bb/v2/usage');
  });

  it('allows a key only with dangerouslyAllowBrowser', () => {
    expect(new BreadBowl({ apiKey: 'k', dangerouslyAllowBrowser: true, fetch: new MockServer().fetch }).apiKey).toBe('k');
  });
});

describe('browser bundle', () => {
  let code: string;

  beforeAll(async () => {
    const out = await build({
      entryPoints: [ENTRY],
      bundle: true,
      platform: 'browser',
      format: 'iife',
      globalName: 'BreadBowlSDK',
      target: 'es2020',
      write: false,
      logLevel: 'silent',
    });
    code = out.outputFiles[0]!.text;
  }, 30_000);

  /** Run the bundle in a fresh realm with web globals only; returns the SDK namespace. */
  function load(options: { webCrypto: boolean; float16Array: boolean; fetch: MockServer['fetch'] }): any {
    const sandbox: Record<string, unknown> = {
      fetch: options.fetch,
      Headers,
      Request,
      Response,
      URL,
      URLSearchParams,
      AbortController,
      AbortSignal,
      DOMException,
      TextEncoder,
      TextDecoder,
      atob,
      btoa,
      setTimeout,
      clearTimeout,
      console,
      document: {},
    };
    if (options.webCrypto) sandbox.crypto = webcrypto;
    sandbox.window = sandbox;
    sandbox.self = sandbox;
    runInNewContext(
      `${options.float16Array ? '' : 'delete globalThis.Float16Array; delete Math.f16round;'}
       if (typeof process !== 'undefined' || typeof Buffer !== 'undefined' || typeof require !== 'undefined') throw new Error('not a browser realm');
       ${code}
       globalThis.BreadBowlSDK = BreadBowlSDK;`,
      sandbox,
    );
    return sandbox.BreadBowlSDK;
  }

  it('has no Node built-ins', () => {
    expect(code).not.toMatch(/require\(["']node:/);
    expect(code).not.toMatch(/\bBuffer\./);
  });

  it.each([
    ['Web Crypto and Float16Array', true, true],
    ['neither', false, false],
  ] as const)('works with %s', async (_name, webCrypto, float16Array) => {
    const done = completedOperation({ counts: { ...completedOperation().counts, upserted: 2, failed: 0 }, items: [] });
    const server = new MockServer().handle((req) => {
      if (req.url.pathname.includes('/documents')) return { body: done };
      if (req.url.pathname === '/bb/v2/usage') return { body: example('getUsage') };
      return { status: 404, body: { error: { code: 'not_found', message: 'nope' } } };
    });
    const sdk = load({ webCrypto, float16Array, fetch: server.fetch });

    // A key is refused in the page; a proxy works.
    expect(() => new sdk.BreadBowl({ apiKey: 'k', fetch: server.fetch })).toThrow(/browser/);
    const client = new sdk.BreadBowl({ apiKey: null, baseURL: 'https://my-app.example/bb', fetch: server.fetch });
    const usage = await client.usage.summary();
    expect(usage.meters.input_tokens).toBe('1250000');
    expect(server.last.headers.get('user-agent')).toBeNull();
    expect(server.last.headers.get('idempotency-key')).toBeNull();

    // Errors map to the bundle's own classes.
    const err: unknown = await client.models.get('nope').catch((e: unknown) => e);
    expect(err).toBeInstanceOf(sdk.NotFoundError);
    expect(err).toBeInstanceOf(sdk.BreadBowlError);

    // Idempotency keys: random UUIDs for mutations, SHA-256 for ingest batches, either way.
    await client.indexes.documents.put('kb', 'a', { text: 'x' });
    expect(server.last.headers.get('idempotency-key')).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    const docs = [
      { doc_id: 'a', text: 'héllo' },
      { doc_id: 'b', text: '\u{1F44B}' },
    ];
    const result = await client.ingest('kb', docs, { limits: {} });
    expect(result.counts.upserted).toBe(2);
    const expectedKey = `ingest-${createHash('sha256').update(canonicalJson({ index: 'kb', request: { documents: docs } })).digest('hex')}`;
    expect(server.last.method).toBe('POST');
    expect(server.last.headers.get('idempotency-key')).toBe(expectedKey);

    // float16 tensors give the same bytes as in Node.
    const rows = [
      [1, 0.1, -2.5],
      [65504, 2 ** -24, 0.71],
    ];
    const tensor = sdk.encodeTensor(rows);
    expect(tensor.data).toBe(encodeTensor(rows).data);
    expect(Array.from(sdk.decodeTensor(tensor).data as ArrayLike<number>)).toEqual([1, 0.0999755859375, -2.5, 65504, 2 ** -24, 0.7099609375]);
  });
});
