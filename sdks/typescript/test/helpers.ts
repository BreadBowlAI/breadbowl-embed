import { readFileSync, existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { APIUserAbortError, BreadBowl, type ClientOptions, type FetchLike } from '../src/index.js';

const here = dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = resolve(here, '../../..');
export const SPEC_PATH = resolve(REPO_ROOT, 'sdks/openapi/bb-embed.v2.yaml');
export const FIXTURE_PATH = resolve(here, 'fixtures/contract.json');
export const SIBLING_FIXTURE = resolve(REPO_ROOT, 'sdks/python/tests/fixtures/contract.json');
export const HAS_SPEC = existsSync(SPEC_PATH);

export interface FixtureOperation {
  method: string;
  path: string;
  authenticated: boolean;
  scopes: string[];
  idempotency_key: boolean;
  path_params: string[];
  query_params: string[];
  request_schema: string | null;
  request_examples: Record<string, any>;
  responses: Record<string, { schema: string | null; headers: string[]; examples: Record<string, any>; abbreviated: string[] }>;
  error_statuses: number[];
  error_codes: Record<string, string[]>;
}

export interface Fixtures {
  spec: { sha256: string; version: string; server_url: string };
  error_codes: Record<string, string[]>;
  error_details: Record<string, string>;
  operations: Record<string, FixtureOperation>;
  errors: { response: string; example: string; code: string; status: number; body: any }[];
  expanded: Record<string, any>;
}

export const FIXTURES = JSON.parse(readFileSync(FIXTURE_PATH, 'utf8')) as Fixtures;

const clone = <T>(v: T): T => structuredClone(v);

/** A response example from the contract (verbatim). */
export function example(operationId: string, status: number | string = 200, name?: string): any {
  const examples = FIXTURES.operations[operationId]!.responses[String(status)]!.examples;
  const key = name ?? Object.keys(examples)[0]!;
  if (!(key in examples)) throw new Error(`no example ${operationId} ${status} ${key}`);
  return clone(examples[key]);
}

/** A response example with abbreviated tensors tiled to their full shape. */
export function expanded(operationId: string, status: number | string, name: string): any {
  return clone(FIXTURES.expanded[`${operationId}/${status}/${name}`]);
}

export function errorBody(code: string): any {
  const e = FIXTURES.errors.find((x) => x.code === code);
  return clone(e ? e.body : { error: { code, message: `${code} (test)` } });
}

export interface Recorded {
  method: string;
  url: URL;
  headers: Headers;
  body: any;
  rawBody: string | undefined;
}

export interface Reply {
  status?: number;
  body?: unknown;
  text?: string;
  headers?: Record<string, string>;
}

type Scripted = { kind: 'response'; reply: Reply } | { kind: 'throw'; error: unknown };
export type Handler = (req: Recorded) => Reply | Promise<Reply>;

/**
 * A server behind a mock fetch: queue scripted responses (`add`, `fail`), or answer with a
 * handler (`handle`); then inspect the recorded requests.
 */
export class MockServer {
  readonly queue: Scripted[] = [];
  readonly requests: Recorded[] = [];
  readonly sleeps: number[] = [];
  private handler: Handler | null = null;

  add(body: unknown, status = 200, headers: Record<string, string> = {}, requestId: string | null = 'req-test-1'): this {
    const h = { ...headers };
    if (requestId !== null && !('x-request-id' in h)) h['x-request-id'] = requestId;
    this.queue.push({ kind: 'response', reply: { status, body, headers: h } });
    return this;
  }

  addText(text: string, status: number, headers: Record<string, string> = {}): this {
    this.queue.push({ kind: 'response', reply: { status, text, headers } });
    return this;
  }

  fail(error: unknown): this {
    this.queue.push({ kind: 'throw', error });
    return this;
  }

  handle(handler: Handler): this {
    this.handler = handler;
    return this;
  }

  readonly fetch: FetchLike = async (input, init) => {
    const headers = new Headers(init.headers);
    const rawBody = typeof init.body === 'string' ? init.body : undefined;
    const req: Recorded = {
      method: init.method ?? 'GET',
      url: new URL(input),
      headers,
      body: rawBody === undefined ? undefined : JSON.parse(rawBody),
      rawBody,
    };
    this.requests.push(req);
    if (init.signal?.aborted) throw new DOMException('aborted', 'AbortError');
    let reply: Reply;
    const next = this.queue.shift();
    if (next) {
      if (next.kind === 'throw') throw next.error instanceof Error ? next.error : new Error(String(next.error));
      reply = next.reply;
    } else if (this.handler) {
      reply = await this.handler(req);
    } else {
      throw new Error(`unexpected request ${req.method} ${input}`);
    }
    if (init.signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const body = reply.text ?? (reply.body === undefined ? null : JSON.stringify(reply.body));
    const respHeaders = new Headers(reply.headers ?? {});
    if (reply.body !== undefined && !respHeaders.has('content-type')) respHeaders.set('content-type', 'application/json');
    return new Response(body, { status: reply.status ?? 200, headers: respHeaders });
  };

  get last(): Recorded {
    return this.requests[this.requests.length - 1]!;
  }
}

export const API_KEY = 'test-key-not-real';
export const BASE_URL = 'https://api.test';

export function makeClient(server: MockServer, options: ClientOptions = {}): BreadBowl {
  const client = new BreadBowl({ apiKey: API_KEY, baseURL: BASE_URL, fetch: server.fetch, ...options });
  client._sleep = (ms: number, signal?: AbortSignal) => {
    server.sleeps.push(ms);
    if (signal?.aborted) return Promise.reject(new APIUserAbortError('request aborted', { cause: signal.reason }));
    return Promise.resolve();
  };
  return client;
}

/** A fetch failure the way undici reports a refused connection. */
export function connectionRefused(): TypeError {
  return new TypeError('fetch failed', { cause: Object.assign(new Error('connect ECONNREFUSED'), { code: 'ECONNREFUSED' }) });
}

/** Resolve after the current macrotask queue drains (lets concurrent work interleave). */
export function tick(): Promise<void> {
  return new Promise((r) => setTimeout(r, 0));
}
