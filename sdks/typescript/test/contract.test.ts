// The SDK agrees with the OpenAPI contract, at runtime (ajv, JSON Schema 2020-12) and at
// compile time (the client's parameter and result types are the generated schema types).
import { createHash } from 'node:crypto';
import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { Ajv2020 } from 'ajv/dist/2020.js';
import { describe, expect, expectTypeOf, it } from 'vitest';
import { parse } from 'yaml';
import {
  APIStatusError,
  BreadBowl,
  ERROR_DETAILS,
  OPERATIONS,
  SPEC_SHA256,
  SPEC_VERSION,
  encodeTensor,
  errorClassFor,
  precomputedChunk,
  queryVectors,
  type DocumentInput,
  type Operation,
  type components,
} from '../src/index.js';
import { FIXTURES, FIXTURE_PATH, HAS_SPEC, MockServer, SIBLING_FIXTURE, SPEC_PATH, example, makeClient } from './helpers.js';
import { REPRESENTATION_ID, allSamples, completedOperation, page } from './samples.js';

type S = components['schemas'];

const suite = HAS_SPEC ? describe : describe.skip;

suite('contract agreement', () => {
  const raw = readFileSync(SPEC_PATH);
  const spec = parse(raw.toString('utf8')) as Record<string, any>;
  const sha = createHash('sha256').update(raw).digest('hex');
  const ajv = new Ajv2020({ strict: false, validateFormats: false, validateSchema: false, allErrors: true });
  ajv.addSchema(spec, 'urn:bb-embed:v1');
  const validator = (pointer: string) => ajv.compile({ $ref: `urn:bb-embed:v1#${pointer}` });
  const check = (pointer: string, value: unknown): void => {
    const validate = validator(pointer);
    const ok = validate(value);
    expect(ok, `${pointer}: ${JSON.stringify(validate.errors)}`).toBe(true);
  };
  const resolvePointer = (pointer: string): any => {
    let node: any = spec;
    for (const part of pointer.replace(/^#?\//, '').split('/')) node = node[part];
    return node.$ref ? resolvePointer(node.$ref) : node;
  };

  it('validation is not vacuous', () => {
    const encode = validator('/components/schemas/EncodeRequest');
    expect(encode({ input: 'x', input_type: 'query' })).toBe(true);
    expect(encode({ input: 'x', input_type: 'query', return: ['routing'] })).toBe(false);
    expect(encode({ input: 'x', input_type: 'passage' })).toBe(false);
    const doc = validator('/components/schemas/DocumentInput');
    expect(doc({ doc_id: 'a', text: 't' })).toBe(true);
    expect(doc({ text: 't' })).toBe(false); // doc_id is required (text or chunks: checked by the server)
    expect(doc({ doc_id: 'a', text: 't', extra: 1 })).toBe(false);
    const del = validator('/components/schemas/DeleteDocumentsRequest');
    expect(del({ doc_ids: ['a'] })).toBe(true);
    expect(del({ doc_ids: ['a'], filter: { field: 'a', op: 'exists', value: true } })).toBe(false);
  });

  describe('freshness', () => {
    it('fixtures were generated from this contract', () => {
      expect(FIXTURES.spec.sha256, 'run `pnpm run generate:fixtures`').toBe(sha);
    });
    it('generated types were generated from this contract', () => {
      expect(SPEC_SHA256, 'run `pnpm run generate:types`').toBe(sha);
      expect(readFileSync(resolve(SPEC_PATH, '../../typescript/src/generated/openapi.ts'), 'utf8')).toContain(sha);
      expect(SPEC_VERSION).toBe(spec.info.version);
      // The legacy pre-release contract was also 1.3.0: this one has `rerank` and no `score`.
      expect(SPEC_VERSION).toMatch(/^1\./);
      expect(Object.keys(OPERATIONS)).toContain('rerank');
      expect(Object.keys(OPERATIONS)).not.toContain('score');
    });
    it('both SDKs share byte-identical fixtures', () => {
      if (!existsSync(SIBLING_FIXTURE)) return;
      expect(readFileSync(SIBLING_FIXTURE)).toEqual(readFileSync(FIXTURE_PATH));
    });
    it('operation table matches the fixture generator', () => {
      expect(Object.keys(OPERATIONS).sort()).toEqual(Object.keys(FIXTURES.operations).sort());
      for (const [id, op] of Object.entries(OPERATIONS)) {
        const f = FIXTURES.operations[id]!;
        expect([op.method, op.path, op.idempotencyKey, op.authenticated, [...op.queryParams]], id).toEqual([
          f.method,
          f.path,
          f.idempotency_key,
          f.authenticated,
          f.query_params,
        ]);
      }
    });
    it('only operations that create or poll operations accept Prefer', () => {
      const prefer = Object.entries(OPERATIONS).filter(([, op]) => op.prefer).map(([id]) => id).sort();
      expect(prefer).toEqual(['deleteDocuments', 'getOperation', 'putDocument', 'upsertDocuments']);
    });
  });

  describe('errors', () => {
    it('per-operation x-error-codes match the spec and the union the classes are tested against', () => {
      for (const [id, op] of Object.entries(OPERATIONS)) {
        expect(op.errorCodes, id).toEqual(spec.paths[op.path][op.method.toLowerCase()]['x-error-codes'] ?? {});
        expect(op.errorCodes, id).toEqual(FIXTURES.operations[id]!.error_codes);
        for (const [status, codes] of Object.entries(op.errorCodes)) {
          for (const code of codes) expect(FIXTURES.error_codes[status], `${id} ${status}`).toContain(code);
          expect(Object.keys(spec.paths[op.path][op.method.toLowerCase()].responses), id).toContain(status);
        }
      }
    });

    // A plausible value for a schema, to drive the typed accessors.
    const sample = (schema: any): unknown => {
      const s = schema.$ref ? resolvePointer(schema.$ref) : schema;
      if (s.oneOf) return sample(s.oneOf[0]);
      if (s.enum) return s.enum[0];
      if (s.examples?.length) return s.examples[0];
      if (s.const !== undefined) return s.const;
      const type = Array.isArray(s.type) ? s.type[0] : s.type;
      if (type === 'string') {
        if (s.format === 'date-time') return '2027-01-01T00:00:00Z';
        // A numeric string (such as a decimal amount) when 'x' does not fit the pattern.
        if (s.pattern && !new RegExp(s.pattern, 'u').test('x') && new RegExp(s.pattern, 'u').test('0')) return '0';
        return 'x';
      }
      if (type === 'integer' || type === 'number') return 3;
      if (type === 'array') return [sample(s.items)];
      if (type === 'object') return Object.fromEntries(Object.entries(s.properties ?? {}).map(([k, v]) => [k, sample(v)]));
      throw new Error(JSON.stringify(s));
    };
    const getterName = (field: string): string =>
      field === 'status' ? 'operationStatus' : field.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());
    const statusOf = (code: string): number =>
      Number(Object.entries(FIXTURES.error_codes).find(([, codes]) => codes.includes(code))![0]);

    it('x-error-details: every field has a typed accessor and detailsFor returns the details', () => {
      expect(ERROR_DETAILS).toEqual(spec.components.schemas.Error['x-error-details']);
      expect(FIXTURES.error_details).toEqual(ERROR_DETAILS);
      for (const [code, schemaName] of Object.entries(ERROR_DETAILS)) {
        const details = sample({ $ref: `#/components/schemas/${schemaName}` }) as Record<string, unknown>;
        check(`/components/schemas/${schemaName}`, details);
        const status = statusOf(code);
        const Cls = errorClassFor(status, code);
        const err = new Cls('m', { status, code, requestId: null, details });
        expect(err.detailsFor(code as keyof typeof ERROR_DETAILS), code).toEqual(details);
        for (const [field, value] of Object.entries(details)) {
          const getter = getterName(field);
          expect(getter in err, `${Cls.name}.${getter}`).toBe(true);
          expect((err as unknown as Record<string, unknown>)[getter], `${Cls.name}.${getter}`).toEqual(value);
        }
      }
      const other = new APIStatusError('m', { status: 409, code: 'operation_finished', requestId: null, details: { status: 'completed' } });
      expect(other.detailsFor('index_name_conflict')).toBeNull();
    });

    it('every shared error example validates', () => {
      for (const e of FIXTURES.errors) check('/components/schemas/ErrorResponse', e.body);
    });
  });

  describe('responses', () => {
    const examples = Object.entries(FIXTURES.operations).flatMap(([id, op]) =>
      Object.entries(op.responses).flatMap(([status, r]) =>
        Object.entries(r.examples).map(([name, body]) => [`${id} ${status} ${name}`, r.schema!, body] as const),
      ),
    );
    it.each(examples)('%s validates against its schema', (_name, schema, body) => {
      check(schema.replace(/^#/, ''), body);
    });
    it('expanded examples still validate', () => {
      for (const [key, body] of Object.entries(FIXTURES.expanded)) {
        const [id, status] = key.split('/') as [string, string];
        check(FIXTURES.operations[id]!.responses[status]!.schema!.replace(/^#/, ''), body);
      }
    });
    it.each(allSamples())('test sample %s validates as %s', (_name, schema, body) => {
      check(`/components/schemas/${schema}`, body);
    });
    it('the client returns response bodies unchanged', async () => {
      const cases: [string, (c: BreadBowl) => Promise<unknown>][] = [
        ['getModel', (c) => c.models.get('m')],
        ['getUsage', (c) => c.usage.summary()],
        ['getDocument', (c) => c.indexes.documents.get('kb', 'd')],
        ['getOperation', (c) => c.operations.get('op_1')],
        ['searchIndex', (c) => c.search('kb', 'q')],
      ];
      for (const [id, run] of cases) {
        const body = example(id);
        const server = new MockServer().add(body);
        const result = await run(makeClient(server));
        expect(JSON.parse(JSON.stringify(result)), id).toEqual(body);
      }
    });
  });

  describe('requests', () => {
    const call = async (c: BreadBowl, id: string, ex: any): Promise<void> => {
      if (id === 'encode') await c.encode(ex);
      else if (id === 'rerank') await c.rerank(ex);
      else if (id === 'createIndex') await c.indexes.create(ex);
      else if (id === 'upsertDocuments') await c.indexes.documents.upsert('kb', ex);
      else if (id === 'searchIndex') await c.search('kb', ex);
      else throw new Error(`no call for request example of ${id}`);
    };
    const reqExamples = Object.entries(FIXTURES.operations).flatMap(([id, op]) =>
      Object.entries(op.request_examples).map(([name, ex]) => [`${id} ${name}`, id, ex] as const),
    );
    it.each(reqExamples)('contract example %s is exactly what the SDK sends', async (_n, id, ex) => {
      const op = FIXTURES.operations[id]!;
      const status = id === 'createIndex' ? '201' : '200';
      const server = new MockServer().add(Object.values(op.responses[status]!.examples)[0], Number(status));
      await call(makeClient(server), id, structuredClone(ex));
      expect(server.last.body).toEqual(ex);
      check(op.request_schema!.replace(/^#/, ''), server.last.body);
    });

    it('requests with every option validate and exercise every property', async () => {
      const server = new MockServer().handle((req) => {
        if (req.url.pathname === '/v1/encode') return { body: example('encode') };
        if (req.url.pathname === '/v1/rerank') return { body: example('rerank') };
        if (req.url.pathname === '/v1/indexes' && req.method === 'POST') return { status: 201, body: example('createIndex', 201) };
        if (req.url.pathname.endsWith('/search')) return { body: example('searchIndex') };
        return { body: completedOperation() };
      });
      const c = makeClient(server);
      const routing = encodeTensor(Array.from({ length: 16 }, (_, i) => Array.from({ length: 4 }, (_, j) => (i === j ? 1 : 0))));
      const value = encodeTensor(Array.from({ length: 16 }, () => [0.5, -0.25, 0.125, 0]), { encoding: 'float', dtype: 'float32' });
      await c.encode({
        model: 'm', input: ['a', 'b'], input_type: 'query', instruction: 'Find it.',
        include: ['routing', 'value', 'attention', 'tokens'], encoding_format: 'float', dtype: 'float32', attention_heads: 'mean',
      });
      await c.rerank({
        model: 'm', query: 'q', instruction: 'Find it.', documents: ['plain', { id: 'a', text: 't', metadata: { k: 1, flag: true, s: 'x' } }],
        top_n: 1, return_documents: true, explain: true, include_attention: true, attention_heads: 'all', encoding_format: 'base64', dtype: 'float16',
      });
      await c.indexes.create({
        name: 'n', description: 'd', labels: { team: 'a' }, model: 'm', search_profile: 'p', text_retention: 'store',
        chunking: { strategy: 'token_window', max_tokens: 128, overlap_tokens: 16, minimum_chunk_tokens: 8 },
        metadata_schema: { a: 'string', b: 'number', c: 'boolean' },
      });
      await c.indexes.documents.upsert('kb', {
        documents: [
          { doc_id: 'd', text: 't', metadata: { year: 2026 } },
          { doc_id: 'v', text: 'vectors', chunks: [precomputedChunk({ routing, value, char_start: 0, char_end: 7, token_count: 2 })] },
        ],
        representation_id: REPRESENTATION_ID,
        force: true,
      });
      await c.search('kb', {
        query: 'q', instruction: 'i', top_k: 3, candidate_k: 50,
        filter: { or: [{ field: 'year', op: 'gte', value: 2025 }, { not: { field: 'tag', op: 'in', value: ['a', 'b'] } }] },
        group_by: 'document', include: ['metadata', 'text', 'explanation', 'vectors', 'attention'],
        attention_heads: 'mean', encoding_format: 'float', dtype: 'float32',
      });
      await c.search('kb', { query: queryVectors({ routing, value, representation_id: REPRESENTATION_ID }), top_k: 3 });
      const byPath: Record<string, string> = {
        '/v1/encode': 'EncodeRequest',
        '/v1/rerank': 'RerankRequest',
        '/v1/indexes': 'CreateIndexRequest',
        '/v1/indexes/kb/documents': 'UpsertDocumentsRequest',
        '/v1/indexes/kb/search': 'SearchRequest',
      };
      for (const r of server.requests) check(`/components/schemas/${byPath[r.url.pathname]!}`, r.body);
      for (const [path, name] of Object.entries(byPath)) {
        const props = Object.keys(resolvePointer(`/components/schemas/${name}`).properties as object).sort();
        const sent = [...new Set(server.requests.filter((r) => r.url.pathname === path).flatMap((r) => Object.keys(r.body)))].sort();
        expect(sent, name).toEqual(props);
      }
      const upserted = server.requests.find((r) => r.url.pathname === '/v1/indexes/kb/documents')!.body;
      const chunkProps = Object.keys(resolvePointer('/components/schemas/PrecomputedChunk').properties as object).sort();
      expect(Object.keys(upserted.documents[1].chunks[0]).sort()).toEqual(chunkProps);
    });

    it('every other request body validates', async () => {
      const server = new MockServer().handle(() => ({ body: completedOperation() }));
      const c = makeClient(server);
      await c.indexes.update('kb', { name: 'kb-2', description: 'x', labels: { a: 'b' } });
      await c.indexes.documents.put('kb', 'd', { text: 't', metadata: { a: 1 }, force: true });
      await c.indexes.documents.put('kb', 'v', { chunks: [precomputedChunk({ routing: [[1, 0]], value: [[0.5, 0.5]] })], representation_id: REPRESENTATION_ID });
      await c.indexes.documents.update('kb', 'd', { metadata: { a: 2 }, remove: ['b'], mode: 'merge' });
      await c.indexes.documents.deleteMany('kb', { doc_ids: ['a', 'b'] });
      await c.indexes.documents.deleteMany('kb', { filter: { and: [{ field: 'year', op: 'lt', value: 2020 }] } });
      await c.tokenize({ model: 'm', input: 'x', input_type: 'query', instruction: 'i', include_tokens: true });
      await c.apiKeys.create({ name: 'k', scopes: ['encode'], expires_at: '2027-01-01T00:00:00Z', rate_limits: { requests_per_minute: 10, max_concurrent_requests: null } });
      await c.apiKeys.update('key_1', { name: 'k2', scopes: ['rerank'], rate_limits: { max_concurrent_requests: 2 } });
      await c.apiKeys.rotate('key_1');
      const schemas: [string, string, string][] = [
        ['PATCH', '/v1/indexes/kb', 'UpdateIndexRequest'],
        ['PUT', '/v1/indexes/kb/documents/d', 'PutDocumentRequest'],
        ['PUT', '/v1/indexes/kb/documents/v', 'PutDocumentRequest'],
        ['PATCH', '/v1/indexes/kb/documents/d', 'UpdateDocumentRequest'],
        ['POST', '/v1/indexes/kb/documents/delete', 'DeleteDocumentsRequest'],
        ['POST', '/v1/tokenize', 'TokenizeRequest'],
        ['POST', '/v1/api-keys', 'CreateApiKeyRequest'],
        ['PATCH', '/v1/api-keys/key_1', 'UpdateApiKeyRequest'],
        ['POST', '/v1/api-keys/key_1/rotate', 'RotateApiKeyRequest'],
      ];
      for (const r of server.requests) {
        const match = schemas.find(([m, p]) => m === r.method && p === r.url.pathname);
        expect(match, `${r.method} ${r.url.pathname}`).toBeDefined();
        check(`/components/schemas/${match![2]}`, r.body);
      }
      expect(server.last.body).toEqual({});
    });

    it('query parameters validate against their schemas', async () => {
      const server = new MockServer().handle((req) =>
        req.url.pathname.endsWith('/doc-1') ? { body: example('getDocument') } : req.url.pathname.endsWith('/daily') ? { body: {} } : { body: page([]) },
      );
      const c = makeClient(server);
      await c.indexes.documents.get('kb', 'doc-1', { include: ['chunks', 'text', 'vectors'], encodingFormat: 'float', dtype: 'float16' });
      await c.indexes.list({ name: 'prod', limit: 100, cursor: 'abc' });
      await c.indexes.documents.list('kb', { docIdPrefix: 'doc-', limit: 1 });
      await c.operations.list({ index: 'kb', status: 'completed' });
      await c.operations.listItems('op_1', { status: 'not_found' });
      await c.apiKeys.list({ status: 'revoked' });
      await c.usage.daily({ start: '2026-12-01', end: '2026-12-31', groupBy: 'model' });
      for (const r of server.requests) {
        const opId = Object.entries(OPERATIONS).find(
          ([, op]) => op.method === r.method && new RegExp(`^${op.path.replace(/\{[a-z_]+\}/g, '[^/]+')}$`).test(r.url.pathname),
        )![0];
        const params: Record<string, any> = {};
        const item = spec.paths[OPERATIONS[opId as keyof typeof OPERATIONS].path];
        for (const p of [...(item.parameters ?? []), ...(item.get.parameters ?? [])] as any[]) {
          const param = p.$ref ? resolvePointer(p.$ref) : p;
          if (param.in === 'query') params[param.name] = param.schema;
        }
        for (const [name, value] of r.url.searchParams) {
          expect(params, `${opId} ${name}`).toHaveProperty(name);
          const schema = params[name].$ref ? resolvePointer(params[name].$ref) : params[name];
          const typed = schema.type === 'integer' ? Number(value) : value;
          const validate = ajv.compile({ ...schema, $id: undefined });
          expect(validate(typed), `${opId} ${name}=${value}`).toBe(true);
        }
      }
    });
  });

  it('client parameter and result types are the contract types (compile time)', () => {
    expectTypeOf<Parameters<BreadBowl['encode']>[0]>().toEqualTypeOf<S['EncodeRequest']>();
    expectTypeOf<Parameters<BreadBowl['rerank']>[0]>().toEqualTypeOf<S['RerankRequest']>();
    expectTypeOf<Parameters<BreadBowl['tokenize']>[0]>().toEqualTypeOf<S['TokenizeRequest']>();
    expectTypeOf<Parameters<BreadBowl['indexes']['create']>[0]>().toEqualTypeOf<S['CreateIndexRequest']>();
    expectTypeOf<Parameters<BreadBowl['search']>[1]>().toEqualTypeOf<S['SearchRequest'] | string>();
    expectTypeOf<DocumentInput>().toExtend<S['DocumentInput']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['encode']>>>().toExtend<S['EncodeResponse']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['rerank']>>>().toExtend<S['RerankResponse']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['search']>>>().toExtend<S['SearchResponse']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['indexes']['get']>>>().toExtend<S['Index']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['indexes']['documents']['get']>>>().toExtend<S['Document']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['indexes']['documents']['upsert']>>>().toExtend<Operation>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['operations']['wait']>>>().toExtend<Operation>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['usage']['summary']>>>().toExtend<S['UsageSummary']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['apiKeys']['create']>>>().toExtend<S['CreatedApiKey']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['indexes']['list']>>['data'][number]>().toEqualTypeOf<S['Index']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['models']['list']>>['data'][number]>().toEqualTypeOf<S['Model']>();
    expectTypeOf<Awaited<ReturnType<BreadBowl['operations']['listItems']>>['data'][number]>().toEqualTypeOf<S['OperationItem']>();
    // A document needs text or chunks; the hand-written type says so.
    // @ts-expect-error no text and no chunks
    const bad: DocumentInput = { doc_id: 'a' };
    expect(bad).toBeDefined();
  });
});
