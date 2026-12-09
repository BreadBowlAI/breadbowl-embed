// The Node entry point: JSONL input and a checkpoint file for resumable ingests.
import { mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { IngestError, type DocumentInput, type IngestCheckpoint } from '../src/index.js';
import { FileCheckpoint, ingestJsonl, readJsonl } from '../src/node.js';
import { MockServer, errorBody, example, makeClient, type Recorded, type Reply } from './helpers.js';
import { completedOperation } from './samples.js';

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'bb-embed-node-'));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const collect = async <T>(it: AsyncIterable<T>): Promise<T[]> => {
  const out: T[] = [];
  for await (const x of it) out.push(x);
  return out;
};

function writeJsonl(name: string, docs: unknown[], extra = ''): string {
  const path = join(dir, name);
  writeFileSync(path, `\uFEFF${docs.map((d) => JSON.stringify(d)).join('\r\n')}\n\n${extra}`);
  return path;
}

describe('readJsonl', () => {
  it('reads one value per line, skipping a BOM and blank lines, CRLF or LF', async () => {
    const path = writeJsonl('docs.jsonl', [{ doc_id: 'a', text: 'é' }, { doc_id: 'b', text: '\u{1F44B}' }]);
    expect(await collect(readJsonl(path))).toEqual([
      { doc_id: 'a', text: 'é' },
      { doc_id: 'b', text: '\u{1F44B}' },
    ]);
  });

  it('reports the line of invalid JSON', async () => {
    const path = writeJsonl('bad.jsonl', [{ doc_id: 'a', text: 't' }], '{"doc_id": \n');
    await expect(collect(readJsonl(path))).rejects.toThrow(/bad\.jsonl:3: not valid JSON/);
  });

  it('stops reading when the consumer stops', async () => {
    const path = writeJsonl('many.jsonl', Array.from({ length: 1000 }, (_, i) => ({ doc_id: `d${i}`, text: 't' })));
    const seen: unknown[] = [];
    for await (const doc of readJsonl(path)) {
      seen.push(doc);
      if (seen.length === 3) break;
    }
    expect(seen).toHaveLength(3);
  });

  it('a missing file fails with ENOENT', async () => {
    await expect(collect(readJsonl(join(dir, 'missing.jsonl')))).rejects.toMatchObject({ code: 'ENOENT' });
  });
});

describe('FileCheckpoint', () => {
  const checkpoint: IngestCheckpoint = {
    version: 1,
    index: 'kb',
    position: 4,
    batches: 2,
    batchSize: 2,
    maxBatchBytes: 1000,
    counts: { upserted: 3, unchanged: 1, failed: 0 },
    inputTokens: 30,
    chunksWritten: 3,
  };

  it('saves atomically, loads and clears', async () => {
    const file = new FileCheckpoint(join(dir, 'ck.json'));
    expect(await file.load()).toBeUndefined();
    await file.save(checkpoint);
    expect(await file.load()).toEqual(checkpoint);
    expect(readdirSync(dir)).toEqual(['ck.json']); // no temporary file left behind
    await file.clear();
    expect(existsSync(file.path)).toBe(false);
    await file.clear(); // clearing twice is fine
  });

  it('a corrupt checkpoint is an error, not a silent restart', async () => {
    const path = join(dir, 'ck.json');
    writeFileSync(path, '{"version":1,');
    await expect(new FileCheckpoint(path).load()).rejects.toThrow(/not a checkpoint/);
  });
});

describe('ingestJsonl', () => {
  /** Upserts succeed except the `failAt`-th, which fails hard. */
  function service(failAt: number | null): MockServer {
    let upserts = 0;
    return new MockServer().handle((req: Recorded): Reply => {
      if (req.method === 'POST') {
        upserts++;
        if (upserts === failAt) return { status: 401, body: errorBody('authentication_failed') };
        const docs = req.body.documents as DocumentInput[];
        const items = docs.map((d, position) => ({ ...completedOperation().items![0]!, position, doc_id: d.doc_id }));
        const counts = { ...completedOperation().counts, total: docs.length, upserted: docs.length, failed: 0 };
        return { body: completedOperation({ id: `op_${upserts}`, counts, items }) };
      }
      return { body: example('getIndex') };
    });
  }

  it('resumes from its checkpoint file after a failure, then finishes', async () => {
    const docs = Array.from({ length: 7 }, (_, i) => ({ doc_id: `d${i}`, text: `t${i}` }));
    const path = writeJsonl('docs.jsonl', docs);
    const options = { limits: { max_documents_per_batch: 2 }, concurrency: 1 };

    const failing = service(3);
    const err = (await ingestJsonl(makeClient(failing), 'kb', path, options).catch((e: unknown) => e)) as IngestError;
    expect(err).toBeInstanceOf(IngestError);
    const saved = JSON.parse(readFileSync(`${path}.checkpoint.json`, 'utf8')) as IngestCheckpoint;
    expect(saved).toMatchObject({ index: 'kb', position: 4, batches: 2 });

    const ok = service(null);
    const seen: IngestCheckpoint[] = [];
    const result = await ingestJsonl(makeClient(ok), 'kb', path, { ...options, onCheckpoint: (c) => void seen.push(c) });
    const sent = ok.requests.filter((r) => r.method === 'POST').flatMap((r) => (r.body.documents as DocumentInput[]).map((d) => d.doc_id));
    expect(sent).toEqual(['d4', 'd5', 'd6']);
    expect(result.counts.upserted).toBe(7);
    expect(seen.map((c) => c.position)).toEqual([6, 7]);
    const final = JSON.parse(readFileSync(`${path}.checkpoint.json`, 'utf8')) as IngestCheckpoint;
    expect(final.position).toBe(7);
  });

  it('checkpointPath null keeps no file; a custom path is used', async () => {
    const path = writeJsonl('docs.jsonl', [{ doc_id: 'a', text: 't' }]);
    await ingestJsonl(makeClient(service(null)), 'kb', path, { checkpointPath: null, limits: {} });
    expect(readdirSync(dir)).toEqual(['docs.jsonl']);
    const custom = join(dir, 'state.json');
    await ingestJsonl(makeClient(service(null)), 'kb', path, { checkpointPath: custom, limits: {} });
    expect(JSON.parse(readFileSync(custom, 'utf8'))).toMatchObject({ position: 1 });
  });
});
