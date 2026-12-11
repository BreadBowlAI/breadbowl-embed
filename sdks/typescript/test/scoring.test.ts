// Local scoring, float16 and int8 storage against conformance/scoring.json (written by the library,
// shared with the hosted service and IMX), plus shapes, errors and generic dimensions.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  INT8_LAYOUT,
  MODEL_DEFAULTS,
  ROUTING_AGGREGATIONS,
  Scorer,
  base64ToBytes,
  concatMatrices,
  decodeTensor,
  dequantizeInt8,
  documentMatrix,
  documentMatrixFromInt8,
  encodeTensor,
  quantizeInt8,
  queryMatrix,
  stackSlots,
  type Base64Tensor,
  type DocumentMatrix,
  type Float32Slots,
  type Int8Slots,
  type PairScore,
  type ScoringParameters,
  type SlotDimensions,
} from '../src/index.js';

interface FixtureTensor extends Omit<Base64Tensor, 'dtype'> {
  dtype: 'float32' | 'float16' | 'int8';
}
interface FixtureSlots {
  routing: FixtureTensor;
  value: FixtureTensor;
}
type Storage = 'float32' | 'float16' | 'int8';
interface FixtureCase {
  name: string;
  scoring: string;
  storage: Storage;
  routing_score: number[][];
  value_score: number[][];
  score: number[][];
}
interface FixtureSet {
  name: string;
  model: { id: string; release_id: string; model_representation_id: string; compute_dtype: string } | null;
  representation: { stored_dtype: string; dimensions: SlotDimensions & { attention_heads: number } } | null;
  dimensions: SlotDimensions;
  queries: (FixtureSlots & { text: string | null })[];
  documents: (FixtureSlots & {
    source: 'model' | 'constructed' | 'synthetic';
    text: string | null;
    float16?: FixtureSlots;
    int8?: FixtureSlots & { value_scale: FixtureTensor };
  })[];
  cases: FixtureCase[];
}
interface Fixture {
  version: number;
  tolerance: { score: number };
  scoring: Record<string, ScoringParameters>;
  storages: Record<Storage, string>;
  int8_layout: { name: string };
  sets: FixtureSet[];
}

const FIXTURE = JSON.parse(
  readFileSync(new URL('../../../conformance/scoring.json', import.meta.url), 'utf8'),
) as Fixture;
const REAL = FIXTURE.sets[0]!;
const V13 = MODEL_DEFAULTS['breadbowl-embed-v1.3'];
const DIMS = V13.dimensions;
/** The contract's name of each score, and PairScore's. */
const NAMES = [
  ['routing_score', 'routing'],
  ['value_score', 'value'],
  ['score', 'combined'],
] as const;

function float32(t: FixtureTensor): Float32Array {
  return decodeTensor(t as Base64Tensor).data;
}
function int8(t: FixtureTensor): Int8Array {
  expect(t.dtype).toBe('int8');
  const bytes = base64ToBytes(t.data);
  return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
}
function stack(items: FixtureSlots[], dims: SlotDimensions = DIMS): Float32Slots {
  return stackSlots(items.map((i) => ({ routing: decodeTensor(i.routing as Base64Tensor), value: i.value as Base64Tensor })), dims);
}
function fixtureInt8(set: FixtureSet = REAL): Int8Slots {
  const join = <T extends Int8Array | Float32Array>(parts: T[], make: (n: number) => T): T => {
    const out = make(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) {
      out.set(p, at);
      at += p.length;
    }
    return out;
  };
  const stored = set.documents.map((d) => d.int8!);
  return {
    layout: 'int8',
    routing: join(stored.map((d) => int8(d.routing)), (n) => new Int8Array(n)),
    value: join(stored.map((d) => int8(d.value)), (n) => new Int8Array(n)),
    value_scale: join(stored.map((d) => float32(d.value_scale)), (n) => new Float32Array(n)),
  };
}
/** A set's documents as `storage` holds them, ready to score. */
function documentsOf(set: FixtureSet, storage: Storage): DocumentMatrix {
  if (storage === 'int8') return documentMatrixFromInt8(fixtureInt8(set), set.dimensions);
  if (storage === 'float16') return documentMatrix(stack(set.documents.map((d) => d.float16!), set.dimensions), set.dimensions);
  return documentMatrix(stack(set.documents, set.dimensions), set.dimensions);
}
const bits = (a: Float32Array): Uint32Array => new Uint32Array(a.buffer, a.byteOffset, a.length);

const QUERY_SLOTS = stack(REAL.queries);
const DOCUMENT_SLOTS = stack(REAL.documents);
const QUERIES = queryMatrix(QUERY_SLOTS, DIMS);
const DOCUMENTS = documentMatrix(DOCUMENT_SLOTS, DIMS);
const STORED = documentMatrixFromInt8(fixtureInt8(), DIMS);

describe('conformance/scoring.json', () => {
  it('names the model, representation, scoring and storage this SDK is tested against', () => {
    expect(FIXTURE.version).toBe(1); // a new version is a changed contract: review it here
    expect(FIXTURE.tolerance).toEqual({ score: 1e-5 });
    expect(REAL.name).toBe('breadbowl-embed-v1.3');
    expect(REAL.model?.id).toBe(REAL.name);
    expect(Object.keys(MODEL_DEFAULTS)).toEqual([REAL.name]);
    expect(REAL.dimensions).toEqual(DIMS);
    expect(FIXTURE.scoring.logmeanexp).toEqual(V13.scoring_defaults);
    expect(Object.keys(FIXTURE.scoring).sort()).toEqual([...ROUTING_AGGREGATIONS].sort());
    expect(FIXTURE.int8_layout.name).toBe(INT8_LAYOUT);
    expect(Object.keys(FIXTURE.storages).sort()).toEqual(['float16', 'float32', 'int8']);
    expect(REAL.cases.map((c) => c.name)).toEqual([
      'logmeanexp / float32',
      'logmeanexp / float16',
      'logmeanexp / int8',
      'max / float32',
      'max / float16',
      'max / int8',
    ]);
    const synthetic = FIXTURE.sets.slice(1);
    expect(synthetic.length).toBe(4);
    for (const set of synthetic) {
      expect(set.model).toBeNull();
      expect(set.cases.map((c) => c.name)).toEqual(['logmeanexp / float32', 'max / float32']);
    }
  });

  it('quantizes to the int8 bytes and scales of the library, byte for byte', () => {
    const q = quantizeInt8(DOCUMENT_SLOTS, DIMS);
    const expected = fixtureInt8();
    expect(q.layout).toBe('int8');
    expect(Buffer.from(q.routing.buffer).equals(Buffer.from(expected.routing.buffer))).toBe(true);
    expect(Buffer.from(q.value.buffer).equals(Buffer.from(expected.value.buffer))).toBe(true);
    expect(bits(q.value_scale)).toEqual(bits(expected.value_scale));
    // The constructed document's edge cases: ties round half to even, -127, scale 1 for zeros.
    const doc = REAL.documents.length - 1;
    expect(REAL.documents[doc]!.source).toBe('constructed');
    const at = (slot: number) => (doc * DIMS.slots + slot) * DIMS.value_dim;
    expect([...q.routing.subarray(at(13), at(13) + 10)]).toEqual([127, 2, 2, -2, 0, 0, 4, -4, 126, -126]);
    expect([...q.value.subarray(at(13), at(13) + 10)]).toEqual([127, 2, 2, -2, 0, 0, 4, -4, 126, -126]);
    expect(q.value_scale[doc * DIMS.slots + 13]).toBe(1 / 16);
    expect(q.value[at(14)]).toBe(-127);
    expect(q.value_scale[doc * DIMS.slots + 15]).toBe(1);
  });

  it('encodes float16 storage as the library rounds it, byte for byte', () => {
    for (const d of REAL.documents) {
      for (const name of ['routing', 'value'] as const) {
        const encoded = encodeTensor(float32(d[name]), { shape: [DIMS.slots, DIMS.routing_dim], dtype: 'float16' });
        expect(encoded.data).toBe(d.float16![name].data);
      }
    }
  });

  it('reads int8 storage back as the library does', () => {
    const stored = fixtureInt8();
    const back = dequantizeInt8(stored, DIMS);
    expect([...back.routing]).toEqual([...stored.routing]);
    for (let v = 0; v < stored.value_scale.length; v++) {
      for (let k = 0; k < DIMS.value_dim; k++) {
        const i = v * DIMS.value_dim + k;
        expect(back.value[i]).toBe(Math.fround(stored.value[i]! * stored.value_scale[v]!));
      }
    }
    const viaSlots = documentMatrix(back, DIMS);
    expect(bits(STORED.routing)).toEqual(bits(viaSlots.routing));
    expect(bits(STORED.value)).toEqual(bits(viaSlots.value));
  });

  // The file's scores are the library's formula in float64 from the stored inputs. This SDK reads
  // float32 and accumulates in float64; its only extra rounding is keeping unit vectors as float32
  // (relative 6e-8), so it lands within 2e-8 of them. The contract's tolerance (1e-5) is what any
  // implementation must meet; 1e-6 here catches a loss of precision early.
  const PRECISION = 1e-6;

  it.each(FIXTURE.sets.flatMap((set) => set.cases.map((c) => ({ set, c, label: `${set.name} | ${c.name}` }))))(
    'reproduces $label',
    ({ set, c }) => {
      const queries = queryMatrix(stack(set.queries, set.dimensions), set.dimensions);
      const documents = documentsOf(set, c.storage);
      const scorer = new Scorer(FIXTURE.scoring[c.scoring]!);
      const all = scorer.scoreAll(queries, documents);
      const routingOnly = scorer.routingAll(queries, documents);
      const out: PairScore = { routing: 0, value: 0, combined: 0 };
      expect([c.score.length, c.score[0]?.length]).toEqual([queries.rows, documents.rows]);
      let worst = 0;
      for (let i = 0; i < queries.rows; i++) {
        for (let j = 0; j < documents.rows; j++) {
          const at = i * documents.rows + j;
          const pair = scorer.pair(queries, i, documents, j, out);
          expect(pair).toBe(out);
          for (const [name, field] of NAMES) {
            const expected = c[name][i]![j]!;
            expect(Math.abs(pair[field] - expected)).toBeLessThan(FIXTURE.tolerance.score);
            worst = Math.max(worst, Math.abs(pair[field] - expected));
            expect(all[field][at]).toBe(pair[field]);
          }
          expect(routingOnly[at]).toBe(pair.routing);
          expect(scorer.routing(queries, i, documents, j)).toBe(pair.routing);
        }
      }
      expect(worst).toBeLessThan(PRECISION);
    },
  );

  it('ranks the relevant document first for each real query', () => {
    const scorer = new Scorer(V13.scoring_defaults);
    const s = scorer.scoreAll(QUERIES, STORED);
    const best = (i: number) => {
      const row = [...s.combined.subarray(i * s.documents, (i + 1) * s.documents)];
      return row.indexOf(Math.max(...row));
    };
    expect(best(0)).toBe(0); // the tour announcement
    expect(best(1)).toBe(1); // the retrieval paper
  });
});

// ------------------------------------------------------------------ an independent reference
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32 - 0.5;
  };
}
function randomSlots(rows: number, dims: SlotDimensions, seed: number, scale = 1): Float32Slots {
  const r = rng(seed);
  return {
    routing: Float32Array.from({ length: rows * dims.slots * dims.routing_dim }, () => r()),
    value: Float32Array.from({ length: rows * dims.slots * dims.value_dim }, () => scale * r()),
  };
}

/** The ScoringParameters formula, written out plainly in float64. */
function reference(q: Float32Slots, qi: number, d: Float32Slots, di: number, dims: SlotDimensions, p: ScoringParameters): PairScore {
  const { slots: n, routing_dim: dk, value_dim: dv } = dims;
  const vec = (a: Float32Array, row: number, slot: number, dim: number) => Array.from(a.subarray((row * n + slot) * dim, (row * n + slot + 1) * dim));
  const unit = (x: number[]) => {
    const norm = Math.max(Math.hypot(...x), 1e-12);
    return x.map((v) => v / norm);
  };
  const dot = (a: number[], b: number[]) => a.reduce((s, v, k) => s + v * b[k]!, 0);
  let routing = 0;
  let value = 0;
  for (let i = 0; i < n; i++) {
    const S = Array.from({ length: n }, (_, j) => dot(unit(vec(q.routing, qi, i, dk)), unit(vec(d.routing, di, j, dk))));
    routing +=
      p.routing_aggregation === 'max'
        ? Math.max(...S)
        : p.tau_k * Math.log(S.reduce((s, x) => s + Math.exp(x / p.tau_k), 0) / n);
    const e = S.map((x) => Math.exp(x / p.tau_v));
    const z = e.reduce((a, b) => a + b, 0);
    const r = new Array<number>(dv).fill(0);
    for (let j = 0; j < n; j++) vec(d.value, di, j, dv).forEach((x, k) => (r[k]! += (e[j]! / z) * x));
    value += dot(unit(vec(q.value, qi, i, dv)), unit(r));
  }
  routing /= n;
  value /= n;
  return { routing, value, combined: p.routing_weight * routing + p.value_weight * value };
}

describe('Scorer', () => {
  // Slot counts that are not multiples of 2 or 4, and dims that differ, exercise every block edge.
  it.each([
    { slots: 1, routing_dim: 3, value_dim: 2 },
    { slots: 3, routing_dim: 5, value_dim: 7 },
    { slots: 5, routing_dim: 8, value_dim: 4 },
    { slots: 6, routing_dim: 4, value_dim: 9 },
    { slots: 7, routing_dim: 2, value_dim: 3 },
    { slots: 16, routing_dim: 12, value_dim: 6 },
  ])('equals the formula for slots $slots, routing_dim $routing_dim, value_dim $value_dim', (dims) => {
    const q = randomSlots(3, dims, 11);
    const d = randomSlots(4, dims, 12, 5);
    const Q = queryMatrix(q, dims);
    const D = documentMatrix(d, dims);
    for (const aggregation of ROUTING_AGGREGATIONS) {
      const p: ScoringParameters = { routing_aggregation: aggregation, tau_k: 0.05, tau_v: 0.2, routing_weight: 1, value_weight: 0.5 };
      const scorer = new Scorer(p);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 4; j++) {
          const got = scorer.pair(Q, i, D, j);
          const want = reference(q, i, d, j, dims, p);
          for (const name of ['routing', 'value', 'combined'] as const) expect(got[name]).toBeCloseTo(want[name], 6);
        }
      }
    }
  });

  it('keeps raw document value magnitudes, and a zero readout scores 0 (as the library)', () => {
    const dims = { slots: 2, routing_dim: 2, value_dim: 2 };
    const p = V13.scoring_defaults;
    const q = queryMatrix({ routing: Float32Array.of(1, 0, 1, 0), value: Float32Array.of(1, 0, 1, 0) }, dims);
    const d = documentMatrix({ routing: Float32Array.of(1, 0, 1, 0), value: Float32Array.of(10, 0, 0, 1) }, dims);
    expect(new Scorer(p).pair(q, 0, d, 0).value).toBeCloseTo(10 / Math.sqrt(101), 6);
    const zq = queryMatrix({ routing: new Float32Array(4), value: new Float32Array(4).fill(1) }, dims);
    const zd = documentMatrix({ routing: new Float32Array(4), value: Float32Array.of(1, 1, -1, -1) }, dims);
    expect(new Scorer(p).pair(zq, 0, zd, 0)).toEqual({ routing: 0, value: 0, combined: 0 });
  });

  it('scores chosen rows in the order given, into reused buffers', () => {
    const scorer = new Scorer(V13.scoring_defaults);
    const queryRows = [2, 0];
    const documentRows = [4, 1, 1];
    const out = { queries: 0, documents: 0, routing: new Float64Array(10), value: new Float64Array(10), combined: new Float64Array(10) };
    const s = scorer.scoreAll(QUERIES, DOCUMENTS, { queryRows, documentRows, out });
    expect(s).toBe(out);
    expect([s.queries, s.documents]).toEqual([2, 3]);
    const routing = new Float64Array(6);
    expect(scorer.routingAll(QUERIES, DOCUMENTS, { queryRows, documentRows, out: routing })).toBe(routing);
    queryRows.forEach((qi, a) => {
      documentRows.forEach((di, b) => {
        const pair = scorer.pair(QUERIES, qi, DOCUMENTS, di);
        expect([s.routing[a * 3 + b], s.value[a * 3 + b], s.combined[a * 3 + b]]).toEqual([pair.routing, pair.value, pair.combined]);
        expect(routing[a * 3 + b]).toBe(pair.routing);
      });
    });
    expect(scorer.scoreAll(QUERIES, DOCUMENTS, { documentRows: [] }).combined.length).toBe(0);
  });

  it('copies and freezes its parameters; MODEL_DEFAULTS is frozen', () => {
    const p = { ...V13.scoring_defaults };
    const scorer = new Scorer(p);
    p.tau_k = 1;
    expect(scorer.scoring.tau_k).toBe(0.02);
    expect(Object.isFrozen(scorer.scoring)).toBe(true);
    expect(Object.isFrozen(MODEL_DEFAULTS)).toBe(true);
    expect(Object.isFrozen(V13.dimensions) && Object.isFrozen(V13.scoring_defaults)).toBe(true);
    expect(() => {
      (V13.scoring_defaults as { tau_k: number }).tau_k = 1;
    }).toThrow(TypeError);
  });

  it('concatenates matrices of one kind', () => {
    const parts = [queryMatrix(randomSlots(2, DIMS, 1), DIMS), queryMatrix(randomSlots(1, DIMS, 2), DIMS)];
    const all = concatMatrices(parts);
    expect(all.kind).toBe('query');
    expect(all.rows).toBe(3);
    const scorer = new Scorer(V13.scoring_defaults);
    expect(scorer.pair(all, 2, DOCUMENTS, 1)).toEqual(scorer.pair(parts[1]!, 0, DOCUMENTS, 1));
    expect(() => concatMatrices([])).toThrow(/at least one matrix/);
    expect(() => concatMatrices([null] as never)).toThrow(/parts\[0\] must be a document matrix .*got null/);
    expect(() => concatMatrices<never>([parts[0], DOCUMENTS] as never)).toThrow(/parts\[1\] must be a query matrix .*got a document matrix/);
    const small = { slots: 1, routing_dim: 2, value_dim: 2 };
    const other = queryMatrix({ routing: Float32Array.of(1, 0), value: Float32Array.of(0, 1) }, small);
    expect(() => concatMatrices([parts[0]!, other])).toThrow(/parts\[1\] has dimensions/);
  });
});

describe('stackSlots', () => {
  it('stacks contract tensors and decoded tensors, float16 or float32', () => {
    const items = REAL.queries.map((q) => ({ routing: q.routing as Base64Tensor, value: q.value as Base64Tensor }));
    expect(stackSlots(items, DIMS)).toEqual(QUERY_SLOTS);
    const halves = stackSlots(
      [{ routing: encodeTensor(decodeTensor(items[0]!.routing)), value: encodeTensor(decodeTensor(items[0]!.value)) }],
      DIMS,
    );
    expect(halves.routing.length).toBe(DIMS.slots * DIMS.routing_dim);
    expect(Math.abs(halves.routing[5]! - QUERY_SLOTS.routing[5]!)).toBeLessThan(1e-3); // float16 rounding
  });

  it('says what is missing or misshapen', () => {
    const t = REAL.queries[0]!.routing as Base64Tensor;
    expect(() => stackSlots([{ routing: t }], DIMS)).toThrow(/items\[0\] has no value tensor; request include: \['routing', 'value'\]/);
    const small = { slots: 2, routing_dim: 256, value_dim: 256 };
    expect(() => stackSlots([{ routing: t, value: t }], small)).toThrow(/items\[0\].routing has shape \[16,256\], expected \[2, 256\]/);
    expect(() => stackSlots('x' as never, DIMS)).toThrow(TypeError);
  });
});

describe('errors', () => {
  const dims = { slots: 2, routing_dim: 3, value_dim: 3 };
  const good = (): Float32Slots => ({ routing: new Float32Array(12).fill(0.5), value: new Float32Array(12).fill(0.5) });

  it('names the wrong dtype, shape or dimension', () => {
    for (const build of [queryMatrix, documentMatrix, quantizeInt8]) {
      expect(() => build({ ...good(), routing: new Float64Array(12) as never }, dims)).toThrow(
        /routing must be a Float32Array, got a Float64Array/,
      );
      expect(() => build({ ...good(), value: [0, 1] as never }, dims)).toThrow(/value must be a Float32Array, got an array/);
      expect(() => build({ ...good(), routing: new Float32Array(10) }, dims)).toThrow(
        /routing has 10 numbers, which is not a whole number of \[2, 3\] rows \(6 each\)/,
      );
      expect(() => build({ ...good(), value: new Float32Array(6) }, dims)).toThrow(/routing has 2 rows but value has 1/);
      expect(() => build(good(), { ...dims, slots: 0 })).toThrow(/dimensions.slots must be a positive integer, got 0/);
      expect(() => build(good(), { ...dims, value_dim: 1.5 })).toThrow(/dimensions.value_dim must be a positive integer, got 1.5/);
      expect(() => build(good(), undefined as never)).toThrow(TypeError);
    }
    for (const build of [queryMatrix, documentMatrix, quantizeInt8]) {
      expect(() => build(null as never, dims)).toThrow(/slots must be \{ routing, value \} Float32Arrays, got null/);
    }
  });

  it('names the first non-finite number', () => {
    for (const build of [queryMatrix, documentMatrix, quantizeInt8]) {
      const s = good();
      s.value[9] = Number.NaN;
      expect(() => build(s, dims)).toThrow(/value\[row 1, slot 1, 0\] is NaN; slot vectors must be finite/);
      const t = good();
      t.routing[4] = -Infinity;
      expect(() => build(t, dims)).toThrow(/routing\[row 0, slot 1, 1\] is -Infinity/);
    }
  });

  it('checks int8 storage: layout, dtypes, rows and scales', () => {
    const stored = quantizeInt8(good(), dims);
    for (const read of [dequantizeInt8, documentMatrixFromInt8]) {
      expect(() => read({ ...stored, layout: 'int8-v2' } as never, dims)).toThrow(
        /int8 storage has layout "int8-v2"; this SDK reads layout "int8"/,
      );
      expect(() => read({ ...stored, layout: undefined } as never, dims)).toThrow(/has layout undefined/);
      expect(() => read({ ...stored, value: new Uint8Array(12) } as never, dims)).toThrow(/value must be an Int8Array, got a Uint8Array/);
      expect(() => read({ ...stored, routing: new Float32Array(12) } as never, dims)).toThrow(/routing must be an Int8Array, got a Float32Array/);
      expect(() => read({ ...stored, value_scale: new Float32Array(3) }, dims)).toThrow(/value_scale has 3 numbers, which is not a whole number of \[2\] rows/);
      expect(() => read({ ...stored, value_scale: new Float32Array(2).fill(1) }, dims)).toThrow(/value has 2 rows but value_scale has 1/);
      expect(() => read({ ...stored, value_scale: new Float32Array(4) }, dims)).toThrow(
        /value_scale\[row 0, slot 0\] is 0; scales are finite and positive/,
      );
      expect(() => read({ ...stored, value_scale: Float32Array.of(1, 1, Number.NaN, 1) }, dims)).toThrow(/value_scale\[row 1, slot 0\] is NaN/);
      expect(() => read(null as never, dims)).toThrow(TypeError);
    }
  });

  it('checks scoring parameters', () => {
    const p = V13.scoring_defaults;
    expect(() => new Scorer({ ...p, routing_aggregation: 'logsumexp' })).toThrow(
      /routing_aggregation "logsumexp" is not supported; this SDK scores "logmeanexp" and "max"/,
    );
    for (const tau of [0, -1, Number.NaN, Infinity, '0.02']) {
      expect(() => new Scorer({ ...p, tau_k: tau as number })).toThrow(/scoring.tau_k must be a finite number above 0/);
      expect(() => new Scorer({ ...p, tau_v: tau as number })).toThrow(/scoring.tau_v must be a finite number above 0/);
    }
    expect(() => new Scorer({ ...p, value_weight: -0.25 })).toThrow(/scoring.value_weight must be a finite number of at least 0/);
    expect(() => new Scorer({ ...p, routing_weight: Number.NaN })).toThrow(/scoring.routing_weight/);
    expect(() => new Scorer(undefined as never)).toThrow(/scoring must be ScoringParameters/);
    expect(new Scorer({ ...p, value_weight: 0 }).pair(QUERIES, 0, DOCUMENTS, 0).combined).toBeCloseTo(
      0.75 * new Scorer(p).routing(QUERIES, 0, DOCUMENTS, 0),
      12,
    );
  });

  it('checks matrices, rows and output buffers', () => {
    const scorer = new Scorer(V13.scoring_defaults);
    expect(() => scorer.pair(DOCUMENTS as never, 0, QUERIES as never, 0)).toThrow(
      /queries must be a query matrix \(from queryMatrix\), got a document matrix/,
    );
    expect(() => scorer.routing(QUERIES, 0, { ...DOCUMENTS, kind: 'passage' } as never, 0)).toThrow(/got a passage matrix/);
    expect(() => scorer.routing(QUERIES, 0, {} as never, 0)).toThrow(/documents must be a document matrix/);
    expect(() => scorer.routing(QUERIES, 0, { ...DOCUMENTS, rows: 9 }, 0)).toThrow(/documents is inconsistent/);
    for (const broken of [
      { dimensions: undefined },
      { dimensions: { ...DIMS, slots: 0 }, rows: 0, routing: new Float32Array(0), value: new Float32Array(0) },
      { rows: -1 },
      { routing: Array.from(DOCUMENTS.routing) },
      { value: new Float64Array(DOCUMENTS.value) },
    ]) {
      expect(() => scorer.routing(QUERIES, 0, { ...DOCUMENTS, ...broken } as never, 0)).toThrow(
        /documents is not a valid document matrix; build it with documentMatrix or documentMatrixFromInt8/,
      );
    }
    const small = documentMatrix(good(), dims);
    expect(() => scorer.pair(QUERIES, 0, small, 0)).toThrow(
      /queries have dimensions \{ slots: 16, routing_dim: 256, value_dim: 256 \} but documents have \{ slots: 2, routing_dim: 3, value_dim: 3 \}/,
    );
    for (const row of [-1, 3, 0.5, Number.NaN]) {
      expect(() => scorer.pair(QUERIES, row, DOCUMENTS, 0)).toThrow(/query row .* is not a row of a matrix with 3 rows/);
    }
    expect(() => scorer.routing(QUERIES, 0, DOCUMENTS, 5)).toThrow(/document row 5 is not a row of a matrix with 5 rows/);
    expect(() => scorer.routingAll(QUERIES, DOCUMENTS, { documentRows: [0, 7] })).toThrow(/documentRows\[1\] 7 is not a row/);
    expect(() => scorer.routingAll(QUERIES, DOCUMENTS, { queryRows: 'ab' as never })).toThrow(/queryRows must be an array of row numbers/);
    expect(() => scorer.routingAll(QUERIES, DOCUMENTS, { out: new Float64Array(14) })).toThrow(/out holds 14 numbers; this batch needs 15/);
    expect(() => scorer.routingAll(QUERIES, DOCUMENTS, { out: new Float32Array(15) as never })).toThrow(
      /out must be a Float64Array, got a Float32Array/,
    );
    const out = { queries: 0, documents: 0, routing: new Float64Array(15), value: new Float64Array(15), combined: new Float64Array(1) };
    expect(() => scorer.scoreAll(QUERIES, DOCUMENTS, { out })).toThrow(/out.combined holds 1 numbers; this batch needs 15/);
  });
});
