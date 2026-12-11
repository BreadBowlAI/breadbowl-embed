// Local pair scoring: the bb-embed score of a query and a document from their slot vectors,
// without a request per pair. The formula is the contract's `ScoringParameters`; the reference
// is breadbowl_embed.scoring, and conformance/scoring.json pins the results.
import { checkInt8, type Int8Slots } from './int8.js';
import {
  checkDimensions,
  checkSlotsObject,
  describe,
  formatDimensions,
  isArrayKind,
  pairRows,
  sameDimensions,
  throwNonFinite,
  type Float32Slots,
  type SlotDimensions,
} from './slots.js';
import type { ScoringParameters } from '../types.js';

/** The routing aggregations public model releases support (`ScoringParameters.routing_aggregation`). */
export const ROUTING_AGGREGATIONS = ['logmeanexp', 'max'] as const;
export type RoutingAggregation = (typeof ROUTING_AGGREGATIONS)[number];

/** What local scoring needs from one model release, as the Models API reports it. */
export interface ModelScoringDefaults {
  /** `model.representation.dimensions` (the part scoring uses). */
  readonly dimensions: Readonly<SlotDimensions>;
  /** `model.scoring_defaults`. */
  readonly scoring_defaults: Readonly<ScoringParameters>;
}

function frozen(model: ModelScoringDefaults): ModelScoringDefaults {
  return Object.freeze({
    dimensions: Object.freeze({ ...model.dimensions }),
    scoring_defaults: Object.freeze({ ...model.scoring_defaults }),
  });
}

/**
 * Dimensions and scoring defaults of the model releases this SDK version is tested against,
 * keyed by model id, so code can score offline. `client.models.get(id)` is the source of truth:
 * its `representation.dimensions` and `scoring_defaults` are the same values.
 */
export const MODEL_DEFAULTS: { readonly 'breadbowl-embed-v1.3': ModelScoringDefaults } = Object.freeze({
  'breadbowl-embed-v1.3': frozen({
    dimensions: { slots: 16, routing_dim: 256, value_dim: 256 },
    scoring_defaults: { routing_aggregation: 'logmeanexp', tau_k: 0.02, tau_v: 0.1, routing_weight: 0.75, value_weight: 0.25 },
  }),
});

/**
 * Queries ready to score: unit routing slots and unit value slots, flat `[rows, slots, dim]`.
 * Build with `queryMatrix`.
 */
export interface QueryMatrix {
  readonly kind: 'query';
  readonly rows: number;
  readonly dimensions: Readonly<SlotDimensions>;
  readonly routing: Float32Array;
  readonly value: Float32Array;
}

/**
 * Documents ready to score: unit routing slots and raw value slots (their magnitudes are part
 * of the model), flat `[rows, slots, dim]`. Build with `documentMatrix` or `documentMatrixFromInt8`.
 */
export interface DocumentMatrix {
  readonly kind: 'document';
  readonly rows: number;
  readonly dimensions: Readonly<SlotDimensions>;
  readonly routing: Float32Array;
  readonly value: Float32Array;
}

/** The three scores of one pair, as the library's `Scores` names them. `combined` is the API's `score`. */
export interface PairScore {
  routing: number;
  value: number;
  combined: number;
}

/** Scores of `queries × documents` pairs, row-major: pair (i, j) is at `i * documents + j`. */
export interface ScoreMatrix {
  queries: number;
  documents: number;
  routing: Float64Array;
  value: Float64Array;
  combined: Float64Array;
}

/** Which rows a batch scores: all of them by default. */
export interface BatchRows {
  /** Query rows to score, in output order. */
  queryRows?: ArrayLike<number> | undefined;
  /** Document rows to score, in output order. */
  documentRows?: ArrayLike<number> | undefined;
}

// ------------------------------------------------------------------ matrices

/** x / max(|x|, 1e-12) for every vector of length `dim` (a zero vector stays zero), into `out`. */
function normalizeInto(x: ArrayLike<number>, dim: number, out: Float32Array): void {
  for (let o = 0; o < out.length; o += dim) {
    let n = 0;
    for (let k = 0; k < dim; k++) {
      const v = x[o + k] ?? 0;
      n += v * v;
    }
    const inv = 1 / Math.max(Math.sqrt(n), 1e-12);
    for (let k = 0; k < dim; k++) out[o + k] = (x[o + k] ?? 0) * inv;
  }
}

function allFinite(x: Float32Array): boolean {
  for (let i = 0; i < x.length; i++) {
    const v = x[i] ?? 0;
    if (v - v !== 0) return false; // NaN or ±Infinity
  }
  return true;
}

function checkSlots(slots: Float32Slots, dims: Readonly<SlotDimensions>): number {
  checkSlotsObject(slots);
  const rows = pairRows(slots.routing, slots.value, 'Float32Array', dims, '');
  if (!allFinite(slots.routing)) throwNonFinite(slots.routing, 'routing', dims.slots, dims.routing_dim);
  if (!allFinite(slots.value)) throwNonFinite(slots.value, 'value', dims.slots, dims.value_dim);
  return rows;
}

/**
 * Queries ready to score from float32 slots (`[rows, slots, dim]`, the form `stackSlots` and
 * the library give): routing and value slots are L2-normalised, as the formula needs.
 * The arrays are copied.
 */
export function queryMatrix(slots: Float32Slots, dimensions: SlotDimensions): QueryMatrix {
  const dims = checkDimensions(dimensions);
  const rows = checkSlots(slots, dims);
  const routing = new Float32Array(slots.routing.length);
  const value = new Float32Array(slots.value.length);
  normalizeInto(slots.routing, dims.routing_dim, routing);
  normalizeInto(slots.value, dims.value_dim, value);
  return Object.freeze({ kind: 'query', rows, dimensions: dims, routing, value });
}

/**
 * Documents ready to score from float32 slots: routing slots are L2-normalised and value slots
 * stay raw, as the formula needs. The arrays are copied.
 */
export function documentMatrix(slots: Float32Slots, dimensions: SlotDimensions): DocumentMatrix {
  const dims = checkDimensions(dimensions);
  const rows = checkSlots(slots, dims);
  const routing = new Float32Array(slots.routing.length);
  normalizeInto(slots.routing, dims.routing_dim, routing);
  return Object.freeze({ kind: 'document', rows, dimensions: dims, routing, value: Float32Array.from(slots.value) });
}

/**
 * Documents ready to score from int8 storage (layout `"int8"`), read back as the library reads
 * it: routing from the int8 numbers, L2-normalised; value as `float32(value_int8 * value_scale)`.
 */
export function documentMatrixFromInt8(stored: Int8Slots, dimensions: SlotDimensions): DocumentMatrix {
  const dims = checkDimensions(dimensions);
  const rows = checkInt8(stored, dims);
  const routing = new Float32Array(stored.routing.length);
  normalizeInto(stored.routing, dims.routing_dim, routing);
  const value = new Float32Array(stored.value.length);
  const q = stored.value;
  const scales = stored.value_scale;
  const dim = dims.value_dim;
  for (let v = 0; v < scales.length; v++) {
    const s = scales[v] ?? 0;
    const o = v * dim;
    for (let k = 0; k < dim; k++) value[o + k] = (q[o + k] ?? 0) * s;
  }
  return Object.freeze({ kind: 'document', rows, dimensions: dims, routing, value });
}

/** Matrices of the same kind and dimensions, one after another (rows add up). */
export function concatMatrices<M extends QueryMatrix | DocumentMatrix>(parts: readonly M[]): M {
  const list: unknown = parts;
  if (!Array.isArray(list) || parts.length === 0) {
    throw new RangeError('concatMatrices needs at least one matrix (it takes the kind and dimensions from them)');
  }
  const first = parts[0] as M;
  const firstKind: unknown = typeof first === 'object' && (first as unknown) !== null ? first.kind : undefined;
  const kind = firstKind === 'query' ? 'query' : 'document';
  for (const [i, p] of parts.entries()) {
    checkMatrix(p, kind, `parts[${i}]`);
    if (!sameDimensions(p.dimensions, first.dimensions)) {
      throw new RangeError(
        `parts[${i}] has dimensions ${formatDimensions(p.dimensions)}, parts[0] has ${formatDimensions(first.dimensions)}`,
      );
    }
  }
  const rows = parts.reduce((n, p) => n + p.rows, 0);
  const { slots, routing_dim, value_dim } = first.dimensions;
  const routing = new Float32Array(rows * slots * routing_dim);
  const value = new Float32Array(rows * slots * value_dim);
  let r = 0;
  let v = 0;
  for (const p of parts) {
    routing.set(p.routing, r);
    value.set(p.value, v);
    r += p.routing.length;
    v += p.value.length;
  }
  return Object.freeze({ kind, rows, dimensions: first.dimensions, routing, value }) as M;
}

function isCount(n: unknown, min: number): boolean {
  return typeof n === 'number' && Number.isSafeInteger(n) && n >= min;
}

/** Cheap enough to run on every call: a few comparisons, no allocation. */
function checkMatrix(m: QueryMatrix | DocumentMatrix, kind: 'query' | 'document', name: string): void {
  const got: unknown = typeof m === 'object' && (m as unknown) !== null ? m.kind : undefined;
  const build = kind === 'query' ? 'queryMatrix' : 'documentMatrix or documentMatrixFromInt8';
  if (got !== kind) {
    const what = typeof got === 'string' ? `a ${got} matrix` : describe(m);
    throw new TypeError(`${name} must be a ${kind} matrix (from ${build}), got ${what}`);
  }
  const d = m.dimensions as Partial<SlotDimensions> | null | undefined;
  if (
    !isCount(m.rows, 0) ||
    typeof d !== 'object' ||
    d === null ||
    !isCount(d.slots, 1) ||
    !isCount(d.routing_dim, 1) ||
    !isCount(d.value_dim, 1) ||
    !isArrayKind(m.routing, 'Float32Array') ||
    !isArrayKind(m.value, 'Float32Array')
  ) {
    throw new TypeError(`${name} is not a valid ${kind} matrix; build it with ${build}`);
  }
  const { slots, routing_dim, value_dim } = m.dimensions;
  if (m.routing.length !== m.rows * slots * routing_dim || m.value.length !== m.rows * slots * value_dim) {
    throw new RangeError(`${name} is inconsistent: its arrays do not hold ${m.rows} rows of ${formatDimensions(m.dimensions)}`);
  }
}

// ------------------------------------------------------------------ kernels

/**
 * out[i * n + j] = Σ_k a[ao + i*dim + k] · b[bo + j*dim + k] for i, j < n: every slot of one
 * row of `a` against every slot of one row of `b`. Blocks of 2 × 4 slot pairs share loads.
 */
function slotProducts(a: Float32Array, ao: number, b: Float32Array, bo: number, n: number, dim: number, out: Float64Array): void {
  let i = 0;
  for (; i + 1 < n; i += 2) {
    const a0 = ao + i * dim;
    const a1 = a0 + dim;
    const o0 = i * n;
    const o1 = o0 + n;
    let j = 0;
    for (; j + 3 < n; j += 4) {
      const b0 = bo + j * dim;
      const b1 = b0 + dim;
      const b2 = b1 + dim;
      const b3 = b2 + dim;
      let s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
      for (let k = 0; k < dim; k++) {
        const x0 = a[a0 + k] ?? 0;
        const x1 = a[a1 + k] ?? 0;
        const y0 = b[b0 + k] ?? 0;
        const y1 = b[b1 + k] ?? 0;
        const y2 = b[b2 + k] ?? 0;
        const y3 = b[b3 + k] ?? 0;
        s00 += x0 * y0;
        s01 += x0 * y1;
        s02 += x0 * y2;
        s03 += x0 * y3;
        s10 += x1 * y0;
        s11 += x1 * y1;
        s12 += x1 * y2;
        s13 += x1 * y3;
      }
      out[o0 + j] = s00;
      out[o0 + j + 1] = s01;
      out[o0 + j + 2] = s02;
      out[o0 + j + 3] = s03;
      out[o1 + j] = s10;
      out[o1 + j + 1] = s11;
      out[o1 + j + 2] = s12;
      out[o1 + j + 3] = s13;
    }
    for (; j < n; j++) {
      const b0 = bo + j * dim;
      let s0 = 0;
      let s1 = 0;
      for (let k = 0; k < dim; k++) {
        const y = b[b0 + k] ?? 0;
        s0 += (a[a0 + k] ?? 0) * y;
        s1 += (a[a1 + k] ?? 0) * y;
      }
      out[o0 + j] = s0;
      out[o1 + j] = s1;
    }
  }
  if (i < n) {
    const a0 = ao + i * dim;
    for (let j = 0; j < n; j++) {
      const b0 = bo + j * dim;
      let s = 0;
      for (let k = 0; k < dim; k++) s += (a[a0 + k] ?? 0) * (b[b0 + k] ?? 0);
      out[i * n + j] = s;
    }
  }
}

/**
 * Σ_j w[i][j] · v[j] for query slots i and i + 1 at once (`two`), or i alone, into r0 and r1:
 * the value readout. Blocks of 4 document slots per pass over the readout.
 */
function readout(
  w: Float64Array,
  i: number,
  two: boolean,
  v: Float32Array,
  vo: number,
  n: number,
  dim: number,
  r0: Float64Array,
  r1: Float64Array,
): void {
  r0.fill(0);
  if (two) r1.fill(0);
  const o0 = i * n;
  const o1 = o0 + n;
  let j = 0;
  for (; j + 3 < n; j += 4) {
    const b0 = vo + j * dim;
    const b1 = b0 + dim;
    const b2 = b1 + dim;
    const b3 = b2 + dim;
    const p0 = w[o0 + j] ?? 0;
    const p1 = w[o0 + j + 1] ?? 0;
    const p2 = w[o0 + j + 2] ?? 0;
    const p3 = w[o0 + j + 3] ?? 0;
    if (two) {
      const q0 = w[o1 + j] ?? 0;
      const q1 = w[o1 + j + 1] ?? 0;
      const q2 = w[o1 + j + 2] ?? 0;
      const q3 = w[o1 + j + 3] ?? 0;
      for (let k = 0; k < dim; k++) {
        const y0 = v[b0 + k] ?? 0;
        const y1 = v[b1 + k] ?? 0;
        const y2 = v[b2 + k] ?? 0;
        const y3 = v[b3 + k] ?? 0;
        r0[k] = (r0[k] ?? 0) + p0 * y0 + p1 * y1 + p2 * y2 + p3 * y3;
        r1[k] = (r1[k] ?? 0) + q0 * y0 + q1 * y1 + q2 * y2 + q3 * y3;
      }
    } else {
      for (let k = 0; k < dim; k++) {
        r0[k] = (r0[k] ?? 0) + p0 * (v[b0 + k] ?? 0) + p1 * (v[b1 + k] ?? 0) + p2 * (v[b2 + k] ?? 0) + p3 * (v[b3 + k] ?? 0);
      }
    }
  }
  for (; j < n; j++) {
    const b = vo + j * dim;
    const p = w[o0 + j] ?? 0;
    const q = two ? (w[o1 + j] ?? 0) : 0;
    for (let k = 0; k < dim; k++) {
      const y = v[b + k] ?? 0;
      r0[k] = (r0[k] ?? 0) + p * y;
      if (two) r1[k] = (r1[k] ?? 0) + q * y;
    }
  }
}

/** cos(u, r) for a unit (or zero) u: u·r / max(|r|, 1e-12). */
function cosineToReadout(u: Float32Array, uo: number, r: Float64Array, dim: number): number {
  let dot = 0;
  let norm = 0;
  for (let k = 0; k < dim; k++) {
    const x = r[k] ?? 0;
    dot += (u[uo + k] ?? 0) * x;
    norm += x * x;
  }
  return dot / Math.max(Math.sqrt(norm), 1e-12);
}

// ------------------------------------------------------------------ scorer

function checkScoring(scoring: ScoringParameters): Readonly<ScoringParameters> {
  if (typeof scoring !== 'object' || (scoring as unknown) === null) {
    throw new TypeError(
      "scoring must be ScoringParameters: a model's scoring_defaults (client.models.get(id)), " +
        `or MODEL_DEFAULTS['breadbowl-embed-v1.3'].scoring_defaults; got ${describe(scoring)}`,
    );
  }
  const aggregation: unknown = scoring.routing_aggregation;
  if (!(ROUTING_AGGREGATIONS as readonly unknown[]).includes(aggregation)) {
    throw new RangeError(
      `scoring.routing_aggregation ${describe(aggregation)} is not supported; ` +
        `this SDK scores ${ROUTING_AGGREGATIONS.map((a) => JSON.stringify(a)).join(' and ')}`,
    );
  }
  for (const key of ['tau_k', 'tau_v'] as const) {
    const v: unknown = scoring[key];
    if (typeof v !== 'number' || !(v > 0 && v < Infinity)) {
      throw new RangeError(`scoring.${key} must be a finite number above 0, got ${describe(v)}`);
    }
  }
  for (const key of ['routing_weight', 'value_weight'] as const) {
    const v: unknown = scoring[key];
    if (typeof v !== 'number' || !(v >= 0 && v < Infinity)) {
      throw new RangeError(`scoring.${key} must be a finite number of at least 0, got ${describe(v)}`);
    }
  }
  return Object.freeze({
    routing_aggregation: scoring.routing_aggregation,
    tau_k: scoring.tau_k,
    tau_v: scoring.tau_v,
    routing_weight: scoring.routing_weight,
    value_weight: scoring.value_weight,
  });
}

function checkRow(row: number, rows: number, name: string): void {
  if (!Number.isInteger(row) || row < 0 || row >= rows) {
    throw new RangeError(`${name} ${describe(row)} is not a row of a matrix with ${rows} rows`);
  }
}

/**
 * Scores query–document pairs locally with one model's `ScoringParameters` (a model's
 * `scoring_defaults` from the Models API, or `MODEL_DEFAULTS[id].scoring_defaults`). With `S` the
 * query × document routing-slot cosines:
 *
 * - `routing = mean_i tau_k · (log Σ_j exp(S[i][j] / tau_k) − log n)` (`logmeanexp`), or
 *   `mean_i max_j S[i][j]` (`max`)
 * - `value = mean_i cos(q_value[i], Σ_j softmax_j(S[i][j] / tau_v) · d_value[j])`
 * - `combined = routing_weight · routing + value_weight · value` (the API's `score`)
 *
 * A scorer keeps its working buffers, so scoring pairs allocates nothing (pass `out` to `pair`
 * to reuse the result too). Scoring is synchronous, so one scorer serves any number of callers;
 * each worker thread makes its own.
 */
export class Scorer {
  readonly scoring: Readonly<ScoringParameters>;
  // Plain (TypeScript-private) fields: the build targets ES2020, where #fields become WeakMaps.
  private readonly useMax: boolean;
  private readonly tauK: number;
  private readonly invTauK: number;
  private readonly invTauV: number;
  private readonly routingWeight: number;
  private readonly valueWeight: number;
  private slots = 0;
  private logSlots = 0;
  private s = new Float64Array(0); // slot cosines of the last pair, [slots, slots]
  private w = new Float64Array(0); // value attention, [slots, slots]
  private r0 = new Float64Array(0); // readouts of two query slots, [value_dim]
  private r1 = new Float64Array(0);
  // [routing, value] of the last pair. The private methods write here rather than return a
  // number, so no double is boxed between them in any compiler tier.
  private readonly last = new Float64Array(2);

  constructor(scoring: ScoringParameters) {
    this.scoring = checkScoring(scoring);
    this.useMax = this.scoring.routing_aggregation === 'max';
    this.tauK = this.scoring.tau_k;
    this.invTauK = 1 / this.scoring.tau_k;
    this.invTauV = 1 / this.scoring.tau_v;
    this.routingWeight = this.scoring.routing_weight;
    this.valueWeight = this.scoring.value_weight;
  }

  /** The routing score of query row `qi` and document row `di`. */
  routing(queries: QueryMatrix, qi: number, documents: DocumentMatrix, di: number): number {
    this.prepare(queries, documents);
    checkRow(qi, queries.rows, 'query row');
    checkRow(di, documents.rows, 'document row');
    this.routingScore(queries, qi, documents, di);
    return this.last[0] ?? 0;
  }

  /**
   * Routing, value and combined score of query row `qi` and document row `di`. The result is
   * written to `out` when given (nothing is allocated), else to a new object.
   */
  pair(queries: QueryMatrix, qi: number, documents: DocumentMatrix, di: number, out?: PairScore): PairScore {
    this.prepare(queries, documents);
    checkRow(qi, queries.rows, 'query row');
    checkRow(di, documents.rows, 'document row');
    this.routingScore(queries, qi, documents, di);
    this.valueScore(queries, qi, documents, di);
    const routing = this.last[0] ?? 0;
    const value = this.last[1] ?? 0;
    const combined = this.routingWeight * routing + this.valueWeight * value;
    if (!out) return { routing, value, combined };
    out.routing = routing;
    out.value = value;
    out.combined = combined;
    return out;
  }

  /**
   * Routing scores of every query row against every document row (or of `queryRows` against
   * `documentRows`), row-major: pair (i, j) is at `i * documents + j`. Written to `out` when
   * given (its first `queries × documents` numbers), else to a new array.
   */
  routingAll(queries: QueryMatrix, documents: DocumentMatrix, options: BatchRows & { out?: Float64Array } = {}): Float64Array {
    this.prepare(queries, documents);
    const qRows = batchRows(options.queryRows, queries.rows, 'queryRows');
    const dRows = batchRows(options.documentRows, documents.rows, 'documentRows');
    const nq = qRows?.length ?? queries.rows;
    const nd = dRows?.length ?? documents.rows;
    const out = options.out ?? new Float64Array(nq * nd);
    checkOutput(out, nq * nd, 'out');
    const last = this.last;
    for (let a = 0; a < nq; a++) {
      const qi = qRows ? (qRows[a] ?? 0) : a;
      for (let b = 0; b < nd; b++) {
        this.routingScore(queries, qi, documents, dRows ? (dRows[b] ?? 0) : b);
        out[a * nd + b] = last[0] ?? 0;
      }
    }
    return out;
  }

  /**
   * Routing, value and combined scores of every query row against every document row (or of
   * `queryRows` against `documentRows`), row-major. Written to `out` when given (its arrays must
   * hold at least `queries × documents` numbers), else to new arrays.
   */
  scoreAll(queries: QueryMatrix, documents: DocumentMatrix, options: BatchRows & { out?: ScoreMatrix } = {}): ScoreMatrix {
    this.prepare(queries, documents);
    const qRows = batchRows(options.queryRows, queries.rows, 'queryRows');
    const dRows = batchRows(options.documentRows, documents.rows, 'documentRows');
    const nq = qRows?.length ?? queries.rows;
    const nd = dRows?.length ?? documents.rows;
    const out = options.out ?? {
      queries: nq,
      documents: nd,
      routing: new Float64Array(nq * nd),
      value: new Float64Array(nq * nd),
      combined: new Float64Array(nq * nd),
    };
    for (const key of ['routing', 'value', 'combined'] as const) checkOutput(out[key], nq * nd, `out.${key}`);
    out.queries = nq;
    out.documents = nd;
    const last = this.last;
    for (let a = 0; a < nq; a++) {
      const qi = qRows ? (qRows[a] ?? 0) : a;
      for (let b = 0; b < nd; b++) {
        const di = dRows ? (dRows[b] ?? 0) : b;
        this.routingScore(queries, qi, documents, di);
        this.valueScore(queries, qi, documents, di);
        const routing = last[0] ?? 0;
        const value = last[1] ?? 0;
        const at = a * nd + b;
        out.routing[at] = routing;
        out.value[at] = value;
        out.combined[at] = this.routingWeight * routing + this.valueWeight * value;
      }
    }
    return out;
  }

  /** Check a pair of matrices and size the buffers for their dimensions. */
  private prepare(queries: QueryMatrix, documents: DocumentMatrix): void {
    checkMatrix(queries, 'query', 'queries');
    checkMatrix(documents, 'document', 'documents');
    if (!sameDimensions(queries.dimensions, documents.dimensions)) {
      throw new RangeError(
        `queries have dimensions ${formatDimensions(queries.dimensions)} but documents have ` +
          `${formatDimensions(documents.dimensions)}; score vectors of one model`,
      );
    }
    const n = queries.dimensions.slots;
    if (n !== this.slots || this.r0.length < queries.dimensions.value_dim) {
      this.slots = n;
      this.logSlots = Math.log(n);
      this.s = new Float64Array(n * n);
      this.w = new Float64Array(n * n);
      this.r0 = new Float64Array(queries.dimensions.value_dim);
      this.r1 = new Float64Array(queries.dimensions.value_dim);
    }
  }

  /** Routing score of a checked pair, into `last[0]`; leaves the slot cosines in `s`. */
  private routingScore(queries: QueryMatrix, qi: number, documents: DocumentMatrix, di: number): void {
    const n = this.slots;
    const dim = queries.dimensions.routing_dim;
    const s = this.s;
    slotProducts(queries.routing, qi * n * dim, documents.routing, di * n * dim, n, dim, s);
    const useMax = this.useMax;
    const tauK = this.tauK;
    const invTauK = this.invTauK;
    const logSlots = this.logSlots;
    let total = 0;
    for (let i = 0; i < n; i++) {
      const o = i * n;
      let max = -Infinity;
      for (let j = 0; j < n; j++) {
        const x = s[o + j] ?? 0;
        if (x > max) max = x;
      }
      if (useMax) {
        total += max;
        continue;
      }
      // tau · log(mean_j exp(s / tau)), shifted by the row's max so no exp overflows.
      let sum = 0;
      for (let j = 0; j < n; j++) sum += Math.exp(((s[o + j] ?? 0) - max) * invTauK);
      total += max + tauK * (Math.log(sum) - logSlots);
    }
    this.last[0] = total / n;
  }

  /** Value score of a checked pair, into `last[1]`; reads the slot cosines `routingScore` left in `s`. */
  private valueScore(queries: QueryMatrix, qi: number, documents: DocumentMatrix, di: number): void {
    const n = this.slots;
    const dim = queries.dimensions.value_dim;
    const s = this.s;
    const w = this.w;
    const invTauV = this.invTauV;
    for (let i = 0; i < n; i++) {
      const o = i * n;
      let max = -Infinity;
      for (let j = 0; j < n; j++) {
        const x = s[o + j] ?? 0;
        if (x > max) max = x;
      }
      let z = 0;
      for (let j = 0; j < n; j++) {
        const e = Math.exp(((s[o + j] ?? 0) - max) * invTauV);
        w[o + j] = e;
        z += e;
      }
      const inv = 1 / z;
      for (let j = 0; j < n; j++) w[o + j] = (w[o + j] ?? 0) * inv;
    }
    const u = queries.value;
    const uo = qi * n * dim;
    const vo = di * n * dim;
    const r0 = this.r0;
    const r1 = this.r1;
    let total = 0;
    for (let i = 0; i < n; i += 2) {
      const two = i + 1 < n;
      readout(w, i, two, documents.value, vo, n, dim, r0, r1);
      total += cosineToReadout(u, uo + i * dim, r0, dim);
      if (two) total += cosineToReadout(u, uo + (i + 1) * dim, r1, dim);
    }
    this.last[1] = total / n;
  }
}

function batchRows(rows: ArrayLike<number> | undefined, count: number, name: string): ArrayLike<number> | null {
  if (rows === undefined) return null;
  if (typeof rows !== 'object' || (rows as unknown) === null || typeof rows.length !== 'number') {
    throw new TypeError(`${name} must be an array of row numbers, got ${describe(rows)}`);
  }
  for (let i = 0; i < rows.length; i++) checkRow(rows[i] ?? Number.NaN, count, `${name}[${i}]`);
  return rows;
}

function checkOutput(out: unknown, size: number, name: string): void {
  if (!(out instanceof Float64Array) && Object.prototype.toString.call(out) !== '[object Float64Array]') {
    throw new TypeError(`${name} must be a Float64Array, got ${describe(out)}`);
  }
  if ((out as Float64Array).length < size) {
    throw new RangeError(`${name} holds ${(out as Float64Array).length} numbers; this batch needs ${size}`);
  }
}
