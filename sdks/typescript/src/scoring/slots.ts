// Slot vectors held in memory for local scoring: flat, row-major typed arrays [rows, slots, dim].
// Shared by the int8 storage helpers (int8.ts) and the scorer (scoring.ts).
import { decodeTensor, type DecodedTensor } from '../tensor.js';
import type { ModelDimensions, Tensor } from '../types.js';

/**
 * The dimensions local scoring needs. A model's `representation.dimensions` (Models API) has
 * them, so it can be passed as is.
 */
export type SlotDimensions = Pick<ModelDimensions, 'slots' | 'routing_dim' | 'value_dim'>;

/**
 * Routing and value slots of a number of texts (rows), flat and row-major:
 * `routing` is `[rows, slots, routing_dim]` and `value` is `[rows, slots, value_dim]`.
 */
export interface Float32Slots {
  routing: Float32Array;
  value: Float32Array;
}

/** Slot tensors of one text: an `EncodedText`, a search result's or rerank result's `encoding`, a stored chunk. */
export interface SlotTensors {
  routing?: Tensor | DecodedTensor | null | undefined;
  value?: Tensor | DecodedTensor | null | undefined;
}

const DIMENSION_KEYS = ['slots', 'routing_dim', 'value_dim'] as const;

/** @internal Validated, frozen copy of `dimensions`. */
export function checkDimensions(dimensions: SlotDimensions): Readonly<SlotDimensions> {
  if (typeof dimensions !== 'object' || (dimensions as unknown) === null) {
    throw new TypeError("dimensions must be { slots, routing_dim, value_dim }: the model's representation.dimensions");
  }
  for (const key of DIMENSION_KEYS) {
    const v: unknown = dimensions[key];
    if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 1) {
      throw new RangeError(`dimensions.${key} must be a positive integer, got ${describe(v)}`);
    }
  }
  return Object.freeze({ slots: dimensions.slots, routing_dim: dimensions.routing_dim, value_dim: dimensions.value_dim });
}

/** @internal Throw a TypeError unless `slots` is an object; `pairRows` checks its arrays. */
export function checkSlotsObject(slots: unknown): void {
  if (typeof slots !== 'object' || slots === null) {
    throw new TypeError(`slots must be { routing, value } Float32Arrays, got ${describe(slots)}`);
  }
}

/** @internal Same three dimensions. */
export function sameDimensions(a: SlotDimensions, b: SlotDimensions): boolean {
  return a.slots === b.slots && a.routing_dim === b.routing_dim && a.value_dim === b.value_dim;
}

/** @internal Dimensions as text, for error messages. */
export function formatDimensions(d: SlotDimensions): string {
  return `{ slots: ${d.slots}, routing_dim: ${d.routing_dim}, value_dim: ${d.value_dim} }`;
}

/** `a Float32Array`, `an Int8Array`. */
function withArticle(noun: string): string {
  return `${/^[AEIO]/i.test(noun) ? 'an' : 'a'} ${noun}`; // a Uint8Array
}

/** @internal A short description of a value for error messages. */
export function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  if (ArrayBuffer.isView(value)) return withArticle(Object.prototype.toString.call(value).slice(8, -1));
  if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'bigint') return String(value);
  if (typeof value === 'string') return JSON.stringify(value);
  return typeof value;
}

type ArrayKind = 'Float32Array' | 'Int8Array';

const ARRAY_TAGS = { Float32Array: '[object Float32Array]', Int8Array: '[object Int8Array]' } as const;

/**
 * @internal Whether `value` is a typed array of this kind, also from another realm (an iframe, a
 * vm context). The `instanceof` test comes first because the scorer checks on every call and it
 * allocates nothing.
 */
export function isArrayKind(value: unknown, kind: ArrayKind): boolean {
  return (
    value instanceof (kind === 'Float32Array' ? Float32Array : Int8Array) ||
    Object.prototype.toString.call(value) === ARRAY_TAGS[kind]
  );
}

/**
 * @internal The number of rows of a flat `[rows, ...]` array with `perRow` numbers per row.
 * Throws a TypeError for another type and a RangeError for a length that is not a whole number of rows.
 */
export function rowsOf(value: unknown, kind: ArrayKind, name: string, perRow: number, shape: string): number {
  if (!isArrayKind(value, kind)) throw new TypeError(`${name} must be ${withArticle(kind)}, got ${describe(value)}`);
  const length = (value as ArrayLike<number>).length;
  if (length % perRow !== 0) {
    throw new RangeError(`${name} has ${length} numbers, which is not a whole number of ${shape} rows (${perRow} each)`);
  }
  return length / perRow;
}

/**
 * @internal Rows of a pair of routing and value arrays, which must agree.
 */
export function pairRows(
  routing: unknown,
  value: unknown,
  kind: ArrayKind,
  dimensions: SlotDimensions,
  what: string,
): number {
  const { slots, routing_dim, value_dim } = dimensions;
  const rows = rowsOf(routing, kind, `${what}routing`, slots * routing_dim, `[${slots}, ${routing_dim}]`);
  const valueRows = rowsOf(value, kind, `${what}value`, slots * value_dim, `[${slots}, ${value_dim}]`);
  if (rows !== valueRows) throw new RangeError(`${what}routing has ${rows} rows but ${what}value has ${valueRows}`);
  return rows;
}

/** @internal Throw a RangeError naming the first non-finite number of a flat `[rows, slots, dim]` array. */
export function throwNonFinite(array: Float32Array, name: string, slots: number, dim: number): never {
  const at = array.findIndex((x) => !Number.isFinite(x));
  const row = Math.floor(at / (slots * dim));
  const slot = Math.floor(at / dim) % slots;
  throw new RangeError(
    `${name}[row ${row}, slot ${slot}, ${at % dim}] is ${String(array[at])}; slot vectors must be finite`,
  );
}

/**
 * Stack the slot tensors of several texts (`encode` results, search hits with `encoding`, stored
 * chunks) into flat Float32Arrays, checking that each is `[slots, dim]`. float16 tensors widen to
 * float32 exactly.
 *
 * ```ts
 * const out = await client.encode({ input: texts, input_type: 'document', include: ['routing', 'value'] });
 * const documents = documentMatrix(stackSlots(out.data, model.representation.dimensions), model.representation.dimensions);
 * ```
 */
export function stackSlots(items: readonly SlotTensors[], dimensions: SlotDimensions): Float32Slots {
  const dims = checkDimensions(dimensions);
  if (!Array.isArray(items)) throw new TypeError(`items must be an array, got ${describe(items)}`);
  const routingRow = dims.slots * dims.routing_dim;
  const valueRow = dims.slots * dims.value_dim;
  const routing = new Float32Array(items.length * routingRow);
  const value = new Float32Array(items.length * valueRow);
  items.forEach((item, i) => {
    for (const [name, out, dim] of [
      ['routing', routing, dims.routing_dim],
      ['value', value, dims.value_dim],
    ] as const) {
      const t = (item as SlotTensors | null | undefined)?.[name];
      if (t === undefined || t === null) {
        throw new TypeError(`items[${i}] has no ${name} tensor; request include: ['routing', 'value']`);
      }
      // A DecodedTensor holds a Float32Array. Checked by its data, not with instanceof, because the
      // CommonJS builds of `breadbowl` and `breadbowl/scoring` each carry their own copy of the class.
      const data: unknown = (t as { data?: unknown }).data;
      const decoded = isArrayKind(data, 'Float32Array') ? (t as DecodedTensor) : decodeTensor(t as Tensor);
      if (decoded.shape.length !== 2 || decoded.shape[0] !== dims.slots || decoded.shape[1] !== dim) {
        throw new RangeError(`items[${i}].${name} has shape ${JSON.stringify(decoded.shape)}, expected [${dims.slots}, ${dim}]`);
      }
      out.set(decoded.data, i * dims.slots * dim);
    }
  });
  return { routing, value };
}
