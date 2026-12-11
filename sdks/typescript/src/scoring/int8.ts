// int8 storage of slot vectors, layout "int8": the open-source library's Index(storage="int8")
// (breadbowl_embed.retrieval.quantize) and IMX feeds store exactly these bytes.
import {
  checkDimensions,
  checkSlotsObject,
  describe,
  pairRows,
  rowsOf,
  throwNonFinite,
  type Float32Slots,
  type SlotDimensions,
} from './slots.js';

/**
 * The name of the int8 storage layout that `quantizeInt8` writes and `dequantizeInt8` and
 * `documentMatrixFromInt8` read. A different quantization would be a new layout with a new name.
 */
export const INT8_LAYOUT = 'int8';

/**
 * Slots in int8 storage, layout `"int8"`. Per vector, in float32: `scale = max|x| / 127` (1 for
 * an all-zero vector) and `q = round_half_even(x / scale)`.
 *
 * - `routing`: Int8Array `[rows, slots, routing_dim]`. Direction only; the scale is dropped,
 *   because routing is compared by cosine.
 * - `value`: Int8Array `[rows, slots, value_dim]`.
 * - `value_scale`: Float32Array `[rows, slots]`; a value slot reads back as
 *   `float32(value_int8 * value_scale)`.
 *
 * The array names are those of the stored arrays (library index shards, IMX tensors).
 */
export interface Int8Slots {
  readonly layout: typeof INT8_LAYOUT;
  routing: Int8Array;
  value: Int8Array;
  value_scale: Float32Array;
}

/** numpy.rint for |x| <= 127.5: round half to even. */
function rint(x: number): number {
  const r = Math.round(x); // half up
  return r - x === 0.5 && (r & 1) !== 0 ? r - 1 : r;
}

/** Quantize `rows * slots` vectors of length `dim`; returns whether any number was not finite. */
function fixedPoint(x: Float32Array, dim: number, q: Int8Array, scales: Float32Array | null): boolean {
  const vectors = x.length / dim;
  for (let v = 0; v < vectors; v++) {
    const o = v * dim;
    let max = 0;
    for (let k = 0; k < dim; k++) {
      const a = Math.abs(x[o + k] ?? 0);
      if (!(a <= max)) {
        if (!Number.isFinite(a)) return false;
        max = a;
      }
    }
    // float32 arithmetic, as numpy computes it: the division is rounded once to float32.
    let scale = Math.fround(max / 127);
    if (scale === 0) scale = 1;
    for (let k = 0; k < dim; k++) q[o + k] = rint(Math.fround((x[o + k] ?? 0) / scale));
    if (scales) scales[v] = scale;
  }
  return true;
}

/**
 * Float32 slots to int8 storage (layout `"int8"`), byte for byte what the library's
 * `Index(storage="int8")` stores and what IMX feeds carry. Throws a RangeError naming the first
 * non-finite number.
 */
export function quantizeInt8(slots: Float32Slots, dimensions: SlotDimensions): Int8Slots {
  const dims = checkDimensions(dimensions);
  checkSlotsObject(slots);
  const rows = pairRows(slots.routing, slots.value, 'Float32Array', dims, '');
  const routing = new Int8Array(slots.routing.length);
  const value = new Int8Array(slots.value.length);
  const value_scale = new Float32Array(rows * dims.slots);
  if (!fixedPoint(slots.routing, dims.routing_dim, routing, null)) {
    throwNonFinite(slots.routing, 'routing', dims.slots, dims.routing_dim);
  }
  if (!fixedPoint(slots.value, dims.value_dim, value, value_scale)) {
    throwNonFinite(slots.value, 'value', dims.slots, dims.value_dim);
  }
  return { layout: INT8_LAYOUT, routing, value, value_scale };
}

/** @internal Check int8 storage against `dimensions`; returns the number of rows. */
export function checkInt8(stored: Int8Slots, dims: Readonly<SlotDimensions>): number {
  if (typeof stored !== 'object' || (stored as unknown) === null) {
    throw new TypeError(`int8 storage must be { layout, routing, value, value_scale }, got ${describe(stored)}`);
  }
  if ((stored.layout as unknown) !== INT8_LAYOUT) {
    throw new RangeError(
      `int8 storage has layout ${describe(stored.layout)}; this SDK reads layout ${JSON.stringify(INT8_LAYOUT)}`,
    );
  }
  const rows = pairRows(stored.routing, stored.value, 'Int8Array', dims, '');
  const scaleRows = rowsOf(stored.value_scale, 'Float32Array', 'value_scale', dims.slots, `[${dims.slots}]`);
  if (scaleRows !== rows) throw new RangeError(`value has ${rows} rows but value_scale has ${scaleRows}`);
  const scales = stored.value_scale;
  for (let i = 0; i < scales.length; i++) {
    const s = scales[i] ?? 0;
    if (!(s > 0 && s < Infinity)) {
      throw new RangeError(
        `value_scale[row ${Math.floor(i / dims.slots)}, slot ${i % dims.slots}] is ${s}; scales are finite and positive`,
      );
    }
  }
  return rows;
}

/**
 * int8 storage (layout `"int8"`) read back as the library reads it: routing as the int8 numbers
 * (direction only, not unit length), value as `float32(value_int8 * value_scale)`.
 */
export function dequantizeInt8(stored: Int8Slots, dimensions: SlotDimensions): Float32Slots {
  const dims = checkDimensions(dimensions);
  checkInt8(stored, dims);
  const routing = Float32Array.from(stored.routing);
  const value = new Float32Array(stored.value.length);
  const q = stored.value;
  const scales = stored.value_scale;
  const dim = dims.value_dim;
  for (let v = 0; v < scales.length; v++) {
    const s = scales[v] ?? 0;
    const o = v * dim;
    // The product of an int8 and a float32 is exact in float64; storing rounds it once, as float32 does.
    for (let k = 0; k < dim; k++) value[o + k] = (q[o + k] ?? 0) * s;
  }
  return { routing, value };
}
