// Contract tensors <-> typed arrays. Decoded values are Float32Array (float16 widens exactly).
// float16 uses the native Float16Array when the runtime has one and is little-endian, and a
// hand-written IEEE 754 binary16 codec otherwise; both give identical results.
import { TensorDecodeError, TensorEncodeError } from './errors.js';
import type { Tensor, TensorAxis, TensorDtype, EncodingFormat } from './types.js';

const ITEMSIZE: Record<TensorDtype, number> = { float16: 2, float32: 4 };
const AXES: readonly TensorAxis[] = ['slot', 'dim', 'head', 'token', 'query_slot', 'document_slot'];
/** The largest finite float16 is 65504; anything from 65520 up rounds to infinity. */
const FLOAT16_OVERFLOW = 65520;

export type Nested = number | Nested[];

// ------------------------------------------------------------------ float16 scalar codec

/** Decode one IEEE 754 binary16 value from its 16 bits. */
export function float16BitsToNumber(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * fraction * 2 ** -24; // zero and subnormals
  if (exponent === 0x1f) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/** Round a number to the nearest binary16 value and return its 16 bits (round half to even). */
export function numberToFloat16Bits(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
  const abs = Math.abs(value);
  if (abs === Number.POSITIVE_INFINITY) return sign | 0x7c00;
  if (abs <= 2 ** -25) return sign; // rounds to zero (the tie at 2^-25 goes to the even zero)
  if (abs < 2 ** -14) {
    // subnormal: value = fraction · 2^-24
    const fraction = roundHalfEven(abs / 2 ** -24);
    return sign | fraction; // fraction 1024 carries into the smallest normal correctly
  }
  let exponent = Math.floor(Math.log2(abs));
  if (abs / 2 ** exponent >= 2) exponent += 1; // guard log2 rounding
  if (abs / 2 ** exponent < 1) exponent -= 1;
  let fraction = roundHalfEven((abs / 2 ** exponent - 1) * 1024);
  if (fraction === 1024) {
    fraction = 0;
    exponent += 1;
  }
  if (exponent > 15) return sign | 0x7c00; // overflow to infinity
  return sign | ((exponent + 15) << 10) | fraction;
}

function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Round to the nearest value representable in `dtype`. */
export function roundToDtype(value: number, dtype: TensorDtype): number {
  return dtype === 'float16' ? float16BitsToNumber(numberToFloat16Bits(value)) : Math.fround(value);
}

// ------------------------------------------------------------------ array codecs

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

interface Float16ArrayLike {
  readonly length: number;
  readonly buffer: ArrayBufferLike;
  [index: number]: number;
}
type Float16ArrayCtor = new (bufferOrLength: ArrayBufferLike | number, byteOffset?: number, length?: number) => Float16ArrayLike;

let useNativeFloat16 = true;

function nativeFloat16(): Float16ArrayCtor | null {
  if (!useNativeFloat16 || !LITTLE_ENDIAN) return null;
  const ctor = (globalThis as { Float16Array?: unknown }).Float16Array;
  return typeof ctor === 'function' ? (ctor as Float16ArrayCtor) : null;
}

/** @internal Tests switch the native Float16Array path off to compare it with the fallback. */
export function _setNativeFloat16(enabled: boolean): void {
  useNativeFloat16 = enabled;
}

/** @internal Whether float16 currently goes through the runtime's Float16Array. */
export function _usesNativeFloat16(): boolean {
  return nativeFloat16() !== null;
}

let float16Table: Float32Array | null = null;

/** All 65 536 float16 values as float32, built on first use (256 KiB). */
function float16Lookup(): Float32Array {
  if (!float16Table) {
    float16Table = new Float32Array(0x10000);
    for (let bits = 0; bits < 0x10000; bits++) float16Table[bits] = float16BitsToNumber(bits);
  }
  return float16Table;
}

/** Decode `size` little-endian float16 values starting at byte 0 of `bytes`. */
function decodeFloat16(bytes: Uint8Array, size: number): Float32Array {
  const F16 = nativeFloat16();
  if (F16 && bytes.byteOffset % 2 === 0) {
    const halves = new F16(bytes.buffer, bytes.byteOffset, size);
    const out = new Float32Array(size);
    for (let i = 0; i < size; i++) out[i] = halves[i] ?? 0;
    return out;
  }
  const table = float16Lookup();
  const out = new Float32Array(size);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < size; i++) out[i] = table[view.getUint16(i * 2, true)] ?? Number.NaN;
  return out;
}

/** Encode values (already checked to be finite and in range) as little-endian float16 bytes. */
function encodeFloat16(values: ArrayLike<number>): Uint8Array {
  const size = values.length;
  const F16 = nativeFloat16();
  if (F16) {
    const halves = new F16(size);
    for (let i = 0; i < size; i++) halves[i] = values[i] ?? 0;
    return new Uint8Array(halves.buffer, 0, size * 2);
  }
  const bytes = new Uint8Array(size * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < size; i++) view.setUint16(i * 2, numberToFloat16Bits(values[i] ?? 0), true);
  return bytes;
}

function decodeFloat32(bytes: Uint8Array, size: number): Float32Array {
  if (LITTLE_ENDIAN && bytes.byteOffset % 4 === 0) return new Float32Array(bytes.buffer, bytes.byteOffset, size).slice();
  const out = new Float32Array(size);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < size; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

function encodeFloat32(values: ArrayLike<number>): Uint8Array {
  const size = values.length;
  const bytes = new Uint8Array(size * 4);
  if (LITTLE_ENDIAN) {
    new Float32Array(bytes.buffer).set(values);
    return bytes;
  }
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < size; i++) view.setFloat32(i * 4, values[i] ?? 0, true);
  return bytes;
}

// ------------------------------------------------------------------ base64

const B64 = /^[A-Za-z0-9+/]*={0,2}$/;

/** Strict RFC 4648 base64 to bytes, without Node's Buffer (works in browsers, Deno, Bun). */
export function base64ToBytes(data: string): Uint8Array {
  if (data.length % 4 !== 0 || !B64.test(data)) {
    throw new TensorDecodeError('tensor data is not valid padded base64');
  }
  let binary: string;
  try {
    binary = atob(data);
  } catch (err) {
    throw new TensorDecodeError('tensor data is not valid base64', { cause: err });
  }
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

// ------------------------------------------------------------------ shapes

/** An array or a typed array (not a DataView). */
function isArrayish(x: unknown): x is ArrayLike<unknown> {
  return Array.isArray(x) || (ArrayBuffer.isView(x) && !(x instanceof DataView));
}

function product(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

function flattenChecked(data: unknown, shape: readonly number[], out: number[], path: string, ErrorClass: typeof TensorDecodeError): void {
  if (shape.length === 0) {
    if (typeof data !== 'number' || !Number.isFinite(data)) {
      throw new ErrorClass(`${path} must be a finite number`);
    }
    out.push(data);
    return;
  }
  if (!isArrayish(data)) throw new ErrorClass(`${path} must be an array of length ${shape[0]}`);
  if (data.length !== shape[0]) {
    throw new ErrorClass(`${path} has length ${data.length}, shape says ${shape[0]}`);
  }
  const rest = shape.slice(1);
  for (let i = 0; i < data.length; i++) flattenChecked(data[i], rest, out, `${path}[${i}]`, ErrorClass);
}

/** The shape of nested arrays, from the first element at each depth. */
function inferShape(values: unknown): number[] {
  const shape: number[] = [];
  let cur: unknown = values;
  while (isArrayish(cur)) {
    shape.push(cur.length);
    cur = cur[0];
  }
  return shape;
}

/** Default axis names by rank: [dim], [slot, dim], [head, slot, token]. */
export function defaultAxes(ndim: number): TensorAxis[] {
  if (ndim === 1) return ['dim'];
  if (ndim === 2) return ['slot', 'dim'];
  if (ndim === 3) return ['head', 'slot', 'token'];
  throw new TensorEncodeError(`tensors have 1 to 3 dimensions, got ${ndim}`);
}

// ------------------------------------------------------------------ decoded tensors

/** A decoded tensor: `data` in row-major order with its `shape` and named `axes`. */
export class DecodedTensor {
  constructor(
    readonly data: Float32Array,
    readonly shape: readonly number[],
    readonly axes: readonly TensorAxis[],
    readonly dtype: TensorDtype,
  ) {
    if (product(shape) !== data.length) {
      throw new RangeError(`${data.length} values do not fill shape ${JSON.stringify(shape)}`);
    }
    if (axes.length !== shape.length) {
      throw new RangeError(`axes ${JSON.stringify(axes)} do not match shape ${JSON.stringify(shape)}`);
    }
  }

  get size(): number {
    return this.data.length;
  }

  get ndim(): number {
    return this.shape.length;
  }

  /** Position of a named axis, e.g. `attention.axis('token') === 2`. */
  axis(name: TensorAxis): number {
    const i = this.axes.indexOf(name);
    if (i < 0) throw new RangeError(`tensor has no axis ${name}; axes are ${this.axes.join(', ')}`);
    return i;
  }

  /** Flat offset of an index prefix (missing trailing indices are 0; negative indices count from the end). */
  offset(...index: number[]): number {
    if (index.length > this.shape.length) throw new RangeError('too many indices');
    let offset = 0;
    for (let k = 0; k < this.shape.length; k++) {
      const dim = this.shape[k] ?? 0;
      let i = index[k] ?? 0;
      if (i < 0) i += dim;
      if (!Number.isInteger(i) || i < 0 || (i >= dim && k < index.length)) {
        throw new RangeError(`index ${index[k] ?? 0} out of range for axis ${k} (${this.axes[k] ?? '?'}) of size ${dim}`);
      }
      offset = offset * dim + i;
    }
    return offset;
  }

  /** One value: `t.get(slot, dim)`. */
  get(...index: number[]): number {
    if (index.length !== this.shape.length) {
      throw new RangeError(`get() needs ${this.shape.length} indices, got ${index.length}`);
    }
    return this.data[this.offset(...index)] ?? Number.NaN;
  }

  /** A view (no copy) of the values under an index prefix: `attention.slice(head, slot)` is that row. */
  slice(...prefix: number[]): Float32Array {
    const size = product(this.shape.slice(prefix.length));
    const start = this.offset(...prefix);
    return this.data.subarray(start, start + size);
  }

  /** Views over the first axis: for a `[slot, dim]` tensor, one Float32Array per slot. */
  rows(): Float32Array[] {
    const n = this.shape[0] ?? 0;
    return Array.from({ length: n }, (_, i) => this.slice(i));
  }

  /** Nested arrays matching `shape`. */
  toNested(): Nested[] {
    const build = (offset: number, dims: readonly number[]): Nested[] => {
      const [first = 0, ...rest] = dims;
      if (rest.length === 0) return Array.from(this.data.subarray(offset, offset + first));
      const step = product(rest);
      return Array.from({ length: first }, (_, i) => build(offset + i * step, rest));
    };
    return build(0, this.shape);
  }

  /** This tensor in contract form (float16 base64 unless told otherwise). */
  toTensor(options: Omit<EncodeTensorOptions, 'shape'> = {}): Tensor {
    return encodeTensor(this.data, { shape: this.shape, axes: options.axes ?? this.axes, ...pickEncoding(options) });
  }
}

function pickEncoding(options: { dtype?: TensorDtype | undefined; encoding?: EncodingFormat | undefined }): {
  dtype?: TensorDtype;
  encoding?: EncodingFormat;
} {
  const out: { dtype?: TensorDtype; encoding?: EncodingFormat } = {};
  if (options.dtype !== undefined) out.dtype = options.dtype;
  if (options.encoding !== undefined) out.encoding = options.encoding;
  return out;
}

function checkDtype(dtype: unknown, ErrorClass: typeof TensorDecodeError): TensorDtype {
  if (dtype !== 'float16' && dtype !== 'float32') throw new ErrorClass(`unsupported dtype ${String(dtype)}`);
  return dtype;
}

function checkEncoding(encoding: unknown, ErrorClass: typeof TensorDecodeError): EncodingFormat {
  if (encoding !== 'base64' && encoding !== 'float') throw new ErrorClass(`unsupported encoding ${String(encoding)}`);
  return encoding;
}

/** Check a tensor's header (it comes from JSON, so check it as unknown). */
function checkHeader(value: unknown): asserts value is Tensor {
  if (value === null || typeof value !== 'object') throw new TensorDecodeError('a tensor must be an object');
  const t = value as { dtype?: unknown; shape?: unknown; axes?: unknown };
  checkDtype(t.dtype, TensorDecodeError);
  if (!Array.isArray(t.shape) || t.shape.length === 0 || t.shape.some((d) => !Number.isInteger(d) || (d as number) < 0)) {
    throw new TensorDecodeError(`invalid shape ${JSON.stringify(t.shape)}`);
  }
  if (!Array.isArray(t.axes) || t.axes.length !== t.shape.length) {
    throw new TensorDecodeError(`axes ${JSON.stringify(t.axes)} do not match shape ${JSON.stringify(t.shape)}`);
  }
}

/** Decode a contract tensor (base64 float16/float32, or nested floats) to a Float32Array. */
export function decodeTensor(tensor: Tensor): DecodedTensor {
  checkHeader(tensor);
  const size = product(tensor.shape);
  let out: Float32Array;
  if (tensor.encoding === 'base64') {
    const byteOrder = (tensor as { byte_order?: unknown }).byte_order;
    if (byteOrder !== undefined && byteOrder !== 'little') {
      throw new TensorDecodeError(`unsupported byte_order ${JSON.stringify(byteOrder)}`);
    }
    if (typeof tensor.data !== 'string') throw new TensorDecodeError('base64 tensor data must be a string');
    const bytes = base64ToBytes(tensor.data);
    const need = size * ITEMSIZE[tensor.dtype];
    if (bytes.length !== need) {
      throw new TensorDecodeError(
        `tensor data has ${bytes.length} bytes; shape ${JSON.stringify(tensor.shape)} of ${tensor.dtype} needs ${need}`,
      );
    }
    out = tensor.dtype === 'float16' ? decodeFloat16(bytes, size) : decodeFloat32(bytes, size);
  } else if ((tensor.encoding as string) === 'float') {
    const flat: number[] = [];
    flattenChecked(tensor.data, tensor.shape, flat, 'data', TensorDecodeError);
    // Round to dtype so both encodings decode to the same values.
    out = new Float32Array(size);
    for (let i = 0; i < size; i++) out[i] = roundToDtype(flat[i] ?? 0, tensor.dtype);
  } else {
    throw new TensorDecodeError(`unsupported encoding ${String((tensor as { encoding: unknown }).encoding)}`);
  }
  return new DecodedTensor(out, [...tensor.shape], [...tensor.axes], tensor.dtype);
}

// ------------------------------------------------------------------ encoding

/**
 * Values for `encodeTensor`: a flat array or typed array (with `shape`), nested arrays (rows may
 * be typed arrays, as `DecodedTensor.rows()` gives), or a decoded tensor.
 */
export type TensorValues =
  | ArrayLike<number>
  | readonly ArrayLike<number>[]
  | readonly (readonly ArrayLike<number>[])[]
  | DecodedTensor;

export interface EncodeTensorOptions {
  /** Required for a flat array of more than one dimension; inferred from nested arrays. */
  shape?: readonly number[] | undefined;
  /** Default by rank: `[dim]`, `[slot, dim]`, `[head, slot, token]`. */
  axes?: readonly TensorAxis[] | undefined;
  /** Default `float16`, what an index stores. */
  dtype?: TensorDtype | undefined;
  /** Default `base64` (compact). `float` sends nested JSON numbers. */
  encoding?: EncodingFormat | undefined;
}

function isNested(values: TensorValues): values is readonly ArrayLike<number>[] {
  return Array.isArray(values) && values.length > 0 && isArrayish(values[0]);
}

/**
 * Build a contract tensor, float16 base64 by default: `encodeTensor(rows)` for a `number[][]`
 * of `[slot, dim]`, or `encodeTensor(float32Array, { shape: [16, 256] })`. Values are rounded to
 * `dtype` (round half to even); non-finite values and values out of the dtype's range throw
 * `TensorEncodeError`.
 */
export function encodeTensor<D extends TensorDtype = 'float16'>(
  values: TensorValues,
  options: EncodeTensorOptions & { dtype?: D | undefined } = {},
): Tensor & { dtype: D } {
  const dtype = checkDtype(options.dtype ?? 'float16', TensorEncodeError);
  const encoding = checkEncoding(options.encoding ?? 'base64', TensorEncodeError);
  let flat: ArrayLike<number>;
  let shape: number[];
  let axes: readonly TensorAxis[] | undefined = options.axes;
  if (values instanceof DecodedTensor) {
    flat = values.data;
    shape = [...values.shape];
    axes ??= values.axes;
    if (options.shape && JSON.stringify([...options.shape]) !== JSON.stringify(shape)) {
      throw new TensorEncodeError(`shape ${JSON.stringify(options.shape)} does not match the tensor's ${JSON.stringify(shape)}`);
    }
  } else if (isNested(values)) {
    shape = inferShape(values);
    if (options.shape && JSON.stringify([...options.shape]) !== JSON.stringify(shape)) {
      throw new TensorEncodeError(`shape ${JSON.stringify(options.shape)} does not match the nested arrays' ${JSON.stringify(shape)}`);
    }
    const out: number[] = [];
    flattenChecked(values, shape, out, 'values', TensorEncodeError);
    flat = out;
  } else {
    flat = values as ArrayLike<number>;
    shape = options.shape ? [...options.shape] : [flat.length];
  }
  if (shape.length < 1 || shape.length > 3 || shape.some((d) => !Number.isInteger(d) || d < 0)) {
    throw new TensorEncodeError(`invalid shape ${JSON.stringify(shape)}: 1 to 3 non-negative integers`);
  }
  const size = product(shape);
  if (flat.length !== size) throw new TensorEncodeError(`${flat.length} values do not fill shape ${JSON.stringify(shape)}`);
  axes ??= defaultAxes(shape.length);
  if (axes.length !== shape.length || axes.some((a) => !AXES.includes(a))) {
    throw new TensorEncodeError(`axes ${JSON.stringify(axes)} do not match shape ${JSON.stringify(shape)}`);
  }
  const limit = dtype === 'float16' ? FLOAT16_OVERFLOW : Infinity;
  for (let i = 0; i < size; i++) {
    const v = flat[i];
    if (typeof v !== 'number' || !Number.isFinite(v) || Math.abs(v) >= limit || !Number.isFinite(Math.fround(v))) {
      throw new TensorEncodeError(`value ${String(v)} at flat position ${i} cannot be encoded as finite ${dtype}`);
    }
  }
  if (encoding === 'float') {
    const rounded = new Float32Array(size);
    for (let i = 0; i < size; i++) rounded[i] = roundToDtype(flat[i] ?? 0, dtype);
    const data = new DecodedTensor(rounded, shape, axes, dtype).toNested() as number[];
    return { encoding: 'float', dtype, shape, axes: [...axes], data } as Tensor & { dtype: D };
  }
  const bytes = dtype === 'float16' ? encodeFloat16(flat) : encodeFloat32(flat);
  return { encoding: 'base64', dtype, shape, axes: [...axes], byte_order: 'little', data: bytesToBase64(bytes) } as Tensor & { dtype: D };
}

/** `product(shape)`: the number of values a tensor holds. */
export function tensorSize(tensor: { readonly shape: readonly number[] }): number {
  return product(tensor.shape);
}
