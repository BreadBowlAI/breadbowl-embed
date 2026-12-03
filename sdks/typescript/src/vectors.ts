// Precomputed vectors: query vectors for `search` and chunk vectors for `upsert`, computed with
// the open-source `breadbowl-embed` library in the index's representation.
import { TensorEncodeError } from './errors.js';
import { DecodedTensor, decodeTensor, encodeTensor, type EncodeTensorOptions } from './tensor.js';
import type { PrecomputedChunk, QueryVectors, Tensor } from './types.js';

const REPRESENTATION_ID = /^sha256:[0-9a-f]{64}$/;

/**
 * Slot vectors, `[slots, dim]`: a contract tensor (sent as is), a decoded tensor, rows (arrays
 * or typed arrays, one per slot), or a flat array with its shape.
 */
export type SlotMatrix =
  | Tensor
  | DecodedTensor
  | readonly ArrayLike<number>[]
  | { readonly data: ArrayLike<number>; readonly shape: readonly [number, number] };

/** How slot vectors are encoded: float16 base64 by default, what an index stores. */
export type VectorEncodingOptions = Pick<EncodeTensorOptions, 'dtype' | 'encoding'>;

function isTensor(value: SlotMatrix): value is Tensor {
  return (
    !(value instanceof DecodedTensor) &&
    !Array.isArray(value) &&
    typeof (value as { encoding?: unknown }).encoding === 'string'
  );
}

function slotTensor(name: string, value: SlotMatrix, options: VectorEncodingOptions): Tensor {
  let tensor: Tensor;
  if (isTensor(value)) tensor = value;
  else if (value instanceof DecodedTensor || Array.isArray(value)) {
    tensor = encodeTensor(value as DecodedTensor | readonly ArrayLike<number>[], { axes: ['slot', 'dim'], ...options });
  } else {
    const { data, shape } = value as { data: ArrayLike<number>; shape: readonly [number, number] };
    tensor = encodeTensor(data, { shape, axes: ['slot', 'dim'], ...options });
  }
  if (tensor.shape.length !== 2) {
    throw new TensorEncodeError(`${name} must be a [slots, dim] matrix, got shape ${JSON.stringify(tensor.shape)}`);
  }
  return tensor;
}

function slotPair(
  routing: SlotMatrix,
  value: SlotMatrix,
  options: VectorEncodingOptions,
): { routing: Tensor; value: Tensor } {
  const r = slotTensor('routing', routing, options);
  const v = slotTensor('value', value, options);
  if (r.shape[0] !== v.shape[0]) {
    throw new TensorEncodeError(`routing has ${r.shape[0]} slots but value has ${v.shape[0]}`);
  }
  return { routing: r, value: v };
}

function checkRepresentationId(id: string): string {
  if (typeof id !== 'string' || !REPRESENTATION_ID.test(id)) {
    throw new TypeError(`representation_id must look like sha256:<64 hex digits>, got ${JSON.stringify(id)}`);
  }
  return id;
}

/**
 * Query vectors for `search`, so the query text never leaves your machine and no encoding is
 * billed. `representation_id` must equal the index's (`index.representation.id`).
 *
 * ```ts
 * await client.search('docs', {
 *   query: queryVectors({ routing, value, representation_id: index.representation.id }),
 * });
 * ```
 */
export function queryVectors(
  input: { routing: SlotMatrix; value: SlotMatrix; representation_id: string },
  options: VectorEncodingOptions = {},
): QueryVectors {
  return { ...slotPair(input.routing, input.value, options), representation_id: checkRepresentationId(input.representation_id) };
}

/**
 * One precomputed chunk for `upsert` (send the request's `representation_id` with it).
 * `char_start`/`char_end` are code-point offsets into the document's `text`, when you send it.
 */
export function precomputedChunk(
  input: {
    routing: SlotMatrix;
    value: SlotMatrix;
    char_start?: number | undefined;
    char_end?: number | undefined;
    token_count?: number | undefined;
  },
  options: VectorEncodingOptions = {},
): PrecomputedChunk {
  const chunk: PrecomputedChunk = slotPair(input.routing, input.value, options);
  for (const key of ['char_start', 'char_end', 'token_count'] as const) {
    const v = input[key];
    if (v === undefined) continue;
    if (!Number.isInteger(v) || v < 0) throw new TypeError(`${key} must be a non-negative integer, got ${String(v)}`);
    chunk[key] = v;
  }
  if (chunk.char_start !== undefined && chunk.char_end !== undefined && chunk.char_end < chunk.char_start) {
    throw new RangeError(`char_end (${chunk.char_end}) is before char_start (${chunk.char_start})`);
  }
  return chunk;
}

/** Decode both slot tensors of an encode result, search result or stored chunk. */
export function decodeSlots(vectors: { routing?: Tensor | undefined; value?: Tensor | undefined }): {
  routing: DecodedTensor | null;
  value: DecodedTensor | null;
} {
  return {
    routing: vectors.routing ? decodeTensor(vectors.routing) : null,
    value: vectors.value ? decodeTensor(vectors.value) : null,
  };
}
