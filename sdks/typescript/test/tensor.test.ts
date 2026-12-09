import { afterEach, describe, expect, it } from 'vitest';
import {
  DecodedTensor,
  TensorDecodeError,
  TensorEncodeError,
  base64ToBytes,
  bytesToBase64,
  decodeSlots,
  decodeTensor,
  defaultAxes,
  encodeTensor,
  float16BitsToNumber,
  numberToFloat16Bits,
  precomputedChunk,
  queryVectors,
  roundToDtype,
  tensorSize,
  type Tensor,
} from '../src/index.js';
import { _setNativeFloat16, _usesNativeFloat16 } from '../src/tensor.js';
import { example, expanded } from './helpers.js';
import { REPRESENTATION_ID } from './samples.js';

function f16(bits: number[]): string {
  const bytes = new Uint8Array(bits.length * 2);
  const view = new DataView(bytes.buffer);
  bits.forEach((b, i) => {
    view.setUint16(i * 2, b, true);
  });
  return Buffer.from(bytes).toString('base64');
}

function f32(values: number[]): string {
  return Buffer.from(new Float32Array(values).buffer).toString('base64');
}

const ALL_BITS = Array.from({ length: 0x10000 }, (_, i) => i);
const HAS_NATIVE = typeof (globalThis as { Float16Array?: unknown }).Float16Array === 'function';

// Both float16 paths: the runtime's Float16Array (Node 24 has it) and the hand-written codec.
const PATHS = [
  ['native Float16Array', true],
  ['portable codec', false],
] as const;

afterEach(() => {
  _setNativeFloat16(true);
});

describe('float16 scalar codec', () => {
  it('decodes known bit patterns', () => {
    expect(float16BitsToNumber(0x3c00)).toBe(1);
    expect(float16BitsToNumber(0xc000)).toBe(-2);
    expect(float16BitsToNumber(0x7bff)).toBe(65504);
    expect(float16BitsToNumber(0x0400)).toBe(2 ** -14); // smallest normal
    expect(float16BitsToNumber(0x03ff)).toBe(1023 * 2 ** -24); // largest subnormal
    expect(float16BitsToNumber(0x0001)).toBe(2 ** -24); // smallest subnormal
    expect(Object.is(float16BitsToNumber(0x8000), -0)).toBe(true);
    expect(float16BitsToNumber(0x7c00)).toBe(Infinity);
    expect(float16BitsToNumber(0xfc00)).toBe(-Infinity);
    expect(float16BitsToNumber(0x7e00)).toBeNaN();
    expect(float16BitsToNumber(0xfe01)).toBeNaN();
  });

  it('round-trips all 65 536 bit patterns (NaNs to the canonical NaN)', () => {
    for (const bits of ALL_BITS) {
      const v = float16BitsToNumber(bits);
      if (Number.isNaN(v)) expect(numberToFloat16Bits(v)).toBe(0x7e00);
      else expect(numberToFloat16Bits(v)).toBe(bits);
    }
  });

  it('agrees with Math.f16round when the runtime has it', () => {
    const f16round = (Math as { f16round?: (x: number) => number }).f16round;
    if (!f16round) return;
    const samples = [0.1, 0.71, 1 / 3, 65519.99, 65520, 2 ** -25, 2 ** -25 * 1.0001, 2 ** -24 * 1.5, 2 ** -24 * 2.5, 1e-9, 12345.678, -0.333];
    for (let i = 0; i < 2000; i++) samples.push((Math.random() - 0.5) * 2 ** (Math.random() * 40 - 25));
    for (const x of samples) expect(roundToDtype(x, 'float16'), String(x)).toBe(f16round(x));
  });

  it('rounds half to even, including subnormals and the overflow boundary', () => {
    expect(float16BitsToNumber(numberToFloat16Bits(0.71))).toBe(0.7099609375);
    expect(numberToFloat16Bits(1 + 2 ** -11)).toBe(0x3c00); // tie → even
    expect(numberToFloat16Bits(1 + 3 * 2 ** -11)).toBe(0x3c02); // tie → even (up)
    expect(numberToFloat16Bits(2 ** -25)).toBe(0); // tie between 0 and the smallest subnormal → 0
    expect(numberToFloat16Bits(2 ** -25 * 1.000001)).toBe(1);
    expect(numberToFloat16Bits(3 * 2 ** -25)).toBe(2); // 1.5 subnormal steps → even
    expect(numberToFloat16Bits(2 ** -14 - 2 ** -25)).toBe(0x0400); // rounds up into the normals
    expect(numberToFloat16Bits(65504)).toBe(0x7bff);
    expect(numberToFloat16Bits(65519.99)).toBe(0x7bff);
    expect(numberToFloat16Bits(65520)).toBe(0x7c00); // the tie rounds to infinity
    expect(numberToFloat16Bits(-70000)).toBe(0xfc00);
    expect(numberToFloat16Bits(-0)).toBe(0x8000);
    expect(numberToFloat16Bits(-(2 ** -26))).toBe(0x8000);
  });

  it('roundToDtype', () => {
    expect(roundToDtype(0.1, 'float32')).toBe(Math.fround(0.1));
    expect(roundToDtype(0.1, 'float16')).toBe(0.0999755859375);
  });
});

describe.each(PATHS)('float16 arrays (%s)', (_name, native) => {
  const run = native && !HAS_NATIVE ? it.skip : it;

  run('decodes every bit pattern like the scalar codec', () => {
    _setNativeFloat16(native);
    expect(_usesNativeFloat16()).toBe(native);
    const t = decodeTensor({ encoding: 'base64', dtype: 'float16', shape: [0x10000], axes: ['dim'], byte_order: 'little', data: f16(ALL_BITS) });
    for (const bits of ALL_BITS) {
      const expected = float16BitsToNumber(bits);
      const got = t.data[bits]!;
      if (Number.isNaN(expected)) expect(got).toBeNaN();
      else expect(Object.is(got, expected), `0x${bits.toString(16)}`).toBe(true);
    }
  });

  run('encodes to the same bytes as the scalar codec', () => {
    _setNativeFloat16(native);
    const values = ALL_BITS.map(float16BitsToNumber).filter((v) => Number.isFinite(v));
    const odd = [0.1, 0.71, 1 / 3, 65519.99, 2 ** -25, 3 * 2 ** -25, 2 ** -14 - 2 ** -25, -1e-9];
    const all = [...values, ...odd];
    expect(encodeTensor(all).data).toBe(f16(all.map(numberToFloat16Bits)));
  });

  run('round-trips through base64 exactly, signed zero included', () => {
    _setNativeFloat16(native);
    const values = new Float32Array([0, -0, 1, -2.5, 65504, -65504, 2 ** -24, 2 ** -14, 0.333251953125]);
    const back = decodeTensor(encodeTensor(values)).data;
    for (let i = 0; i < values.length; i++) expect(Object.is(back[i], values[i]), String(values[i])).toBe(true);
  });
});

describe('float32 and layout', () => {
  it('base64 float32, row-major, indexing helpers', () => {
    const t = decodeTensor({ encoding: 'base64', dtype: 'float32', shape: [2, 3], axes: ['slot', 'dim'], byte_order: 'little', data: f32([1, 2, 3, 4, 5, 0.1]) });
    expect(t).toBeInstanceOf(DecodedTensor);
    expect(t.toNested()).toEqual([
      [1, 2, 3],
      [4, 5, Math.fround(0.1)],
    ]);
    expect(t.get(1, 2)).toBe(Math.fround(0.1));
    expect(t.get(-1, 0)).toBe(4);
    expect(Array.from(t.slice(1))).toEqual([4, 5, Math.fround(0.1)]);
    expect(t.rows().map((r) => Array.from(r))).toEqual([
      [1, 2, 3],
      [4, 5, Math.fround(0.1)],
    ]);
    expect(t.axis('dim')).toBe(1);
    expect([t.size, t.ndim, t.dtype]).toEqual([6, 2, 'float32']);
    expect(() => t.axis('head')).toThrow(RangeError);
    expect(() => t.get(2, 0)).toThrow(RangeError);
    expect(() => t.get(0)).toThrow(RangeError);
    expect(t.slice(1).buffer).toBe(t.data.buffer); // a view, not a copy
  });

  it('3-D float tensors', () => {
    const data = [
      [
        [0.5, 0.25],
        [0.125, 0.125],
      ],
    ];
    const t = decodeTensor({ encoding: 'float', dtype: 'float32', shape: [1, 2, 2], axes: ['head', 'slot', 'token'], data });
    expect(t.toNested()).toEqual(data);
    expect(Array.from(t.slice(0, 1))).toEqual([0.125, 0.125]);
  });

  it('float encoding is rounded to dtype, so both encodings decode alike', () => {
    const asFloat = decodeTensor({ encoding: 'float', dtype: 'float16', shape: [1], axes: ['dim'], data: [0.71] });
    const asB64 = decodeTensor({ encoding: 'base64', dtype: 'float16', shape: [1], axes: ['dim'], byte_order: 'little', data: f16([numberToFloat16Bits(0.71)]) });
    expect(asFloat.data[0]).toBe(asB64.data[0]);
  });

  it('zero-sized axes', () => {
    const t = decodeTensor({ encoding: 'base64', dtype: 'float16', shape: [16, 0], axes: ['slot', 'token'], byte_order: 'little', data: '' });
    expect(t.toNested()).toEqual(Array.from({ length: 16 }, () => []));
    expect(tensorSize(t)).toBe(0);
  });

  it('base64 helpers are strict and Buffer-free', () => {
    const bytes = new Uint8Array(70_000).map((_, i) => (i * 31) % 256);
    const b64 = bytesToBase64(bytes);
    expect(b64).toBe(Buffer.from(bytes).toString('base64'));
    expect(base64ToBytes(b64)).toEqual(bytes);
    expect(() => base64ToBytes('AAA')).toThrow(TensorDecodeError);
    expect(() => base64ToBytes('A A=')).toThrow(TensorDecodeError);
  });
});

describe('encodeTensor', () => {
  it('defaults to float16 base64 with axes by rank', () => {
    const t = encodeTensor([
      [1, 0],
      [0, 1],
    ]);
    expect(t).toEqual({ encoding: 'base64', dtype: 'float16', shape: [2, 2], axes: ['slot', 'dim'], byte_order: 'little', data: f16([0x3c00, 0, 0, 0x3c00]) });
    expect(defaultAxes(1)).toEqual(['dim']);
    expect(defaultAxes(3)).toEqual(['head', 'slot', 'token']);
    expect(() => defaultAxes(4)).toThrow(TensorEncodeError);
  });

  it.each([
    ['float16', 'base64'],
    ['float16', 'float'],
    ['float32', 'base64'],
    ['float32', 'float'],
  ] as const)('round-trips %s %s from every input form', (dtype, encoding) => {
    const rows = [
      [1, 2.5, -3],
      [0.1, 0, 7],
    ];
    const expected = rows.flat().map((v) => roundToDtype(v, dtype));
    const forms = [
      encodeTensor(rows, { dtype, encoding }),
      encodeTensor(new Float32Array(rows.flat()), { shape: [2, 3], dtype, encoding }),
      encodeTensor(rows.flat(), { shape: [2, 3], dtype, encoding }),
      encodeTensor(
        rows.map((r) => new Float64Array(r)),
        { dtype, encoding },
      ),
      encodeTensor(decodeTensor(encodeTensor(rows, { dtype: 'float32' })), { dtype, encoding }),
    ];
    forms.forEach((t, i) => {
      expect([t.dtype, t.encoding, t.shape, t.axes], `form ${i}`).toEqual([dtype, encoding, [2, 3], ['slot', 'dim']]);
      if (t.encoding === 'base64') expect(t.byte_order).toBe('little');
      // Form 4 went through float32 first; 0.1 rounds the same either way for these dtypes.
      expect(Array.from(decodeTensor(t).data), `form ${i}`).toEqual(expected.map((v) => Math.fround(v)));
    });
  });

  it('DecodedTensor.toTensor re-encodes, keeping axes', () => {
    const t = decodeTensor({
      encoding: 'float',
      dtype: 'float32',
      shape: [1, 2, 2],
      axes: ['head', 'query_slot', 'document_slot'],
      data: [
        [
          [1, 2],
          [3, 4],
        ],
      ],
    });
    const again = t.toTensor();
    expect(again.axes).toEqual(['head', 'query_slot', 'document_slot']);
    expect(again.dtype).toBe('float16');
    expect(decodeTensor(again).toNested()).toEqual(t.toNested());
    expect(t.toTensor({ encoding: 'float', dtype: 'float32' }).data).toEqual([
      [
        [1, 2],
        [3, 4],
      ],
    ]);
  });

  const bad: [string, () => unknown, RegExp][] = [
    ['NaN', () => encodeTensor([1, Number.NaN]), /NaN at flat position 1/],
    ['Infinity', () => encodeTensor([Infinity]), /finite float16/],
    ['float16 overflow', () => encodeTensor([65520]), /finite float16/],
    ['float16 negative overflow', () => encodeTensor([-1e6]), /finite float16/],
    ['float32 overflow', () => encodeTensor([1e39], { dtype: 'float32' }), /finite float32/],
    ['ragged rows', () => encodeTensor([[1, 2], [3]]), /length 1/],
    ['shape mismatch', () => encodeTensor([1, 2, 3], { shape: [2, 2] }), /do not fill/],
    ['nested shape mismatch', () => encodeTensor([[1, 2]], { shape: [2, 1] }), /does not match/],
    ['4-D', () => encodeTensor(new Float32Array(16), { shape: [2, 2, 2, 2] }), /1 to 3/],
    ['axes', () => encodeTensor([1, 2], { axes: ['slot', 'dim'] }), /axes/],
    ['unknown axis', () => encodeTensor([1], { axes: ['row' as never] }), /axes/],
    ['dtype', () => encodeTensor([1], { dtype: 'bfloat16' as never }), /dtype/],
    ['encoding', () => encodeTensor([1], { encoding: 'hex' as never }), /encoding/],
  ];
  it.each(bad)('rejects %s', (_name, run, message) => {
    expect(run).toThrow(TensorEncodeError);
    expect(run).toThrow(message);
  });

  it('65504 and values that round down to it are allowed', () => {
    expect(Array.from(decodeTensor(encodeTensor([65504, 65519])).data)).toEqual([65504, 65504]);
  });
});

describe('decode validation', () => {
  const cases: [string, unknown, RegExp][] = [
    ['short data', { encoding: 'base64', dtype: 'float16', shape: [3], axes: ['dim'], byte_order: 'little', data: f16([1, 2]) }, /needs 6/],
    ['float32 length', { encoding: 'base64', dtype: 'float32', shape: [2], axes: ['dim'], byte_order: 'little', data: f16([1, 2]) }, /needs 8/],
    ['bad base64', { encoding: 'base64', dtype: 'float16', shape: [1], axes: ['dim'], byte_order: 'little', data: '!!!!' }, /base64/],
    ['unpadded', { encoding: 'base64', dtype: 'float16', shape: [1], axes: ['dim'], byte_order: 'little', data: 'AAA' }, /base64/],
    ['data type', { encoding: 'base64', dtype: 'float16', shape: [1], axes: ['dim'], byte_order: 'little', data: [1] }, /must be a string/],
    ['dtype', { encoding: 'base64', dtype: 'float64', shape: [1], axes: ['dim'], data: '' }, /dtype/],
    ['encoding', { encoding: 'hex', dtype: 'float16', shape: [1], axes: ['dim'], data: '' }, /encoding/],
    ['axes', { encoding: 'base64', dtype: 'float16', shape: [1, 1], axes: ['dim'], data: '' }, /axes/],
    ['shape', { encoding: 'base64', dtype: 'float16', shape: [-1], axes: ['dim'], data: '' }, /shape/],
    ['empty shape', { encoding: 'base64', dtype: 'float16', shape: [], axes: [], data: '' }, /shape/],
    ['byte order', { encoding: 'base64', dtype: 'float16', shape: [1], axes: ['dim'], byte_order: 'big', data: f16([1]) }, /byte_order/],
    ['ragged', { encoding: 'float', dtype: 'float16', shape: [2, 2], axes: ['slot', 'dim'], data: [[1, 2], [3]] }, /length 1/],
    ['too deep', { encoding: 'float', dtype: 'float16', shape: [2], axes: ['dim'], data: [[1], [2]] }, /finite number/],
    ['boolean', { encoding: 'float', dtype: 'float16', shape: [2], axes: ['dim'], data: [1, true] }, /finite number/],
    ['scalar data', { encoding: 'float', dtype: 'float32', shape: [1], axes: ['dim'], data: 3 }, /array/],
    ['not an object', null, /object/],
  ];
  it.each(cases)('%s', (_name, tensor, message) => {
    expect(() => decodeTensor(tensor as Tensor)).toThrow(TensorDecodeError);
    expect(() => decodeTensor(tensor as Tensor)).toThrow(message);
  });
});

describe('contract tensors', () => {
  it('the expanded encode example decodes to the declared shapes', () => {
    const item = expanded('encode', 200, 'example').data[0];
    const { routing, value } = decodeSlots(item);
    expect(routing!.shape).toEqual([16, 256]);
    expect(value!.axes).toEqual(['slot', 'dim']);
    expect(routing!.size).toBe(16 * 256);
    expect(routing!.data.every(Number.isFinite)).toBe(true);
    expect(decodeSlots({}).routing).toBeNull();
  });

  it('verbatim contract examples are abbreviated and rejected', () => {
    const item = example('encode').data[0];
    expect(() => decodeTensor(item.routing)).toThrow(/needs 8192/);
  });
});

describe('precomputed vectors', () => {
  const routing = Array.from({ length: 16 }, (_, i) => Array.from({ length: 8 }, (_, j) => (i === j ? 1 : 0)));
  const value = Array.from({ length: 16 }, () => Array.from({ length: 8 }, () => 0.5));

  it('queryVectors builds float16 base64 slot tensors', () => {
    const q = queryVectors({ routing, value, representation_id: REPRESENTATION_ID });
    expect(q.representation_id).toBe(REPRESENTATION_ID);
    expect([q.routing.dtype, q.routing.encoding, q.routing.shape, q.routing.axes]).toEqual(['float16', 'base64', [16, 8], ['slot', 'dim']]);
    expect(decodeTensor(q.value).toNested()).toEqual(value);
    const asFloat = queryVectors({ routing, value, representation_id: REPRESENTATION_ID }, { encoding: 'float', dtype: 'float32' });
    expect(asFloat.routing.data).toEqual(routing);
  });

  it('accepts tensors, decoded tensors, typed-array rows and flat data with a shape', () => {
    const tensor = encodeTensor(routing);
    const decoded = decodeTensor(tensor);
    const forms = [tensor, decoded, decoded.rows(), { data: decoded.data, shape: [16, 8] as const }];
    for (const r of forms) {
      const q = queryVectors({ routing: r, value, representation_id: REPRESENTATION_ID });
      expect(q.routing).toEqual(tensor);
    }
  });

  it('precomputedChunk carries offsets and validates them', () => {
    const c = precomputedChunk({ routing, value, char_start: 0, char_end: 12, token_count: 4 });
    expect(Object.keys(c).sort()).toEqual(['char_end', 'char_start', 'routing', 'token_count', 'value']);
    expect(() => precomputedChunk({ routing, value, char_start: 5, char_end: 2 })).toThrow(RangeError);
    expect(() => precomputedChunk({ routing, value, token_count: -1 })).toThrow(TypeError);
    expect(Object.keys(precomputedChunk({ routing, value })).sort()).toEqual(['routing', 'value']);
  });

  it('rejects mismatched slots, wrong rank and a malformed representation_id', () => {
    expect(() => queryVectors({ routing, value: value.slice(1), representation_id: REPRESENTATION_ID })).toThrow(/16 slots but value has 15/);
    expect(() => queryVectors({ routing: encodeTensor([1, 2]), value, representation_id: REPRESENTATION_ID })).toThrow(/\[slots, dim\]/);
    expect(() => queryVectors({ routing, value, representation_id: 'sha256:abc' })).toThrow(TypeError);
    expect(() => queryVectors({ routing, value, representation_id: REPRESENTATION_ID.toUpperCase() })).toThrow(TypeError);
  });
});
