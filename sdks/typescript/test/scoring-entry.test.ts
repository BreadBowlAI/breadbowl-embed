// `breadbowl/scoring` is the local scorer alone. Clients that only score stored vectors (IMX, NTK)
// import it without the HTTP client, the network code or Node built-ins.
import { readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import * as root from '../src/index.js';
import * as scoring from '../src/scoring/index.js';

const SRC = fileURLToPath(new URL('../src/', import.meta.url));

/** Modules a file imports at run time (`import type` and `export type` lines are erased). */
function runtimeImports(file: string): string[] {
  const text = readFileSync(file, 'utf8');
  const found: string[] = [];
  for (const m of text.matchAll(/^(?:import|export)\s+(type\s+)?[^;]*?\sfrom\s+'([^']+)';/gms)) {
    const [, typeOnly, spec] = m;
    if (typeOnly === undefined && spec !== undefined) found.push(spec);
  }
  return found;
}

/** Every source file reachable at run time from `entry`, relative to src/. */
function runtimeGraph(entry: string): Set<string> {
  const seen = new Set<string>();
  const visit = (file: string): void => {
    const name = relative(SRC, file);
    if (seen.has(name)) return;
    seen.add(name);
    for (const spec of runtimeImports(file)) {
      if (!spec.startsWith('.')) {
        seen.add(spec); // a package or a node: built-in
        continue;
      }
      visit(resolve(dirname(file), spec.replace(/\.js$/, '.ts')));
    }
  };
  visit(join(SRC, entry));
  return seen;
}

describe('breadbowl/scoring', () => {
  it('reaches only the scorer, tensor decoding and the error classes at run time', () => {
    expect([...runtimeGraph('scoring/index.ts')].sort()).toEqual([
      'errors.ts',
      'scoring/index.ts',
      'scoring/int8.ts',
      'scoring/scorer.ts',
      'scoring/slots.ts',
      'tensor.ts',
    ]);
  });

  it('exports the same objects as the package root', () => {
    const names = Object.keys(scoring).sort();
    expect(names).toEqual([
      'INT8_LAYOUT',
      'MODEL_DEFAULTS',
      'ROUTING_AGGREGATIONS',
      'Scorer',
      'concatMatrices',
      'dequantizeInt8',
      'documentMatrix',
      'documentMatrixFromInt8',
      'quantizeInt8',
      'queryMatrix',
      'stackSlots',
    ]);
    for (const name of names) expect(root[name as keyof typeof root]).toBe(scoring[name as keyof typeof scoring]);
  });

  it('stacks decoded tensors from another copy of the package (CommonJS builds bundle their own)', () => {
    const dims = { slots: 2, routing_dim: 3, value_dim: 3 };
    const routing = root.decodeTensor(root.encodeTensor(Float32Array.of(1, 2, 3, 4, 5, 6), { shape: [2, 3], dtype: 'float32' }));
    const foreign = { data: Float32Array.of(6, 5, 4, 3, 2, 1), shape: [2, 3], axes: ['slot', 'dim'], dtype: 'float32' };
    const stacked = scoring.stackSlots([{ routing, value: foreign as unknown as root.DecodedTensor }], dims);
    expect(Array.from(stacked.routing)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(Array.from(stacked.value)).toEqual([6, 5, 4, 3, 2, 1]);
  });
});
