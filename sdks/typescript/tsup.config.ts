import { defineConfig } from 'tsup';

export default defineConfig({
  // breadbowl/scoring is the local scorer alone, without the HTTP client.
  entry: { index: 'src/index.ts', node: 'src/node.ts', scoring: 'src/scoring/index.ts' },
  format: ['esm', 'cjs'],
  dts: true,
  sourcemap: true,
  clean: true,
  // ES2020 keeps BigInt and optional chaining native for Node 18, Bun, Deno and browsers.
  target: 'es2020',
  platform: 'neutral',
  // src/node.ts imports node:fs and friends; they stay imports.
  external: [/^node:/],
  treeshake: true,
});
