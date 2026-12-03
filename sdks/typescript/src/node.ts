/// <reference types="node" />
// Node-only helpers (`@breadbowl/embed/node`): read documents from a JSONL file and keep an
// ingest checkpoint in a file, so a large load can be stopped and resumed. The main entry point
// has no Node dependency; this one uses node:fs. It imports only types from the rest of the SDK,
// so the CommonJS build does not carry a second copy of the SDK's classes.
import { createReadStream } from 'node:fs';
import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import type { BreadBowl } from './client.js';
import type { IngestCheckpoint, IngestOptions, IngestResult } from './ingest.js';
import type { IndexRef } from './resource.js';
import type { DocumentInput } from './types.js';

export interface ReadJsonlOptions {
  signal?: AbortSignal | undefined;
}

/**
 * Stream one JSON value per line from a file (UTF-8, LF or CRLF, an optional BOM). Blank lines
 * are skipped; a line that is not JSON throws a SyntaxError with its line number. When the
 * consumer stops iterating, reading stops and the file is closed.
 */
export async function* readJsonl<T = DocumentInput>(path: string, options: ReadJsonlOptions = {}): AsyncGenerator<T, void, undefined> {
  const stream = createReadStream(path, { encoding: 'utf8', signal: options.signal });
  const lines = createInterface({ input: stream, crlfDelay: Infinity });
  let lineNumber = 0;
  try {
    for await (const line of lines) {
      lineNumber++;
      const text = lineNumber === 1 ? line.replace(/^\uFEFF/, '') : line;
      if (text.trim() === '') continue;
      let value: T;
      try {
        value = JSON.parse(text) as T;
      } catch (err) {
        throw new SyntaxError(`${path}:${lineNumber}: not valid JSON (${(err as Error).message})`, { cause: err });
      }
      yield value;
    }
  } finally {
    lines.close();
    stream.destroy();
  }
}

/**
 * An ingest checkpoint kept in a JSON file. `save` writes a temporary file and renames it over
 * the checkpoint, so a crash never leaves a torn checkpoint.
 */
export class FileCheckpoint {
  constructor(readonly path: string) {}

  /** The saved checkpoint, or undefined when there is none yet. */
  async load(): Promise<IngestCheckpoint | undefined> {
    let text: string;
    try {
      text = await readFile(this.path, 'utf8');
    } catch (err) {
      if ((err as { code?: unknown }).code === 'ENOENT') return undefined;
      throw err;
    }
    try {
      return JSON.parse(text) as IngestCheckpoint;
    } catch (err) {
      throw new SyntaxError(`${this.path} is not a checkpoint (invalid JSON)`, { cause: err });
    }
  }

  async save(checkpoint: IngestCheckpoint): Promise<void> {
    const tmp = `${this.path}.${process.pid}.tmp`;
    await writeFile(tmp, `${JSON.stringify(checkpoint, null, 2)}\n`, 'utf8');
    await rename(tmp, this.path);
  }

  /** Remove the checkpoint (for example once an ingest has finished). */
  async clear(): Promise<void> {
    await rm(this.path, { force: true });
  }
}

export interface IngestJsonlOptions extends Omit<IngestOptions, 'resumeFrom'> {
  /**
   * A checkpoint file: resumed from when it exists, updated as batches finish. Default:
   * `<path>.checkpoint.json`. Pass `null` for none.
   */
  checkpointPath?: string | null | undefined;
}

/**
 * Ingest a JSONL file of documents (one `{doc_id, text, metadata?}` per line), resumable: run
 * it again after a crash or a stop and it continues from its checkpoint file. Each batch is sent
 * with the same idempotency key as before, so nothing is created twice.
 */
export async function ingestJsonl(
  client: BreadBowl,
  index: IndexRef,
  path: string,
  options: IngestJsonlOptions = {},
): Promise<IngestResult> {
  const { checkpointPath = `${path}.checkpoint.json`, onCheckpoint, ...rest } = options;
  const file = checkpointPath === null ? null : new FileCheckpoint(checkpointPath);
  const resumeFrom = file ? await file.load() : undefined;
  return client.ingest(index, readJsonl(path, { signal: options.signal }), {
    ...rest,
    resumeFrom: resumeFrom ?? null,
    onCheckpoint: async (checkpoint) => {
      await file?.save(checkpoint);
      await onCheckpoint?.(checkpoint);
    },
  });
}
