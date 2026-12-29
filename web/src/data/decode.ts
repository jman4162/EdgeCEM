/** Turns the payload that Python embeds into typed arrays, and refuses it if it is unlabelled. */

import type { Explore, Payload, Plane, Run, View } from './types';

export interface NdArray {
  /** Real values, or pairs of real and imaginary parts when `complex` is set. */
  data: Float32Array | Float64Array | Uint32Array;
  shape: number[];
  complex: boolean;
}

interface ArrayRef {
  offset: number;
  dtype: string;
  shape: number[];
  scale?: number;
}

interface Dtype {
  bytes: number;
  parts: 1 | 2;
  read: (buffer: ArrayBuffer, offset: number, length: number, scale: number) => NdArray['data'];
}

/** Rounded values keep their lowest code for "no field here". */
function rounded(codes: Int16Array | Int8Array, missing: number, scale: number): Float32Array {
  const out = new Float32Array(codes.length);
  for (let i = 0; i < codes.length; i++) {
    const code = codes[i] ?? missing;
    out[i] = code === missing ? NaN : code * scale;
  }
  return out;
}

const DTYPES: Record<string, Dtype> = {
  '<f4': { bytes: 4, parts: 1, read: (b, o, n) => new Float32Array(b, o, n) },
  '<f8': { bytes: 8, parts: 1, read: (b, o, n) => new Float64Array(b, o, n) },
  '<u4': { bytes: 4, parts: 1, read: (b, o, n) => new Uint32Array(b, o, n) },
  '<c8': { bytes: 4, parts: 2, read: (b, o, n) => new Float32Array(b, o, n) },
  '<ci2': { bytes: 2, parts: 2, read: (b, o, n, s) => rounded(new Int16Array(b, o, n), -32768, s) },
  '<ci1': { bytes: 1, parts: 2, read: (b, o, n, s) => rounded(new Int8Array(b, o, n), -128, s) },
};

function isRef(node: object): node is ArrayRef {
  return 'offset' in node && 'dtype' in node && 'shape' in node;
}

function readArray(ref: ArrayRef, buffer: ArrayBuffer): NdArray {
  const type = DTYPES[ref.dtype];
  const sizes = [ref.offset, ...ref.shape];
  if (!type || !sizes.every((n) => Number.isSafeInteger(n) && n >= 0)) {
    throw new Error(`cannot read an array of type ${ref.dtype}`);
  }
  const length = ref.shape.reduce((a, n) => a * n, 1) * type.parts;
  if (ref.offset + length * type.bytes > buffer.byteLength) {
    throw new Error('the data is shorter than its description says');
  }
  return {
    data: type.read(buffer, ref.offset, length, ref.scale ?? 1),
    shape: ref.shape,
    complex: type.parts === 2,
  };
}

/** Copies nested data with every array description replaced by the array itself. */
export function resolve(node: unknown, buffer: ArrayBuffer): unknown {
  if (Array.isArray(node)) return node.map((x) => resolve(x, buffer));
  if (node !== null && typeof node === 'object') {
    if (isRef(node)) return readArray(node, buffer);
    return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, resolve(v, buffer)]));
  }
  return node;
}

export async function unpack(base64: string): Promise<ArrayBuffer> {
  const packed = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

/** A result may only be shown together with what limits it. */
export function checkLabels(what: Partial<View>): void {
  const fault =
    (typeof what.status !== 'string' && 'status') ||
    ((typeof what.label !== 'string' || !what.label.trim()) && 'label') ||
    (typeof what.expected_error_db !== 'number' && 'expected error') ||
    (typeof what.approximate !== 'boolean' && 'whether it is approximate') ||
    (!Array.isArray(what.failed_checks) && 'failed checks');
  if (fault) throw new Error(`This result does not state its ${fault}, so it is not shown.`);
}

/**
 * Writes out a plane that was stored as half of its groups. The array is symmetric, so group
 * n-1-i is the mirror image of group i from left to right.
 */
export function unfold(plane: Plane): Plane {
  if (!plane.mirrored) return plane;
  const [half = 0, parts = 0, rows = 0, columns = 0] = plane.basis.shape;
  const groups = plane.offsets.shape[0] ?? 0;
  if (groups !== 2 * half) throw new Error('a mirrored field needs an even number of groups');
  const size = 2 * parts * rows * columns;
  const from = plane.basis.data;
  const data = new Float32Array(groups * size);
  data.set(from);
  for (let g = 0; g < half; g++) {
    const to = (groups - 1 - g) * size;
    for (let line = 0; line < parts * rows; line++) {
      for (let c = 0; c < columns; c++) {
        const [source, target] = [2 * (line * columns + c), 2 * ((line + 1) * columns - 1 - c)];
        data[to + target] = from[g * size + source] ?? NaN;
        data[to + target + 1] = from[g * size + source + 1] ?? NaN;
      }
    }
  }
  return {
    ...plane,
    mirrored: false,
    basis: { data, shape: [groups, parts, rows, columns], complex: true },
  };
}

export interface Loaded {
  run: Run | null;
  explore: Explore | null;
}

export async function load(payload: Payload): Promise<Loaded> {
  if (payload.kind !== 'edgecem-payload' || payload.version !== 1) {
    throw new Error('This page and its data come from different versions of EdgeCEM.');
  }
  const { blobs } = payload;
  let run: Run | null = null;
  let explore: Explore | null = null;
  if (payload.run) {
    run = resolve(payload.run, await unpack(blobs.run ?? '')) as Run;
    checkLabels(run.view);
  }
  if (payload.explore) {
    explore = resolve(payload.explore, await unpack(blobs.explore ?? '')) as Explore;
    explore.designs.forEach(checkLabels);
  }
  return { run, explore };
}
