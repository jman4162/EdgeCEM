/** A field snapshot as pixels. The fourth channel says whether a cell may be drawn at all. */

import type { Snapshot } from '../physics/steer';

export function pixels(field: Snapshot, into?: Float32Array): Float32Array {
  const cells = field.rows * field.columns;
  const out = into?.length === 4 * cells ? into : new Float32Array(4 * cells);
  for (let i = 0; i < cells; i++) {
    const [re, im, size] = [field.wave[2 * i], field.wave[2 * i + 1], field.magnitude[i]];
    const known = Number.isFinite(re) && Number.isFinite(im) && Number.isFinite(size);
    out[4 * i] = known ? (re ?? 0) : 0;
    out[4 * i + 1] = known ? (im ?? 0) : 0;
    out[4 * i + 2] = known ? (size ?? 0) : 0;
    out[4 * i + 3] = known ? 1 : 0;
  }
  return out;
}
