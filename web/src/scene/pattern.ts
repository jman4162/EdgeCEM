/** A radiation pattern as a surface: distance and colour both show the gain in decibels. */

import * as THREE from 'three';
import type { NdArray } from '../data/decode';
import { lut, type Theme } from '../physics/colour';

export const RANGE_DB = 30;

export function balloon(
  theta: NdArray,
  phi: NdArray,
  gain: Float64Array,
  peak: number,
  theme: Theme,
): THREE.BufferGeometry {
  const [nt, np] = [theta.data.length, phi.data.length];
  const position = new Float32Array(3 * nt * (np + 1));
  const colours = new Float32Array(3 * nt * (np + 1));
  const table = lut('amount', theme);
  const colour = new THREE.Color();
  for (let i = 0; i < nt; i++) {
    const t = theta.data[i] ?? 0;
    for (let j = 0; j <= np; j++) {
      const p = phi.data[j % np] ?? 0;
      const share = Math.max(0, 1 + ((gain[i * np + (j % np)] ?? -Infinity) - peak) / RANGE_DB);
      const k = i * (np + 1) + j;
      position.set(
        [share * Math.sin(t) * Math.cos(p), share * Math.sin(t) * Math.sin(p), share * Math.cos(t)],
        3 * k,
      );
      // start a little up the ramp, or the smallest lobes vanish into the page
      const c = 4 * Math.round(255 * Math.min(0.12 + 0.88 * share, 1));
      colour.setRGB(
        (table[c] ?? 0) / 255,
        (table[c + 1] ?? 0) / 255,
        (table[c + 2] ?? 0) / 255,
        THREE.SRGBColorSpace,
      );
      colour.toArray(colours, 3 * k);
    }
  }
  const index: number[] = [];
  for (let i = 0; i + 1 < nt; i++) {
    for (let j = 0; j < np; j++) {
      const k = i * (np + 1) + j;
      index.push(k, k + np + 1, k + 1, k + 1, k + np + 1, k + np + 2);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colours, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}
