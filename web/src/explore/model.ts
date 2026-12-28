/** Shapes to draw and words to say about a radome, from its measurements. No fields here. */

import type { Construction, Design, Drawn, Explore, Shape } from '../data/types';
import type { Profile, Surface } from '../physics/section';

export function find(
  data: Explore,
  shape: Shape,
  construction: Construction,
  thickness: number,
): Design {
  let best: Design | undefined;
  for (const d of data.designs) {
    if (d.shape !== shape || d.construction !== construction) continue;
    const nearer =
      Math.abs(d.thickness_m - thickness) < Math.abs((best?.thickness_m ?? 1e9) - thickness);
    if (!best || nearer) best = d;
  }
  if (!best) throw new Error(`No ${construction} ${shape} was solved.`);
  return best;
}

export const steps = (data: Explore, shape: Shape, construction: Construction): number[] =>
  data.designs
    .filter((d) => d.shape === shape && d.construction === construction)
    .map((d) => d.thickness_m)
    .sort((a, b) => a - b);

/** Beam strength against the same antenna with no radome, in percent of the power. */
export const percent = (lossDb: number): number => 100 * 10 ** (-lossDb / 10);

/** Loss at whole degrees. The antenna is symmetric, so left and right are the same. */
export function lossAt(design: Design, data: Explore, theta: number): number {
  const i = data.steer_deg.indexOf(Math.abs(Math.round(theta)));
  const loss = design.loss_db[i];
  if (loss === undefined) throw new Error(`No beam was solved at ${theta} degrees.`);
  return loss;
}

/** The profile turned about the z axis. */
export function revolve(drawn: Drawn, around = 72): Surface {
  const n = drawn.outline.shape[0] ?? 0;
  const vertices = new Float32Array(3 * n * around);
  const triangles: number[] = [];
  for (let i = 0; i < n; i++) {
    const [s, z] = [drawn.outline.data[2 * i] ?? 0, drawn.outline.data[2 * i + 1] ?? 0];
    for (let j = 0; j < around; j++) {
      const p = (2 * Math.PI * j) / around;
      vertices.set([s * Math.cos(p), s * Math.sin(p), z], 3 * (i * around + j));
      if (i + 1 === n) continue;
      const [a, b] = [i * around + j, i * around + ((j + 1) % around)];
      triangles.push(a, b, a + around, b, b + around, a + around);
    }
  }
  return { vertices, triangles };
}

/** The wall where the slice cuts it, from the right rim over the tip to the left rim. */
export function profile(drawn: Drawn): Profile {
  const n = drawn.outline.shape[0] ?? 0;
  const pair = (a: ArrayLike<number>, i: number): [number, number] => [
    a[2 * i] ?? 0,
    a[2 * i + 1] ?? 0,
  ];
  const out: Profile = { points: [], normals: [] };
  for (let i = 0; i < n; i++) {
    out.points.push(pair(drawn.outline.data, i));
    out.normals.push(pair(drawn.normals.data, i));
  }
  for (let i = n - 2; i >= 0; i--) {
    const [p, m] = [pair(drawn.outline.data, i), pair(drawn.normals.data, i)];
    out.points.push([-p[0], p[1]]);
    out.normals.push([-m[0], m[1]]);
  }
  return out;
}

function box(x: number, y: number, z: number, w: number, d: number, h: number): Surface {
  const vertices: number[] = [];
  for (const k of [-1, 1])
    for (const j of [-1, 1])
      for (const i of [-1, 1]) vertices.push(x + (i * w) / 2, y + (j * d) / 2, z + (k * h) / 2);
  const quads = [
    [0, 2, 3, 1],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 4, 6, 2],
    [1, 3, 7, 5],
  ] as const;
  return { vertices, triangles: quads.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]) };
}

function join(parts: Surface[]): Surface {
  const vertices: number[] = [];
  const triangles: number[] = [];
  for (const p of parts) {
    const base = vertices.length / 3;
    for (let i = 0; i < p.vertices.length; i++) vertices.push(p.vertices[i] ?? 0);
    for (let i = 0; i < p.triangles.length; i++) triangles.push(base + (p.triangles[i] ?? 0));
  }
  return { vertices, triangles };
}

/** The metal strips and the plate behind them. Strips are drawn wider than they are. */
export function antenna(array: Explore['array'], wavelength: number): Surface {
  const [low, high] = array.bounds_m;
  const [w, d] = [(high[0] ?? 0) - (low[0] ?? 0), (high[1] ?? 0) - (low[1] ?? 0)];
  const parts = [box(0, 0, -array.ground_spacing_m, w, d, 0.03 * wavelength)];
  for (let i = 0; i < array.nx; i++) {
    for (let j = 0; j < array.ny; j++) {
      const x = (i - (array.nx - 1) / 2) * array.spacing_m;
      const y = (j - (array.ny - 1) / 2) * array.spacing_m;
      parts.push(box(x, y, 0, 0.42 * wavelength, 0.07 * wavelength, 0.02 * wavelength));
    }
  }
  return join(parts);
}

/** Distance along the wall's thickness counted in waves, which are shorter inside a dense layer. */
export function waves(
  layers: { thickness_m: number; eps_r: number }[],
  wavelength: number,
): number {
  return layers.reduce((sum, x) => sum + (x.thickness_m * Math.sqrt(x.eps_r)) / wavelength, 0);
}

/**
 * What a flat wall of this kind does, in words. Echoes from the two faces of a slab cancel when it
 * is half a wave thick and add when it is a quarter. Two equal thin skins do so when the gap adds a
 * quarter wave, because both of their echoes start alike.
 */
export function explain(design: Design, wavelength: number): string {
  const t = waves(design.layers, wavelength);
  if (design.construction === 'solid') {
    if (t < 0.12) return 'So thin that the wave hardly notices it. But thin walls break easily.';
    if (Math.abs(t - 0.25) < 0.08)
      return 'About a quarter of a wave fits in the wall. The echoes from its two faces join up, and part of the beam is thrown back inside.';
    if (Math.abs(t - 0.5) < 0.06)
      return 'Half a wave fits in the wall. The echo from one face cancels the echo from the other, so the beam gets out.';
    if (Math.abs(t - 0.75) < 0.08)
      return 'Three quarters of a wave fit in the wall. The two echoes join up again.';
    return `${t.toFixed(2)} waves fit in the wall. Its two echoes partly cancel.`;
  }
  const gap =
    Math.sqrt(design.layers[1]?.eps_r ?? 1) * ((design.layers[1]?.thickness_m ?? 0) / wavelength);
  if (gap < 0.12) return 'The two skins sit close together, so their echoes join up.';
  if (gap < 0.29)
    return 'The echo from the far skin comes back half a wave late, which cancels the echo from the near one.';
  return 'The skins are now too far apart, and their echoes begin to join up again.';
}
