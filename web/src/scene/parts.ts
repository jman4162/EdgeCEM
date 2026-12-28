/** The antenna, the radome with its layers, and the platform, as they are meshed. */

import type { MeshData, View } from '../data/types';
import { crossSection, faces, type Surface } from '../physics/section';
import { radians } from '../physics/steer';
import type { Stage, Window2d } from './stage';

export const surface = (m: Pick<MeshData, 'vertices' | 'triangles'>): Surface => ({
  vertices: m.vertices.data,
  triangles: m.triangles.data,
});

/** The part of a mesh with one tag, such as an antenna at one position of its gimbal. */
export function tagged(m: MeshData, tag: number): Surface {
  const kept: number[] = [];
  for (let i = 0; i < m.tags.data.length; i++) {
    if (m.tags.data[i] === tag) kept.push(...Array.from(m.triangles.data.slice(3 * i, 3 * i + 3)));
  }
  return { vertices: m.vertices.data, triangles: Uint32Array.from(kept) };
}

interface Extent {
  /** Farthest from the axis through the antenna. */
  r: number;
  low: number;
  high: number;
}

function extent(points: ArrayLike<number>): Extent {
  const e = { r: 0, low: Infinity, high: -Infinity };
  for (let i = 0; i + 2 < points.length; i += 3) {
    e.r = Math.max(e.r, Math.hypot(points[i] ?? 0, points[i + 1] ?? 0));
    e.low = Math.min(e.low, points[i + 2] ?? 0);
    e.high = Math.max(e.high, points[i + 2] ?? 0);
  }
  return e;
}

/** A window that holds the antenna and radome whole, and of a large platform the near part. */
export function windowFor(meshes: View['meshes']): Window2d {
  const parts = [meshes.array, meshes.radome].filter((m) => m != null);
  const all = parts.map((m) => extent(m.vertices.data));
  let r = Math.max(...all.map((e) => e.r));
  let low = Math.min(...all.map((e) => e.low));
  let high = Math.max(...all.map((e) => e.high));
  if (meshes.platform) {
    const p = extent(meshes.platform.vertices.data);
    const size = Math.max(2 * r, high - low);
    r = Math.min(Math.max(r, p.r), 1.5 * r);
    low = Math.max(Math.min(low, p.low), low - 0.8 * size);
    high = Math.min(Math.max(high, p.high), high + 0.8 * size);
  }
  const edge = 0.12 * Math.max(2 * r, high - low);
  return { a: [-r - edge, r + edge], b: [low - edge, high + edge] };
}

/**
 * Without a window to fill, the camera holds what is drawn. `position` picks one of the places
 * where a gimbal puts the antenna; its mesh holds them all.
 */
export function drawParts(
  stage: Stage,
  meshes: View['meshes'],
  wavelength: number,
  phiDeg: number,
  window?: Window2d,
  position?: number,
): void {
  const { array, radome, platform } = meshes;
  stage.setFrame(wavelength, phiDeg, window ?? windowFor(meshes));
  const antenna = position === undefined ? surface(array) : tagged(array, position);
  stage.setSolid('array', antenna, 'metal');
  if (platform) stage.setSolid('platform', surface(platform), 'body');
  else stage.drop('platform');
  if (!radome) {
    stage.drop('radome');
    return;
  }
  const edges = faces(radome.layers.map((x) => x.thickness_m));
  const phi = radians(phiDeg);
  stage.setRadome(
    surface(radome),
    crossSection(surface(radome), [Math.cos(phi), Math.sin(phi), 0]),
    radome.layers.map((x, i) => ({
      inner: edges[i] ?? 0,
      outer: edges[i + 1] ?? 0,
      eps_r: x.eps_r,
    })),
  );
}
