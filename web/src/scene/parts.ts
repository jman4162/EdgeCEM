/** The antenna, the radome with its layers, and the platform, as they are meshed. */

import type { MeshData, View } from '../data/types';
import { crossSection, faces, type Surface } from '../physics/section';
import { radians } from '../physics/steer';
import type { Stage, Window2d } from './stage';

export const surface = (m: Pick<MeshData, 'vertices' | 'triangles'>): Surface => ({
  vertices: m.vertices.data,
  triangles: m.triangles.data,
});

/** Without a window to fill, the camera holds the radome, or the array if there is none. */
export function drawParts(
  stage: Stage,
  meshes: View['meshes'],
  wavelength: number,
  phiDeg: number,
  window?: Window2d,
): void {
  const { array, radome, platform } = meshes;
  const points = (radome ?? array).vertices.data;
  let reach = 0;
  for (let i = 0; i < points.length; i++) reach = Math.max(reach, Math.abs(points[i] ?? 0));
  stage.setFrame(
    wavelength,
    phiDeg,
    window ?? { a: [-1.6 * reach, 1.6 * reach], b: [-0.9 * reach, 1.7 * reach] },
  );
  stage.setSolid('array', surface(array), 'metal');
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
