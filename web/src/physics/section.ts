/** Where a surface crosses the plane of a slice, and the wall layers drawn along that line. */

export type Vec3 = readonly [number, number, number];
export interface Surface {
  vertices: ArrayLike<number>;
  triangles: ArrayLike<number>;
}
/** Points (s, z) in the plane with the outward normal at each. */
export interface Profile {
  points: [number, number][];
  normals: [number, number][];
}

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The lines where a mesh crosses the vertical plane through the z axis with direction `u`. */
export function crossSection(mesh: Surface, u: Vec3): Profile[] {
  const across: Vec3 = [-u[1], u[0], 0];
  const count = mesh.vertices.length / 3;
  const at = (i: number): Vec3 => [
    mesh.vertices[3 * i] ?? 0,
    mesh.vertices[3 * i + 1] ?? 0,
    mesh.vertices[3 * i + 2] ?? 0,
  ];
  let size = 0;
  for (let i = 0; i < mesh.vertices.length; i++) {
    size = Math.max(size, Math.abs(mesh.vertices[i] ?? 0));
  }
  // a tiny shift, so that no vertex lies exactly on the plane
  const side = Float64Array.from({ length: count }, (_, i) => dot(at(i), across) + 1e-7 * size);

  // each crossed edge is one point, shared by the two triangles beside it
  const points = new Map<string, { p: [number, number]; n: [number, number]; to: string[] }>();
  const cross = (p: number, q: number): string => {
    const key = p < q ? `${p},${q}` : `${q},${p}`;
    if (!points.has(key)) {
      const [sp, sq] = [side[p] ?? 0, side[q] ?? 0];
      const t = sp / (sp - sq);
      const [a, b] = [at(p), at(q)];
      const s = dot(a, u) + t * (dot(b, u) - dot(a, u));
      points.set(key, { p: [s, a[2] + t * (b[2] - a[2])], n: [0, 0], to: [] });
    }
    return key;
  };
  for (let t = 0; t < mesh.triangles.length; t += 3) {
    const tri = [0, 1, 2].map((k) => mesh.triangles[t + k] ?? 0) as [number, number, number];
    const ends: string[] = [];
    for (const [i, j] of [
      [0, 1],
      [1, 2],
      [2, 0],
    ] as const) {
      if ((side[tri[i]] ?? 0) * (side[tri[j]] ?? 0) < 0) ends.push(cross(tri[i], tri[j]));
    }
    const [first, second] = ends;
    if (first === undefined || second === undefined) continue;
    const [a, b, c] = tri.map(at) as [Vec3, Vec3, Vec3];
    const e: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const f: Vec3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const normal: Vec3 = [
      e[1] * f[2] - e[2] * f[1],
      e[2] * f[0] - e[0] * f[2],
      e[0] * f[1] - e[1] * f[0],
    ];
    for (const [key, other] of [
      [first, second],
      [second, first],
    ] as const) {
      const point = points.get(key);
      if (!point) continue;
      point.to.push(other);
      point.n[0] += dot(normal, u);
      point.n[1] += normal[2];
    }
  }

  const lines: Profile[] = [];
  const used = new Set<string>();
  const follow = (start: string): void => {
    const line: Profile = { points: [], normals: [] };
    let key: string | undefined = start;
    while (key !== undefined && !used.has(key)) {
      used.add(key);
      const point = points.get(key);
      if (!point) break;
      const length = Math.hypot(...point.n) || 1;
      line.points.push(point.p);
      line.normals.push([point.n[0] / length, point.n[1] / length]);
      key = point.to.find((k) => !used.has(k));
    }
    // a loop ends where it began
    if (line.points.length > 2 && points.get(start)?.to.length === 2) {
      const last = line.points.at(-1);
      const first = line.points[0];
      const firstNormal = line.normals[0];
      const step = line.points[1];
      if (last && first && step && firstNormal) {
        const gap = Math.hypot(last[0] - first[0], last[1] - first[1]);
        if (gap < 4 * Math.hypot(step[0] - first[0], step[1] - first[1])) {
          line.points.push(first);
          line.normals.push(firstNormal);
        }
      }
    }
    if (line.points.length > 1) lines.push(line);
  };
  for (const [key, point] of points) if (point.to.length === 1) follow(key);
  for (const key of points.keys()) follow(key);
  return lines;
}

/** Distances of the faces of each layer from the middle of the wall, from the inside outward. */
export function faces(thicknesses: number[]): number[] {
  const total = thicknesses.reduce((a, b) => a + b, 0);
  const out = [-total / 2];
  for (const t of thicknesses) out.push((out.at(-1) ?? 0) + t);
  return out;
}

/** Triangles between two offsets of a profile, as (s, z) pairs. */
export function ribbon(profile: Profile, inner: number, outer: number): Float32Array {
  const n = profile.points.length;
  const out = new Float32Array(Math.max(0, n - 1) * 12);
  const place = (i: number, d: number): [number, number] => {
    const p = profile.points[i] ?? [0, 0];
    const m = profile.normals[i] ?? [0, 0];
    return [p[0] + d * m[0], p[1] + d * m[1]];
  };
  for (let i = 0; i + 1 < n; i++) {
    const [a, b, c, d] = [
      place(i, inner),
      place(i, outer),
      place(i + 1, inner),
      place(i + 1, outer),
    ];
    out.set([...a, ...b, ...c, ...b, ...d, ...c], 12 * i);
  }
  return out;
}
