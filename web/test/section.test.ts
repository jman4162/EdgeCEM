import { describe, expect, it } from 'vitest';
import { load } from '../src/data/decode';
import { beamPeak } from '../src/physics/beam';
import { lut } from '../src/physics/colour';
import { crossSection, faces, ribbon } from '../src/physics/section';
import { fixture } from './fixture';

describe('the line where a surface crosses the slice', () => {
  it('follows a dome once, from rim to rim, with normals outward', async () => {
    const { run } = await load(fixture().payload);
    const mesh = run!.view.meshes.radome!;
    const surface = { vertices: mesh.vertices.data, triangles: mesh.triangles.data };
    for (const u of [
      [1, 0, 0],
      [0, 1, 0],
      [Math.SQRT1_2, Math.SQRT1_2, 0],
    ] as const) {
      const lines = crossSection(surface, u);
      expect(lines).toHaveLength(1);
      const { points, normals } = lines[0]!;
      const radius = 1.7 * 0.0299792458;
      for (let i = 0; i < points.length; i++) {
        const [s, z] = points[i]!;
        const r = Math.hypot(s, z);
        expect(r / radius).toBeGreaterThan(0.98);
        expect(r / radius).toBeLessThan(1.001);
        expect((s * normals[i]![0] + z * normals[i]![1]) / r).toBeGreaterThan(0.95);
      }
      const reach = points.map((p) => p[0]);
      expect(Math.max(...reach) - Math.min(...reach)).toBeCloseTo(2 * radius, 2);
    }
  });

  it('closes a loop', () => {
    // a square tube along y, open at both ends, cut by the plane y = 0
    const corners = [
      [1, 1],
      [-1, 1],
      [-1, -1],
      [1, -1],
    ] as const;
    const vertices = [-1, 1].flatMap((y) => corners.flatMap(([x, z]) => [x, y, z]));
    const triangles = [0, 1, 2, 3].flatMap((i) => {
      const j = (i + 1) % 4;
      return [i, j, i + 4, j, j + 4, i + 4];
    });
    const lines = crossSection({ vertices, triangles }, [1, 0, 0]);
    expect(lines).toHaveLength(1);
    expect(lines[0]!.points[0]).toEqual(lines[0]!.points.at(-1));
  });

  it('puts the layers around the middle of the wall', () => {
    expect(faces([1, 4, 1])).toEqual([-3, -2, 2, 3]);
    const flat = {
      points: [
        [0, 0],
        [1, 0],
      ] as [number, number][],
      normals: [
        [0, 1],
        [0, 1],
      ] as [number, number][],
    };
    const strip = ribbon(flat, -3, -2);
    expect(strip).toHaveLength(12);
    expect(Math.min(...strip.filter((_, i) => i % 2))).toBe(-3);
    expect(Math.max(...strip.filter((_, i) => i % 2))).toBe(-2);
  });
});

it('finds the peak between samples', () => {
  const theta = Float64Array.from({ length: 361 }, (_, i) => i - 180);
  const gain = theta.map((t) => 20 - 0.02 * (t - 12.3) ** 2);
  const peak = beamPeak(theta, gain, 10)!;
  expect(peak.theta_deg).toBeCloseTo(12.3, 6);
  expect(peak.gain_dbi).toBeCloseTo(20, 6);
  expect(beamPeak(theta, theta, 10)).toEqual({ gain_dbi: 55, theta_deg: null }); // still rising
});

it('shows zero in the middle of the wave ramp in the grey of the page', () => {
  for (const theme of ['light', 'dark'] as const) {
    const table = lut('wave', theme);
    const middle = [...table.slice(4 * 127, 4 * 127 + 3)];
    expect(Math.max(...middle) - Math.min(...middle)).toBeLessThan(14);
  }
});
