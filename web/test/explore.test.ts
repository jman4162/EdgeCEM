import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { checkLabels, load, unfold } from '../src/data/decode';
import type { Design, Explore, Plane } from '../src/data/types';
import { score } from '../src/explore/Challenge';
import { GOAL, LESSONS } from '../src/explore/lessons';
import { explain, find, lossAt, percent, profile, revolve, steps } from '../src/explore/model';
import { wavelength } from '../src/physics/steer';

const FILE = new URL('../../src/edgecem/web/gallery.json', import.meta.url);

/** Share of the field that a flat wall reflects head-on, from its characteristic matrix. */
function reflected(layers: { thickness_m: number; eps_r: number }[], lam: number): number {
  // [a, j b; j c, d] stays in this form for layers without loss
  let [a, b, c, d] = [1, 0, 0, 1];
  for (const l of layers) {
    const n = Math.sqrt(l.eps_r);
    const k = (2 * Math.PI * n * l.thickness_m) / lam;
    const [cos, up, down] = [Math.cos(k), Math.sin(k) / n, Math.sin(k) * n];
    [a, b, c, d] = [a * cos - b * down, a * up + b * cos, c * cos + d * down, d * cos - c * up];
  }
  return Math.hypot(a - d, b - c) / Math.hypot(a + d, b + c);
}

describe('a mirrored field', () => {
  it('is written out with left and right exchanged', () => {
    const axis = { data: Float32Array.of(0), shape: [1], complex: false };
    const half: Plane = {
      phi_deg: 90,
      case: 'bare',
      a: axis,
      b: axis,
      offsets: { data: new Float32Array(4), shape: [2, 2], complex: false },
      n_ports: 2,
      margin_m: 0,
      components: ['across'],
      basis: {
        data: Float32Array.of(1, 2, 3, 4, NaN, NaN, 7, 8),
        shape: [1, 1, 2, 2],
        complex: true,
      },
      mirrored: true,
    };
    const whole = unfold(half);
    expect(whole.basis.shape).toEqual([2, 1, 2, 2]);
    expect(Array.from(whole.basis.data.slice(8))).toEqual([3, 4, 1, 2, 7, 8, NaN, NaN]);
    expect(unfold(whole)).toBe(whole);
    const odd = { ...half, offsets: { ...half.offsets, shape: [3, 2] } };
    expect(() => unfold(odd)).toThrow('even number');
  });
});

describe('the radomes solved in advance', async () => {
  const file = JSON.parse(readFileSync(FILE, 'utf8')) as { explore: unknown; blob: string };
  const payload = {
    kind: 'edgecem-payload',
    version: 1,
    run: null,
    explore: file.explore,
    blobs: { explore: file.blob },
  };
  const data = (await load(payload)).explore as Explore;
  const lam = wavelength(data.frequency_hz);

  it('are explained in words that fit what the wall does', () => {
    for (const d of data.designs) {
      const [words, r] = [explain(d, lam), reflected(d.layers, lam)];
      if (/cancels/.test(words)) expect(r, words).toBeLessThan(0.21);
      else if (/join up/.test(words)) expect(r, words).toBeGreaterThan(0.27);
      else if (/hardly notices/.test(words)) expect(r, words).toBeLessThan(0.3);
      else expect(words).toMatch(/partly cancel/);
    }
  });

  it('start every lesson at a radome that exists', () => {
    for (const { start } of LESSONS) {
      const kind = start.construction ?? 'solid';
      expect(steps(data, start.shape, kind)).toContain(
        find(data, start.shape, kind, start.thickness_m ?? 0).thickness_m,
      );
      const sizes = steps(data, start.shape, kind).map((t) => +(t * 1e3).toFixed(3));
      expect(sizes).toContain(+((start.thickness_m ?? 0) * 1e3).toFixed(3));
    }
  });

  it('allow the challenge to be won, but not by most walls', () => {
    const noses = data.designs.filter((d) => d.shape === 'nose');
    const won = noses.filter((d) => score(d).verdict === 'won');
    expect(won.length).toBeGreaterThan(0);
    expect(won.length).toBeLessThan(noses.length / 4);
    for (const d of won) {
      expect(d.status).toBe('ok');
      expect(d.thickness_m).toBeGreaterThanOrEqual(GOAL.least_m - 1e-9);
      expect(Math.min(...d.loss_db.map(percent))).toBeGreaterThanOrEqual(GOAL.percent);
    }
  });

  it('refuse to show a loss that nobody solved', () => {
    const d = data.designs[0] as Design;
    expect(lossAt(d, data, -20)).toBe(lossAt(d, data, 20));
    expect(() => lossAt(d, data, 70)).toThrow('No beam was solved');
    expect(() => checkLabels({ ...d, label: ' ' })).toThrow('label');
  });

  it('are drawn as closed shells with the wall on both sides of the slice', () => {
    for (const drawn of Object.values(data.shapes)) {
      const shell = revolve(drawn, 24);
      const top = Math.max(...Array.from(shell.triangles));
      expect(3 * (top + 1)).toBeLessThanOrEqual(shell.vertices.length);
      const line = profile(drawn);
      const [first, last] = [line.points[0]!, line.points[line.points.length - 1]!];
      expect(first[0]).toBeCloseTo(drawn.radius_m, 6);
      expect(last[0]).toBeCloseTo(-drawn.radius_m, 6);
      for (const n of line.normals) expect(Math.hypot(...n)).toBeCloseTo(1, 5);
    }
  });
});
