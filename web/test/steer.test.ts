import { beforeAll, describe, expect, it } from 'vitest';
import { load } from '../src/data/decode';
import type { FrequencyData, Plane, View } from '../src/data/types';
import {
  aimed,
  cutGain,
  patternGain,
  percentile,
  planeBeam,
  unchecked,
  wavelength,
} from '../src/physics/steer';
import { tagged } from '../src/scene/parts';
import { ordered } from '../src/views/ScanView';
import { fixture } from './fixture';

const runs = { 'an array': fixture(), 'a dish on a gimbal': fixture('gimbal') };

/** Largest difference, after checking that the same entries are missing. */
function worst(got: ArrayLike<number>, want: (number | null)[]): number {
  expect(got.length).toBe(want.length);
  let most = 0;
  for (let i = 0; i < want.length; i++) {
    const w = want[i];
    const g = got[i] ?? NaN;
    if (w === null || w === undefined) expect(g).toBeNaN();
    else most = Math.max(most, Math.abs(g - w));
  }
  return most;
}

describe.each(Object.entries(runs))('the beams of %s are what Python gives', (_, run) => {
  const { payload, expected } = run;
  let view: View;
  let at: FrequencyData;
  beforeAll(async () => {
    view = (await load(payload)).run!.view;
    at = view.frequencies[0]!;
  });

  it('on every cut', () => {
    for (const w of expected.cuts) {
      const pattern = at.patterns[w.case]!;
      const got = cutGain(pattern, pattern.cuts[w.cut]!, at.frequency_hz, w.theta, view.beams);
      // deep nulls amplify rounding in decibels, so compare the power
      const power = (g: number) => 10 ** (g / 10);
      const top = Math.max(...w.gain_dbi.map(power));
      expect(worst(got.map(power), w.gain_dbi.map(power)) / top).toBeLessThan(1e-5);
    }
  });

  it('over the whole sphere', () => {
    for (const w of expected.patterns) {
      const got = patternGain(at.patterns[w.case]!, at.frequency_hz, w.theta, w.phi, view.beams);
      const power = (g: number) => 10 ** (g / 10);
      const top = Math.max(...w.gain_dbi.map(power));
      expect(worst(got.map(power), w.gain_dbi.map(power)) / top).toBeLessThan(1e-5);
    }
  });

  it('for near fields, with the same cells hidden', () => {
    for (const w of expected.planes) {
      const got = planeBeam(at.planes[w.plane]!, at.frequency_hz, w.theta);
      const top = Math.max(...w.magnitude.map((x) => x ?? 0));
      expect(got.polarization).toBe(w.polarization);
      expect(worst(got.magnitude, w.magnitude) / top).toBeLessThan(1e-5);
      const re = got.wave.filter((_, i) => i % 2 === 0);
      const im = got.wave.filter((_, i) => i % 2 === 1);
      expect(worst(re, w.wave_re) / top).toBeLessThan(1e-5);
      expect(worst(im, w.wave_im) / top).toBeLessThan(1e-5);
    }
  });
});

it('sends the crests outward as time passes', () => {
  // an outgoing wave exp(-jkr)/r under exp(+j omega t): crests move by c dt
  const f = 10e9;
  const lam = wavelength(f);
  const n = 400;
  const a = Float64Array.from({ length: n }, (_, i) => 3 * lam + (i * 2 * lam) / n);
  const basis = new Float32Array(2 * n);
  a.forEach((r, i) => {
    basis[2 * i] = Math.cos((2 * Math.PI * r) / lam) / r;
    basis[2 * i + 1] = -Math.sin((2 * Math.PI * r) / lam) / r;
  });
  const plane: Plane = {
    phi_deg: 0,
    case: 'bare',
    a: { data: a, shape: [n], complex: false },
    b: { data: Float64Array.of(0), shape: [1], complex: false },
    offsets: { data: Float64Array.of(0, 0), shape: [1, 2], complex: false },
    n_ports: 1,
    margin_m: 0,
    components: ['across'],
    basis: { data: basis, shape: [1, 1, 1, n], complex: true },
  };
  const { wave } = planeBeam(plane, f, 0);
  const crest = (cycles: number): number => {
    const [c, s] = [Math.cos(2 * Math.PI * cycles), Math.sin(2 * Math.PI * cycles)];
    let [best, where] = [-Infinity, 0];
    for (let i = 0; i < n / 2 + 60; i++) {
      const value = (wave[2 * i]! * c - wave[2 * i + 1]! * s) * a[i]!;
      if (value > best) [best, where] = [value, a[i]!];
    }
    return where;
  };
  expect((crest(0.2) - crest(0.1)) / lam).toBeCloseTo(0.1, 2);
});

it('ignores missing values in percentiles', () => {
  expect(percentile(Float32Array.of(NaN, 1, 2, 3, 4, NaN), 0.5)).toBe(3);
  expect(percentile(Float32Array.of(NaN), 0.5)).toBe(0);
});

describe('an antenna on a gimbal', () => {
  let view: View;
  beforeAll(async () => {
    view = (await load(runs['a dish on a gimbal'].payload)).run!.view;
  });

  it('is shown only where it was solved', () => {
    expect([-80, 3, 13, 70].map((t) => aimed(view, t))).toEqual([0, 0, 25, 25]);
    expect(aimed({}, 13)).toBe(13);
  });
  it('has no beam in between, in any picture', () => {
    const at = view.frequencies[0]!;
    const pattern = at.patterns.bare!;
    expect(() => cutGain(pattern, pattern.cuts[0]!, 10e9, 12, view.beams)).toThrow('no beam');
    const plane = at.planes.find((p) => p.theta_deg === 25)!;
    expect(() => planeBeam(plane, 10e9, 0)).toThrow('25 only');
  });
  it('is drawn at one position at a time', () => {
    const { array } = view.meshes;
    const each = view.beams!.map((b) => tagged(array, b.port).triangles.length / 3);
    expect(new Set(view.beams!.map((b) => b.port)).size).toBe(3); // straight ahead only once
    expect(each.every((n) => n > 0 && n < array.tags.data.length)).toBe(true);
  });
});

describe('beams of a scan', () => {
  it('outside the scanned angles count as unchecked', () => {
    expect(unchecked([30, 0], 12)).toBeNull();
    expect(unchecked([30, 0], 30)).toBeNull();
    expect(unchecked([30, 0], 31)).toEqual([0, 30]);
    expect(unchecked([30, 0], -5)).toEqual([0, 30]);
    expect(unchecked([0], 1)).toEqual([0, 0]);
  });

  it('are plotted by angle, whatever order the problem has', () => {
    const rows = [0, 30, -30].map((theta_deg) => ({ theta_deg }));
    expect(ordered(rows).map((r) => r.theta_deg)).toEqual([-30, 0, 30]);
    expect(rows[0]?.theta_deg).toBe(0);
    expect(ordered(undefined)).toEqual([]);
  });
});
