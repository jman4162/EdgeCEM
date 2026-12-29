import { describe, expect, it } from 'vitest';
import {
  antennaOf,
  metres,
  parse,
  parseList,
  PRESETS,
  type Problem,
  replatform,
  reshape,
  show,
  swap,
  tidy,
  write,
} from '../src/app/design';
import { freeName } from '../src/app/state';
import { wavelength } from '../src/physics/steer';

const base = {
  frequencies_hz: [9e9, 10e9],
  array: { element: { type: 'dipole' }, nx: 4, ny: 2, dx_m: 0.015, dy_m: 0.015 },
} satisfies Problem;
const lam = wavelength(10e9);

describe('what people type', () => {
  it('takes numbers and nothing else', () => {
    expect(['5', ' 5.25 ', '.5', '-3', '+2.', '1e-3'].map(parse)).toEqual([
      5, 5.25, 0.5, -3, 2, 1e-3,
    ]);
    // 5,4 would silently become 54 or 5 if it were let through
    for (const text of ['', ' ', '5,4', '5 mm', '0x10', 'Infinity', 'NaN', '1e999', '--1', '.']) {
      expect(parse(text), text).toBeNull();
    }
  });
  it('takes lists with commas, spaces or semicolons', () => {
    expect(parseList('0, 20;40  60,')).toEqual([0, 20, 40, 60]);
    for (const text of ['', ',', '0, x', '1-2']) expect(parseList(text), text).toBeNull();
  });
  it('shows lengths in a unit and reads them back unchanged', () => {
    for (const unit of ['mm', 'in', 'wavelength'] as const) {
      const scale = metres(unit, base);
      for (const m of [0.0009, 0.0054, 0.075, 0.0213]) {
        const again = +((parse(show(m / scale)) ?? NaN) * scale).toPrecision(12);
        expect(Math.abs(again - m) / m).toBeLessThan(1e-5);
      }
    }
    expect(show(0.0054 / 1e-3)).toBe('5.4');
  });
  it('measures wavelengths at the highest frequency, as the mesher does', () => {
    expect(metres('wavelength', base)).toBe(lam);
  });
});

describe('changing the shape', () => {
  it('keeps the wall and gives each shape only the sizes it has', () => {
    const dome = reshape(base, 'dome');
    const layers = [{ thickness_m: 0.0067, eps_r: 4.4, loss_tangent: 0.015 }];
    dome.radome = { ...dome.radome!, layers, offset_z_m: 0.01 };
    const nose = reshape(dome, 'ogive').radome!;
    expect(nose.layers).toEqual(layers);
    expect(Object.keys(nose).sort()).toEqual(['layers', 'length_m', 'radius_m', 'shape']);
    expect(nose.length_m!).toBeGreaterThanOrEqual(2 * nose.radius_m!);
    const flat = reshape(dome, 'flat').radome!;
    expect(Object.keys(flat).sort()).toEqual([
      'height_m',
      'layers',
      'shape',
      'size_x_m',
      'size_y_m',
    ]);
    expect(reshape(dome, 'none').radome).toBeNull();
  });
  it('leaves room between the antenna and a new radome', () => {
    for (const n of [1, 4, 12]) {
      const wide = { ...base, array: { ...base.array, nx: n, ny: n } };
      const corner = Math.hypot(n * 0.015, n * 0.015) / 2;
      expect(reshape(wide, 'dome').radome!.radius_m!).toBeGreaterThan(corner + 0.9 * lam);
    }
  });
  it('makes a new radome tall enough for elements that stand up', () => {
    for (const [length_m, tall] of [[undefined, 1.5 * lam] as const, [0.08, 0.08] as const]) {
      const element = { type: 'vivaldi' as const, ...(length_m && { length_m }) };
      const upright = { ...base, array: { ...base.array, element } };
      expect(reshape(upright, 'flat').radome!.height_m!).toBeGreaterThan(tall + 0.9 * lam);
      const corner = Math.hypot(4 * 0.015, 2 * 0.015) / 2;
      const dome = reshape(upright, 'dome').radome!.radius_m!;
      expect(dome).toBeGreaterThan(Math.hypot(corner, tall) + 0.9 * lam);
      const nose = reshape(upright, 'ogive').radome!;
      // the nose is still wider than the array at the height of the tips
      const bend = (nose.radius_m! ** 2 + nose.length_m! ** 2) / (2 * nose.radius_m!);
      const there = Math.sqrt(bend ** 2 - tall ** 2) - bend + nose.radius_m!;
      expect(there).toBeGreaterThan(corner + 0.5 * lam);
    }
  });
  it('puts a new platform wholly below the antenna', () => {
    for (const shape of ['cylinder', 'box', 'plate', 'sphere'] as const) {
      const p = replatform(base, shape).platform!;
      const up = p.radius_m ?? (p.size_m?.[2] ?? 0) / 2;
      expect(p.center_m![2] + up, shape).toBeLessThan(-0.9 * lam);
    }
  });
  it('starts from walls with whole hundredths of a millimetre', () => {
    for (const p of PRESETS) {
      for (const x of p.layers(lam).map(tidy)) {
        expect(x.thickness_m).toBeGreaterThan(0);
        expect(x.thickness_m * 1e5).toBeCloseTo(Math.round(x.thickness_m * 1e5), 6);
      }
    }
  });
});

describe('changing the antenna', () => {
  const covered = { ...reshape(base, 'ogive'), scan: { theta_deg: [0, -40], phi_deg: [0] } };
  it('leaves one antenna, keeps the wall, and drops a platform it cannot have', () => {
    const mounted = replatform(covered, 'plate');
    for (const kind of ['array', 'aperture', 'near_field'] as const) {
      const next = swap(mounted, kind);
      expect(antennaOf(next)).toBe(kind);
      expect([next.array, next.aperture, next.near_field].filter(Boolean)).toHaveLength(1);
      expect(next.radome!.layers).toEqual(covered.radome!.layers);
      expect(next.radome!.shape).toBe('ogive');
      expect(!!next.platform).toBe(kind === 'array');
    }
    expect(swap({ ...base, radome: null }, 'aperture').radome).toBeNull();
  });
  it('makes a nose cone that clears the dish wherever it turns', () => {
    const { aperture, radome } = swap(covered, 'aperture');
    const [r, h] = [radome!.radius_m!, radome!.length_m!];
    const bend = (r ** 2 + h ** 2) / (2 * r);
    const reach = aperture!.size_x_m / 2;
    for (let t = -40; t <= 40; t += 5) {
      for (const side of [-1, 1]) {
        const a = (t * Math.PI) / 180;
        const [x, z] = [side * reach * Math.cos(a), -side * reach * Math.sin(a)];
        expect(z).toBeGreaterThanOrEqual(radome!.offset_z_m! - 1e-4);
        const gap = bend - Math.hypot(Math.abs(x) + bend - r, z - radome!.offset_z_m!);
        expect(gap).toBeGreaterThan(0.6 * lam);
      }
    }
  });
  it('puts a flat radome beyond a long arm, and wide enough for every beam', () => {
    for (const [arm, scan] of [
      [0.6, [0]],
      [1.5, [0, 40]],
      [0, [-30, 45]],
      [2, [30]],
    ] as const) {
      const dish = { shape: 'circular' as const, size_x_m: 3 * lam, arm_m: arm * lam };
      const design = {
        frequencies_hz: [10e9],
        aperture: dish,
        scan: { theta_deg: [...scan], phi_deg: [0] },
      };
      const { height_m, size_x_m } = reshape(design, 'flat').radome!;
      for (const t of scan) {
        const [sin, cos] = [Math.sin((t * Math.PI) / 180), Math.cos((t * Math.PI) / 180)];
        for (const rim of [-1.5 * lam, 1.5 * lam]) {
          const [x, z] = [arm * lam * sin + rim * cos, arm * lam * cos - rim * sin];
          expect(height_m! - z, `arm ${arm}, theta ${t}`).toBeGreaterThan(0.9 * lam);
          const meets = x + ((height_m! - z) * sin) / cos;
          expect(Math.abs(meets), `arm ${arm}, theta ${t}`).toBeLessThan(size_x_m! / 2);
        }
      }
    }
  });
  it('makes no radome narrower than the planner accepts', () => {
    const small = { shape: 'circular' as const, size_x_m: 2 * lam };
    const design = { frequencies_hz: [9e9, 10e9], aperture: small };
    const long = wavelength(9e9);
    expect(reshape(design, 'dome').radome!.radius_m! / long).toBeGreaterThanOrEqual(2.2);
    expect(reshape(design, 'ogive').radome!.radius_m! / long).toBeGreaterThanOrEqual(1.8);
  });
});

describe('using a design elsewhere', () => {
  const full = { ...reshape(base, 'dome'), platform: null, scan: { theta_deg: [0], phi_deg: [0] } };
  it('writes JSON that is the design', () => {
    expect(JSON.parse(write('json', full, 'a', true))).toEqual(full);
  });
  it('asks for the same thing in all three forms', () => {
    const command = write('command', full, 'nose-2', true);
    expect(command).toContain(write('json', full, 'nose-2', true));
    expect(command).toContain('edgecem run nose-2.json --out nose-2 --fields');
    expect(write('command', full, 'nose-2', false)).not.toContain('--fields');
    const python = write('python', full, 'nose-2', true);
    expect(python).toContain('"platform": None');
    expect(python).toContain('"nose-2", fields=True)');
    expect(python).not.toMatch(/\b(null|true|false|undefined)\b/);
  });
});

it('finds a name that no run and no job has', () => {
  expect(freeName([])).toBe('design-1');
  expect(freeName([{ run_id: 'design-1' }, { job: 'design-2' }, { run_id: 'x' }])).toBe('design-3');
  expect(freeName([{ run_id: 'x' }], 'nose')).toBe('nose-1');
});
