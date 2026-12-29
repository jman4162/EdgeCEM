/** The design being edited. It is the problem itself, in metres; units only change how it is shown. */

import { wavelength } from '../physics/steer';

/** Either constants or a material, never both. */
export interface Layer {
  thickness_m: number;
  eps_r?: number;
  loss_tangent?: number;
  material?: string;
}

/** How far every layer may be off, either way. `eps_r` is a fraction. */
export interface Limits {
  thickness_m: number;
  eps_r: number;
}
export interface Radome {
  shape: 'flat' | 'dome' | 'ogive';
  layers: Layer[];
  height_m?: number;
  size_x_m?: number;
  size_y_m?: number;
  radius_m?: number;
  length_m?: number;
  half_angle_deg?: number;
  offset_z_m?: number;
}
export type LengthUnit = 'm' | 'cm' | 'mm' | 'in' | 'ft';
export interface Platform {
  shape: 'plate' | 'box' | 'cylinder' | 'sphere' | 'file';
  center_m?: [number, number, number];
  size_m?: [number, number, number];
  radius_m?: number;
  length_m?: number;
  axis?: 'x' | 'y' | 'z';
  path?: string;
  unit?: LengthUnit;
}
export interface ArrayPart {
  element: { type: 'dipole' | 'vivaldi' } & Record<string, unknown>;
  nx: number;
  ny: number;
  dx_m: number;
  dy_m: number;
  z0_ohm?: number;
  ground_spacing_m?: number;
  ground?: boolean;
  ground_margin_m?: number;
}
export interface AperturePart {
  shape: 'circular' | 'rectangular';
  size_x_m: number;
  size_y_m?: number | null;
  edge_taper_db?: number;
  polarization_deg?: number;
  arm_m?: number;
}
/** As src/edgecem/problem.py describes it. Keys the form does not show are kept as they are. */
export interface Problem {
  frequencies_hz: number[];
  /** One of these three is the antenna. */
  array?: ArrayPart | null;
  aperture?: AperturePart | null;
  near_field?: { path: string; arm_m?: number } | null;
  radome?: Radome | null;
  platform?: Platform | null;
  scan?: { theta_deg: number[]; phi_deg: number[] };
  accuracy_db?: number;
  memory_limit_gb?: number;
  time_limit_min?: number;
}

export type Unit = 'mm' | 'in' | 'wavelength';

/** Metres in one unit. Wavelengths are those of the highest frequency, as the mesher uses. */
export function metres(unit: Unit, problem: Problem): number {
  if (unit === 'mm') return 1e-3;
  if (unit === 'in') return 0.0254;
  return wavelength(Math.max(...problem.frequencies_hz));
}

/** What a field shows: at most six digits, and never 1.4999999999999999. */
export const show = (value: number): string => String(+value.toPrecision(6));

/** A number as people type it, or null. A decimal comma is not taken for one. */
export function parse(text: string): number | null {
  const clean = text.trim();
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(clean)) return null;
  const value = Number(clean);
  return Number.isFinite(value) ? value : null;
}

/** Numbers with commas or spaces between them, or null if anything else is there. */
export function parseList(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  const values = parts.map(parse);
  return values.length > 0 && values.every((v) => v !== null) ? values : null;
}

const GLASS = { eps_r: 4.4, loss_tangent: 0.015 };
const FOAM = { eps_r: 1.1, loss_tangent: 0.002 };

export interface Preset {
  name: string;
  layers: (lam: number) => Layer[];
}

/** Starting points, with the materials of the Explore part. Tune them on the wall plot. */
export const PRESETS: Preset[] = [
  {
    name: 'Sandwich',
    layers: (lam) => [
      { thickness_m: 0.025 * lam, ...GLASS },
      { thickness_m: 0.2 * lam, ...FOAM },
      { thickness_m: 0.025 * lam, ...GLASS },
    ],
  },
  {
    name: 'Half-wave solid',
    // a little under half a wave, where the wall reflects least over a range of angles
    layers: (lam) => [{ thickness_m: (0.47 * lam) / Math.sqrt(GLASS.eps_r), ...GLASS }],
  },
  { name: 'Thin skin', layers: (lam) => [{ thickness_m: 0.025 * lam, ...GLASS }] },
];

export type Antenna = 'array' | 'aperture' | 'near_field';
export const antennaOf = (p: Problem): Antenna =>
  p.near_field ? 'near_field' : p.aperture ? 'aperture' : 'array';

/** Another kind of antenna, with a radome of the same shape and wall that fits over it. */
export function swap(problem: Problem, kind: Antenna): Problem {
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  const next: Problem = { ...problem, array: null, aperture: null, near_field: null };
  if (kind === 'array') {
    next.array = {
      element: { type: 'dipole' },
      nx: 4,
      ny: 4,
      dx_m: round(lam / 2),
      dy_m: round(lam / 2),
      z0_ohm: 70,
      ground_spacing_m: round(lam / 4),
    };
  } else if (kind === 'aperture') {
    next.aperture = { shape: 'circular', size_x_m: round(3 * lam), edge_taper_db: 10 };
  } else next.near_field = { path: '' };
  if (kind !== 'array') next.platform = null; // the planner refuses the two together
  const { radome } = problem;
  if (!radome) return next;
  return reshape({ ...next, radome: { shape: radome.shape, layers: radome.layers } }, radome.shape);
}

/** A radome with room for an antenna that a gimbal turns as far as the beams of the design ask. */
function around(problem: Problem, shape: Radome['shape'], layers: Layer[]): Radome {
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  // the planner has least radii for its wall model, in the longest wavelengths
  const least = (n: number): number => up(n * wavelength(Math.min(...problem.frequencies_hz)));
  const { aperture, near_field } = problem;
  const half = aperture
    ? aperture.shape === 'circular'
      ? aperture.size_x_m / 2
      : Math.hypot(aperture.size_x_m, aperture.size_y_m ?? aperture.size_x_m) / 2
    : 1.5 * lam; // the size of an imported antenna is in its file
  const arm = aperture?.arm_m ?? near_field?.arm_m ?? 0;
  const reach = Math.hypot(half, arm);
  const turns = (problem.scan?.theta_deg ?? [0]).map(Math.abs);
  const turned = Math.max(...turns);
  const [sin, cos] = [Math.sin((turned * Math.PI) / 180), Math.cos((turned * Math.PI) / 180)];
  const low = reach * sin; // how far its rim dips below the middle
  if (shape === 'dome') {
    const radius = Math.max(round(reach + lam), least(2.2));
    // the ray from the lowest point of the rim still has to meet the wall
    const meets = Math.sqrt(radius ** 2 - reach ** 2) * cos - low;
    const beyond = (Math.asin(Math.max(0, -meets) / radius) * 180) / Math.PI;
    return { shape, layers, radius_m: radius, half_angle_deg: Math.ceil(95 + beyond) };
  }
  if (shape === 'ogive') {
    // twice as long as its radius, so its side bends with 2.5 radii around a point behind the axis
    let radius = Math.max(round(reach + lam), least(1.8));
    while (2.5 * radius - Math.hypot(1.5 * radius, low) < reach + 0.8 * lam) {
      radius = round(1.05 * radius + 1e-4);
    }
    return { shape, layers, radius_m: radius, length_m: 2 * radius, offset_z_m: -round(low) };
  }
  const at = turns.map((t) => [Math.sin((t * Math.PI) / 180), Math.cos((t * Math.PI) / 180)]);
  const height = round(Math.max(...at.map(([s = 0, c = 1]) => arm * c + half * s)) + lam);
  // where the ray from the lower side of the antenna meets the wall
  const far = at.map(
    ([s = 0, c = 1]) => arm * s + half * c + ((height - arm * c + half * s) * s) / c,
  );
  const size = round(2 * (Math.max(...far) + lam));
  return { shape, layers, height_m: height, size_x_m: size, size_y_m: size };
}

/** A radome of another shape that fits over the same antenna. */
export function reshape(problem: Problem, shape: Radome['shape'] | 'none'): Problem {
  if (shape === 'none') return { ...problem, radome: null };
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  const { array, radome } = problem;
  if (!array) {
    const layers = radome?.layers ?? (PRESETS[0] as Preset).layers(lam).map(tidy);
    return { ...problem, radome: around(problem, shape, layers) };
  }
  const across = Math.hypot(array.nx * array.dx_m, array.ny * array.dy_m) / 2;
  // dipoles lie flat; the planner makes a Vivaldi 1.5 wavelengths tall unless it is told otherwise
  const { type, length_m } = array.element;
  const tall = type === 'vivaldi' ? (typeof length_m === 'number' ? length_m : 1.5 * lam) : 0;
  const least = Math.hypot(across, tall) + lam;
  const kept = radome?.radius_m ?? 0;
  const layers = radome?.layers ?? (PRESETS[0] as Preset).layers(lam).map(tidy);
  if (shape === 'dome') {
    return { ...problem, radome: { shape, layers, radius_m: kept || round(least) } };
  }
  // a nose twice as long as its radius bends with 2.5 radii, and is this wide at a height
  const width = (r: number): number => Math.sqrt((2.5 * r) ** 2 - tall ** 2) - 1.5 * r;
  let radius = kept || round(across + lam);
  while (tall > 0 && !(width(radius) >= across + lam)) radius = round(1.05 * radius + 1e-4);
  if (shape === 'ogive') {
    const length = Math.max(radome?.length_m ?? 0, round(2 * radius));
    return { ...problem, radome: { shape, layers, radius_m: radius, length_m: length } };
  }
  const size = round(2 * radius + 2 * lam);
  return {
    ...problem,
    radome: { shape, layers, height_m: round(tall + lam), size_x_m: size, size_y_m: size },
  };
}

export function replatform(problem: Problem, shape: Platform['shape'] | 'none'): Problem {
  if (shape === 'none') return { ...problem, platform: null };
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  const [r, l] = [round(1.5 * lam), round(8 * lam)];
  const below = (depth: number): [number, number, number] => [0, 0, -round(depth)];
  const made: Record<Platform['shape'], Platform> = {
    cylinder: { shape, radius_m: r, length_m: l, axis: 'x', center_m: below(r + lam) },
    box: { shape, size_m: [l, 2 * r, r], center_m: below(r / 2 + lam) },
    plate: { shape, size_m: [l, l, 0], center_m: below(lam) },
    sphere: { shape, radius_m: r, center_m: below(r + lam) },
    file: { shape, path: '', unit: 'mm', center_m: [0, 0, 0] },
  };
  return { ...problem, platform: made[shape] };
}

const round = (m: number): number => +(Math.round(m * 1e4) / 1e4).toFixed(4); // 0.1 mm
const up = (m: number): number => +(Math.ceil(m * 1e4) / 1e4).toFixed(4);
export const tidy = (x: Layer): Layer => ({
  ...x,
  thickness_m: +(Math.round(x.thickness_m * 1e5) / 1e5).toFixed(5), // 0.01 mm
});

export type Form = 'json' | 'command' | 'python';

/** The design as something to paste elsewhere. All three describe the same run. */
export function write(form: Form, problem: Problem, name: string, fields: boolean): string {
  const json = JSON.stringify(problem, null, 2);
  if (form === 'json') return json;
  if (form === 'command') {
    return [
      `cat > ${name}.json <<'EOF'`,
      json,
      'EOF',
      `edgecem run ${name}.json --out ${name}${fields ? ' --fields' : ''}`,
      `edgecem report ${name}`,
    ].join('\n');
  }
  return [
    'from edgecem.planner import run',
    'from edgecem.report import write_report',
    '',
    `outcome = run(${python(problem)}, "${name}"${fields ? ', fields=True' : ''})`,
    'print(outcome.status, outcome.label)',
    `write_report("${name}")`,
  ].join('\n');
}

function python(value: unknown, depth = 0): string {
  const [pad, end] = ['    '.repeat(depth + 1), '    '.repeat(depth)];
  if (value === null || value === undefined) return 'None';
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  if (Array.isArray(value)) {
    if (value.every((v) => typeof v === 'number')) return `[${value.join(', ')}]`;
    return `[\n${value.map((v) => `${pad}${python(v, depth + 1)},\n`).join('')}${end}]`;
  }
  if (typeof value === 'object') {
    const rows = Object.entries(value).filter(([, v]) => v !== undefined);
    return `{\n${rows.map(([k, v]) => `${pad}${JSON.stringify(k)}: ${python(v, depth + 1)},\n`).join('')}${end}}`;
  }
  return JSON.stringify(value);
}
