/**
 * Adds up what the solver found for each element, or group of elements, into the field of a beam.
 * There is no solver here. Time dependence is exp(+j omega t); see `convention` in view.json.
 */

import type { NdArray } from '../data/decode';
import type { Cut, Pattern, Plane, Position } from '../data/types';

const C0 = 299792458;
const ETA0 = 1.25663706127e-6 * C0; // as in src/edgecem/constants.py
const FLOOR = 1e-30;

export const radians = (degrees: number): number => (degrees * Math.PI) / 180;
export const db = (power: number): number => 10 * Math.log10(Math.max(power, FLOOR));
export const wavelength = (frequency: number): number => C0 / frequency;

const at = (a: NdArray, i: number): number => a.data[i] ?? NaN;

/** Incident waves of half a watt in total that align the elements toward a direction. */
export function steeringWeights(
  positions: NdArray,
  frequency: number,
  thetaDeg: number,
  phiDeg: number,
): Float64Array {
  const n = positions.shape[0] ?? 0;
  const k = (2 * Math.PI * frequency) / C0;
  const [t, p] = [radians(thetaDeg), radians(phiDeg)];
  const d = [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)] as const;
  const out = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    const path =
      at(positions, 3 * i) * d[0] +
      at(positions, 3 * i + 1) * d[1] +
      at(positions, 3 * i + 2) * d[2];
    out[2 * i] = Math.cos(k * path) / Math.sqrt(n);
    out[2 * i + 1] = -Math.sin(k * path) / Math.sqrt(n);
  }
  return out;
}

const same = (a: number, b: number): boolean => Math.abs(a - b) < 1e-6;

/** What drives each port: steering for an array, or one port for an antenna on a gimbal. */
export function weights(
  positions: NdArray,
  frequency: number,
  theta: number,
  phi: number,
  turned?: Position[],
): Float64Array {
  if (!turned) return steeringWeights(positions, frequency, theta, phi);
  const beam = turned.find((b) => same(b.theta_deg, theta) && same(b.phi_deg, phi));
  if (!beam) throw new Error(`This run has no beam at theta ${theta}, phi ${phi}.`);
  const out = new Float64Array(2 * (positions.shape[0] ?? 0));
  out[2 * beam.port] = 1;
  return out;
}

/** The angle that is shown: any for an array, and the nearest one solved for a gimbal. */
export function aimed(run: { beams?: Position[] }, theta: number): number {
  if (!run.beams) return theta;
  const all = run.beams.map((b) => b.theta_deg);
  return all.reduce((best, t) => (Math.abs(t - theta) < Math.abs(best - theta) ? t : best));
}

/** Sum over the first axis of `basis` with complex `weights`; the rest is laid out as before. */
export function combine(basis: NdArray, weights: Float64Array): Float64Array {
  const groups = basis.shape[0] ?? 0;
  const size = groups ? basis.data.length / groups : 0;
  const out = new Float64Array(size);
  for (let g = 0; g < groups; g++) {
    const wr = weights[2 * g] ?? 0;
    const wi = weights[2 * g + 1] ?? 0;
    for (let i = 0; i < size; i += 2) {
      const re = basis.data[g * size + i] ?? NaN;
      const im = basis.data[g * size + i + 1] ?? NaN;
      out[i] = (out[i] ?? 0) + wr * re - wi * im;
      out[i + 1] = (out[i + 1] ?? 0) + wr * im + wi * re;
    }
  }
  return out;
}

/** Realized gain in dBi from the two components of the far field, half a watt arriving. */
function gain(theta: Float64Array, phi: Float64Array): Float64Array {
  const out = new Float64Array(theta.length / 2);
  for (let i = 0; i < out.length; i++) {
    const power =
      (theta[2 * i] ?? 0) ** 2 +
      (theta[2 * i + 1] ?? 0) ** 2 +
      (phi[2 * i] ?? 0) ** 2 +
      (phi[2 * i + 1] ?? 0) ** 2;
    out[i] = db((4 * Math.PI * power) / ETA0);
  }
  return out;
}

/** The scanned range in degrees if `theta` lies outside it, where nothing was checked. */
export function unchecked(scanned: number[], theta: number): [number, number] | null {
  const [low, high] = [Math.min(...scanned), Math.max(...scanned)];
  return theta < low - 1e-9 || theta > high + 1e-9 ? [low, high] : null;
}

export function cutGain(
  pattern: Pattern,
  cut: Cut,
  frequency: number,
  theta: number,
  turned?: Position[],
): Float64Array {
  const w = weights(pattern.positions, frequency, theta, cut.phi_deg, turned);
  return gain(combine(cut.f_theta, w), combine(cut.f_phi, w));
}

/** Gain on the whole theta-phi grid, rows of constant theta. */
export function patternGain(
  pattern: Pattern,
  frequency: number,
  theta: number,
  phi: number,
  turned?: Position[],
): Float64Array {
  const w = weights(pattern.positions, frequency, theta, phi, turned);
  return gain(combine(pattern.f_theta, w), combine(pattern.f_phi, w));
}

export interface Snapshot {
  rows: number;
  columns: number;
  /** The component of E that shows the wave best: pairs of real and imaginary parts. */
  wave: Float32Array;
  /** Length of the complex vector E in V/m. NaN where there is no trustworthy field. */
  magnitude: Float32Array;
  polarization: 'across plane' | 'in plane';
}

/** Component names in the order Python tries them when it picks the one to show. */
const ACROSS = 'across';

export function planeBeam(
  plane: Plane,
  frequency: number,
  thetaDeg: number,
  prefer?: Snapshot['polarization'],
): Snapshot {
  if (plane.theta_deg !== undefined && !same(plane.theta_deg, thetaDeg)) {
    throw new Error(`This plane holds the beam at theta ${plane.theta_deg} only.`);
  }
  const groups = plane.offsets.shape[0] ?? 0;
  const [rows, columns] = [plane.basis.shape[2] ?? 0, plane.basis.shape[3] ?? 0];
  const k = (2 * Math.PI * frequency) / C0;
  const t = radians(thetaDeg);
  const weights = new Float64Array(2 * groups);
  for (let g = 0; g < groups; g++) {
    const path =
      at(plane.offsets, 2 * g) * Math.sin(t) + at(plane.offsets, 2 * g + 1) * Math.cos(t);
    weights[2 * g] = Math.cos(k * path) / Math.sqrt(plane.n_ports);
    weights[2 * g + 1] = -Math.sin(k * path) / Math.sqrt(plane.n_ports);
  }
  const e = combine(plane.basis, weights);
  const cells = rows * columns;
  const part = (name: string): number => plane.components.indexOf(name);
  const [across, u, v] = [part(ACROSS), part('u'), part('v')];

  const magnitude = new Float32Array(cells);
  let [acrossPower, inPlanePower] = [0, 0];
  for (let i = 0; i < cells; i++) {
    let sum = 0;
    for (let c = 0; c < plane.components.length; c++) {
      const j = 2 * (c * cells + i);
      sum += (e[j] ?? NaN) ** 2 + (e[j + 1] ?? NaN) ** 2;
    }
    magnitude[i] = Math.sqrt(sum);
  }

  // in the plane, the wave is the part at right angles to the line from the array's middle
  const turned = new Float32Array(2 * cells);
  if (u >= 0 || v >= 0) {
    for (let row = 0; row < rows; row++) {
      const b = at(plane.b, row);
      for (let column = 0; column < columns; column++) {
        const a = at(plane.a, column);
        const r = Math.max(Math.hypot(a, b), FLOOR);
        const i = row * columns + column;
        for (const q of [0, 1]) {
          const eu = u >= 0 ? (e[2 * (u * cells + i) + q] ?? NaN) : 0;
          const ev = v >= 0 ? (e[2 * (v * cells + i) + q] ?? NaN) : 0;
          turned[2 * i + q] = (b / r) * eu - (a / r) * ev;
        }
        const power = (turned[2 * i] ?? 0) ** 2 + (turned[2 * i + 1] ?? 0) ** 2;
        if (Number.isFinite(power)) inPlanePower += power;
      }
    }
  }
  if (across >= 0) {
    for (let i = 0; i < 2 * cells; i++) {
      const x = e[2 * across * cells + i] ?? NaN;
      if (Number.isFinite(x)) acrossPower += x * x;
    }
  }
  const polarization = prefer ?? (acrossPower >= inPlanePower ? 'across plane' : 'in plane');
  let wave: Float32Array = turned;
  if (polarization === 'across plane') {
    wave =
      across >= 0
        ? Float32Array.from(e.subarray(2 * across * cells, 2 * (across + 1) * cells))
        : new Float32Array(2 * cells).map((_, i) => (magnitude[i >> 1] ?? NaN) * 0);
  } else if (u < 0 && v < 0) {
    wave = turned.map((_, i) => (magnitude[i >> 1] ?? NaN) * 0);
  }
  return { rows, columns, wave, magnitude, polarization };
}

/** A value near the top of the finite ones, so that a few hot cells do not set the colours. */
export function percentile(values: Float32Array, share: number): number {
  const finite = values.filter(Number.isFinite).sort();
  if (finite.length === 0) return 0;
  return finite[Math.min(finite.length - 1, Math.floor(share * finite.length))] ?? 0;
}
