/** Numbers a person reads off a beam, worked out the way src/edgecem/array.py does. */

import type { FrequencyData, Position } from '../data/types';
import { cutGain } from './steer';

export interface Peak {
  gain_dbi: number;
  /** Null when the maximum lies on the edge of the window, so that it is no peak. */
  theta_deg: number | null;
}

/** Highest gain within 45 degrees of the command, between samples where there is a peak. */
export function beamPeak(
  theta: ArrayLike<number>,
  gain: ArrayLike<number>,
  command: number,
): Peak | null {
  let [first, best, last] = [-1, -1, -1];
  for (let i = 0; i < theta.length; i++) {
    if (Math.abs((theta[i] ?? NaN) - command) > 45) continue;
    if (first < 0) first = i;
    last = i;
    if (best < 0 || (gain[i] ?? -Infinity) > (gain[best] ?? -Infinity)) best = i;
  }
  const [low, top, high] = [gain[best - 1], gain[best], gain[best + 1]];
  const [at, next] = [theta[best], theta[best + 1]];
  if (top === undefined) return null;
  if (best === first || best === last) return { gain_dbi: top, theta_deg: null };
  if (low === undefined || high === undefined || at === undefined || next === undefined) {
    return { gain_dbi: top, theta_deg: null };
  }
  const bend = low - 2 * top + high;
  const shift = bend < 0 ? (0.5 * (low - high)) / bend : 0;
  return { gain_dbi: top - 0.25 * (low - high) * shift, theta_deg: at + shift * (next - at) };
}

export interface Reading {
  with: Peak | null;
  without: Peak | null;
  /** Drop in peak gain caused by the radome. */
  loss_db: number | null;
}

export function read(at: FrequencyData, phi: number, theta: number, turned?: Position[]): Reading {
  const peak = (name: 'covered' | 'bare'): Peak | null => {
    const pattern = at.patterns[name];
    const cut = pattern?.cuts.find((c) => Math.abs(c.phi_deg - phi) < 1e-6);
    if (!pattern || !cut) return null;
    const gain = cutGain(pattern, cut, at.frequency_hz, theta, turned);
    return beamPeak(cut.theta_deg.data, gain, theta);
  };
  const [covered, bare] = [peak('covered'), peak('bare')];
  return {
    with: covered,
    without: bare,
    loss_db: covered && bare ? bare.gain_dbi - covered.gain_dbi : null,
  };
}
