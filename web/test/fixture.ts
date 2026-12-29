import { readFileSync } from 'node:fs';
import type { Payload } from '../src/data/types';

export interface Expected {
  cuts: { case: 'covered' | 'bare'; cut: number; theta: number; gain_dbi: number[] }[];
  patterns: { case: 'covered' | 'bare'; theta: number; phi: number; gain_dbi: number[] }[];
  planes: {
    plane: number;
    theta: number;
    polarization: string;
    wave_re: (number | null)[];
    wave_im: (number | null)[];
    magnitude: (number | null)[];
  }[];
}

/** A run that Python wrote, with what Python makes of it; see scripts/web_fixture.py. */
export function fixture(name = 'fixture'): { payload: Payload; expected: Expected } {
  const text = readFileSync(new URL(`./${name}.json`, import.meta.url), 'utf8');
  return JSON.parse(text) as { payload: Payload; expected: Expected };
}
