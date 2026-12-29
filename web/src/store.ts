/** What the person has chosen. Everything drawn follows from this and the loaded data. */

import { create } from 'zustand';
import type { Theme } from './physics/colour';

export type Mode = 'engineer' | 'explore';
export type Tab = 'scene' | 'pattern' | 'wall' | 'scan' | 'evidence';
export type Show = 'wave' | 'strength' | 'incidence' | 'loss' | 'phase';
export type Compare = 'both' | 'covered' | 'bare';

interface Choices {
  mode: Mode;
  tab: Tab;
  frequency: number;
  phi: number;
  theta: number;
  show: Show;
  compare: Compare;
  playing: boolean;
  theme: Theme;
  set: (change: Partial<Omit<Choices, 'set'>>) => void;
}

const prefers = (query: string): boolean =>
  typeof window !== 'undefined' && window.matchMedia(`(prefers-${query})`).matches;

/** Where a run opens: at its first beam, and with nothing left over from the run before it. */
export const opening = (scan: { theta_deg: number[] }): Partial<Choices> => ({
  tab: 'scene',
  frequency: 0,
  phi: 0,
  theta: scan.theta_deg[0] ?? 0,
  show: 'wave',
  compare: 'both',
});

export const useChoices = create<Choices>((set) => ({
  mode: 'engineer',
  tab: 'scene',
  frequency: 0,
  phi: 0,
  theta: 0,
  show: 'wave',
  compare: 'both',
  playing: !prefers('reduced-motion: reduce'),
  theme: prefers('color-scheme: dark') ? 'dark' : 'light',
  set,
}));
