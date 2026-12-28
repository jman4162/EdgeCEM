/** Colour ramps, as 256 entries for the scene and as gradients for legends. */

export type Rgb = readonly [number, number, number];
export type Theme = 'light' | 'dark';

export function rgb(hex: string): Rgb {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Waves: two poles that colour-blind readers can tell apart, and the page's own grey at zero. */
const WAVE: Record<Theme, string[]> = {
  light: ['#0e3d7e', '#257de0', '#e9edea', '#e8492f', '#8a1a12'],
  dark: ['#9dc8f7', '#338ced', '#1c2623', '#e5533b', '#ffb3a1'],
};
/** Amounts: one hue, from the surface to full strength. */
const AMOUNT: Record<Theme, string[]> = {
  light: ['#e9edea', '#9dc8f7', '#519ced', '#2370cd', '#0e3d7e'],
  dark: ['#1c2623', '#1757ac', '#338ced', '#84b9f3', '#e3f0fe'],
};

export type Ramp = 'wave' | 'amount';

export function stops(ramp: Ramp, theme: Theme): string[] {
  return (ramp === 'wave' ? WAVE : AMOUNT)[theme];
}

export function lut(ramp: Ramp, theme: Theme): Uint8Array {
  const anchors = stops(ramp, theme).map(rgb);
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (anchors.length - 1);
    const k = Math.min(Math.floor(t), anchors.length - 2);
    const [low, high] = [anchors[k] ?? [0, 0, 0], anchors[k + 1] ?? [0, 0, 0]];
    for (const c of [0, 1, 2] as const) {
      out[4 * i + c] = Math.round(low[c] + (high[c] - low[c]) * (t - k));
    }
    out[4 * i + 3] = 255;
  }
  return out;
}

export const gradient = (ramp: Ramp, theme: Theme): string =>
  `linear-gradient(to right, ${stops(ramp, theme).join(', ')})`;
