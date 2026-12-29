/** Numbers as people read them. A missing value is written out, never shown as zero. */

const NONE = 'not available';
const minus = (text: string): string => text.replace('-', '\u2212');

export function fixed(value: number | null | undefined, digits: number, unit = ''): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NONE;
  const rounded = value.toFixed(digits);
  const text = Number(rounded) === 0 ? (0).toFixed(digits) : rounded;
  return minus(text) + (unit && (unit === '°' || unit === '%' ? unit : `\u00a0${unit}`));
}

export const degrees = (value: number | null | undefined, digits = 0): string =>
  fixed(value, digits, '°');

export function frequency(hz: number): string {
  return hz >= 1e9
    ? `${+(hz / 1e9).toPrecision(5)}\u00a0GHz`
    : `${+(hz / 1e6).toPrecision(5)}\u00a0MHz`;
}

export function length(metres: number): string {
  if (metres < 0.01) return fixed(metres * 1000, 2, 'mm');
  if (metres < 1) return fixed(metres * 100, 1, 'cm');
  return fixed(metres, 2, 'm');
}

/** Millimetres with no zeros at the end, for walls that differ by a fraction of one. */
export const mm = (metres: number): string => `${+(metres * 1000).toFixed(2)}\u00a0mm`;

/** With a capital, unless it starts with the name of a field such as `radome.layers`. */
export const sentence = (text: string): string =>
  /^\w+[._]\w/.test(text) ? text : text.charAt(0).toUpperCase() + text.slice(1);
