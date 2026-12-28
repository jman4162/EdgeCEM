import type { Case, FrequencyData, View } from '../data/types';
import { aimed } from '../physics/steer';
import { useChoices } from '../store';
import { Choice, Slider } from '../ui/controls';
import { degrees, frequency } from '../ui/format';

export const NAMES: Record<Case, string> = {
  covered: 'With the radome',
  bare: 'Without the radome',
};
export const COLOURS: Record<Case, string> = {
  covered: 'var(--series-1)',
  bare: 'var(--series-2)',
};

/** What a run holds at the chosen frequency and scan plane. */
export function useSelection(view: View) {
  const chosen = useChoices();
  const c = { ...chosen, theta: aimed(view, chosen.theta) };
  const at = view.frequencies[Math.min(c.frequency, view.frequencies.length - 1)];
  if (!at) throw new Error('This run holds no results.');
  const planes = view.scan.phi_deg;
  const phi = planes[Math.min(c.phi, planes.length - 1)] ?? 0;
  const cases = (['covered', 'bare'] as const).filter((name) => at.patterns[name]);
  const shown = cases.length > 1 && c.compare !== 'both' ? [c.compare] : cases;
  return { c, at, phi, cases, shown };
}

export function caseName(name: Case, cases: Case[]): string {
  return cases.length > 1 ? NAMES[name] : 'The antenna';
}

/** Frequency and scan plane, shown only where there is something to choose. */
export function RunChoices({ view }: { view: View }) {
  const { frequency: f, phi, set } = useChoices();
  return (
    <>
      {view.frequencies.length > 1 && (
        <Choice
          label="Frequency"
          value={f}
          options={view.frequencies.map((x: FrequencyData, i) => ({
            value: i,
            label: frequency(x.frequency_hz),
          }))}
          onChange={(value) => set({ frequency: value })}
        />
      )}
      {view.scan.phi_deg.length > 1 && (
        <Choice
          label="Scan plane"
          value={phi}
          options={view.scan.phi_deg.map((p, i) => ({ value: i, label: `phi ${degrees(p)}` }))}
          onChange={(value) => set({ phi: value })}
        />
      )}
    </>
  );
}

/** Any direction for an array. An antenna on a gimbal has only the positions that were solved. */
export function BeamControl({ view }: { view: View }) {
  const { theta, set } = useChoices();
  if (view.beams) {
    const angles = [...new Set(view.scan.theta_deg)].sort((a, b) => a - b);
    return (
      <Choice
        label="Turn the antenna to"
        value={aimed(view, theta)}
        options={angles.map((t) => ({ value: t, label: degrees(t) }))}
        onChange={(value) => set({ theta: value })}
      />
    );
  }
  return (
    <Slider
      label="Steer the beam"
      value={theta}
      min={-75}
      max={75}
      step={1}
      text={degrees(theta)}
      marks={view.scan.theta_deg}
      onChange={(value) => set({ theta: value })}
    />
  );
}
