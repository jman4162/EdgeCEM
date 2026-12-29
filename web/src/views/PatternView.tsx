/** The far field: in all directions, and along the scan plane. */

import { useEffect, useMemo } from 'react';
import type { Case, View } from '../data/types';
import { cutGain, patternGain } from '../physics/steer';
import { balloon, RANGE_DB } from '../scene/pattern';
import { useStage } from '../scene/useStage';
import { Plot } from '../ui/Plot';
import { degrees } from '../ui/format';
import { BeamControl, caseName, COLOURS, RunChoices, useSelection } from './shared';

export function PatternView({ view }: { view: View }) {
  const { c, at, phi, cases } = useSelection(view);
  const { canvas, stage, error } = useStage();
  const panels = cases.join();

  const whole = useMemo(() => {
    const gains = new Map<Case, Float64Array>();
    let peak = -Infinity;
    for (const name of cases) {
      const pattern = at.patterns[name];
      if (!pattern) continue;
      const gain = patternGain(pattern, at.frequency_hz, c.theta, phi, view.beams);
      for (const g of gain) peak = Math.max(peak, g);
      gains.set(name, gain);
    }
    return { gains, peak };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- cases and beams follow from at
  }, [at, phi, c.theta]);

  useEffect(() => {
    if (!stage) return;
    stage.setFrame(1, phi, { a: [-1.05, 1.05], b: [-0.55, 1.4] });
    stage.setCases(panels.split(',') as Case[]);
    stage.look(30, 20);
  }, [stage, phi, panels]);

  useEffect(() => {
    if (!stage) return;
    stage.setTheme(c.theme);
    for (const [name, gain] of whole.gains) {
      const pattern = at.patterns[name];
      if (!pattern) continue;
      const shape = balloon(pattern.theta, pattern.phi, gain, whole.peak, c.theme);
      stage.setCustom(name, shape, name);
    }
    stage.setBeam(c.theta, 0.3, 1.08);
  }, [stage, at, whole, c.theta, c.theme]);

  const cut = useMemo(
    () =>
      cases.flatMap((name) => {
        const pattern = at.patterns[name];
        const line = pattern?.cuts.find((x) => x.phi_deg === phi);
        if (!pattern || !line) return [];
        return [
          {
            name: caseName(name, cases),
            colour: COLOURS[name],
            y: cutGain(pattern, line, at.frequency_hz, c.theta, view.beams),
            dashed: name === 'bare' && cases.length > 1,
          },
        ];
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- cases and beams follow from at
    [at, phi, c.theta],
  );
  const angles = at.patterns[cases[0] ?? 'bare']?.cuts[0]?.theta_deg.data ?? [];
  const top = Math.ceil((whole.peak + 2) / 5) * 5;
  return (
    <div className="split">
      <div className="stack">
        <div className="stage short">
          <canvas ref={canvas} aria-label="Radiation in every direction" role="img" />
          {error && <p className="note over">{error} The plot below still works.</p>}
          {cases.length > 1 && (
            <div className="captions" aria-hidden="true">
              {cases.map((name) => (
                <span key={name}>{caseName(name, cases)}</span>
              ))}
            </div>
          )}
        </div>
        <Plot
          title="Realized gain along the scan plane"
          yLabel="dBi"
          yUnit="dBi"
          xLabel={`Direction from straight ahead, in the phi ${degrees(phi)} plane`}
          x={angles}
          series={cut}
          yRange={[top - 50, top]}
          xTicks={[-180, -120, -60, 0, 60, 120, 180]}
          mark={{ x: c.theta, name: 'commanded' }}
          onPick={(x) => Math.abs(x) <= 75 && c.set({ theta: x })}
          height={270}
          digits={1}
        />
      </div>
      <div className="side">
        <BeamControl view={view} />
        <RunChoices view={view} />
        <p className="note">
          In the 3D shape, distance and colour both show gain, from the peak at the outside to{' '}
          {RANGE_DB} dB below it at the centre.{' '}
          {view.beams
            ? 'Select a direction in the plot to turn the antenna to the nearest position solved.'
            : 'Select a direction in the plot to steer there.'}
        </p>
      </div>
    </div>
  );
}
