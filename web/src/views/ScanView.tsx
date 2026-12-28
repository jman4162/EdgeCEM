/** What was computed for each beam that was scanned, from summary.json. */

import type { Summary, View } from '../data/types';
import { Plot, type Series } from '../ui/Plot';
import { degrees } from '../ui/format';
import { RunChoices, useSelection } from './shared';

/** By angle: a problem may list its beams in any order. */
export function ordered<T extends { theta_deg: number }>(rows: T[] | undefined): T[] {
  return [...(rows ?? [])].sort((a, b) => a.theta_deg - b.theta_deg);
}

export function ScanView({ view, summary }: { view: View; summary: Summary }) {
  const { c, phi } = useSelection(view);
  const result = summary.results[Math.min(c.frequency, summary.results.length - 1)];
  const scan = ordered(result?.scans.find((s) => s.phi_deg === phi)?.scan);
  const effect = result?.radome_effect?.find((s) => s.phi_deg === phi);
  const x = scan.map((r) => r.theta_deg);
  const rows = ordered(effect?.scan);
  const nulls = rows.flatMap((r) =>
    r.null_shift_deg == null ? [] : [{ ...r, null_shift_deg: r.null_shift_deg }],
  );
  const common = {
    x,
    xLabel: 'Commanded beam direction',
    points: true,
    height: 210,
    onPick: (theta: number) => c.set({ theta }),
    mark: { x: c.theta, name: 'chosen' },
  };
  const two = (covered: Series['y'], bare: Series['y']): Series[] => [
    { name: 'With the radome', colour: 'var(--series-1)', y: covered },
    { name: 'Without it', colour: 'var(--series-2)', y: bare, dashed: true },
  ];
  const one = (y: Series['y']): Series[] => [{ name: 'Value', colour: 'var(--series-1)', y }];
  if (scan.length < 2) {
    return (
      <div className="page">
        <p className="note">
          This run scanned one beam. Name more angles under <code>scan</code> in the problem to see
          how it changes with direction.
        </p>
      </div>
    );
  }
  return (
    <div className="page">
      <h2>Scanning in the phi {degrees(phi)} plane</h2>
      <div className="row">
        <RunChoices view={view} />
      </div>
      <div className="pair">
        <Plot
          {...common}
          title="Gain in the commanded direction"
          yLabel="dBi"
          yUnit="dBi"
          series={one(scan.map((r) => r.realized_gain_dbi))}
        />
        <Plot
          {...common}
          title={
            view.beams
              ? 'Standing-wave ratio from what the radome sends back'
              : 'Worst standing-wave ratio of any element'
          }
          yLabel="VSWR"
          yUnit=""
          series={
            effect
              ? two(
                  rows.map((r) => r.worst_vswr_covered),
                  rows.map((r) => r.worst_vswr_bare),
                )
              : one(scan.map((r) => r.worst_active_vswr))
          }
        />
        {effect && (
          <>
            <Plot
              {...common}
              title="Loss in peak gain from the radome"
              yLabel="dB"
              yUnit="dB"
              series={one(rows.map((r) => r.insertion_loss_db))}
            />
            <Plot
              {...common}
              title="Highest sidelobe, against the beam"
              yLabel="dB"
              yUnit="dB"
              digits={1}
              series={two(
                rows.map((r) => r.sidelobe_covered_db),
                rows.map((r) => r.sidelobe_bare_db),
              )}
            />
            {nulls.length > 0 && (
              <div>
                <Plot
                  {...common}
                  x={nulls.map((r) => r.theta_deg)}
                  title="How far the radome moves the tracking null"
                  yLabel="degrees"
                  yUnit="°"
                  series={[
                    {
                      name: 'In the scan plane',
                      colour: 'var(--series-1)',
                      y: nulls.map((r) => r.null_shift_deg),
                      band: [-1, 1].map((side) =>
                        nulls.map((r) => r.null_shift_deg + side * (r.null_shift_error_deg ?? 0)),
                      ) as [number[], number[]],
                    },
                    {
                      name: 'Across it',
                      colour: 'var(--series-2)',
                      y: nulls.map((r) => r.null_shift_across_deg ?? null),
                      dashed: true,
                    },
                  ]}
                />
                <p className="note">
                  A tracking radar compares the two halves of its antenna and follows the direction
                  where they agree. The radome moves that direction. The band is the expected error.
                </p>
              </div>
            )}
            <div>
              <Plot
                {...common}
                title={
                  effect.boresight_error_reliable
                    ? 'Boresight error'
                    : 'Boresight error, as a trend only'
                }
                yLabel="degrees"
                yUnit="°"
                series={one(rows.map((r) => r.boresight_error_deg))}
              />
              {!effect.boresight_error_reliable && effect.pointing_note && (
                <p className="note warn">{effect.pointing_note}</p>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
