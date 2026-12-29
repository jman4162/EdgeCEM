/** The antenna, the radome and the wave between them, on one slice through the middle. */

import { useEffect, useMemo } from 'react';
import type { Case, Plane, View } from '../data/types';
import { read } from '../physics/beam';
import { gradient } from '../physics/colour';
import { crossSection, faces, type Surface, type Vec3 } from '../physics/section';
import { percentile, planeBeam, radians, wavelength } from '../physics/steer';
import { useStage } from '../scene/useStage';
import type { Show } from '../store';
import { Choice, PlayButton, Readout } from '../ui/controls';
import { degrees, fixed, length } from '../ui/format';
import { BeamSlider, caseName, RunChoices, useSelection } from './shared';

const WALLS = { incidence: 'incidence_deg', loss: 'loss_db', phase: 'phase_deg' } as const;
const FAINT = 0.01; // of the strongest power density, as in src/edgecem/render.py

const surface = (m: {
  vertices: { data: ArrayLike<number> };
  triangles: { data: ArrayLike<number> };
}) => ({ vertices: m.vertices.data, triangles: m.triangles.data }) satisfies Surface;

export function SceneView({ view }: { view: View }) {
  const { c, at, phi, cases, shown } = useSelection(view);
  const { canvas, stage, error } = useStage();
  const lam = wavelength(at.frequency_hz);
  const planes = at.planes.filter((p) => p.phi_deg === phi);
  const frame: Plane | undefined = planes[0];
  const wall = c.show in WALLS ? WALLS[c.show as keyof typeof WALLS] : null;
  const map = at.wall_maps.reduce<(typeof at.wall_maps)[number] | null>((best, m) => {
    if (m.phi_deg !== phi) return best;
    const nearer = !best || Math.abs(m.theta_deg - c.theta) < Math.abs(best.theta_deg - c.theta);
    return nearer ? m : best;
  }, null);

  const fields = useMemo(() => {
    const bare = planes.find((p) => p.case === 'bare');
    if (!bare) return null;
    const plain = planeBeam(bare, at.frequency_hz, c.theta);
    const out = new Map<Case, ReturnType<typeof planeBeam>>([['bare', plain]]);
    const covered = planes.find((p) => p.case === 'covered');
    if (covered) {
      out.set('covered', planeBeam(covered, at.frequency_hz, c.theta, plain.polarization));
    }
    const top = percentile(plain.magnitude, 0.97); // one scale for both, from the open array
    return { out, top, strongest: percentile(plain.magnitude, 0.995) };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- planes follow from these
  }, [at, phi, c.theta]);

  useEffect(() => {
    stage?.setTheme(c.theme);
  }, [stage, c.theme]);

  useEffect(() => {
    if (!stage) return;
    const u: Vec3 = [Math.cos(radians(phi)), Math.sin(radians(phi)), 0];
    const { array, radome, platform } = view.meshes;
    const points = (radome ?? array).vertices.data;
    let reach = 0;
    for (let i = 0; i < points.length; i++) reach = Math.max(reach, Math.abs(points[i] ?? 0));
    const window = frame
      ? { a: frame.a.data, b: frame.b.data }
      : { a: [-1.6 * reach, 1.6 * reach], b: [-0.9 * reach, 1.7 * reach] };
    stage.setFrame(lam, phi, window);
    stage.setSolid('array', surface(array), 'metal');
    if (platform) stage.setSolid('platform', surface(platform), 'body');
    if (radome) {
      const edges = faces(radome.layers.map((x) => x.thickness_m));
      stage.setRadome(
        surface(radome),
        crossSection(surface(radome), u),
        radome.layers.map((x, i) => ({
          inner: edges[i] ?? 0,
          outer: edges[i + 1] ?? 0,
          eps_r: x.eps_r,
        })),
      );
    }
    stage.look();
  }, [stage, view, frame, lam, phi, c.theme]);

  const panels = wall ? 'covered' : shown.join();
  useEffect(() => {
    stage?.setCases(panels.split(',') as Case[]);
    stage?.look();
  }, [stage, panels]);

  const range = useMemo(() => {
    if (!wall || !map) return null;
    const power = map.power_density.data;
    let most = 0;
    for (let i = 0; i < power.length; i++) most = Math.max(most, power[i] ?? 0);
    const faint = (i: number): boolean => (power[i] ?? 0) < FAINT * most;
    let [low, high] = [Infinity, -Infinity];
    const values = map[wall].data;
    let turn: [number, number] = [0, 0];
    if (wall === 'phase_deg') {
      // turned so that the middle of the scale is the mean phase
      for (let i = 0; i < values.length; i++) {
        const a = radians(values[i] ?? 0);
        turn = [turn[0] + (power[i] ?? 0) * Math.cos(a), turn[1] + (power[i] ?? 0) * Math.sin(a)];
      }
    }
    const mean = (Math.atan2(turn[1], turn[0]) * 180) / Math.PI;
    const shownValues =
      wall === 'phase_deg'
        ? Float32Array.from(values, (v) => ((((v - mean + 180) % 360) + 360) % 360) - 180)
        : Float32Array.from(values);
    shownValues.forEach((v, i) => {
      if (faint(i)) return;
      low = Math.min(low, v);
      high = Math.max(high, v);
    });
    if (wall === 'phase_deg') {
      const most = Math.max(Math.abs(low), Math.abs(high), 0.1);
      [low, high] = [-most, most];
    } else low = 0;
    return { values: shownValues, low, high: Math.max(high, low + 1e-3), faint, mean };
  }, [wall, map]);

  useEffect(() => {
    if (!stage) return;
    const { radome } = view.meshes;
    if (radome) {
      stage.setWallColours(
        surface(radome),
        range && { ...range, ramp: wall === 'phase_deg' ? 'wave' : 'amount' },
      );
    }
    if (range || !fields || !frame) {
      stage.hideSlices();
      return;
    }
    for (const [name, field] of fields.out) {
      stage.setSlice(name, { a: frame.a.data, b: frame.b.data }, field, {
        top: c.show === 'strength' ? fields.strongest : fields.top,
        strength: c.show === 'strength',
        contrast: 1,
      });
    }
  }, [stage, view, frame, fields, range, wall, c.show, c.theme]);

  useEffect(() => {
    if (!stage) return;
    const top = frame ? (frame.b.data[frame.b.data.length - 1] ?? 0) : 0;
    stage.setBeam(range ? null : c.theta, lam, 0.86 * top);
  }, [stage, frame, range, c.theta, c.theme, lam]);

  const moving = c.playing && c.show === 'wave' && !!fields;
  useEffect(() => {
    stage?.setSpeed(moving ? 0.6 : 0);
  }, [stage, moving]);

  const now = useMemo(() => read(at, phi, c.theta), [at, phi, c.theta]);
  const options: { value: Show; label: string }[] = [
    { value: 'wave', label: 'The wave' },
    { value: 'strength', label: 'Field strength' },
    ...(at.wall_maps.length
      ? ([
          { value: 'incidence', label: 'Angle on the wall' },
          { value: 'loss', label: 'Loss in the wall' },
          { value: 'phase', label: 'Phase through the wall' },
        ] as const)
      : []),
  ];
  return (
    <div className="split">
      <div className="stage">
        <canvas ref={canvas} aria-label="Slice through the antenna and radome" role="img" />
        {error && <p className="note over">{error} The other views still work.</p>}
        {!error && !fields && !wall && (
          <p className="note over">
            This run saved no near fields, so there is no wave to show. Solve it again with{' '}
            <code>edgecem run problem.json --fields</code>.
          </p>
        )}
        {!wall && shown.length > 1 && (
          <div className="captions" aria-hidden="true">
            {shown.map((name) => (
              <span key={name}>{caseName(name, cases)}</span>
            ))}
          </div>
        )}
        <Legend show={c.show} theme={c.theme} range={range} top={fields?.top ?? null} />
      </div>
      <div className="side">
        <Choice
          label="Show"
          value={c.show}
          options={options}
          onChange={(show) => c.set({ show })}
        />
        <BeamSlider view={view} />
        {wall && map && map.theta_deg !== c.theta && (
          <p className="note">
            The wall was mapped for beams that were scanned. This is the nearest,{' '}
            {degrees(map.theta_deg)}.
          </p>
        )}
        {wall && (
          <p className="note">
            Grey parts get less than {100 * FAINT}% of the strongest power density.
          </p>
        )}
        {!wall && cases.length > 1 && (
          <Choice
            label="Compare"
            value={c.compare}
            options={[
              { value: 'both', label: 'Side by side' },
              { value: 'covered', label: 'With' },
              { value: 'bare', label: 'Without' },
            ]}
            onChange={(compare) => c.set({ compare })}
          />
        )}
        <RunChoices view={view} />
        {c.show === 'wave' && fields && (
          <PlayButton playing={c.playing} onChange={() => c.set({ playing: !c.playing })} />
        )}
        <dl>
          {now.with && (
            <Readout name="Gain with the radome">{fixed(now.with.gain_dbi, 1, 'dBi')}</Readout>
          )}
          {now.without && (
            <Readout name={now.with ? 'Gain without it' : 'Gain'}>
              {fixed(now.without.gain_dbi, 1, 'dBi')}
            </Readout>
          )}
          {now.with && <Readout name="Loss from the radome">{fixed(now.loss_db, 2, 'dB')}</Readout>}
          {view.meshes.radome && (
            <Readout name="Wall">
              {length(view.meshes.radome.thickness_m)}, {view.meshes.radome.layers.length}{' '}
              {view.meshes.radome.layers.length === 1 ? 'layer' : 'layers'}
            </Readout>
          )}
        </dl>
        {!wall && fields && (
          <p className="note">
            Plain areas are within {length(Math.max(...planes.map((p) => p.margin_m)))} of a surface
            or inside a solid body. The solver has no field there that can be trusted.
          </p>
        )}
      </div>
    </div>
  );
}

function Legend(props: {
  show: Show;
  theme: 'light' | 'dark';
  range: { low: number; high: number; mean: number } | null;
  top: number | null;
}) {
  const { show, range, top } = props;
  const ends: [string, string, string] | null =
    show === 'wave'
      ? top === null
        ? null
        : [fixed(-top, 1), 'Electric field now (V/m, half a watt in)', fixed(top, 1, 'V/m')]
      : show === 'strength'
        ? top === null
          ? null
          : ['\u221240', 'Field strength, against the peak without a radome', fixed(0, 0, 'dB')]
        : range && show === 'phase'
          ? [
              degrees(range.low),
              `Phase, relative to its mean of ${degrees(range.mean)}`,
              degrees(range.high),
            ]
          : range && show === 'loss'
            ? [fixed(range.low, 1), 'Loss passing through the wall', fixed(range.high, 2, 'dB')]
            : range && [
                degrees(range.low),
                'Angle of arrival on the wall (0\u00b0 is straight on)',
                degrees(range.high),
              ];
  if (!ends) return null;
  const ramp = show === 'wave' || show === 'phase' ? 'wave' : 'amount';
  return (
    <div className="legend">
      <span>{ends[1]}</span>
      <i style={{ background: gradient(ramp, props.theme) }} />
      <span>{ends[0]}</span>
      <span>{ends[2]}</span>
    </div>
  );
}
