/** The wave under a radome. The wall can be pulled, and the beam can be dragged. */

import { useEffect, useMemo, useRef } from 'react';
import { unfold } from '../data/decode';
import type { Design, Explore } from '../data/types';
import { faces } from '../physics/section';
import { percentile, planeBeam, radians, wavelength } from '../physics/steer';
import { useStage } from '../scene/useStage';
import { useChoices } from '../store';
import { antenna, profile, revolve } from './model';

const PULL = 0.2; // metres of wall for each metre that the pointer moves
const CYCLES = 0.6; // per second on screen

interface PictureProps {
  data: Explore;
  design: Design;
  theta: number;
  bare: boolean;
  onSteer: ((theta: number) => void) | null;
  onPull: ((thickness: number) => void) | null;
}

type Drag =
  | { kind: 'steer' }
  | { kind: 'pull'; from: [number, number]; normal: [number, number]; thickness: number };

export function Picture({ data, design, theta, bare, onSteer, onPull }: PictureProps) {
  const { theme, playing } = useChoices();
  const { canvas, stage, error } = useStage();
  const drag = useRef<Drag | null>(null);
  const lam = wavelength(data.frequency_hz);
  const drawn = data.shapes[design.shape];
  const phi = drawn.bare.phi_deg;
  const line = useMemo(() => profile(drawn), [drawn]);
  const shell = useMemo(() => revolve(drawn), [drawn]);
  const open = useMemo(() => unfold(drawn.bare), [drawn]);
  const plane = useMemo(() => unfold(design.plane), [design]);
  const top = open.b.data[open.b.data.length - 1] ?? 0;
  const reach = 0.86 * top;

  useEffect(() => {
    if (!stage) return;
    stage.setTheme(theme);
    stage.setFrame(lam, phi, { a: open.a.data, b: open.b.data });
    stage.setSolid('array', antenna(data.array, lam), 'metal');
  }, [stage, data, theme, lam, phi, open]);

  useEffect(() => {
    stage?.look(16, 10);
  }, [stage, open]);

  useEffect(() => {
    stage?.setCases([bare ? 'bare' : 'covered']);
  }, [stage, bare]);

  useEffect(() => {
    if (!stage) return;
    const edges = faces(design.layers.map((x) => x.thickness_m));
    const layers = design.layers.map((x, i) => ({
      inner: edges[i] ?? 0,
      outer: edges[i + 1] ?? 0,
      eps_r: x.eps_r,
    }));
    stage.setRadome(shell, [line], layers);
  }, [stage, design, shell, line, theme]);

  useEffect(() => {
    if (!stage) return;
    const alone = planeBeam(open, data.frequency_hz, theta);
    const covered = planeBeam(plane, data.frequency_hz, theta, alone.polarization);
    const look = { top: percentile(alone.magnitude, 0.97), strength: false, contrast: 1 };
    const window = { a: open.a.data, b: open.b.data };
    stage.setSlice('bare', window, alone, look);
    stage.setSlice('covered', window, covered, look);
  }, [stage, data, open, plane, theta, theme]);

  const steering = onSteer !== null;
  useEffect(() => {
    stage?.setBeam(steering ? theta : null, lam, reach);
  }, [stage, steering, theta, lam, reach, theme]);

  useEffect(() => {
    stage?.setSpeed(playing ? CYCLES : 0);
  }, [stage, playing]);

  /** What a press at this point would take hold of. */
  const under = (e: React.PointerEvent): Drag | null => {
    const p = stage?.pick(e.clientX, e.clientY);
    if (!p) return null;
    const near = e.pointerType === 'mouse' ? 0.35 * lam : 0.6 * lam;
    const t = radians(theta);
    if (onSteer && Math.hypot(p.s - reach * Math.sin(t), p.z - reach * Math.cos(t)) < 1.4 * near) {
      return { kind: 'steer' };
    }
    if (!onPull || bare) return null;
    let [best, at] = [near, -1];
    line.points.forEach(([s, z], i) => {
      const d = Math.hypot(p.s - s, p.z - z);
      if (d < best) [best, at] = [d, i];
    });
    const normal = line.normals[at];
    if (!normal) return null;
    return { kind: 'pull', from: [p.s, p.z], normal, thickness: design.thickness_m };
  };
  const move = (e: React.PointerEvent): void => {
    const held = drag.current;
    if (!held) {
      e.currentTarget.classList.toggle('holds', under(e) !== null);
      return;
    }
    const p = stage?.pick(e.clientX, e.clientY);
    if (!p) return;
    if (held.kind === 'steer') {
      const most = data.steer_deg[data.steer_deg.length - 1] ?? 0;
      const angle = Math.round((Math.atan2(p.s, Math.max(p.z, 1e-9)) * 180) / Math.PI);
      onSteer?.(Math.min(Math.max(angle, -most), most));
    } else {
      const out = (p.s - held.from[0]) * held.normal[0] + (p.z - held.from[1]) * held.normal[1];
      onPull?.(held.thickness + PULL * out);
    }
  };
  const release = (): void => {
    drag.current = null;
    stage?.setTurning(true);
  };
  const slower = Math.round(data.frequency_hz / CYCLES / 1e9);
  return (
    <div
      className="stage"
      onPointerDownCapture={(e) => {
        drag.current = under(e);
        if (drag.current) {
          stage?.setTurning(false);
          e.currentTarget.setPointerCapture(e.pointerId);
        }
      }}
      onPointerMove={move}
      onPointerUp={release}
      onPointerCancel={release}
    >
      <canvas
        ref={canvas}
        role="img"
        aria-label={`The wave ${bare ? 'with no radome' : 'under the radome'}, cut through the middle`}
      />
      {error && <p className="note over">{error} The numbers beside it still work.</p>}
      <p className="speed">
        {playing
          ? `Really ${data.frequency_hz / 1e9} billion waves a second. Shown ${slower} billion times slower.`
          : 'The wave, frozen at one moment.'}
      </p>
    </div>
  );
}
