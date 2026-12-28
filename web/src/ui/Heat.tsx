/** A map of one quantity over two, with the value under the pointer. */

import { useEffect, useRef, useState } from 'react';
import { lut, gradient, type Theme } from '../physics/colour';
import { niceTicks, useWidth } from './Plot';
import { fixed } from './format';

interface HeatProps {
  title: string;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  /** Rows of constant y. */
  z: ArrayLike<number>;
  top: number;
  unit: string;
  xLabel: string;
  yLabel: string;
  yText: (y: number) => string;
  yMarks: number[];
  theme: Theme;
  chosen: { x: number; y: number };
  onChoose: (x: number, y: number) => void;
}

const PAD = { left: 56, right: 12, top: 8, bottom: 38 };

export function Heat(props: HeatProps) {
  const { x, y, z, top, theme } = props;
  const [ref, width] = useWidth<HTMLElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [near, setNear] = useState<{ i: number; j: number } | null>(null);
  const height = Math.min(320, Math.max(220, 0.62 * width));
  const [w, h] = [width - PAD.left - PAD.right, height - PAD.top - PAD.bottom];

  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context) return;
    const image = context.createImageData(x.length, y.length);
    const table = lut('amount', theme);
    for (let j = 0; j < y.length; j++) {
      for (let i = 0; i < x.length; i++) {
        const v = z[j * x.length + i] ?? 0;
        const k = 4 * Math.round(255 * Math.min(Math.max(v / top, 0), 1));
        const at = 4 * ((y.length - 1 - j) * x.length + i);
        image.data.set(table.subarray(k, k + 4), at);
      }
    }
    context.putImageData(image, 0, 0);
  }, [x, y, z, top, theme]);

  const ends = (v: ArrayLike<number>): [number, number] => [v[0] ?? 0, v[v.length - 1] ?? 1];
  const [x0, x1] = ends(x);
  const [y0, y1] = ends(y);
  const px = (v: number): number => PAD.left + ((v - x0) / (x1 - x0)) * w;
  const py = (v: number): number => PAD.top + h - ((v - y0) / (y1 - y0)) * h;
  const index = (share: number, n: number): number =>
    Math.min(Math.max(Math.round(share * (n - 1)), 0), n - 1);
  const under = (e: React.MouseEvent): { i: number; j: number } => {
    const box = e.currentTarget.getBoundingClientRect();
    return {
      i: index((e.clientX - box.left - PAD.left) / w, x.length),
      j: index(1 - (e.clientY - box.top - PAD.top) / h, y.length),
    };
  };
  const at = near ?? {
    i: index((props.chosen.x - x0) / (x1 - x0), x.length),
    j: index((props.chosen.y - y0) / (y1 - y0), y.length),
  };
  const move = (di: number, dj: number): void => {
    const i = Math.min(Math.max(at.i + di, 0), x.length - 1);
    const j = Math.min(Math.max(at.j + dj, 0), y.length - 1);
    props.onChoose(x[i] ?? 0, y[j] ?? 0);
  };
  return (
    <figure className="plot heat" ref={ref}>
      <figcaption>
        <strong>{props.title}</strong>
        <span className="value" role="status">
          {`${fixed(x[at.i], 0, '°')}, ${props.yText(y[at.j] ?? 0)}: `}
          <b>{fixed(z[at.j * x.length + at.i], 2, props.unit)}</b>
        </span>
      </figcaption>
      <div style={{ position: 'relative', height }}>
        <canvas
          ref={canvas}
          width={x.length}
          height={y.length}
          style={{ left: PAD.left, top: PAD.top, width: w, height: h }}
        />
        <svg
          width={width}
          height={height}
          role="application"
          aria-label={`${props.title}. Arrow keys move the point that is read.`}
          tabIndex={0}
          className="pickable"
          onPointerMove={(e) => setNear(under(e))}
          onPointerLeave={() => setNear(null)}
          onClick={(e) => {
            const to = under(e); // a tap sends no move before it
            props.onChoose(x[to.i] ?? 0, y[to.j] ?? 0);
          }}
          onKeyDown={(e) => {
            const by = {
              ArrowRight: [1, 0],
              ArrowLeft: [-1, 0],
              ArrowUp: [0, 1],
              ArrowDown: [0, -1],
            }[e.key];
            if (!by) return;
            e.preventDefault();
            setNear(null);
            move(by[0] ?? 0, by[1] ?? 0);
          }}
        >
          {niceTicks(y0, y1, 5).map((t) => (
            <text key={t} x={PAD.left - 7} y={py(t) + 4} textAnchor="end">
              {props.yText(t)}
            </text>
          ))}
          {niceTicks(x0, x1, Math.max(3, w / 80)).map((t) => (
            <text key={t} x={px(t)} y={PAD.top + h + 17} textAnchor="middle">
              {fixed(t, 0, '°')}
            </text>
          ))}
          <text className="axis" x={PAD.left + w} y={height - 4} textAnchor="end">
            {props.xLabel}
          </text>
          {props.yMarks.map((f) => (
            <line key={f} className="mark" x1={PAD.left} x2={PAD.left + w} y1={py(f)} y2={py(f)} />
          ))}
          <circle className="reticle" cx={px(x[at.i] ?? 0)} cy={py(y[at.j] ?? 0)} r={6} />
        </svg>
      </div>
      <div className="legend flat">
        <i style={{ background: gradient('amount', theme) }} />
        <span>0</span>
        <span>{fixed(top, 0, props.unit)} and more</span>
      </div>
    </figure>
  );
}
