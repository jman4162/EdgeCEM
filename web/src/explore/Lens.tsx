/** The wall under a magnifying glass: its layers, and how the wave is squeezed inside them. */

import { useRef } from 'react';
import type { WallLayer } from '../data/types';
import { fixed } from '../ui/format';
import { useWidth } from '../ui/Plot';

const HEIGHT = 132;

interface LensProps {
  layers: WallLayer[];
  wavelength: number;
  /** Total wall thickness at the far end of the drag, in metres. */
  most: number;
  onDrag: (total: number) => void;
}

export function Lens({ layers, wavelength, most, onDrag }: LensProps) {
  const [ref, width] = useWidth<HTMLElement>();
  const held = useRef(false);
  const start = 0.2 * width;
  const scale = (0.68 * width) / most;
  const total = layers.reduce((s, x) => s + x.thickness_m, 0);
  const end = start + scale * total;

  // the phase of the wave at each point: it runs faster through a dense layer
  const points: string[] = [];
  const blocks: { x: number; w: number; dense: boolean }[] = [];
  let edge = start;
  for (const l of layers) {
    blocks.push({ x: edge, w: l.thickness_m * scale, dense: l.eps_r > 2 });
    edge += l.thickness_m * scale;
  }
  let phase = (-2 * Math.PI * start) / scale / wavelength;
  for (let x = 0; x <= width; x += 1.5) {
    const k = blocks.findIndex((b) => x >= b.x && x < b.x + b.w);
    const slow = k < 0 ? 1 : Math.sqrt(layers[k]?.eps_r ?? 1);
    phase += (2 * Math.PI * 1.5 * slow) / scale / wavelength;
    points.push(`${x.toFixed(1)},${(HEIGHT / 2 - 26 * Math.sin(phase)).toFixed(1)}`);
  }
  const follow = (e: React.PointerEvent): void => {
    const box = e.currentTarget.getBoundingClientRect();
    onDrag((e.clientX - box.left - start) / scale);
  };
  return (
    <figure className="lens" ref={ref}>
      <svg
        width={width}
        height={HEIGHT}
        role="img"
        aria-label={`The wall enlarged: ${layers.length === 1 ? 'one layer' : `${layers.length} layers`}, ${fixed(total * 1000, 2, 'mm')} in all`}
        onPointerDown={(e) => {
          held.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          follow(e);
        }}
        onPointerMove={(e) => held.current && follow(e)}
        onPointerUp={() => (held.current = false)}
        onPointerCancel={() => (held.current = false)}
      >
        {blocks.map((b, i) => (
          <rect
            key={i}
            className={b.dense ? 'dense' : 'foam'}
            x={b.x}
            y={0}
            width={b.w}
            height={HEIGHT}
          />
        ))}
        <polyline className="inside" points={points.join(' ')} />
        <g className="handle" transform={`translate(${end} ${HEIGHT / 2})`}>
          <line y1={-HEIGHT / 2} y2={HEIGHT / 2} />
          <circle r={15} />
          <path d="M-4 -5l-5 5 5 5M4 -5l5 5-5 5" />
        </g>
        <text x={8} y={HEIGHT - 9}>
          antenna
        </text>
        <text x={width - 8} y={HEIGHT - 9} textAnchor="end">
          outside
        </text>
      </svg>
    </figure>
  );
}
