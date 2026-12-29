/** Line plots in SVG: a crosshair with values, arrow keys, and the numbers as a table. */

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { fixed } from './format';

export interface Series {
  name: string;
  /** CSS colour, usually one of the `--series` variables. */
  colour: string;
  y: ArrayLike<number | null>;
  dashed?: boolean;
  /** Lowest and highest value it may take, drawn as a shaded band. */
  band?: [ArrayLike<number>, ArrayLike<number>];
}

interface PlotProps {
  title: string;
  x: ArrayLike<number>;
  series: Series[];
  xLabel: string;
  yLabel: string;
  xUnit?: string;
  yUnit: string;
  digits?: number;
  height?: number;
  yRange?: [number, number];
  xTicks?: number[];
  /** A vertical line, such as the commanded direction. */
  mark?: { x: number; name: string };
  onPick?: (x: number) => void;
  points?: boolean;
}

const PAD = { left: 48, right: 14, top: 12, bottom: 38 };

export function niceTicks(low: number, high: number, about: number): number[] {
  const span = high - low;
  if (!(span > 0)) return [low];
  const raw = span / about;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 5, 10].find((m) => m * power >= raw * 0.999) ?? 10) * power;
  const out: number[] = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + 1e-9 * span; k++) {
    out.push(+(k * step).toPrecision(12));
  }
  return out;
}

export function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(480);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry && entry.contentRect.width > 0) setWidth(entry.contentRect.width);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

export function Plot(props: PlotProps) {
  const { x, series, digits = 2, height = 240, xUnit = '°', mark, onPick } = props;
  const [ref, width] = useWidth<HTMLElement>();
  const [near, setNear] = useState<number | null>(null);
  const [open, setOpen] = useState(false);
  const id = useId();

  const [x0, x1] = [x[0] ?? 0, x[x.length - 1] ?? 1];
  const [y0, y1] = useMemo(() => {
    if (props.yRange) return props.yRange;
    let [low, high] = [Infinity, -Infinity];
    for (const s of series) {
      for (let i = 0; i < s.y.length; i++) {
        const v = s.y[i];
        if (v === null || v === undefined || !Number.isFinite(v)) continue;
        low = Math.min(low, v);
        high = Math.max(high, v);
      }
    }
    if (low > high) return [0, 1] as const;
    const room = Math.max(0.08 * (high - low), 10 ** -digits);
    return [low >= 0 && low < 0.4 * high ? 0 : low - room, high + room] as const;
  }, [props.yRange, series, digits]);

  const [w, h] = [width - PAD.left - PAD.right, height - PAD.top - PAD.bottom];
  const px = (v: number): number => PAD.left + ((v - x0) / (x1 - x0 || 1)) * w;
  const py = (v: number): number => PAD.top + h - ((v - y0) / (y1 - y0 || 1)) * h;
  const path = (y: Series['y']): string => {
    let [out, pen] = ['', 'M'];
    for (let i = 0; i < x.length; i++) {
      const v = y[i];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        pen = 'M';
        continue;
      }
      out += `${pen}${px(x[i] ?? 0).toFixed(1)},${py(Math.max(v, y0 - (y1 - y0))).toFixed(1)}`;
      pen = 'L';
    }
    return out;
  };
  const between = ([low, high]: NonNullable<Series['band']>): string => {
    const edge = (y: ArrayLike<number>, i: number): string =>
      `${px(x[i] ?? 0).toFixed(1)},${py(Math.min(y[i] ?? 0, y1 + (y1 - y0))).toFixed(1)}`;
    const along = Array.from(x, (_, i) => i);
    return `M${along.map((i) => edge(high, i)).join('L')}L${along
      .reverse()
      .map((i) => edge(low, i))
      .join('L')}Z`;
  };
  const closest = (at: number): number => {
    let best = 0;
    for (let i = 1; i < x.length; i++) {
      if (Math.abs((x[i] ?? 0) - at) < Math.abs((x[best] ?? 0) - at)) best = i;
    }
    return best;
  };
  const under = (e: React.MouseEvent<SVGSVGElement>): number => {
    const box = e.currentTarget.getBoundingClientRect();
    return closest(x0 + ((e.clientX - box.left - PAD.left) / w) * (x1 - x0));
  };
  const step = (by: number): void =>
    setNear((i) => Math.min(Math.max((i ?? closest(mark?.x ?? x0)) + by, 0), x.length - 1));

  const value = (s: Series, i: number): string => {
    const at = fixed(s.y[i], digits, props.yUnit);
    if (!s.band) return at;
    return `${at} (${fixed(s.band[0][i], digits)} to ${fixed(s.band[1][i], digits)})`;
  };
  const xTicks = props.xTicks ?? niceTicks(x0, x1, Math.max(3, w / 80));
  const nearX = near === null ? null : (x[near] ?? null);
  return (
    <figure className="plot" ref={ref}>
      <figcaption>
        <strong>{props.title}</strong>
        <span className="unit">{props.yLabel}</span>
        {series.length > 1 && (
          <span className="keys">
            {series.map((s) => (
              <span key={s.name} className="key">
                <svg viewBox="0 0 22 8" aria-hidden="true">
                  <line
                    x1="1"
                    y1="4"
                    x2="21"
                    y2="4"
                    style={{ stroke: s.colour }}
                    strokeDasharray={s.dashed ? '5 4' : undefined}
                  />
                </svg>
                {s.name}
              </span>
            ))}
          </span>
        )}
      </figcaption>
      <svg
        width={width}
        height={height}
        role="img"
        aria-labelledby={`${id}-say`}
        tabIndex={0}
        onPointerMove={(e) => setNear(under(e))}
        onPointerLeave={() => setNear(null)}
        onClick={(e) => onPick?.(x[under(e)] ?? 0)} // a tap sends no move before it
        onBlur={() => setNear(null)}
        onKeyDown={(e) => {
          const by = { ArrowRight: 1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[e.key];
          if (by !== undefined) {
            e.preventDefault();
            step(by);
          } else if (e.key === 'Enter' && nearX !== null) onPick?.(nearX);
        }}
        className={onPick ? 'pickable' : undefined}
      >
        <title id={`${id}-say`}>
          {`${props.title}, against ${props.xLabel}. Arrow keys read values.`}
        </title>
        <clipPath id={`${id}-clip`}>
          <rect x={PAD.left} y={PAD.top} width={Math.max(w, 0)} height={h} />
        </clipPath>
        {niceTicks(y0, y1, h / 42).map((t) => (
          <g key={t}>
            <line className="grid" x1={PAD.left} x2={PAD.left + w} y1={py(t)} y2={py(t)} />
            <text x={PAD.left - 7} y={py(t) + 4} textAnchor="end">
              {fixed(t, Math.max(0, -Math.floor(Math.log10((y1 - y0) / 4))), '')}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={px(t)} y={PAD.top + h + 17} textAnchor="middle">
            {fixed(t, Number.isInteger(t) ? 0 : 1, xUnit === '°' ? '°' : '')}
          </text>
        ))}
        <text className="axis" x={PAD.left + w} y={height - 4} textAnchor="end">
          {props.xLabel}
        </text>
        {mark && mark.x >= x0 && mark.x <= x1 && (
          <line className="mark" x1={px(mark.x)} x2={px(mark.x)} y1={PAD.top} y2={PAD.top + h} />
        )}
        <g clipPath={`url(#${id}-clip)`}>
          {series.map(
            (s) =>
              s.band && (
                <path
                  key={s.name}
                  d={between(s.band)}
                  className="band"
                  style={{ fill: s.colour }}
                />
              ),
          )}
          {series.map((s) => (
            <path
              key={s.name}
              d={path(s.y)}
              className="line"
              style={{ stroke: s.colour }}
              strokeDasharray={s.dashed ? '6 5' : undefined}
            />
          ))}
        </g>
        {props.points &&
          series.map((s) =>
            Array.from(s.y, (v, i) =>
              v === null || !Number.isFinite(v) ? null : (
                <circle
                  key={`${s.name}${i}`}
                  cx={px(x[i] ?? 0)}
                  cy={py(v)}
                  r={4}
                  style={{ fill: s.colour }}
                  className="dot"
                />
              ),
            ),
          )}
        {near !== null && nearX !== null && (
          <>
            <line className="hair" x1={px(nearX)} x2={px(nearX)} y1={PAD.top} y2={PAD.top + h} />
            {series.map((s) => {
              const v = s.y[near];
              if (v === null || v === undefined || !Number.isFinite(v) || v < y0) return null;
              return (
                <circle
                  key={s.name}
                  cx={px(nearX)}
                  cy={py(v)}
                  r={4.5}
                  style={{ fill: s.colour }}
                  className="dot"
                />
              );
            })}
          </>
        )}
      </svg>
      {near !== null && nearX !== null && (
        <div
          className="tip"
          role="status"
          style={
            px(nearX) > width / 2
              ? { right: width - px(nearX) + 10, top: PAD.top + 26 }
              : { left: px(nearX) + 10, top: PAD.top + 26 }
          }
        >
          <b>{fixed(nearX, digits > 2 ? 2 : Number.isInteger(nearX) ? 0 : 1, xUnit)}</b>
          {series.map((s) => (
            <span key={s.name}>
              <i style={{ background: s.colour }} />
              {series.length > 1 && `${s.name} `}
              {value(s, near)}
            </span>
          ))}
        </div>
      )}
      <details onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>Show the numbers</summary>
        {open && (
          <div className="table">
            <table>
              <thead>
                <tr>
                  <th scope="col">{props.xLabel}</th>
                  {series.map((s) => (
                    <th key={s.name} scope="col">
                      {s.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Array.from(x, (v, i) => (
                  <tr key={i}>
                    <th scope="row">{fixed(v, Number.isInteger(v) ? 0 : 2, xUnit)}</th>
                    {series.map((s) => (
                      <td key={s.name}>{value(s, i)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </figure>
  );
}
