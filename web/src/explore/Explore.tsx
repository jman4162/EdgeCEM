/** Radomes to play with. Every number comes from solver results in gallery.json. */

import { useMemo, useState } from 'react';
import type { Construction, Design, Explore as Data, Shape } from '../data/types';
import { wavelength } from '../physics/steer';
import { useChoices } from '../store';
import { Choice, PlayButton, Slider } from '../ui/controls';
import { degrees, fixed, mm } from '../ui/format';
import { Plot, type Series } from '../ui/Plot';
import { Trust } from '../ui/Trust';
import { Challenge } from './Challenge';
import { Lens } from './Lens';
import { type Lesson, type LessonId, LESSONS } from './lessons';
import { explain, find, lossAt, percent, steps } from './model';
import { Picture } from './Picture';

const FIRST = LESSONS[0] as Lesson;

export function Explore({ data }: { data: Data }) {
  const { playing, set } = useChoices();
  const [id, setId] = useState<LessonId>('thickness');
  const lesson = LESSONS.find((l) => l.id === id) ?? FIRST;
  const [shape, setShape] = useState<Shape>(FIRST.start.shape);
  const [construction, setConstruction] = useState<Construction>('solid');
  const [thickness, setThickness] = useState(FIRST.start.thickness_m ?? 0);
  const [theta, setTheta] = useState(0);
  const [bare, setBare] = useState(false);
  const [tried, setTried] = useState<ReadonlySet<Design>>(
    () => new Set([find(data, 'dome', 'solid', FIRST.start.thickness_m ?? 0)]),
  );
  const design = find(data, shape, construction, thickness);
  const lam = wavelength(data.frequency_hz);

  const choose = (next: {
    shape?: Shape;
    construction?: Construction;
    thickness?: number;
  }): void => {
    const d = find(
      data,
      next.shape ?? shape,
      next.construction ?? construction,
      next.thickness ?? thickness,
    );
    setShape(d.shape);
    setConstruction(d.construction);
    setThickness(d.thickness_m);
    setTried((old) => (old.has(d) ? old : new Set(old).add(d)));
  };
  const begin = (next: Lesson): void => {
    const { start } = next;
    setId(next.id);
    setTheta(start.theta);
    setBare(false);
    choose({ shape: start.shape, construction: start.construction, thickness: start.thickness_m });
  };

  const sizes = steps(data, shape, construction);
  const at = sizes.indexOf(design.thickness_m);
  const extra = construction === 'sandwich' ? 2 * data.materials.skin_m : 0;
  return (
    <>
      <Trust of={design} />
      <main className="explore">
        <Picture
          data={data}
          design={design}
          theta={theta}
          bare={bare}
          onSteer={lesson.steer ? setTheta : null}
          onPull={lesson.wall ? (t) => choose({ thickness: t }) : null}
        />
        <div className="bench">
          <nav aria-label="Lessons" className="lessons">
            {LESSONS.map((l) => (
              <button
                key={l.id}
                type="button"
                aria-current={l.id === id ? 'step' : undefined}
                onClick={() => begin(l)}
              >
                {l.tab}
              </button>
            ))}
          </nav>
          <div className="words">
            <h2>{lesson.title}</h2>
            {lesson.text.map((p) => (
              <p key={p}>{p}</p>
            ))}
          </div>
          {id === 'nose' && (
            <Choice
              label="Shape"
              value={shape}
              options={[
                { value: 'nose', label: 'Nose cone' },
                { value: 'dome', label: 'Dome' },
              ]}
              onChange={(value) => choose({ shape: value })}
            />
          )}
          {id === 'challenge' && (
            <Choice
              label="Wall"
              value={construction}
              options={[
                { value: 'solid', label: 'Solid' },
                { value: 'sandwich', label: 'Sandwich' },
              ]}
              onChange={(value) => choose({ construction: value })}
            />
          )}
          {lesson.wall && (
            <>
              <Lens
                layers={design.layers}
                wavelength={lam}
                most={(sizes[sizes.length - 1] ?? 0) + extra}
                onDrag={(total) => choose({ thickness: total - extra })}
              />
              <Slider
                label={construction === 'solid' ? 'Thickness of the wall' : 'Thickness of the foam'}
                value={at}
                min={0}
                max={sizes.length - 1}
                step={1}
                text={mm(design.thickness_m)}
                onChange={(i) => choose({ thickness: sizes[i] ?? design.thickness_m })}
              />
            </>
          )}
          {lesson.steer && (
            <Slider
              label="Direction of the beam"
              value={theta}
              min={-(data.steer_deg[data.steer_deg.length - 1] ?? 0)}
              max={data.steer_deg[data.steer_deg.length - 1] ?? 0}
              step={1}
              text={degrees(theta)}
              onChange={setTheta}
            />
          )}
          {id === 'challenge' && <Challenge data={data} design={design} />}
          <Gauge design={design} loss={lossAt(design, data, theta)} />
          {lesson.wall && <p className="insight">{explain(design, lam)}</p>}
          <div className="row">
            <PlayButton playing={playing} onChange={() => set({ playing: !playing })} />
            <button type="button" className="plain" onClick={() => setBare(!bare)}>
              {bare ? 'Put the radome back' : 'Take the radome off'}
            </button>
          </div>
          {(id === 'thickness' || id === 'sandwich') && (
            <Tried
              data={data}
              design={design}
              tried={tried}
              onPick={(t) => choose({ thickness: t })}
            />
          )}
          {(id === 'steer' || id === 'nose') && (
            <Angles
              data={data}
              design={design}
              theta={theta}
              both={id === 'nose'}
              onPick={setTheta}
            />
          )}
        </div>
      </main>
    </>
  );
}

/** How much of the beam is left, and how far off that number may be. */
export function Gauge({ design, loss }: { design: Design; loss: number }) {
  const value = percent(loss);
  const error = design.expected_error_db;
  // a wall adds no power, so more than 100% can only come from a beam that got narrower
  const [low, high] = [
    percent(loss + error),
    Math.min(percent(loss - error), Math.max(value, 100)),
  ];
  const rough = design.status !== 'ok';
  return (
    <div className={rough ? 'gauge rough' : 'gauge'} role="status">
      <p>
        <strong>{fixed(value, 0, '%')}</strong> as strong as with no radome
      </p>
      <div className="bar" aria-hidden="true">
        <i style={{ width: `${Math.min(value, 100)}%` }} />
        <b style={{ left: `${low}%`, width: `${Math.min(high, 100) - low}%` }} />
      </div>
      <p className="note">
        {rough
          ? 'Walls like this one gave our solver trouble in tests, so take the number as a rough guide.'
          : `Our solver is not perfect. The true number should lie between ${fixed(low, 0, '%')} and ${fixed(high, 0, '%')}.`}
        {value >= 100.5 &&
          ' More than 100% means that the wall squeezed the beam a little, or that the solver is a little off.'}
      </p>
    </div>
  );
}

/** Beam strength against thickness, for the walls tried so far. */
function Tried(props: {
  data: Data;
  design: Design;
  tried: ReadonlySet<Design>;
  onPick: (thickness: number) => void;
}) {
  const { data, design, tried } = props;
  const [all, setAll] = useState(false);
  const family = useMemo(
    () =>
      steps(data, design.shape, design.construction).map((t) =>
        find(data, design.shape, design.construction, t),
      ),
    [data, design.shape, design.construction],
  );
  const seen = family.filter((d) => all || tried.has(d));
  const pick = (wanted: boolean): (number | null)[] =>
    family.map((d) =>
      seen.includes(d) && (d.status === 'ok') === wanted ? percent(d.loss_db[0] ?? NaN) : null,
    );
  const series: Series[] = [
    { name: 'Checked', colour: 'var(--series-1)', y: pick(true) },
    { name: 'Rough guide', colour: 'var(--series-2)', y: pick(false), dashed: true },
  ];
  return (
    <div>
      <Plot
        title="Your results"
        yLabel="% of the beam"
        yUnit="%"
        xLabel={
          design.construction === 'solid'
            ? 'Thickness of the wall (mm)'
            : 'Thickness of the foam (mm)'
        }
        xUnit=" mm"
        x={family.map((d) => d.thickness_m * 1000)}
        series={series.filter((s) => Array.from(s.y).some((v) => v !== null))}
        yRange={[50, 110]}
        digits={0}
        height={190}
        points
        onPick={(mm) => props.onPick(mm / 1000)}
        mark={{ x: design.thickness_m * 1000, name: 'now' }}
      />
      {seen.length < family.length && (
        <button type="button" className="plain" onClick={() => setAll(true)}>
          {`Show all ${family.length} (you have tried ${seen.length})`}
        </button>
      )}
    </div>
  );
}

/** Beam strength against direction, for one shape or for both with the same wall. */
export function Angles(props: {
  data: Data;
  design: Design;
  theta: number;
  both: boolean;
  onPick: (theta: number) => void;
}) {
  const { data, design } = props;
  const other = find(
    data,
    design.shape === 'dome' ? 'nose' : 'dome',
    design.construction,
    design.thickness_m,
  );
  const names = { dome: 'Dome', nose: 'Nose cone' };
  const colours = { dome: 'var(--series-1)', nose: 'var(--series-2)' };
  const shown = props.both
    ? [design, other].sort((a, b) => a.shape.localeCompare(b.shape))
    : [design];
  return (
    <Plot
      title="Beam strength in each direction"
      yLabel="% of the beam"
      yUnit="%"
      xLabel="Angle from straight ahead"
      x={data.steer_deg}
      series={shown.map((d) => ({
        name: names[d.shape],
        colour: colours[d.shape],
        y: d.loss_db.map(percent),
        dashed: d.shape === 'nose' && props.both,
      }))}
      yRange={[50, 110]}
      digits={0}
      height={190}
      mark={{ x: Math.abs(props.theta), name: 'now' }}
      onPick={props.onPick}
    />
  );
}
