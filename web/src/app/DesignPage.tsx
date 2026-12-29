/** The design on the left; what it looks like and what the planner makes of it on the right. */

import { useEffect, useRef, useState } from 'react';
import { useStage } from '../scene/useStage';
import { drawParts, windowFor } from '../scene/parts';
import { wavelength } from '../physics/steer';
import { useChoices } from '../store';
import { Choice } from '../ui/controls';
import { fixed, frequency, sentence } from '../ui/format';
import { Plot } from '../ui/Plot';
import { DesignForm } from './DesignForm';
import { type Form, type Limits, type Problem, write } from './design';
import { NumberField } from './fields';
import { cancel, openRun, savesFields, setLimits, solve, useApp } from './state';

export function DesignPage({ problem }: { problem: Problem }) {
  return (
    <div className="design">
      <DesignForm problem={problem} />
      <main>
        <Preview problem={problem} />
        <div className="under">
          <Verdict />
          <Wall />
          <Share problem={problem} />
        </div>
      </main>
    </div>
  );
}

function Preview({ problem }: { problem: Problem }) {
  const { theme } = useChoices();
  const { shown, planned } = useApp();
  const { canvas, stage, error } = useStage();
  const aimed = useRef<number[] | null>(null);
  const lam = wavelength(Math.max(...problem.frequencies_hz));
  useEffect(() => {
    if (!stage || !shown) return;
    stage.setTheme(theme);
    stage.setCases(['covered']);
    // of the places where a gimbal puts the antenna, the first; a mesh of an array has no such tags
    const position = shown.array.regions[0]?.startsWith('beam ') ? 0 : undefined;
    drawParts(stage, shown, lam, problem.scan?.phi_deg[0] ?? 0, undefined, position);
    // aim again when the thing to look at has another size, not while a number changes a little
    const { a, b } = windowFor(shown);
    const next = [(a[1] ?? 0) / lam, (b[0] ?? 0) / lam, (b[1] ?? 0) / lam];
    const size = (next[2] ?? 0) - (next[1] ?? 0);
    if (
      !aimed.current ||
      next.some((x, i) => Math.abs(x - (aimed.current?.[i] ?? 0)) > 0.1 * size)
    ) {
      stage.look();
      aimed.current = next;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- a new design brings new meshes
  }, [stage, shown, theme]);
  return (
    <div className="stage preview">
      <canvas ref={canvas} role="img" aria-label="The design, as it would be meshed" />
      {error && <p className="note over">{error}</p>}
      {!planned?.meshes && shown && <p className="speed">The last design that could be built.</p>}
    </div>
  );
}

function minutes(m: number): string {
  if (m < 0.2) return 'a few seconds';
  if (m < 1.5) return 'about a minute';
  return `about ${Math.round(m)} minutes`;
}

/** Which solver does which part, as in "Array: method of moments, radome: thin sheet". */
const solvers = (by: Record<string, string>): string =>
  sentence(
    Object.entries(by)
      .map(([part, how]) => `${part}: ${how}`)
      .join(', '),
  );

const ENDED: Record<string, string> = {
  failed: 'failed',
  refused: 'was refused',
  cancelled: 'was cancelled',
};

function Verdict() {
  const app = useApp();
  const { planned, planError, faults, name, runs, jobs, starting } = app;
  const [clash, setClash] = useState<{ name: string; text: string } | null>(null);
  // the newest one, which may be of an earlier design, so it is always named
  const job = jobs.find((j) => j.state === 'running') ?? jobs[jobs.length - 1];
  const running = job?.state === 'running';
  const plan = planned?.plan;
  const ready = !!plan?.feasible && !running && !starting && faults.length === 0 && !!name;
  const go = (replace: boolean): void => {
    setClash(null);
    void solve(replace).then((text) => setClash(text === null ? null : { name, text }));
  };
  return (
    <section className="verdict-box" aria-label="Plan">
      <div role="status">
        {app.problem?.near_field?.path === '' ? (
          <>
            <h2>No near-field file yet</h2>
            <p>Type its name above to see whether it can be solved.</p>
          </>
        ) : planError ? (
          <>
            <h2 className="bad">This cannot be planned</h2>
            <p>{sentence(planError)}</p>
          </>
        ) : !plan ? (
          <h2 className="muted">Planning</h2>
        ) : plan.feasible && plan.chosen ? (
          <>
            <h2>
              Can be solved, with an expected error of{' '}
              {fixed(plan.chosen.expected_error_db, 1, 'dB')}
            </h2>
            <p>
              {sentence(minutes(plan.chosen.estimated_minutes))} for{' '}
              {plan.chosen.unknowns.toLocaleString('en')} unknowns and{' '}
              {fixed(plan.chosen.memory_gb, 1, 'GB')} of memory. {solvers(plan.chosen.solvers)}.
            </p>
          </>
        ) : (
          <>
            <h2 className="bad">Refused: no solver here can do this well enough</h2>
            <ul>
              {plan.alternatives.map((a) => (
                <li key={solvers(a.solvers)}>
                  {solvers(a.solvers)}: {a.why_not.join('; ')}.
                </li>
              ))}
            </ul>
          </>
        )}
        {plan && plan.notes.length > 0 && (
          <ul className="note">
            {plan.notes.map((n) => (
              <li key={n}>{sentence(n)}</li>
            ))}
          </ul>
        )}
      </div>
      {faults.length > 0 && (
        <p className="bad">One of the fields has a value that cannot be used. Correct it first.</p>
      )}
      <div className="go">
        <div className="field wide">
          <label htmlFor="run-name">Name of the run</label>
          <span className="box">
            <input
              id="run-name"
              type="text"
              value={name}
              spellCheck={false}
              disabled={running}
              onChange={(e) => {
                useApp.setState({ name: e.target.value.replace(/[^A-Za-z0-9_-]/g, '-') });
              }}
            />
          </span>
        </div>
        <label className="check">
          <input
            type="checkbox"
            checked={savesFields(app)}
            disabled={!!planned?.fields_refused}
            onChange={(e) => useApp.setState({ fields: e.target.checked })}
          />
          Save the wave (takes longer)
        </label>
        <button type="button" className="main" disabled={!ready} onClick={() => go(false)}>
          Solve
        </button>
      </div>
      {planned?.fields_refused && (
        <p className="note">The wave cannot be saved: {planned.fields_refused}.</p>
      )}
      {clash?.name === name && (
        <p className="clash" role="alert">
          {sentence(clash.text)}.{' '}
          <button type="button" className="plain" disabled={!ready} onClick={() => go(true)}>
            Replace it
          </button>
        </p>
      )}
      {job && (
        <div className={`job ${job.state}`} role="status">
          {running ? (
            <>
              <progress aria-label="Solving" />
              <p>
                {job.job}: {job.progress || 'starting'}, {Math.round(job.elapsed_s)} s
              </p>
              <button type="button" className="plain" onClick={() => void cancel(job.job)}>
                Cancel
              </button>
            </>
          ) : job.state === 'finished' ? (
            <>
              <p>
                {job.job} finished in {Math.round(job.elapsed_s)} s.{' '}
                {sentence(runs.find((r) => r.run_id === job.job)?.label ?? '')}.
              </p>
              <button type="button" className="main" onClick={() => void openRun(job.job)}>
                Look at it
              </button>
            </>
          ) : (
            <p className="bad">
              {job.job} {ENDED[job.state]}. {sentence(job.error ?? '')}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

const LIMITS: Limits = { thickness_m: 5e-5, eps_r: 0.02 };

function Wall() {
  const { wall, wallOf, wallError, problem, limits, unit } = useApp();
  const [at, setAt] = useState(0);
  const row = wall?.rows[Math.min(at, wall.rows.length - 1)];
  // without limits, whatever is wrong with the wall is in the plan already
  if (!row && !(limits && wallError)) return null;
  const small = unit === 'in' ? { scale: 0.0254, unit: 'in' } : { scale: 1e-3, unit: 'mm' };
  return (
    <section className={wallOf === problem ? undefined : 'stale'}>
      {wall && row ? (
        <>
          {wall.rows.length > 1 && (
            <Choice
              label="Frequency"
              value={at}
              options={wall.rows.map((x, i) => ({ value: i, label: frequency(x.frequency_hz) }))}
              onChange={setAt}
            />
          )}
          <Plot
            title={`Loss of the flat wall at ${frequency(row.frequency_hz)}`}
            yLabel="dB"
            yUnit="dB"
            xLabel="Angle of arrival (0° is straight on)"
            x={wall.incidence_deg}
            series={(['te', 'tm'] as const).map((p, i) => ({
              name: p.toUpperCase(),
              colour: `var(--series-${i + 1})`,
              dashed: i === 1,
              y: row.loss[p],
              band: limits ? [row.low[p], row.high[p]] : undefined,
            }))}
            yRange={[0, 6]}
            height={210}
          />
        </>
      ) : (
        <p className="bad">{sentence(wallError ?? '')}.</p>
      )}
      <div className="limits">
        <label className="check">
          <input
            type="checkbox"
            checked={limits !== null}
            onChange={(e) => setLimits(e.target.checked ? LIMITS : null)}
          />
          Show what manufacturing limits do
        </label>
        {limits && (
          <>
            <NumberField
              label="Each thickness, either way"
              value={limits.thickness_m}
              {...small}
              least={0}
              aside
              onChange={(thickness_m) => setLimits({ ...limits, thickness_m })}
            />
            <NumberField
              label="Each permittivity, either way"
              value={limits.eps_r}
              scale={0.01}
              unit="%"
              least={0}
              aside
              onChange={(eps_r) => setLimits({ ...limits, eps_r })}
            />
            <p className="note">
              The band holds the lowest and highest loss found among walls within these limits, with
              every layer off by its own amount.
            </p>
          </>
        )}
      </div>
    </section>
  );
}

function Share({ problem }: { problem: Problem }) {
  const app = useApp();
  const [form, setForm] = useState<Form>('command');
  const [copied, setCopied] = useState(false);
  const text = write(form, problem, app.name || 'design', savesFields(app));
  return (
    <details className="share">
      <summary>Use this design elsewhere</summary>
      <div className="row">
        <Choice
          hideLabel
          label="Form"
          value={form}
          options={[
            { value: 'command', label: 'Command line' },
            { value: 'python', label: 'Python' },
            { value: 'json', label: 'JSON' },
          ]}
          onChange={(value) => {
            setForm(value);
            setCopied(false);
          }}
        />
        <button
          type="button"
          className="plain"
          onClick={() => {
            navigator.clipboard.writeText(text).then(
              () => setCopied(true),
              () => setCopied(false),
            );
          }}
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre tabIndex={0}>{text}</pre>
    </details>
  );
}
