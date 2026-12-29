/** Why the numbers should be believed, how far, and what nobody has checked. */

import type { Run } from '../data/types';
import { fixed, frequency, sentence } from '../ui/format';

export function EvidenceView({ run }: { run: Run }) {
  const { view, summary, problem } = run;
  const { plan, results } = summary;
  const warnings = results.flatMap((r) =>
    r.warnings.map((w) => (results.length > 1 ? `${frequency(r.frequency_hz)}: ${w}` : w)),
  );
  return (
    <div className="page prose">
      <h2>How this was solved</h2>
      <p>
        The error expected for the gain of the main beam is {fixed(view.expected_error_db, 1, 'dB')}
        , against a goal of {fixed(plan.accuracy_goal_db, 1, 'dB')}. It comes from the comparisons
        below, not from this run.
      </p>
      <div className="table">
        <table>
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Solver</th>
              <th scope="col">Error in tests</th>
              <th scope="col">Compared with</th>
              <th scope="col">Simplified</th>
            </tr>
          </thead>
          <tbody>
            {plan.domains.map((d) => (
              <tr key={d.domain}>
                <th scope="row">{sentence(d.domain)}</th>
                <td>{sentence(d.solver)}</td>
                <td>{fixed(d.measured_error_db, 1, 'dB')}</td>
                <td>{sentence(d.evidence)}</td>
                <td>{d.approximations.map(sentence).join('. ') || 'Nothing listed'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>Checks after solving</h3>
      {view.failed_checks.length ? (
        <ul className="bad">
          {view.failed_checks.map((f) => (
            <li key={f}>{sentence(f)}</li>
          ))}
        </ul>
      ) : (
        <p>All passed.</p>
      )}
      {warnings.length > 0 && (
        <>
          <h3>Warnings</h3>
          <ul>
            {warnings.map((w) => (
              <li key={w}>{sentence(w)}</li>
            ))}
          </ul>
        </>
      )}
      <h3>Limits of what is shown</h3>
      <ul>
        {[...view.notes, ...plan.notes].map((n) => (
          <li key={n}>{sentence(n)}</li>
        ))}
      </ul>
      <h3>Run it again</h3>
      <p>
        Save this as <code>problem.json</code> and use{' '}
        <code>edgecem run problem.json --fields</code>. The hash of the problem is{' '}
        <code className="hash">{view.problem_sha256}</code>.
      </p>
      <details>
        <summary>The problem as JSON</summary>
        <pre>{JSON.stringify(problem, null, 2)}</pre>
      </details>
      <p>
        Solved with{' '}
        {Object.entries(view.software)
          .map(([name, v]) => `${name === 'edgecem' ? 'EdgeCEM' : name} ${v}`)
          .join(', ')}
        , {plan.chosen.unknowns.toLocaleString('en')} unknowns, {plan.chosen.precision} precision.
      </p>
    </div>
  );
}
