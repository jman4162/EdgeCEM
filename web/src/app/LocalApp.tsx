/** The local app: design, runs, one run, and Explore. */

import { useEffect, useState } from 'react';
import { Engineer } from '../App';
import { Explore } from '../explore/Explore';
import { useChoices } from '../store';
import { sentence } from '../ui/format';
import { Api, takeToken } from './api';
import { DesignPage } from './DesignPage';
import { begin, cancel, edit, follow, openExplore, openRun, saveRun, useApp } from './state';
import type { Problem } from './design';

export function LocalApp() {
  const { page, problem, open, explore, trouble } = useApp();
  const { theme, set } = useChoices();
  const [fault, setFault] = useState<string | null>(null);
  useEffect(() => {
    begin(new Api(takeToken())).catch((error: unknown) => {
      setFault(error instanceof Error ? error.message : String(error));
    });
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  if (fault) {
    return (
      <div className="failure" role="alert">
        <h1>The app cannot start</h1>
        <p>{sentence(fault)}</p>
      </div>
    );
  }
  if (!problem) return null;
  const go = (next: 'design' | 'runs'): void => {
    if (next === 'runs') void follow();
    useApp.setState({ page: next });
  };
  return (
    <div className="app">
      <header>
        <h1>{page === 'run' && open ? open.name : 'EdgeCEM'}</h1>
        <nav aria-label="Pages">
          <button type="button" aria-pressed={page === 'design'} onClick={() => go('design')}>
            Design
          </button>
          <button
            type="button"
            aria-pressed={page === 'runs' || page === 'run'}
            onClick={() => go('runs')}
          >
            Runs
          </button>
          <button
            type="button"
            aria-pressed={page === 'explore'}
            onClick={() => void openExplore()}
          >
            Explore
          </button>
        </nav>
        {page === 'run' && open && (
          <>
            <button type="button" className="plain" onClick={() => void saveRun(open.name)}>
              Save as one page
            </button>
            <button
              type="button"
              className="plain"
              onClick={() => {
                edit(open.problem as unknown as Problem);
                go('design');
              }}
            >
              Edit a copy
            </button>
          </>
        )}
        <button
          type="button"
          className="theme"
          onClick={() => set({ theme: theme === 'dark' ? 'light' : 'dark' })}
        >
          {theme === 'dark' ? 'Light page' : 'Dark page'}
        </button>
      </header>
      {trouble && (
        <p className="trouble" role="alert">
          {sentence(trouble)}
        </p>
      )}
      {page === 'design' && <DesignPage problem={problem} />}
      {page === 'runs' && <RunsPage />}
      {page === 'run' && open && <Engineer run={open} />}
      {page === 'explore' && explore && <Explore data={explore} />}
    </div>
  );
}

function RunsPage() {
  const { runs, jobs, workspace } = useApp();
  const busy = jobs.filter((j) => j.state === 'running');
  return (
    <main>
      <div className="page">
        <h2>Runs</h2>
        <p className="note">
          Every run in {workspace}, whether it was made here, from the command line or by an agent.
        </p>
        {busy.map((j) => (
          <div key={j.job} className="job running" role="status">
            <progress aria-label={`Solving ${j.job}`} />
            <p>
              {j.job}: {j.progress || 'starting'}, {Math.round(j.elapsed_s)} s
            </p>
            <button type="button" className="plain" onClick={() => void cancel(j.job)}>
              Cancel
            </button>
          </div>
        ))}
        {runs.length === 0 && busy.length === 0 ? (
          <p>There are none yet. Open Design and select Solve.</p>
        ) : (
          <div className="table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Finished</th>
                  <th scope="col">What to know about it</th>
                  <td />
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.run_id}>
                    <th scope="row" className="when">
                      {r.run_id}
                    </th>
                    <td className="when">{new Date(r.finished_at * 1000).toLocaleString()}</td>
                    <td className={r.status === 'ok' ? undefined : 'bad'}>
                      {r.state === 'finished'
                        ? sentence(r.label)
                        : `The latest attempt was ${r.state}. What is here belongs to an earlier design.`}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="plain"
                        disabled={r.state !== 'finished'}
                        onClick={() => void openRun(r.run_id)}
                      >
                        Open
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </main>
  );
}
