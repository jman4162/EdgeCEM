import { useEffect } from 'react';
import type { Loaded } from './data/decode';
import type { Run } from './data/types';
import { Explore } from './explore/Explore';
import { type Tab, useChoices } from './store';
import { aimed, unchecked } from './physics/steer';
import { degrees } from './ui/format';
import { Trust } from './ui/Trust';
import { EvidenceView } from './views/EvidenceView';
import { PatternView } from './views/PatternView';
import { ScanView } from './views/ScanView';
import { SceneView } from './views/SceneView';
import { WallView } from './views/WallView';

const TABS: { id: Tab; name: string; icon: string }[] = [
  { id: 'scene', name: 'Scene', icon: 'M3 16a9 9 0 0 1 18 0M7 16a5 5 0 0 1 10 0M10 20h4' },
  {
    id: 'pattern',
    name: 'Pattern',
    icon: 'M12 20C6 13 7 4 12 3c5 1 6 10 0 17M12 20c-4-1-7-3-8-6M12 20c4-1 7-3 8-6',
  },
  { id: 'wall', name: 'Wall', icon: 'M8 3v18M12 3v18M16 3v18M2 9l6 3M16 12l6 3' },
  { id: 'scan', name: 'Scan', icon: 'M4 20V4M4 20h16M7 15l4-5 4 3 4-7' },
  { id: 'evidence', name: 'Evidence', icon: 'M6 3h9l4 4v14H6zM9 12l2.5 2.5L16 10' },
];

export function App({ run, explore }: Loaded) {
  const { mode, theme, set } = useChoices();
  const both = run !== null && explore !== null;
  const exploring = explore !== null && (run === null || mode === 'explore');
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  return (
    <div className="app">
      <header>
        <h1>{exploring ? 'Build a radome' : run?.name}</h1>
        {both && (
          <nav aria-label="Mode">
            <button
              type="button"
              aria-pressed={!exploring}
              onClick={() => set({ mode: 'engineer' })}
            >
              This run
            </button>
            <button type="button" aria-pressed={exploring} onClick={() => set({ mode: 'explore' })}>
              Explore
            </button>
          </nav>
        )}
        <button
          type="button"
          className="theme"
          onClick={() => set({ theme: theme === 'dark' ? 'light' : 'dark' })}
        >
          {theme === 'dark' ? 'Light page' : 'Dark page'}
        </button>
      </header>
      {exploring ? <Explore data={explore} /> : run && <Engineer run={run} />}
    </div>
  );
}

export function Engineer({ run }: { run: Run }) {
  const { tab, theta: chosen, set } = useChoices();
  const { view, summary } = run;
  const theta = aimed(view, chosen);
  const steers = tab === 'scene' || tab === 'pattern';
  const range = steers ? unchecked(view.scan.theta_deg, theta) : null;
  const beyond =
    range &&
    `Nobody checked a beam at ${degrees(theta)}: this run scanned ${
      range[0] === range[1]
        ? `only ${degrees(range[0])}`
        : range.map((x) => degrees(x)).join(' to ')
    }. For the beams it scanned:`;
  const tabs = TABS.filter((t) => t.id !== 'wall' || view.wall);
  return (
    <>
      <Trust of={view} beyond={beyond} />
      <div className="engineer">
        <nav aria-label="Views" className="views">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              aria-current={t.id === tab ? 'page' : undefined}
              onClick={() => set({ tab: t.id })}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d={t.icon} />
              </svg>
              {t.name}
            </button>
          ))}
        </nav>
        <main key={tab}>
          {tab === 'scene' && <SceneView view={view} />}
          {tab === 'pattern' && <PatternView view={view} />}
          {tab === 'wall' && <WallView view={view} />}
          {tab === 'scan' && <ScanView view={view} summary={summary} />}
          {tab === 'evidence' && <EvidenceView run={run} />}
        </main>
      </div>
    </>
  );
}
