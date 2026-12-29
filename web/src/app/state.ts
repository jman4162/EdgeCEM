/** What the local app holds: the design, what the planner says of it, and the runs. */

import { create } from 'zustand';
import { load } from '../data/decode';
import type { Explore, Run } from '../data/types';
import { opening, useChoices } from '../store';
import {
  type Api,
  type Job,
  type MaterialInfo,
  type Planned,
  Refusal,
  type RunRow,
  type WallCurves,
} from './api';
import type { Limits, Problem, Unit } from './design';

export type Page = 'design' | 'runs' | 'run' | 'explore';

interface AppState {
  api: Api | null;
  page: Page;
  workspace: string;
  problem: Problem | null;
  unit: Unit;
  name: string;
  fields: boolean;
  /** The verdict on `problem` as it is now; null while the planner works. */
  planned: Planned | null;
  /** The last geometry that could be built, to look at while a new one is made. */
  shown: Planned['meshes'];
  planError: string | null;
  wall: WallCurves | null;
  wallError: string | null;
  /** The design that `wall` belongs to. */
  wallOf: Problem | null;
  materials: MaterialInfo[];
  /** Limits to show on the wall chart, or null for the wall as designed. */
  limits: Limits | null;
  runs: RunRow[];
  jobs: Job[];
  /** A run was asked for, and the server has not answered yet. */
  starting: boolean;
  open: Run | null;
  explore: Explore | null;
  /** Fields whose text is not a usable value. The design still holds their last good one. */
  faults: string[];
  /** Something the person has to know, with no better place to say it. */
  trouble: string | null;
}

export const useApp = create<AppState>(() => ({
  api: null,
  page: 'design',
  workspace: '',
  problem: null,
  unit: 'mm',
  name: 'design-1',
  fields: true,
  planned: null,
  shown: null,
  planError: null,
  wall: null,
  wallError: null,
  wallOf: null,
  materials: [],
  limits: null,
  runs: [],
  jobs: [],
  starting: false,
  open: null,
  explore: null,
  faults: [],
  trouble: null,
}));

const { setState: set, getState: get } = useApp;
const KEPT = 'edgecem-design';
const words = (error: unknown): string => (error instanceof Error ? error.message : String(error));
const api = (): Api => {
  const { api } = get();
  if (!api) throw new Error('the app has not started');
  return api;
};

/** Runs `work`, and says so on the page if it fails. */
async function attempt(work: () => Promise<void>): Promise<void> {
  try {
    await work();
    set({ trouble: null });
  } catch (error) {
    set({ trouble: words(error) });
  }
}

export async function begin(made: Api): Promise<void> {
  const start = await made.start();
  let problem = start.capabilities.example_problem;
  try {
    const kept = JSON.parse(sessionStorage.getItem(KEPT) ?? 'null') as Problem | null;
    const antenna = kept?.array ?? kept?.aperture ?? kept?.near_field;
    if (kept && antenna && kept.frequencies_hz.length) problem = kept;
  } catch {
    // a damaged copy is not worth more than the example
  }
  set({
    api: made,
    workspace: start.workspace,
    runs: start.runs,
    name: freeName(start.runs),
    materials: start.capabilities.materials,
  });
  edit(problem);
  void follow();
}

/** The first of stem-1, stem-2 and so on that no run or job has. */
export function freeName(
  taken_by: ({ run_id: string } | { job: string })[],
  stem = 'design',
): string {
  const taken = new Set(taken_by.map((r) => ('job' in r ? r.job : r.run_id)));
  let n = 1;
  while (taken.has(`${stem}-${n}`)) n++;
  return `${stem}-${n}`;
}

export function fault(field: string, wrong: boolean): void {
  const { faults } = get();
  if (faults.includes(field) === wrong) return;
  set({ faults: wrong ? [...faults, field] : faults.filter((f) => f !== field) });
}

let waiting: ReturnType<typeof setTimeout> | undefined;
let asked: AbortController | undefined;

/** Changes the design and asks the planner about it. Only the answer to the newest edit counts. */
export function edit(problem: Problem): void {
  try {
    sessionStorage.setItem(KEPT, JSON.stringify(problem));
  } catch {
    // private windows may refuse; the design then lasts until the page is closed
  }
  asked?.abort();
  drawing?.abort();
  clearTimeout(waiting);
  clearTimeout(redrawing);
  const { name, runs, jobs } = get();
  const used = jobs.some((j) => j.job === name && j.state !== 'running');
  // an old verdict must not stand beside a new design, nor a new design take a used name
  set({
    problem,
    planned: null,
    planError: null,
    name: used ? freeName([...runs, ...jobs], name.replace(/-\d+$/, '')) : name,
  });
  const control = new AbortController();
  asked = control;
  waiting = setTimeout(() => {
    const current = (): boolean => asked === control;
    void drawWall(problem, control);
    api()
      .plan(problem, control.signal)
      .then((planned) => {
        // a design that is too large to mesh leaves the last one in the picture
        if (current()) set({ planned, shown: planned.meshes ?? get().shown, trouble: null });
      })
      .catch((error: unknown) => {
        if (!current() || control.signal.aborted) return;
        if (error instanceof Refusal && error.code === 0) set({ trouble: words(error) });
        set({ planError: words(error) });
      });
  }, 250);
}

let drawing: AbortController | undefined;
let redrawing: ReturnType<typeof setTimeout> | undefined;

/** The wall chart, or why there is none. A newer one ends it, and so does a newer design. */
async function drawWall(problem: Problem, design: AbortController): Promise<void> {
  drawing?.abort();
  const mine = new AbortController();
  drawing = mine;
  const layers = problem.radome?.layers;
  let wall: WallCurves | null = null;
  let wallError: string | null = null;
  try {
    if (layers?.length) {
      wall = await api().wall(layers, problem.frequencies_hz, get().limits, mine.signal);
    }
  } catch (error) {
    wallError = words(error);
  }
  if (asked === design && drawing === mine) set({ wall, wallError, wallOf: problem });
}

export function setLimits(limits: Limits | null): void {
  set({ limits });
  clearTimeout(redrawing);
  redrawing = setTimeout(() => {
    const { problem } = get();
    if (problem && asked) void drawWall(problem, asked);
  }, 250);
}

let following = false;
let askAgain = false;
let wake: (() => void) | undefined;

/**
 * Asks for the state of running jobs until none is left. One that gets no answer may have ended
 * since, so it keeps asking, less and less often.
 */
export async function follow(): Promise<void> {
  askAgain = true; // an answer on its way may be older than what the caller wants to see
  wake?.();
  if (following) return;
  following = true;
  let missed = 0;
  let said: string | null = null;
  try {
    for (;;) {
      askAgain = false;
      try {
        const { runs, jobs } = await api().runs();
        set({ runs, jobs });
        if (said !== null && get().trouble === said) set({ trouble: null });
        missed = 0;
        said = null;
      } catch (error) {
        missed++;
        said = words(error);
        set({ trouble: said });
      }
      if (askAgain && !missed) continue;
      if (!get().jobs.some((j) => j.state === 'running')) return;
      await new Promise<void>((done) => {
        wake = done;
        setTimeout(done, Math.min(700 * 2 ** missed, 15_000));
      });
    }
  } finally {
    following = false;
    wake = undefined;
  }
}

/** Whether a run would save its wave: asked for, and possible. */
export const savesFields = (s: Pick<AppState, 'fields' | 'planned'>): boolean =>
  s.fields && !s.planned?.fields_refused;

/** Starts solving. Returns the reason when a run of this name is already there. */
export async function solve(replace: boolean): Promise<string | null> {
  const { problem, name, planned, faults, starting } = get();
  if (!problem || !planned?.plan.feasible || faults.length || starting) return null;
  set({ starting: true });
  try {
    const job = await api().begin(name, problem, savesFields(get()), replace);
    set({ trouble: null, jobs: [...get().jobs.filter((j) => j.job !== name), job] });
  } catch (error) {
    if (error instanceof Refusal && error.code === 409) return error.message;
    set({ trouble: words(error) });
    return null;
  } finally {
    set({ starting: false });
  }
  void follow();
  return null;
}

export const cancel = (id: string): Promise<void> =>
  attempt(async () => {
    await api().cancel(id);
    await follow();
  });

export const openRun = (id: string): Promise<void> =>
  attempt(async () => {
    const { run } = await load(await api().view(id));
    if (run) useChoices.getState().set(opening(run.view.scan));
    set({ open: run, page: 'run' });
  });

export const saveRun = (id: string): Promise<void> => attempt(() => api().save(id));

export const openExplore = (): Promise<void> =>
  attempt(async () => {
    if (!get().explore) set({ explore: (await load(await api().explore())).explore });
    set({ page: 'explore' });
  });
