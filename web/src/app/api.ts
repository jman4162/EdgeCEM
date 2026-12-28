/** Calls to the server behind `edgecem ui`, which runs on this computer. */

import { resolve, unpack } from '../data/decode';
import type { Payload, View } from '../data/types';
import type { Layer, Limits, Problem } from './design';

export interface PlanReply {
  feasible: boolean;
  accuracy_goal_db: number;
  geometry: Record<string, unknown>;
  notes: string[];
  alternatives: { solvers: Record<string, string>; expected_error_db: number; why_not: string[] }[];
  chosen?: {
    solvers: Record<string, string>;
    expected_error_db: number;
    unknowns: number;
    memory_gb: number;
    estimated_minutes: number;
  };
  domains?: { domain: string; solver: string; approximations: string[]; pointing?: string }[];
}

export interface Planned {
  plan: PlanReply;
  /** Why this run could not save near fields, if so. */
  fields_refused: string | null;
  /** Null when the planner refused before it built any, as for a radome far too large to solve. */
  meshes: View['meshes'] | null;
}

export interface RunRow {
  run_id: string;
  state: string;
  status: string;
  label: string;
  fields: boolean;
  finished_at: number;
}

export interface Job {
  job: string;
  state: 'running' | 'finished' | 'refused' | 'failed' | 'cancelled';
  elapsed_s: number;
  progress: string;
  error?: string;
}

export interface MaterialInfo {
  name: string;
  low_hz: number;
  high_hz: number;
  /** Its values in the middle of that range. */
  at_middle: { eps_r: number; loss_tangent: number };
  eps_r_error: number | null;
  source: string;
  note: string;
}

type Pair = Record<'te' | 'tm', number[]>;

/** Loss of the flat wall against angle, exact at each frequency of the design. */
export interface WallCurves {
  incidence_deg: number[];
  rows: {
    frequency_hz: number;
    layers: { eps_r: number; loss_tangent: number }[];
    loss: Pair;
    low: Pair;
    high: Pair;
  }[];
}

export interface Start {
  workspace: string;
  capabilities: { example_problem: Problem; materials: MaterialInfo[] };
  runs: RunRow[];
}

/** The server said no, and why. `code` is the HTTP status, or 0 if nothing answered. */
export class Refusal extends Error {
  constructor(
    readonly code: number,
    message: string,
  ) {
    super(message);
  }
}

const KEY = 'edgecem-token';

/** The token comes after # in the address. It is kept for this tab, and removed from the address. */
export function takeToken(): string {
  const given = window.location.hash.slice(1);
  // a new address pasted into this tab changes only the part after #, which loads nothing
  window.addEventListener('hashchange', () => {
    if (window.location.hash.length > 1) window.location.reload();
  });
  if (given) window.history.replaceState(null, '', window.location.pathname);
  try {
    if (given) sessionStorage.setItem(KEY, given);
    return given || (sessionStorage.getItem(KEY) ?? '');
  } catch {
    return given; // the browser keeps nothing, so a reload will need the address again
  }
}

/** Tells this page from others, so that its newer designs replace its older ones. */
const PAGE = String(Math.random()).slice(2);

export class Api {
  constructor(private readonly token: string) {}

  private async call(path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
    let reply: Response;
    try {
      reply = await fetch(`/api/${path}`, {
        method: body === undefined ? 'GET' : 'POST',
        headers: { 'X-EdgeCEM-Token': this.token },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal,
      });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new Refusal(0, 'EdgeCEM has stopped. Start it again with "edgecem ui".');
    }
    if (!reply.ok) {
      const { error } = (await reply.json().catch(() => ({}))) as { error?: string };
      throw new Refusal(reply.status, error ?? `The server answered with code ${reply.status}.`);
    }
    return reply;
  }

  private async json<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    return (await (await this.call(path, body, signal)).json()) as T;
  }

  start = (): Promise<Start> => this.json('start');
  explore = (): Promise<Payload> => this.json('explore');
  runs = (): Promise<{ runs: RunRow[]; jobs: Job[] }> => this.json('runs');
  view = (id: string): Promise<Payload> => this.json(`runs/${encodeURIComponent(id)}/view`);
  cancel = (id: string): Promise<Job> => this.json(`runs/${encodeURIComponent(id)}/cancel`, {});

  begin = (id: string, problem: Problem, fields: boolean, replace: boolean): Promise<Job> =>
    this.json('runs', { run_id: id, problem, fields, replace });

  async plan(problem: Problem, signal: AbortSignal): Promise<Planned> {
    const reply = await this.json<Planned & { blob: string }>(
      'plan',
      { problem, page: PAGE },
      signal,
    );
    const meshes = resolve(reply.meshes, await unpack(reply.blob)) as Partial<View['meshes']>;
    return { ...reply, meshes: meshes.array ? { ...meshes, array: meshes.array } : null };
  }

  wall = (
    layers: Layer[],
    frequencies_hz: number[],
    tolerance: Limits | null,
    signal: AbortSignal,
  ): Promise<WallCurves> =>
    this.json(
      'wall',
      {
        layers,
        frequencies_hz,
        // no limit on the loss tangent, since the page speaks of the other two only
        tolerance: tolerance && { ...tolerance, loss_tangent: 0 },
        page: PAGE,
      },
      signal,
    );

  /** Saves the run as one page that works without this server. */
  async save(id: string): Promise<void> {
    const page = await (await this.call(`runs/${encodeURIComponent(id)}/report`)).blob();
    const link = document.createElement('a');
    link.href = URL.createObjectURL(page);
    link.download = `${id}.html`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  }
}
