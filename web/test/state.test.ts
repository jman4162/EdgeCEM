import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { type Api, type Job, Refusal } from '../src/app/api';
import { follow, useApp } from '../src/app/state';

const job = (state: Job['state']): Job => ({ job: 'a', state }) as Job;
const { setState: set, getState: get } = useApp;

/** A server that gives these answers one after another, and then the last one again. */
function answers(...given: (Job[] | Error)[]): () => number {
  let asked = 0;
  const runs = (): Promise<unknown> => {
    const next = given[Math.min(asked++, given.length - 1)]!;
    return next instanceof Error ? Promise.reject(next) : Promise.resolve({ runs: [], jobs: next });
  };
  set({ api: { runs } as unknown as Api });
  return () => asked;
}

describe('following jobs', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    set({ jobs: [job('running')], runs: [], trouble: null });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('asks again after a failed answer, and takes back what it said', async () => {
    const asked = answers(new Refusal(500, 'no'), new Refusal(0, 'gone'), [job('finished')]);
    const done = follow();
    await vi.advanceTimersByTimeAsync(0);
    expect(get().trouble).toBe('no');
    await vi.advanceTimersByTimeAsync(10_000);
    await done;
    expect(asked()).toBe(3);
    expect(get().jobs[0]!.state).toBe('finished');
    expect(get().trouble).toBeNull();
  });
  it('asks less and less often while nothing answers, and at once when told to', async () => {
    const asked = answers(new Refusal(0, 'gone'));
    void follow();
    await vi.advanceTimersByTimeAsync(120_000);
    const before = asked();
    expect(before).toBeGreaterThan(5);
    expect(before).toBeLessThan(20);
    void follow();
    await vi.advanceTimersByTimeAsync(0);
    expect(asked()).toBe(before + 1);
    answers([job('finished')]);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(get().jobs[0]!.state).toBe('finished');
  });
  it('leaves other trouble on the page, and stops when no job is left', async () => {
    const asked = answers([job('running')], [job('finished')]);
    set({ trouble: 'something else' });
    const done = follow();
    await vi.advanceTimersByTimeAsync(5_000);
    await done;
    expect(asked()).toBe(2);
    expect(get().trouble).toBe('something else');
  });
  it('does not keep asking when it knows of no job', async () => {
    set({ jobs: [] });
    const asked = answers(new Refusal(500, 'no'));
    await follow();
    expect(asked()).toBe(1);
    expect(get().trouble).toBe('no');
  });
});
