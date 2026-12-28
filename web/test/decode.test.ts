import { describe, expect, it } from 'vitest';
import { load, resolve } from '../src/data/decode';
import type { NdArray } from '../src/data/decode';
import type { View } from '../src/data/types';
import { fixture } from './fixture';

function changed(change: (view: Record<string, unknown>) => void) {
  const { payload } = fixture();
  change((payload.run as { view: Record<string, unknown> }).view);
  return payload;
}

describe('loading', () => {
  it('turns every description into an array', async () => {
    const { run } = await load(fixture().payload);
    const at = run!.view.frequencies[0]!;
    expect(at.patterns.covered!.positions.shape).toEqual([6, 3]);
    expect(at.planes.map((p) => [p.phi_deg, p.case])).toEqual([
      [0, 'covered'],
      [0, 'bare'],
      [90, 'covered'],
      [90, 'bare'],
    ]);
    expect(run!.view.meshes.radome!.triangles.data).toBeInstanceOf(Uint32Array);
  });

  it.each(['status', 'label', 'expected_error_db', 'approximate', 'failed_checks'] as const)(
    'refuses a result without its %s',
    async (key: keyof View) => {
      await expect(load(changed((view) => delete view[key]))).rejects.toThrow('not shown');
    },
  );

  it('refuses a blank label', async () => {
    await expect(load(changed((view) => (view.label = '  ')))).rejects.toThrow('label');
  });

  it('refuses data from another version', async () => {
    const payload = { ...fixture().payload, version: 2 };
    await expect(load(payload)).rejects.toThrow('different versions');
  });

  it('refuses descriptions that reach outside the data', () => {
    const buffer = new ArrayBuffer(16);
    const read = (ref: object) => () => resolve(ref, buffer);
    expect(read({ offset: 0, dtype: '<f8', shape: [3] })).toThrow('shorter');
    expect(read({ offset: -8, dtype: '<f8', shape: [1] })).toThrow('cannot read');
    expect(read({ offset: 0, dtype: '<f2', shape: [1] })).toThrow('cannot read');
  });

  it('restores rounded values and keeps missing ones missing', () => {
    const buffer = new Int16Array([32767, -16384, -32768, -32768]).buffer;
    const ref = { offset: 0, dtype: '<ci2', shape: [2], scale: 2 / 32767 };
    const { data, complex } = resolve(ref, buffer) as NdArray;
    expect(complex).toBe(true);
    expect(data[0]).toBeCloseTo(2, 6);
    expect(data[1]).toBeCloseTo(-1.00003, 5);
    expect([data[2], data[3]]).toEqual([NaN, NaN]);
  });
});
