import { expect, test } from 'vitest';
import { sentence } from '../src/ui/format';

test('sentences get a capital, names of fields keep their spelling', () => {
  expect(sentence('the wall touches the antenna')).toBe('The wall touches the antenna');
  expect(sentence('radome.layers is empty')).toBe('radome.layers is empty');
  expect(sentence('quartz_cyanate is known from 4 to 40 GHz')).toMatch(/^quartz/);
  expect(sentence('')).toBe('');
});
