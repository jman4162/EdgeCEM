/** Starts `edgecem ui` and uses it as a person would. EDGECEM names the command to test. */

import { type ChildProcess, execFileSync, spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, type Page, test } from '@playwright/test';

const command = process.env.EDGECEM ?? 'edgecem';
const solving = 180_000; // a small case takes seconds here; test machines are slower
let server: ChildProcess;
let url = '';
let folder = '';

test.describe.configure({ mode: 'serial' });

test.beforeAll(async () => {
  folder = mkdtempSync(join(tmpdir(), 'edgecem-ui-'));
  server = spawn(command, ['ui', '--no-browser', '--workspace', folder]);
  url = await new Promise<string>((found, failed) => {
    let out = '';
    server.stdout?.on('data', (part) => {
      out += String(part);
      if (out.includes('\n')) found((JSON.parse(out.split('\n')[0] ?? '') as { url: string }).url);
    });
    server.on('exit', (code) => failed(new Error(`edgecem ui ended with code ${code}`)));
  });
});

test.afterAll(() => {
  server.kill('SIGINT');
  rmSync(folder, { recursive: true, force: true });
});

async function open(page: Page): Promise<string[]> {
  const faults: string[] = [];
  const home = new URL(url).origin;
  page.on('pageerror', (e) => faults.push(`error: ${e.message}`));
  page.on('console', (m) => m.type() === 'error' && faults.push(`console: ${m.text()}`));
  page.on('request', (r) => {
    if (!r.url().startsWith(home) && !/^(data|blob):/.test(r.url())) faults.push(r.url());
  });
  await page.goto(url);
  await expect(page.getByRole('heading', { name: /Can be solved/ })).toBeVisible();
  return faults;
}

const verdict = (page: Page) => page.getByRole('region', { name: 'Plan' });
const field = (page: Page, name: string) => page.getByRole('textbox', { name, exact: true });

test('without the token the page says how to get in', async ({ page }) => {
  await page.goto(new URL(url).origin);
  await expect(page.getByRole('alert')).toContainText('edgecem ui');
});

test('the token does not stay in the address, and a reload still works', async ({ page }) => {
  await open(page);
  expect(page.url()).not.toContain('#');
  await page.reload();
  await expect(page.getByRole('heading', { name: /Can be solved/ })).toBeVisible();
});

test('the plan follows what is typed, and wrong text stops a solve', async ({ page }) => {
  const faults = await open(page);
  const solve = page.getByRole('button', { name: 'Solve' });
  await field(page, 'Largest error to accept').fill('0.1');
  await expect(verdict(page)).toContainText('Refused');
  await expect(verdict(page)).toContainText('above the goal of 0.1 dB');
  await expect(solve).toBeDisabled();
  await field(page, 'Largest error to accept').fill('1.5');
  await expect(verdict(page)).toContainText('Can be solved');
  await expect(solve).toBeEnabled();
  await field(page, 'Thickness of layer 1').fill('0,9');
  await expect(page.getByText('Type a number')).toBeVisible();
  await expect(solve).toBeDisabled();
  await field(page, 'Thickness of layer 1').fill('0.9');
  await field(page, 'Radius').first().fill('3000');
  await expect(verdict(page)).toContainText('above the 100,000-triangle meshing limit');
  await expect(page.getByText('The last design that could be built.')).toBeVisible();
  await expect(solve).toBeDisabled();
  await field(page, 'Radius').first().fill('75');
  await expect(verdict(page)).toContainText('Can be solved');
  await expect(page.getByText('The last design that could be built.')).toHaveCount(0);
  await field(page, 'Thickness of layer 1').fill('0,9');
  // the wrong text goes away together with the field that holds it
  await page.getByRole('group', { name: 'Shape' }).first().getByText('None').click();
  await expect(solve).toBeEnabled();
  expect(faults).toEqual([]);
});

test('a preset replaces wrong text, and is what will be solved', async ({ page }) => {
  await open(page);
  await field(page, 'Thickness of layer 1').fill('0,9');
  await expect(page.getByText('Type a number')).toBeVisible();
  await page.getByRole('button', { name: 'Sandwich' }).click();
  await expect(field(page, 'Thickness of layer 1')).toHaveValue('0.75');
  await expect(page.getByText('Type a number')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Solve' })).toBeEnabled();
});

test('a new radome of any shape has room for elements that stand up', async ({ page }) => {
  await open(page);
  await field(page, 'Elements along x').fill('2');
  await field(page, 'Elements along y').fill('2');
  await page.getByText('Metal Vivaldi').click();
  const shape = page.getByRole('group', { name: 'Shape' }).first();
  for (const name of ['Dome', 'Nose cone', 'Flat']) {
    await shape.getByText('None').click();
    await shape.getByText(name).click();
    await expect(verdict(page)).toContainText(/Can be solved|Refused/);
    await expect(verdict(page)).not.toContainText('touches');
    await expect(verdict(page)).not.toContainText('wavelengths from the array');
  }
});

test('each kind of antenna can be designed, and a dish gets a radome it can turn in', async ({
  page,
}) => {
  const faults = await open(page);
  const kind = page.getByRole('group', { name: 'Kind' }).first();
  await kind.getByText('Dish or panel').click();
  await expect(field(page, 'Elements along x')).toHaveCount(0);
  await expect(field(page, 'Diameter')).toBeVisible();
  const shape = page.getByRole('group', { name: 'Shape' }).first();
  for (const name of ['Dome', 'Nose cone', 'Flat']) {
    await shape.getByText('None').click();
    await shape.getByText(name).click();
    // a fresh verdict, about this shape
    await expect(verdict(page)).toContainText(/Can be solved|Refused/);
    await expect(verdict(page)).not.toContainText('of the antenna at some gimbal position');
    await expect(verdict(page)).not.toContainText('of the beam meets the radome');
  }
  await kind.getByText('From a file').click();
  await expect(verdict(page)).toContainText('No near-field file yet');
  await expect(page.getByRole('button', { name: 'Solve' })).toBeDisabled();
  await field(page, 'Near field in the workspace (CSV)').fill('missing.csv');
  await expect(verdict(page)).toContainText("No file 'missing.csv' in the workspace");
  await kind.getByText('Phased array').click();
  await expect(verdict(page)).toContainText('Can be solved');
  expect(faults.filter((f) => !f.includes('400'))).toEqual([]); // the refused paths
});

test('units change what is shown and not the design', async ({ page }) => {
  await open(page);
  await expect(field(page, 'Radius').first()).toHaveValue('75');
  await page.getByText('inches').click();
  await expect(field(page, 'Radius').first()).toHaveValue('2.95276');
  await field(page, 'Radius').first().fill('3');
  await page.getByText('mm', { exact: true }).first().click();
  await expect(field(page, 'Radius').first()).toHaveValue('76.2');
});

test('a material brings its values, and is refused where it has none', async ({ page }) => {
  await open(page);
  await page.getByLabel('Material of layer 1').selectOption('quartz_cyanate');
  await expect(page.getByText(/3\.269, loss tangent 0\.004 at 10\s*GHz/)).toBeVisible();
  await expect(verdict(page)).toContainText('leaves out the uncertainty');
  await page.getByText('Show what manufacturing limits do').click();
  await expect(page.locator('.plot .band')).toHaveCount(2);
  await field(page, 'Frequencies').fill('3');
  await expect(verdict(page)).toContainText('quartz_cyanate is known from 4 to 40 GHz');
  await expect(page.getByRole('button', { name: 'Solve' })).toBeDisabled();
});

test('own values start from the material that was chosen, also beyond its data', async ({
  page,
}) => {
  await open(page);
  await field(page, 'Frequencies').fill('30');
  await page.getByLabel('Material of layer 2').selectOption('rohacell_31_hf');
  await expect(verdict(page)).toContainText('rohacell_31_hf is known from');
  await page.getByLabel('Material of layer 2').selectOption({ label: 'Own values' });
  await expect(page.getByLabel('Permittivity of layer 2')).toHaveValue(/^1\.0/);
});

test('a limit that makes no sense does not keep the design from being solved', async ({ page }) => {
  await open(page);
  await expect(verdict(page)).toContainText('Can be solved');
  await page.getByText('Show what manufacturing limits do').click();
  await field(page, 'Each thickness, either way').fill('');
  await expect(page.getByText('Type a number')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Solve' })).toBeEnabled();
});

test('nothing is cut off on a phone, and the whole radome is in the picture', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page);
  await page.getByText('Nose cone').click();
  await expect(verdict(page)).toContainText('Can be solved');
  const cut = await page.evaluate(() =>
    [...document.querySelectorAll('.design *, header *')]
      .filter((e) => {
        const box = e.getBoundingClientRect();
        return box.width > 0 && !e.closest('pre') && (box.right > innerWidth + 1 || box.left < -1);
      })
      .map((e) => `${e.tagName} ${e.textContent.slice(0, 40)}`),
  );
  expect(cut).toEqual([]);
});

test('solve, look, save, and solve again under another name', async ({ page }) => {
  test.setTimeout(3 * solving);
  const faults = await open(page);
  await page.getByText('Nothing', { exact: true }).click();
  await field(page, 'Elements along x').fill('2');
  await field(page, 'Elements along y').fill('2');
  await expect(verdict(page)).toContainText('expected error of 0.8 dB');
  await page.getByRole('button', { name: 'Solve' }).dblclick();
  await expect(page.locator('.trouble')).toHaveCount(0);
  await expect(verdict(page)).toContainText('design-1 finished', { timeout: solving });
  await expect(verdict(page)).toContainText('within 0.8 dB');

  await field(page, 'Elements along x').fill('3');
  await expect(field(page, 'Name of the run')).toHaveValue('design-2');
  await field(page, 'Name of the run').fill('design-1');
  await expect(verdict(page)).toContainText('Can be solved');
  await page.getByRole('button', { name: 'Solve' }).click();
  await expect(page.getByRole('alert')).toContainText('already something named');
  await field(page, 'Name of the run').fill('design-3'); // the message is about another name
  await expect(page.getByRole('button', { name: 'Replace it' })).toHaveCount(0);

  await page.getByRole('button', { name: 'Look at it' }).click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('design-1');
  await expect(page.locator('.trust')).toContainText('within 0.8 dB');
  const saved = page.waitForEvent('download', { timeout: 60_000 });
  await page.getByRole('button', { name: 'Save as one page' }).click();
  expect((await saved).suggestedFilename()).toBe('design-1.html');
  await page.getByRole('button', { name: 'Edit a copy' }).click();
  await expect(field(page, 'Elements along x')).toHaveValue('2');
  expect(faults.filter((f) => !f.includes('409'))).toEqual([]);
});

test('a run made from the command line appears, and one in progress can be cancelled', async ({
  page,
}) => {
  test.setTimeout(3 * solving);
  await open(page);
  await page.getByText('Use this design elsewhere').click();
  await page.getByText('JSON', { exact: true }).click();
  const problem = JSON.parse(await page.locator('.share pre').innerText()) as object;
  const small = { ...problem, platform: null, radome: null };
  const reply = execFileSync(command, ['run', '-', '--out', join(folder, 'by-agent')], {
    input: JSON.stringify(small),
    stdio: ['pipe', 'pipe', 'ignore'],
  });
  expect((JSON.parse(String(reply)) as { status: string }).status).toBe('ok');
  await page.getByRole('button', { name: 'Runs' }).click();
  await expect(page.getByRole('row', { name: /by-agent/ })).toContainText('Checks passed');

  await page.getByRole('button', { name: 'Design' }).click();
  await field(page, 'Name of the run').fill('long');
  await page.getByRole('button', { name: 'Solve' }).click();
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(verdict(page)).toContainText('long was cancelled', { timeout: 30_000 });
});
