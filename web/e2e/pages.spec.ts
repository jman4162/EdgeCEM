/** Opens pages written by scripts/e2e_pages.py from disk, the way a person would. */

import { fileURLToPath } from 'node:url';
import { expect, type Page, test } from '@playwright/test';

const url = (name: string): string =>
  `file://${fileURLToPath(new URL(`pages/${name}.html`, import.meta.url))}`;

/** Everything that went wrong or left the page since it was opened. */
async function open(page: Page, name: string): Promise<string[]> {
  const faults: string[] = [];
  page.on('pageerror', (e) => faults.push(`error: ${e.message}`));
  page.on('console', (m) => {
    // the software renderer of a test machine warns about its own speed
    if (m.type() === 'error') faults.push(`console: ${m.text()}`);
  });
  page.on('request', (r) => {
    if (!/^(file|data|blob):/.test(r.url())) faults.push(`request: ${r.url()}`);
  });
  await page.goto(url(name));
  await expect(page.locator('h1')).toBeVisible();
  return faults;
}

/** How many different colours the picture shows. */
async function colours(page: Page): Promise<number> {
  const png = (await page.locator('.stage canvas').screenshot()).toString('base64');
  return page.evaluate(async (data) => {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
    const canvas = new OffscreenCanvas(image.width, image.height);
    const context = canvas.getContext('2d')!;
    context.drawImage(image, 0, 0);
    const { data: px } = context.getImageData(0, 0, image.width, image.height);
    const seen = new Set<number>();
    for (let i = 0; i < px.length; i += 4) {
      seen.add(((px[i]! >> 4) << 8) | ((px[i + 1]! >> 4) << 4) | (px[i + 2]! >> 4));
    }
    return seen.size;
  }, png);
}

const tab = (page: Page, name: string) =>
  page.getByRole('navigation', { name: 'Views' }).getByRole('button', { name });

test('a run opens offline and every view draws something', async ({ page }) => {
  const faults = await open(page, 'run');
  await expect(page.locator('.trust')).toContainText('expected within');
  await expect.poll(() => colours(page)).toBeGreaterThan(40);
  await tab(page, 'Pattern').click();
  await expect.poll(() => colours(page)).toBeGreaterThan(20);
  await expect(page.locator('.plot .line')).toHaveCount(2);
  await tab(page, 'Wall').click();
  await expect(page.locator('.heat canvas')).toHaveCount(2);
  await tab(page, 'Scan').click();
  await expect(page.locator('.plot').first()).toBeVisible();
  await tab(page, 'Evidence').click();
  await expect(page.locator('table')).toContainText('locally flat');
  expect(faults).toEqual([]);
});

test('the wave lies in the plane that was chosen', async ({ page, context }) => {
  const picture = async (p: Page, first: 'Scene' | 'Pattern'): Promise<Buffer> => {
    await open(p, 'run');
    // the strength of the field does not depend on when the picture is taken
    await p.getByText('Field strength', { exact: true }).click();
    await tab(p, first).click();
    await p.getByText('phi 90').click();
    await tab(p, 'Scene').click();
    await p.waitForTimeout(1500);
    return p.locator('.stage canvas').screenshot();
  };
  // turned while it is on screen, and drawn for the first time after the choice
  const turned = await picture(page, 'Scene');
  const fresh = await picture(await context.newPage(), 'Pattern');
  expect(turned.equals(fresh)).toBe(true);
});

test('a beam that was not scanned is marked in the views that steer', async ({ page }) => {
  await open(page, 'run');
  await expect(page.locator('.trust')).not.toContainText('Nobody checked');
  await page.getByRole('slider', { name: 'Steer the beam' }).fill('60');
  await expect(page.getByRole('alert')).toContainText(
    'Nobody checked a beam at 60\u00b0: this run scanned 0\u00b0 to 25\u00b0',
  );
  await tab(page, 'Pattern').click();
  await expect(page.getByRole('alert')).toContainText('Nobody checked');
  await tab(page, 'Scan').click();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('an antenna on a gimbal is shown only where it was solved', async ({ page }) => {
  const faults = await open(page, 'gimbal');
  const position = page.getByRole('group', { name: 'Turn the antenna to' });
  await expect(position.getByRole('radio')).toHaveCount(2);
  await expect(page.getByRole('slider', { name: 'Steer the beam' })).toHaveCount(0);
  await page.getByText('Field strength', { exact: true }).click();
  await page.waitForTimeout(1000);
  const ahead = await page.locator('.stage canvas').screenshot();
  await position.getByText('25\u00b0').click();
  await page.waitForTimeout(1000);
  const turned = await page.locator('.stage canvas').screenshot();
  expect(turned.equals(ahead)).toBe(false);

  await tab(page, 'Pattern').click();
  await expect(position.getByRole('radio', { name: '25\u00b0' })).toBeChecked();
  const plot = page.locator('.plot svg.pickable');
  const box = (await plot.boundingBox())!;
  await plot.click({ position: { x: 0.51 * box.width, y: 0.5 * box.height } });
  await expect(position.getByRole('radio', { name: '0\u00b0', exact: true })).toBeChecked();
  await expect(page.getByRole('alert')).toHaveCount(0); // there is no beam that nobody checked

  await tab(page, 'Scan').click();
  await expect(
    page.getByText('How far the radome moves the tracking null', { exact: true }),
  ).toBeVisible();
  await tab(page, 'Evidence').click();
  await expect(page.locator('table').first()).toContainText('Given aperture field');
  expect(faults).toEqual([]);
});

test('a tap on a plot steers the beam', async ({ browser }) => {
  const context = await browser.newContext({
    hasTouch: true,
    viewport: { width: 1024, height: 768 },
  });
  const page = await context.newPage();
  await open(page, 'run');
  await tab(page, 'Pattern').click();
  const plot = page.locator('.plot svg.pickable');
  const box = (await plot.boundingBox())!;
  await plot.tap({ position: { x: 0.6 * box.width, y: 0.5 * box.height } });
  await expect(page.getByRole('slider', { name: 'Steer the beam' })).not.toHaveValue('0');
  await context.close();
});

test('a suspect run says so in every view and on paper', async ({ page }) => {
  await open(page, 'suspect');
  for (const name of ['Scene', 'Pattern', 'Wall', 'Scan', 'Evidence']) {
    await tab(page, name).click();
    await expect(page.getByRole('alert')).toContainText('power is not conserved');
  }
  await page.emulateMedia({ media: 'print' });
  await expect(page.getByRole('alert')).toBeVisible();
});

test('a run with no radome and no fields says what is missing', async ({ page }) => {
  const faults = await open(page, 'bare');
  await expect(page.locator('.stage')).toContainText('saved no near fields');
  await expect(tab(page, 'Wall')).toHaveCount(0);
  await tab(page, 'Pattern').click();
  await expect(page.locator('.plot .line')).toHaveCount(1);
  await tab(page, 'Scan').click();
  await expect(page.locator('.plot').first()).toBeVisible();
  expect(faults).toEqual([]);
});

test('without WebGL the numbers and plots remain', async ({ page }) => {
  await page.addInitScript(() => {
    // eslint-disable-next-line @typescript-eslint/unbound-method -- called with `this` below
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string) {
      return kind.startsWith('webgl') ? null : real.call(this, kind as '2d');
    } as typeof real;
  });
  await page.goto(url('run'));
  await expect(page.locator('.stage')).toContainText('cannot draw 3D');
  await expect(page.locator('.side dl')).toContainText('dBi');
  await tab(page, 'Pattern').click();
  await expect(page.locator('.plot .line')).toHaveCount(2);
});

test('the wave stands still for people who asked for less motion', async ({ browser }) => {
  const page = await browser.newPage({ reducedMotion: 'reduce' });
  await open(page, 'explore');
  await expect(page.locator('.speed')).toContainText('frozen');
  const picture = page.locator('.stage canvas');
  await page.waitForTimeout(800);
  const first = await picture.screenshot();
  await page.waitForTimeout(400);
  expect(first.equals(await picture.screenshot())).toBe(true);
  await page.getByRole('button', { name: 'Play the wave' }).click();
  await expect.poll(async () => first.equals(await picture.screenshot())).toBe(false);
  await page.close();
});

test('Explore works from the keyboard and labels what was not checked', async ({ page }) => {
  const faults = await open(page, 'explore');
  await expect.poll(() => colours(page)).toBeGreaterThan(40);
  const strength = page.locator('.gauge strong');
  const before = await strength.textContent();
  const slider = page.getByRole('slider', { name: 'Thickness of the wall' });
  await slider.focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press('ArrowRight');
  await expect(page.locator('.lens')).toBeVisible();
  await expect(strength).not.toHaveText(before ?? '');
  await expect(page.locator('.insight')).toContainText('quarter of a wave');
  await expect(page.locator('.trust')).toContainText('Outside the range');
  await expect(page.locator('.gauge')).toContainText('rough guide');
  expect(faults).toEqual([]);
});

test('the wall can be pulled and the beam dragged', async ({ page }) => {
  await open(page, 'explore');
  const lens = (await page.locator('.lens svg').boundingBox())!;
  await page.mouse.move(lens.x + 0.25 * lens.width, lens.y + 60);
  await page.mouse.down();
  await page.mouse.move(lens.x + 0.6 * lens.width, lens.y + 60, { steps: 5 });
  await page.mouse.up();
  await expect(page.getByRole('slider', { name: 'Thickness of the wall' })).not.toHaveValue('0');

  await page.getByRole('button', { name: 'Steering' }).click();
  const slider = page.getByRole('slider', { name: 'Direction of the beam' });
  await expect(slider).toHaveValue('20');
  // find the grip by the cursor it gives, then drag it to the left
  const stage = (await page.locator('.stage').boundingBox())!;
  let grip: [number, number] | null = null;
  for (let y = 0.05; y < 0.5 && !grip; y += 0.03) {
    for (let x = 0.4; x < 0.95 && !grip; x += 0.02) {
      await page.mouse.move(stage.x + x * stage.width, stage.y + y * stage.height);
      if (await page.locator('.stage.holds').count()) {
        grip = [stage.x + x * stage.width, stage.y + y * stage.height];
      }
    }
  }
  expect(grip).not.toBeNull();
  await page.mouse.down();
  await page.mouse.move(stage.x + 0.3 * stage.width, stage.y + 0.25 * stage.height, { steps: 6 });
  await page.mouse.up();
  await expect.poll(async () => Number(await slider.inputValue())).toBeLessThan(0);
});

test('a phone shows the picture and the controls without sideways scrolling', async ({
  browser,
}) => {
  const page = await browser.newPage({ viewport: { width: 375, height: 740 }, hasTouch: true });
  for (const name of ['explore', 'run']) {
    await open(page, name);
    await expect(page.locator('.stage canvas')).toBeVisible();
    const extra = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(extra).toBe(0);
  }
  await page.close();
});
