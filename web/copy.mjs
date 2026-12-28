// Puts the built page into the Python package, so that its users need no Node. The page is handed
// on as one file, so the licences of what is bundled in it go inside.
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

const require = createRequire(import.meta.url);
const fromReactDom = createRequire(require.resolve('react-dom/package.json'));
const parts = [
  ['React', require.resolve('react/package.json')],
  ['React DOM', require.resolve('react-dom/package.json')],
  ['scheduler', fromReactDom.resolve('scheduler/package.json')],
  ['three.js', join(dirname(require.resolve('three')), '..', 'package.json')],
  ['zustand', join(dirname(require.resolve('zustand')), 'package.json')],
  ['B612 typeface', require.resolve('@fontsource/b612/package.json')],
];
const texts = parts.map(([name, path]) => {
  const text = readFileSync(join(dirname(path), 'LICENSE'), 'utf8').trim();
  if (text.includes('-->')) throw new Error(`the licence of ${name} would end the comment`);
  return `${name}\n\n${text}`;
});
const page = readFileSync(new URL('dist/index.html', import.meta.url), 'utf8');
const end = page.lastIndexOf('</body>');
if (end < 0) throw new Error('the built page has no end');
const notice = `<!--\nThis page contains the following software and typeface.\n\n${texts.join('\n\n\n')}\n-->\n`;
writeFileSync(
  new URL('../src/edgecem/web/viewer.html', import.meta.url),
  page.slice(0, end) + notice + page.slice(end),
);
