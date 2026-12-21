import { mkdir, readFile, copyFile, writeFile } from 'node:fs/promises';
import { resolve, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import model from './model.js';

const here = dirname(fileURLToPath(import.meta.url));
const log = await readFile(resolve(here, '../logs/blizzard_metrics.csv'), 'utf8');
const html = await readFile(join(here, 'index.html'), 'utf8');
model.parseLog(log);
const marker = '<!-- BUNDLED_ARCHIVE -->';
if (html.split(marker).length !== 2) throw new Error('Archive embed marker must occur exactly once.');
const out = resolve(process.argv[2] || join(here, 'dist'));
await mkdir(out);
const asJSON = JSON.stringify(log).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
await writeFile(join(out, 'index.html'), html.replace(marker, `<script id="archive" type="application/json">${asJSON}</script>`));
for (const file of ['panel.css', 'model.js', 'workbench.js']) await copyFile(join(here, file), join(out, file));
await writeFile(join(out, 'blizzard_metrics.csv'), log);
console.log(`Open ${join(out, 'index.html')}`);
