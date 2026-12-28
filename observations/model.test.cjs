const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { parseLog, summarize, duration, stamp } = require('./model.js');

const csv = readFileSync(join(__dirname, '../logs/blizzard_metrics.csv'), 'utf8');
const [header] = csv.split(/\r?\n/);
const log = (...lines) => [header, ...lines].join('\n');
const line = (timestamp, intensity = 0, vis = 100) => `${timestamp},${intensity},0,0,Good,${vis}`;

test('the retained CSV has reproducible review facts', () => {
  const rows = parseLog(csv), results = summarize(rows);
  assert.equal(rows.length, 91);
  assert.equal(results.outages, 4);
  assert.equal(results.bounds, 9);
  assert.equal(results.saturated, 83);
  assert.equal(results.longest.gap, 12206);
  assert.equal(Math.max(...rows.map(row => row.intensity)), 297.484);
  assert.equal(stamp(results.longest.epoch), '2026-02-23 01:08:26 UTC');
  assert.equal(duration(results.longest.gap), '3h 23m 26s');
});

test('coverage threshold is strict; numeric extremes are not silently clipped', () => {
  const rows = parseLog(log(line(300), line(390, 101), line(481, -1), line(482, 1, 101)));
  assert.deepEqual(rows.map(row => row.outage), [false, false, true, false]);
  assert.deepEqual(rows.map(row => row.bound), [false, true, true, true]);
  assert.deepEqual(rows.map(row => row.intensity), [0, 101, -1, 1]);
});

test('rows are strict, finite and monotone; earlier data cannot be sorted away', () => {
  for (const bad of [
    'not a csv', log(), log(line(120), line(120)), log(line(120),line(119)),
    log(line(1, 'NaN')), log(line(-1)), log(line(253402300800)), log('120,2,0,0,bogus,100'),
    log('120,2,0,0,Good,100,99'), log('120,,0,0,Good,100'), log('120,2,0,0,Good,'),
    log('120,2,0,-1,Good,100'),
  ]) assert.throws(() => parseLog(bad));
  assert.equal(parseLog('\uFEFF'+csv).length,91);
});

test('the sole row has no invented predecessor or outage', () => {
  const rows = parseLog(log(line(0)));
  assert.equal(rows[0].gap, null);
  assert.equal(summarize(rows).longest, null);
  assert.equal(duration(null), 'No prior row');
});
