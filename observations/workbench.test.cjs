const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

// Test DOM state and handlers without claiming browser rendering or layout QA.
class NodeStub {
  constructor() { this.children = []; this.attributes = {}; this.events = {}; this.dataset = {}; }
  append(...kids) { this.children.push(...kids); }
  replaceChildren(...kids) { this.children = kids; }
  setAttribute(key, value) { this.attributes[key] = String(value); }
  addEventListener(name, callback) { this.events[name] = callback; }
  find(predicate) {
    if (predicate(this)) return this;
    for (const child of this.children) {
      const result = child.find(predicate);
      if (result) return result;
    }
  }
}
const file = (name) => readFileSync(join(__dirname, name), 'utf8');
function makeEnv() {
  const nodes = Object.fromEntries([...file('index.html').matchAll(/\bid="([^"]+)"/g)].map((m) => [m[1],new NodeStub()]));
  nodes.archive = new NodeStub();
  nodes.archive.textContent = JSON.stringify(file('../logs/blizzard_metrics.csv'));
  const document = {
    getElementById: (id) => nodes[id],
    createElement: () => new NodeStub(),
    createElementNS: () => new NodeStub(),
    createDocumentFragment: () => new NodeStub(),
  };
  runInNewContext(file('workbench.js'), { document, ObservationModel: require('./model.js') });
  return nodes;
}

test('startup, interval focus, stepping, ledger, import refusal, and restore', async () => {
  const n = makeEnv();
  assert.equal(n['report-title'].textContent, 'Observation 74');
  assert.match(n['gap-callout'].textContent, /3h 23m 26s/);
  assert.equal(n['row-count'].textContent, '91');
  assert.equal(n['bound-count'].textContent, '9');
  assert.equal(n['saturation-count'].textContent, '83/91');
  const fullPaths = n.chart.children.filter(x => x.attributes.class === 'snow' && x.attributes.d);
  assert.equal(fullPaths.length, 1);
  assert.equal(fullPaths[0].attributes.d.match(/M/g).length, 5);
  n.zoom.events.click();
  assert.equal(n.zoom.attributes['aria-pressed'], 'true');
  assert.match(n['chart-summary'].textContent, /^[1-9] rows/);
  n.next.events.click();
  assert.equal(n['report-title'].textContent, 'Observation 75');
  n.filter.events.change({ target: { value: 'all' } });
  assert.match(n['pagination-status'].textContent, /1–16 of 91/);
  n.newer.events.click();
  assert.match(n['pagination-status'].textContent, /17–32 of 91/);
  const row = n['ledger-rows'].find(x => x.dataset.row === 16);
  row.events.click();
  assert.equal(n['report-title'].textContent, 'Observation 17');
  const input = n['load-csv'];
  await input.events.change({ target: {files: [{ size: 4, text: async () => 'oops'}]} });
  assert.match(n.notice.textContent, /previous log is still shown/);
  assert.equal(n['row-count'].textContent, '91');
  const one = file('../logs/blizzard_metrics.csv').split(/\r?\n/).slice(0,2).join('\n');
  await input.events.change({ target: {files: [{size: one.length, name: '<my-local-log>.csv', text: async () => one}]} });
  assert.equal(n['archive-name'].textContent, '<my-local-log>.csv');
  assert.equal(n['row-count'].textContent, '1');
  n.restore.events.click();
  assert.equal(n['archive-name'].textContent, 'Bundled archive');
  assert.equal(n['row-count'].textContent, '91');
});

const tickLabels = (n) => n.chart.children
  .filter(x => x.attributes.class === 'ticks time-tick').map(x => x.textContent);

test('elapsed chart ticks identify dates and stay distinct at day and second scales', async () => {
  const n = makeEnv();
  assert.deepEqual(tickLabels(n), ['+0s', '+2h 23m 25s', '+4h 46m 51s']);
  assert.match(n['chart-summary'].textContent,
    /Elapsed from 2026-02-22 20:40:09 UTC to 2026-02-23 01:27:00 UTC/);

  const [header, first] = file('../logs/blizzard_metrics.csv').split(/\r?\n/);
  const [epoch, ...data] = first.split(',');
  async function readWithOffsets(offsets) {
    const csv = [header, ...offsets.map(seconds => [Number(epoch)+seconds, ...data].join(','))].join('\n');
    const target = { files: [{ size: csv.length, name: 'local.csv', text: async () => csv }] };
    await n['load-csv'].events.change({ target });
    assert.match(n.notice.textContent, /No data left this browser/);
  }
  await readWithOffsets([0, 172800]);
  assert.deepEqual(tickLabels(n), ['+0s', '+1d', '+2d']);
  assert.match(n['chart-summary'].textContent,
    /Elapsed from 2026-02-22 20:40:09 UTC to 2026-02-24 20:40:09 UTC/);
  assert.equal(n.chart.children.filter(x => x.attributes.class === 'gap-fill').length, 1);
  const path = n.chart.children.find(x => x.attributes.class === 'snow' && x.attributes.d);
  assert.equal(path.attributes.d.match(/M/g).length, 2);
  n.zoom.events.click();
  assert.deepEqual(tickLabels(n), ['+0s', '+2m 30s', '+5m']);
  assert.match(n['chart-summary'].textContent, /Elapsed from 2026-02-24 20:35:09 UTC to 2026-02-24 20:40:09 UTC/);

  await readWithOffsets([0, 6]);
  assert.deepEqual(tickLabels(n), ['+0s', '+3s', '+6s']);
  await readWithOffsets([0, 1]);
  assert.deepEqual(tickLabels(n), ['+0s', '+1s']);
  await readWithOffsets([0]);
  assert.deepEqual(tickLabels(n), ['+0s']);
  assert.match(n['chart-summary'].textContent, /Single timestamp: 2026-02-22 20:40:09 UTC/);
});
