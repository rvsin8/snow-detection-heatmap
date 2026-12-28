'use strict';
(() => {
  const { parseLog, summarize, stamp, duration } = globalThis.ObservationModel;
  const byId = (id) => document.getElementById(id);
  const set = (id, value) => { byId(id).textContent = String(value); };
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = (tag, props, text) => {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const archive = JSON.parse(byId('archive').textContent);
  const report = byId('details');
  const palette = { intensity: 'snow', visibility: 'vis' };
  const chart = byId('chart');
  const state = { rows: [], selected: 0, focused: false, filter: 'notable', page: 0 };
  const pageSize = 16;
  let loadGeneration = 0;

  function initialize(csv, name) {
    const rows = parseLog(csv);
    const summary = summarize(rows);
    state.rows = rows;
    state.selected = summary.longest?.index ?? 0;
    state.focused = false;
    state.filter = 'notable';
    state.page = 0;
    byId('filter').value = state.filter;
    set('archive-name', name);
    set('archive-range', `${stamp(rows[0].epoch)} to ${stamp(rows.at(-1).epoch)}`);
    set('row-count', rows.length);
    set('gap-count', summary.outages);
    set('bound-count', summary.bounds);
    set('saturation-count', `${summary.saturated}/${rows.length}`);
    set('gap-callout', summary.longest
      ? `Largest unlogged interval: ${duration(summary.longest.gap)}. The absence of rows tells us nothing about conditions inside it.`
      : 'No intervals exceed the 90-second review threshold. Coverage still reflects logged time, not operating status.');
    refresh();
  }

  function refresh() {
    drawReport();
    drawChart();
    drawLedger();
  }

  function select(index) {
    if (!Number.isInteger(index) || index < 0 || index >= state.rows.length) return;
    state.selected = index;
    refresh();
  }

  function drawReport() {
    const row = state.rows[state.selected];
    const previous = state.rows[state.selected - 1];
    set('report-title', `Observation ${row.index + 1}`);
    set('selected-utc', stamp(row.epoch));
    byId('prev').disabled = row.index === 0;
    byId('next').disabled = row.index === state.rows.length - 1;
    const prior = previous ? `Since ${stamp(previous.epoch)}` : 'No earlier record in the file';
    const pairs = [
      ['Raw intensity', row.intensity], ['Frame-to-frame change', row.rate],
      ['Visibility proxy', `${row.visibility} · ${row.label}`], ['Vehicle counter output', row.traffic],
      ['Time from prior row', duration(row.gap)], ['Previous timestamp', prior],
    ];
    const fragment = document.createDocumentFragment();
    for (const [label, value] of pairs) {
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = label; dd.textContent = value;
      const group = document.createElement('div');
      group.append(dt, dd);
      fragment.append(group);
    }
    report.replaceChildren(fragment);
    const notes = [];
    if (row.outage) notes.push('This row follows a coverage break.');
    if (row.bound) notes.push('A recorded value exceeds the current detector’s expected bounds. It is shown raw, not rounded away.');
    if (row.saturated) notes.push('A ceiling value cannot distinguish relatively sharp frames from one another.');
    if (notes.length === 0) notes.push('No audit flag applies to this row. The saved outputs still lack ground-truth validation.');
    set('assessment', notes.join(' '));
  }

  function elapsedTick(seconds) {
    if (seconds === 0) return '+0s';
    const parts = [];
    for (const [unit, size] of [['d', 86400], ['h', 3600], ['m', 60], ['s', 1]]) {
      const amount = Math.floor(seconds / size);
      if (amount) parts.push(`${amount}${unit}`);
      seconds %= size;
    }
    return '+' + parts.join(' ');
  }

  function drawChart() {
    const W = 800, H = 300, L = 52, R = 20, T = 18, B = 44;
    const rows = state.rows;
    const current = rows[state.selected];
    const first = rows[0].epoch, last = rows.at(-1).epoch;
    const low = state.focused ? Math.max(first, current.epoch - 300) : first;
    const end = state.focused ? Math.min(last, current.epoch + 300) : last;
    const high = Math.max(low + 1, end); // Layout padding only for a single observation.
    const inView = (r) => r.epoch >= low && r.epoch <= high;
    const selectedRows = rows.filter(inView);
    const values = selectedRows.flatMap((row) => [row.intensity, row.visibility]);
    let max = 100, min = 0;
    for (const value of values) { if (value > max) max = value; if (value < min) min = value; }
    // Validate finite input, but accommodate logs with values near JavaScript's numeric extremes.
    const denominator = (max / 2 - min / 2);
    const x = (seconds) => L + (seconds - low) * (W - L - R) / (high - low);
    const y = (value) => T + ((max / 2 - value / 2) / denominator) * (H - T - B);
    const append = (tag, attrs, text) => chart.append(svg(tag, attrs, text));
    chart.replaceChildren();
    const boxes = svg('defs', {});
    const pattern = svg('pattern', { id: 'gap-pattern', width: 8, height: 8, patternUnits: 'userSpaceOnUse' });
    pattern.append(svg('path', { d: 'M-2 2 L2 -2 M0 8 L8 0 M6 10 L10 6', class: 'hatch' }));
    boxes.append(pattern);
    chart.append(boxes);

    for (const row of rows) {
      if (!row.outage) continue;
      const a = Math.max(row.epoch - row.gap, low), b = Math.min(row.epoch, high);
      if (b <= a) continue;
      append('rect', { x: x(a), y: T, width: x(b) - x(a), height: H - T - B, class: 'gap-fill' });
    }
    for (const value of [...new Set([min, 0, 100, max])].sort((a,b)=>a-b)) {
      const at = y(value);
      if (value !== 100 && value !== 0 && Math.abs(at - y(value > 100 ? 100 : 0)) < 16) continue;
      append('line', { x1: L, y1: at, x2: W - R, y2: at, class: value === 100 ? 'limit' : 'grid' });
      append('text', { x: L - 8, y: at + 4, 'text-anchor': 'end', class: 'ticks' }, new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format(value));
    }
    const tickTimes = [...new Set([low, low + Math.floor((end - low) / 2), end])];
    for (const at of tickTimes) {
      append('text', { x: x(at), y: H-16, 'text-anchor': at === low ? 'start' : at === end ? 'end' : 'middle', class: 'ticks time-tick' }, elapsedTick(at - low));
    }
    append('line', { x1: x(current.epoch), y1: T, x2: x(current.epoch), y2: H-B, class: 'cursor' });
    for (const [series, cls] of Object.entries(palette)) {
      let path = '';
      for (let i = 0; i < selectedRows.length; i += 1) {
        const row = selectedRows[i];
        path += `${i === 0 || row.outage ? 'M' : ' L'}${x(row.epoch).toFixed(2)} ${y(row[series]).toFixed(2)}`;
      }
      append('path', { d: path, class: cls });
      for (const row of selectedRows) {
        append('circle', { cx: x(row.epoch), cy: y(row[series]), r: row.index === current.index ? 5 : 2.4, class: cls });
      }
    }
    const hit = svg('rect', { x: L, y: T, width: W-L-R, height: H-T-B, class: 'hit' });
    hit.addEventListener('click', (event) => {
      const zoom = chart.getScreenCTM();
      if (!zoom) return;
      const here = new DOMPoint(event.clientX, event.clientY).matrixTransform(zoom.inverse());
      const closest = selectedRows.reduce((best, row) =>
        Math.abs(x(row.epoch) - here.x) < Math.abs(x(best.epoch) - here.x) ? row : best, current);
      select(closest.index);
    });
    chart.append(hit);
    byId('zoom').setAttribute('aria-pressed', String(state.focused));
    set('zoom', state.focused ? 'Show full session' : 'Focus on selection');
    const range = low === end ? `Single timestamp: ${stamp(low)}.` :
      `Elapsed from ${stamp(low)} to ${stamp(end)}.`;
    set('chart-summary', `${selectedRows.length} rows shown. ${range} Dashed line: expected intensity limit (100).`);
  }

  function drawLedger() {
    const match = (row) => state.filter === 'all' ||
      (state.filter === 'notable' ? row.outage || row.bound : row[state.filter]);
    const filtered = state.rows.filter(match);
    const start = state.page * pageSize;
    const visible = filtered.slice(start, start + pageSize);
    const container = byId('ledger-rows');
    const focusRow = document.activeElement?.dataset?.row;
    const fragment = document.createDocumentFragment();
    for (const row of visible) {
      const tr = document.createElement('tr');
      if (row.index === state.selected) tr.className = 'selected';
      const th = document.createElement('th');
      th.scope = 'row';
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = stamp(row.epoch);
      button.dataset.row = row.index;
      button.setAttribute('aria-pressed', String(row.index === state.selected));
      button.addEventListener('click', () => select(row.index));
      th.append(button);
      tr.append(th);
      const flags = [row.outage && 'Break', row.bound && 'Out of bounds', row.saturated && 'Ceiling'].filter(Boolean);
      for (const val of [duration(row.gap), row.intensity, row.visibility, flags.join(' · ') || 'No flag']) {
        const td = document.createElement('td'); td.textContent = val; tr.append(td);
      }
      fragment.append(tr);
    }
    if (visible.length === 0) {
      const tr = document.createElement('tr'), td = document.createElement('td');
      td.colSpan = 5; td.textContent = 'No rows match this filter.'; tr.append(td); fragment.append(tr);
    }
    container.replaceChildren(fragment);
    if (focusRow !== undefined) container.querySelector(`[data-row="${Number(focusRow)}"]`)?.focus({ preventScroll: true });
    set('pagination-status', visible.length ? `Showing ${start + 1}–${start + visible.length} of ${filtered.length} matches` : '0 matches');
    byId('older').disabled = state.page === 0;
    byId('newer').disabled = start + visible.length >= filtered.length;
  }

  byId('load-csv').addEventListener('change', async (event) => {
    const file = event.target.files[0], token = ++loadGeneration;
    if (!file) return;
    try {
      if (file.size > 1024 * 1024) throw new Error('Choose a log smaller than 1 MB.');
      const csv = await file.text();
      if (token !== loadGeneration) return;
      initialize(csv, file.name);
      set('notice', 'Local CSV loaded. No data left this browser.');
    } catch (error) {
      if (token === loadGeneration) set('notice', error.message + ' The previous log is still shown.');
    } finally { if (token === loadGeneration) event.target.value = ''; }
  });
  byId('restore').addEventListener('click', () => {
    loadGeneration++;
    initialize(archive, 'Bundled archive');
    set('notice', 'Bundled archive restored.');
    byId('load-csv').value = '';
  });
  byId('filter').addEventListener('change', (e) => {
    state.filter = e.target.value; state.page = 0; drawLedger();
  });
  byId('older').addEventListener('click', () => { state.page -= 1; drawLedger(); });
  byId('newer').addEventListener('click', () => { state.page += 1; drawLedger(); });
  byId('prev').addEventListener('click', () => select(state.selected - 1));
  byId('next').addEventListener('click', () => select(state.selected + 1));
  byId('zoom').addEventListener('click', () => { state.focused = !state.focused; drawChart(); });
  initialize(archive, 'Bundled archive');
})();
