'use strict';
(function (global) {
  const HEADER = 'timestamp_epoch,snow_intensity_pct,snow_rate_per_frame,vehicles_per_min,visibility_label,visibility_score';
  const GAP_SECONDS = 90;

  // The exporter has exactly six unquoted numeric/enum fields.
  function parseLog(text) {
    if (typeof text !== 'string' || text.length > 1024 * 1024) {
      throw new Error('Choose a log smaller than 1 MB.');
    }
    const lines = text.replace(/^\uFEFF/, '').trimEnd().split(/\r?\n/);
    if (lines.shift() !== HEADER) throw new Error('The CSV header does not match the archive schema.');
    if (lines.length === 0 || lines.length > 5000) throw new Error('The log must contain 1–5,000 records.');
    if (lines.length === 1 && lines[0] === '') throw new Error('The log has no records.');
    let previous = null;
    return lines.map((line, index) => {
      const cells = line.split(',');
      const numeric = /^-?(?:\d+(?:\.\d*)?|\.\d+)$/;
      const number = (i) => numeric.test(cells[i] || '') ? Number(cells[i]) : NaN;
      const [epoch, intensity, rate, traffic, visibility] = [0, 1, 2, 3, 5].map(number);
      if (cells.length !== 6 || !Number.isSafeInteger(epoch) || epoch < 0 || epoch > 253402300799 ||
          !Number.isFinite(intensity) || !Number.isFinite(rate) || !Number.isSafeInteger(traffic) ||
          traffic < 0 || !Number.isFinite(visibility) || !['Good', 'Moderate', 'Poor'].includes(cells[4])) {
        throw new Error(`Invalid value or missing field on CSV line ${index + 2}.`);
      }
      if (previous !== null && epoch <= previous) {
        throw new Error(`Timestamps are not strictly increasing at CSV line ${index + 2}.`);
      }
      const gap = previous === null ? null : epoch - previous;
      previous = epoch;
      return {
        index, epoch, intensity, rate, traffic, label: cells[4], visibility, gap,
        outage: gap !== null && gap > GAP_SECONDS,
        bound: intensity < 0 || intensity > 100 || visibility < 0 || visibility > 100,
        saturated: visibility === 100,
      };
    });
  }

  function summarize(rows) {
    return rows.reduce((summary, row) => {
      summary.outages += +row.outage;
      summary.bounds += +row.bound;
      summary.saturated += +row.saturated;
      if (row.outage && (!summary.longest || row.gap > summary.longest.gap)) summary.longest = row;
      return summary;
    }, { outages: 0, bounds: 0, saturated: 0, longest: null });
  }

  function duration(seconds) {
    if (seconds === null) return 'No prior row';
    const h = Math.floor(seconds / 3600);
    const m = Math.floor(seconds / 60) % 60;
    const s = seconds % 60;
    return [h ? `${h}h` : '', m || h ? `${m}m` : '', `${s}s`].filter(Boolean).join(' ');
  }

  function stamp(epoch) {
    return new Date(epoch * 1000).toISOString().replace('T', ' ').replace('.000Z', ' UTC');
  }

  const api = { GAP_SECONDS, parseLog, summarize, duration, stamp };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else Object.defineProperty(global, 'ObservationModel', { value: Object.freeze(api) });
})(globalThis);
