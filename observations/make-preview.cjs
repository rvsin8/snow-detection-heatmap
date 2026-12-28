const { readFileSync, writeFileSync } = require('node:fs');
const { join } = require('node:path');
const { parseLog, summarize, duration, stamp } = require('./model.js');

const rows = parseLog(readFileSync(join(__dirname, '../logs/blizzard_metrics.csv'), 'utf8'));
const facts = summarize(rows);
const first = rows[0].epoch, last = rows.at(-1).epoch;
const x = (t) => 48 + (t - first) * 1000 / Math.max(last - first, 1);
const largest = facts.longest;
const lane = rows.map((r) => `<line x1="${x(r.epoch).toFixed(2)}" x2="${x(r.epoch).toFixed(2)}" y1="195" y2="226" stroke="${r.bound ? '#9e3422' : '#315e77'}" stroke-width="1.4"/>`).join('');
const start = largest ? x(largest.epoch-largest.gap) : 0;
const stop = largest ? x(largest.epoch) : 0;
const gap = largest
  ? `<rect x="${start}" y="184" width="${stop-start}" height="54" fill="url(#hatch)"/><text x="${(start+stop)/2}" y="174" text-anchor="middle" font-size="19" font-weight="700" fill="#772a1d">${duration(largest.gap)} between rows</text>`
  : '';
const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 340" width="1100" height="340" role="img" aria-labelledby="caption description">
<title id="caption">Snow Observatory log coverage</title><desc id="description">${rows.length} archived rows spread across ${duration(last-first)}. ${largest ? `Largest interval without a row: ${duration(largest.gap)}.` : 'No interval exceeds the review threshold.'}</desc>
<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M-2 2 L2 -2 M0 8 L8 0 M6 10 L10 6" stroke="#b5cbd4" fill="none"/></pattern></defs>
<rect width="1100" height="340" fill="#eff5f7"/>
<g font-family="sans-serif" fill="#112d3a">
<text x="48" y="42" font-size="15" letter-spacing="2" font-weight="700">SNOW OBSERVATORY / COVERAGE NOTE</text>
<text x="44" y="100" font-size="53" font-weight="700" font-family="Georgia,serif">A gap isn’t a clear sky.</text>
<text x="48" y="135" font-size="20" fill="#405d68">Each tick is a saved detector row. Compare the spacing, not the weather.</text>
<rect x="48" y="188" width="1000" height="45" fill="#fbfdff" stroke="#bdcfd6"/>
${gap}${lane}
<text x="48" y="259" font-size="16">${stamp(first)}</text>
<text x="1048" y="259" text-anchor="end" font-size="16">${stamp(last)}</text>
<line x1="48" x2="1048" y1="282" y2="282" stroke="#bdcfd6"/>
<text x="48" y="311" font-size="17" font-weight="700">${rows.length} saved rows</text>
<text x="327" y="311" font-size="17" font-weight="700" fill="#772a1d">${facts.bounds} out-of-bounds rows</text>
<text x="1048" y="311" text-anchor="end" font-size="17" font-weight="700">${facts.saturated} visibility scores at 100</text>
</g></svg>\n`;
writeFileSync(process.argv[2] || join(__dirname,'coverage.svg'), svg);
