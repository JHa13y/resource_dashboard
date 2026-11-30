/* W32 item 1: does handing Chart.js a shared `plugins` object actually share
   it? A tracked claim needs tracked evidence (W27), so this is the probe that
   answers it — run it, don't quote a paraphrase.

   Method (the part W31 got wrong):
   - REAL vendored Chart.js (`static/chart.umd.min.js`, 4.5.1) in a REAL
     browser (headless Chrome), so `getContext('2d')` returns a context. The
     earlier node attempt never constructed a chart — it printed
     `Failed to create chart: can't acquire context from the given item` —
     so everything it printed was void.
   - The probe never reads the verdict off `a.options.plugins === b.options.plugins`.
     That comparison is malformed as evidence: the left side is an options
     SUB-object and the right side of the W31 version was a whole `Chart`
     instance, so it answers false whatever Chart.js does internally.
   - Instead: retain the object that was passed in, write a key no defaults
     registry could invent (`__w32Sentinel7c4e__`) THROUGH `chart.options`,
     and read the sentinel back off the retained object and off the sibling
     chart.
   - The `chartDefaults` literal and `makeLineChart` are extracted from
     `templates/index.html` at run time, so the probe measures the shipped
     construction site rather than a paraphrase of it.

   Run:  node documentation/evidence/w32_chartjs_options_probe.mjs
   Exit status is 0 if the harness ran; the verdict is the printed table. */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {execFileSync} from 'node:child_process';

const repo = path.resolve(import.meta.dirname, '..', '..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

/** The source from `opener` through the end of the `{...}` that opens inside
 *  it — brace-matched, same slice discipline as `_js_block_span` in
 *  tests/test_metrics.py. Keeps a function's parameter list attached. */
function declOf(src, opener) {
  const at = src.indexOf(opener);
  if (at < 0) throw new Error(`missing ${opener}`);
  const start = src.indexOf('{', at);
  let depth = 0;
  for (let i = start; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) return src.slice(at, i + 1);
    }
  }
  throw new Error(`unbalanced braces after ${opener}`);
}

const html = fs.readFileSync(path.join(repo, 'templates/index.html'), 'utf8');
const chartJs = fs.readFileSync(path.join(repo, 'static/chart.umd.min.js'), 'utf8');

const chartDefaultsSrc = `${declOf(html, 'const chartDefaults =')};`;
const hexToRgbaSrc = declOf(html, 'function hexToRgba(');
const makeLineChartSrc = declOf(html, 'function makeLineChart(');

const probe = String.raw`
const SENTINEL = '__w32Sentinel7c4e__';
const out = [];
const say = (label, value) => out.push(label.padEnd(64) + ' ' + value);
const canvas = (id) => {
  const c = document.createElement('canvas');
  c.id = id;
  c.width = 320;
  c.height = 120;
  document.body.appendChild(c);
  return c;
};
const line = (id, options) => new Chart(canvas(id).getContext('2d'), {
  type: 'line', data: {labels: [], datasets: [{label: id, data: []}]}, options,
});
const show = (v) => v === undefined ? 'undefined'
  : typeof v === 'object' ? '{' + Object.keys(v).join(',') + '}' : String(v);

try {
  /* A: the shape makeLineChart had before W31 — chartDefaults itself. */
  const passedToA = chartDefaults;
  const chartA = line('probe-a', passedToA);
  /* B: the shipped shape — its own plugins, shallow-spread from the literal. */
  const passedToB = {plugins: {...chartDefaults.plugins}};
  const chartB = line('probe-b', passedToB);
  /* C: a chart built by the shipped makeLineChart() itself. */
  canvas('probe-c');
  const chartC = makeLineChart('probe-c', 'C', '#22d3ee');
  /* D: a chart that never touches chartDefaults — the control that tells a
     shared USER object apart from a write into Chart.defaults. */
  const passedToD = {plugins: {legend: {display: 'D-own'}}};
  const chartD = line('probe-d', passedToD);
  /* E: the whole-object handoff item 2 must catch — its own options object,
     but the plugins object handed over by reference. */
  const passedToE = {plugins: chartDefaults.plugins};
  const chartE = line('probe-e', passedToE);

  say('Chart.version', Chart.version);

  /* --- 1. Is the identity probe meaningful at all? --- */
  say('1a chart.options === the object passed in', chartA.options === passedToA);
  say('1b chart.options.plugins === the plugins passed in',
      chartA.options.plugins === passedToA.plugins);
  say('1c chart.options.plugins.legend === the legend passed in',
      chartA.options.plugins.legend === passedToA.plugins.legend);

  /* --- 2. Write-through, measured off the RETAINED object, never off
     chart.options. A key no defaults registry could invent. --- */
  chartA.options.plugins[SENTINEL] = 'written-through-A';
  say('2a retained passed-in object sees the sentinel', show(passedToA.plugins[SENTINEL]));
  say('2b sibling B (shallow spread) sees it', show(passedToB.plugins[SENTINEL]));
  say('2c sibling E (plugins handed by reference) sees it',
      show(passedToE.plugins[SENTINEL]));

  /* --- 3. What the shallow spread does NOT separate: plugins.legend is one
     object. Level-3 write through B, read off the retained raw objects. --- */
  say('3a B.plugins.legend === chartDefaults.plugins.legend (raw)',
      passedToB.plugins.legend === chartDefaults.plugins.legend);
  chartB.options.plugins.legend.display = 'MUTATED-THROUGH-B';
  say('3b chartDefaults.plugins.legend.display (raw)',
      show(chartDefaults.plugins.legend.display));
  say('3c control D legend.display (never touched chartDefaults)',
      show(passedToD.plugins.legend.display));
  say('3d Chart.defaults.plugins.legend.display',
      show(Chart.defaults.plugins.legend.display));
  say('3e resolved legend.display on A / C / E',
      [chartA, chartC, chartE].map(c => show(c.options.plugins.legend.display)).join(' / '));

  /* --- 4. The W31 sentence W32 deletes: does a plugins.legend REPLACEMENT on
     one chart change another chart's TOOLTIP? --- */
  const tipBefore = show(chartC.options.plugins.tooltip);
  chartA.options.plugins.legend = {display: true, position: 'bottom'};
  const tipAfter = show(chartC.options.plugins.tooltip);
  say('4a C tooltip before / after A replaces plugins.legend',
      tipBefore + ' -> ' + tipAfter + '  changed=' + (tipBefore !== tipAfter));
  say('4b retained A.plugins.legend after the replacement',
      show(passedToA.plugins.legend));
  say('4c retained B.plugins.legend after the replacement',
      show(passedToB.plugins.legend));
  say('4d retained E.plugins.legend after the replacement',
      show(passedToE.plugins.legend));
} catch (err) {
  say('PROBE ERROR', String((err && err.stack) || err));
}

document.getElementById('out').textContent = out.join('\n');
document.title = 'W32 probe done';
`;

const page = `<!doctype html><html><head><meta charset="utf-8"><title>W32 probe</title></head>
<body>
<script>${chartJs}</script>
<script>${chartDefaultsSrc}\n${hexToRgbaSrc}\n${makeLineChartSrc}</script>
<pre id="out"></pre>
<script>${probe}</script>
</body></html>`;

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'w32-probe-'));
const file = path.join(dir, 'probe.html');
fs.writeFileSync(file, page);

let dom;
try {
  dom = execFileSync(CHROME, [
    '--headless=new', '--disable-gpu', '--allow-file-access-from-files',
    `--user-data-dir=${path.join(dir, 'profile')}`,
    '--virtual-time-budget=4000', '--dump-dom', `file://${file}`,
  ], {encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'ignore']});
} catch (err) {
  console.error('chrome failed:', err.message);
  process.exit(2);
}

const m = /<pre id="out">([\s\S]*?)<\/pre>/.exec(dom);
if (!m) {
  console.error('no probe output in DOM; harness failed');
  console.error(dom.slice(0, 2000));
  process.exit(3);
}
const decode = (s) => s
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'");
console.log(decode(m[1]));
fs.rmSync(dir, {recursive: true, force: true});
