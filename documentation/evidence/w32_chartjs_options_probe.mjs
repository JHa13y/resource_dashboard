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
   - What the extraction does and does not guard (W33): the `chartDefaults`
     literal and `makeLineChart` are sliced out of `templates/index.html` at run
     time, so the harness runs the shipped literal — but the rows labelled
     "shipped shape" (2b, 3a) measure the probe's OWN one shipped-shape sibling
     (`passedToB`), written below. Delete `plugins: {...chartDefaults.plugins}`
     from `makeLineChart` and every row printed here is byte-identical. This
     script is evidence about Chart.js; guarding the template is the pin's job
     in tests/test_metrics.py.

   W33 item 4: the probe ASSERTS. Two failure classes used to be silent:
   (a) an extraction that returns a BALANCED BUT WRONG slice — `declOf` does
       throw on a missing opener or unbalanced braces, but a decoy declaration
       earlier in the file, or a brace inside a template literal, slices
       successfully onto the wrong code. Every slice is now checked for what it
       is supposed to be, and `chartDefaults` is parsed and its keys compared.
   (b) a regressed VERDICT. Every row has an expectation below; a row that
       disagrees, goes missing, or appears unannounced exits non-zero instead of
       printing a confident table for a human to notice.

   Run:  node documentation/evidence/w32_chartjs_options_probe.mjs
   Exit: 0 harness ran and every expectation held
         2 Chrome failed
         3 harness produced no readable output
         4 a slice was not what it should be (extraction drift)
         5 a printed verdict disagrees with its expectation (behaviour changed)
   Keep `w32_chartjs_options_probe_20261129.txt` in sync with what this prints. */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import {execFileSync} from 'node:child_process';

const repo = path.resolve(import.meta.dirname, '..', '..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

function fail(code, message) {
  console.error(message);
  process.exit(code);
}

/** The source from `opener` through the end of the `{...}` that opens inside
 *  it — brace-matched, same slice discipline as `_js_block_span` in
 *  tests/test_metrics.py. Keeps a function's parameter list attached.
 *  Throws on a missing opener or unbalanced braces; that is the ONLY thing it
 *  can promise, which is why every caller asserts the slice below. */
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

/** Assert a slice IS what it was extracted to be (W33): non-empty, opening
 *  with the expected declaration, and carrying the named landmarks. A slice
 *  that is balanced but wrong returns successfully from `declOf`, so this is
 *  the only thing standing between a decoy declaration and a confident table. */
function assertSlice(name, src, opener, landmarks) {
  if (!src || !src.trim()) fail(4, `slice ${name}: empty`);
  if (!src.startsWith(opener)) {
    fail(4, `slice ${name}: does not start with ${JSON.stringify(opener)}, `
      + `got ${JSON.stringify(src.slice(0, 70))}`);
  }
  for (const needle of landmarks) {
    if (!src.includes(needle)) {
      fail(4, `slice ${name}: missing landmark ${JSON.stringify(needle)} — the `
        + 'slice is balanced but not the declaration this probe measures');
    }
  }
}

const html = fs.readFileSync(path.join(repo, 'templates/index.html'), 'utf8');
const chartJs = fs.readFileSync(path.join(repo, 'static/chart.umd.min.js'), 'utf8');

const chartDefaultsSrc = `${declOf(html, 'const chartDefaults =')};`;
const hexToRgbaSrc = declOf(html, 'function hexToRgba(');
const makeLineChartSrc = declOf(html, 'function makeLineChart(');

assertSlice('chartDefaults', chartDefaultsSrc, 'const chartDefaults =',
  ['plugins', 'scales', 'animation']);
assertSlice('hexToRgba', hexToRgbaSrc, 'function hexToRgba(', ['rgba(']);
assertSlice('makeLineChart', makeLineChartSrc, 'function makeLineChart(',
  ['new Chart(', 'canvasId']);

/* Parse the extracted literal and check its SHAPE, not just its text: a decoy
   `const chartDefaults = {};` earlier in the template slices cleanly above the
   real one, and a key-list check on the wrong object would still print a table. */
const EXPECTED_DEFAULTS = {
  keys: ['animation', 'maintainAspectRatio', 'plugins', 'responsive', 'scales'],
  pluginsKeys: ['legend'],
};
let parsedDefaults;
try {
  const ctx = vm.createContext({});
  vm.runInNewContext(`${chartDefaultsSrc}\nglobalThis.__cd = chartDefaults;`, ctx);
  parsedDefaults = ctx.__cd;
} catch (err) {
  fail(4, `chartDefaults slice does not evaluate: ${err.message}`);
}
if (!parsedDefaults || typeof parsedDefaults !== 'object') {
  fail(4, `chartDefaults slice is not an object: ${String(parsedDefaults)}`);
}
const gotKeys = Object.keys(parsedDefaults).sort();
if (gotKeys.join(',') !== EXPECTED_DEFAULTS.keys.join(',')) {
  fail(4, `chartDefaults keys ${JSON.stringify(gotKeys)} != expected `
    + `${JSON.stringify(EXPECTED_DEFAULTS.keys)} — the slice is not the `
    + 'literal the construction sites spread');
}
const gotPlugins = Object.keys(parsedDefaults.plugins || {}).sort();
if (gotPlugins.join(',') !== EXPECTED_DEFAULTS.pluginsKeys.join(',')) {
  fail(4, `chartDefaults.plugins keys ${JSON.stringify(gotPlugins)} != expected `
    + `${JSON.stringify(EXPECTED_DEFAULTS.pluginsKeys)}`);
}

const probe = String.raw`
const SENTINEL = '__w32Sentinel7c4e__';
const rows = [];
const say = (label, value) => rows.push([label, String(value)]);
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
/* A VALUE digest (W33): row 4a first compared two key lists, and two identical
   key lists can hide different values. Functions and cycles are replaced by
   named placeholders so the digest is stable and total, and the comparison is
   over values, not names. */
const digest = (o) => {
  const seen = new WeakSet();
  const json = JSON.stringify(o, (k, v) => {
    if (typeof v === 'function') return '[fn]';
    if (v && typeof v === 'object') {
      if (seen.has(v)) return '[circular]';
      seen.add(v);
    }
    return v;
  });
  return (json === undefined ? String(o) : json.length + ':' + json.slice(0, 48));
};

try {
  /* A: the shape makeLineChart had before W31 — chartDefaults itself. */
  const passedToA = chartDefaults;
  const chartA = line('probe-a', passedToA);
  /* B: the shape the shipped sites use — its own plugins, shallow-spread from
     the literal. THE PROBE'S OWN REPLICA, not the shipped construction site. */
  const passedToB = {plugins: {...chartDefaults.plugins}};
  const chartB = line('probe-b', passedToB);
  /* C: a chart built by the extracted makeLineChart() itself. */
  canvas('probe-c');
  const chartC = makeLineChart('probe-c', 'C', '#22d3ee');
  /* D: a chart that never touches chartDefaults. W33: this control rules out
     NOTHING — it reads the raw object passed in, which nothing writes, so it
     reads D-own by construction and would read D-own under a global-registry
     theory too. Row 3d is the one that excludes Chart.defaults. */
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
  say('3c control D legend.display (reads D-own by construction)',
      show(passedToD.plugins.legend.display));
  say('3d Chart.defaults.plugins.legend.display (the exclusion)',
      show(Chart.defaults.plugins.legend.display));
  say('3e resolved legend.display on A / C / E',
      [chartA, chartC, chartE].map(c => show(c.options.plugins.legend.display)).join(' / '));

  /* --- 4. The W31 sentence W32 deletes: does a plugins.legend REPLACEMENT on
     one chart change another chart's TOOLTIP? Compared BY VALUE (W33). --- */
  const tipBefore = digest(chartC.options.plugins.tooltip);
  chartA.options.plugins.legend = {display: true, position: 'bottom'};
  const tipAfter = digest(chartC.options.plugins.tooltip);
  say('4a C tooltip value digest before / after A replaces plugins.legend',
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

document.getElementById('out').textContent = rows.map(r => r.join('\t')).join('\n');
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

/* Every row, with the verdict this entry in DECISIONS.md rests on. A row whose
   value changes is a behaviour change in the vendored Chart.js, and the prose
   has to be rewritten — so it exits non-zero rather than waiting for someone
   to read a table. `~` prefixes a regex match, anything else is exact. */
const EXPECT = [
  ['Chart.version', '4.5.1'],
  ['1a chart.options === the object passed in', 'false'],
  ['1b chart.options.plugins === the plugins passed in', 'false'],
  ['1c chart.options.plugins.legend === the legend passed in', 'false'],
  ['2a retained passed-in object sees the sentinel', 'written-through-A'],
  ['2b sibling B (shallow spread) sees it', 'undefined'],
  ['2c sibling E (plugins handed by reference) sees it', 'written-through-A'],
  ['3a B.plugins.legend === chartDefaults.plugins.legend (raw)', 'true'],
  ['3b chartDefaults.plugins.legend.display (raw)', 'MUTATED-THROUGH-B'],
  ['3c control D legend.display (reads D-own by construction)', 'D-own'],
  ['3d Chart.defaults.plugins.legend.display (the exclusion)', 'true'],
  ['3e resolved legend.display on A / C / E',
   'MUTATED-THROUGH-B / MUTATED-THROUGH-B / MUTATED-THROUGH-B'],
  ['4a C tooltip value digest before / after A replaces plugins.legend',
   '~changed=false$'],
  ['4b retained A.plugins.legend after the replacement', '{display,position}'],
  ['4c retained B.plugins.legend after the replacement', '{display}'],
  ['4d retained E.plugins.legend after the replacement', '{display,position}'],
];

const rows = decode(m[1]).split('\n').filter((l) => l.trim() !== '')
  .map((l) => l.split('\t'));
fs.rmSync(dir, {recursive: true, force: true});
const seen = new Map();
for (const [label, ...rest] of rows) seen.set(label, rest.join('\t'));

const width = Math.max(...EXPECT.map((e) => e[0].length));
const problems = [];
for (const [label, want] of EXPECT) {
  const got = seen.get(label);
  if (got === undefined) {
    problems.push(`MISSING  ${label}`);
    continue;
  }
  const held = want.startsWith('~')
    ? new RegExp(want.slice(1)).test(got)
    : got === want;
  console.log(`${held ? 'ok  ' : 'FAIL'}  ${label.padEnd(width)}  ${got}`);
  if (!held) problems.push(`EXPECTED ${want}  GOT ${got}  (${label})`);
  seen.delete(label);
}
for (const [label, got] of seen) {
  problems.push(`UNEXPECTED ROW ${label} = ${got}`);
}

if (problems.length) {
  console.error('\nprobe verdict did not match its expectations:');
  for (const p of problems) console.error('  ' + p);
  process.exit(5);
}
console.log(`\nall ${EXPECT.length} expectations held.`);
