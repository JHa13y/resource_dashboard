/* W34 item 4 — the executed check for the GPU card surface: the reconcile, the
   W34 hold across a degraded tick, and the identity stamp that decides whether
   a trend line is cleared.
 *
 * This is the W33 reconcile harness, moved out of `docs/` (gitignored, so the
 * only thing that ever executed brand-new destructive code was a script nobody
 * runs) and extended to the shapes that had been reasoned about but never run.
 * It has no host dependency — a DOM stub plus `node:vm`, no browser, no Chart.js
 * — so unlike `w32_chartjs_options_probe.mjs` it belongs in CI, and
 * `tests/test_metrics.py::test_w34_evidence_harness_executes_the_gpu_surface`
 * runs it as part of `pytest`.
 *
 * Every scenario builds a FRESH sandbox: the hold is state, and state that
 * leaks between scenarios would hide the very thing being pinned.
 *
 * Run:  node documentation/evidence/w34_gpu_reconcile_harness.mjs
 *       node documentation/evidence/w34_gpu_reconcile_harness.mjs mutate=raw-tick
 *       node documentation/evidence/w34_gpu_reconcile_harness.mjs mutate=no-hold
 *       node documentation/evidence/w34_gpu_reconcile_harness.mjs mutate=always-fallback
 *
 * The `mutate=` modes re-apply a known regression to the extracted source. A
 * run in a mutate mode MUST print FAIL — that is this artifact's anti-vacuity
 * check, and the reason the scenarios below are worth the bytes they cost:
 *   raw-tick        reconcile against the raw tick instead of the held list
 *                   (the W34 item 1 regression)  → the hold scenarios FAIL.
 *   no-hold         delete the hold: a degraded tick reconciles against `[]`.
 *   always-fallback restore the unconditional `idx-${index}` fallback (W34
 *                   item 2) → the BDF-flap scenarios FAIL. */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const repo = path.resolve(import.meta.dirname, '..', '..');
const html = fs.readFileSync(path.join(repo, 'templates/index.html'), 'utf8');

/** The declaration from `opener` through the brace that closes it. */
function declOf(src, opener) {
  const at = src.indexOf(opener);
  if (at < 0) throw new Error(`missing ${opener}`);
  const start = src.indexOf('{', at);
  let depth = 0;
  for (let i = start; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) return src.slice(at, i + 1);
  }
  throw new Error(`unbalanced braces after ${opener}`);
}

/** One statement, from `opener` through the first `;` — for the hold's state. */
function stmtOf(src, opener) {
  const at = src.indexOf(opener);
  if (at < 0) throw new Error(`missing ${opener}`);
  const end = src.indexOf(';', at);
  if (end < 0) throw new Error(`unterminated ${opener}`);
  return src.slice(at, end + 1);
}

let source = [
  'const MAX_POINTS = 60;',
  declOf(html, 'function colorFor('),
  declOf(html, 'function nowLabel('),
  declOf(html, 'function gpuIndex('),
  declOf(html, 'function gpuIdentity('),
  declOf(html, 'function gpuIsPositional('),
  declOf(html, 'function gpuIdentityFor('),
  declOf(html, 'function gpuScope('),
  stmtOf(html, 'const GPU_HOLD_TICKS'),
  stmtOf(html, 'let gpuHeld'),
  declOf(html, 'function gpuTickUsable('),
  declOf(html, 'function gpuReport('),
  declOf(html, 'function makeGpuChart('),
  'var gpuCharts = {};',
  declOf(html, 'function updateGPUs('),
].join('\n');

const mode = (process.argv[2] || '').replace(/^mutate=/, '');
if (mode === 'raw-tick') {
  // The W33 shape: `present` from the raw tick, so an empty tick is a fact.
  source = source.replace(
    'report.gpus.map((gpu, position) => gpuScope(sysKey, gpu, position))',
    'gpus.map((gpu, position) => gpuScope(sysKey, gpu, position))');
} else if (mode === 'no-hold') {
  // The hold exists but never holds: a degraded tick answers "no GPUs".
  source = source.replace(
    'if (gpuHeld.gpus.length && gpuHeld.staleTicks < GPU_HOLD_TICKS) {',
    'if (false) {');
} else if (mode === 'always-fallback') {
  // The W33 shape: whatever this tick reported IS the identity.
  source = source.replace(
    'const identity = gpuIdentityFor(card, gpu, index);',
    'const identity = gpuIdentity(gpu, index);');
}
if (mode && !['raw-tick', 'no-hold', 'always-fallback'].includes(mode)) {
  throw new Error(`unknown mutate mode ${mode}`);
}

/* --- The physical cards -------------------------------------------------- */
/* `_merge_gpu_lists` renumbers the merged list on every scrape
   (`for i, gpu in enumerate(kept): gpu["index"] = i`), so the index a card
   carries is its POSITION in that tick's list — which is why one scope can
   change physical card between ticks, and why the reconcile needs an identity
   stamp that is not the scope. */
const nv = { name: 'NVIDIA GeForce RTX 3090', pci_bus_id: '00000001:00:00.0',
  utilization_pct: 42, temperature_c: 71 };
const amd = { name: 'AMD Radeon AI PRO R9700', pci_bus_id: '0000:e0:00.0',
  utilization_pct: 11, temperature_c: 44 };
const tick = (...cards) => cards.map((c, i) => ({ ...c, index: i }));

/* --- DOM + Chart stubs --------------------------------------------------- */
function freshRun() {
  const byId = new Map();
  const charts = [];
  class Chart {
    constructor(ctx, cfg) {
      this.data = cfg.data;
      this.options = cfg.options;
      this.destroyed = false;
      charts.push(this);
    }
    destroy() { this.destroyed = true; }
    update() {}
  }
  function el(id) {
    const node = {
      id,
      dataset: {},
      style: {},
      children: [],
      textContent: '',
      title: '',
      className: '',
      _html: '',
      getContext: () => ({}),
      remove() {
        const parent = node.parentNode;
        if (!parent) return;
        parent.children = parent.children.filter((c) => c !== node);
        for (const [k, v] of byId) {
          if (v === node || v.parentNode === node) byId.delete(k);
        }
      },
    };
    Object.defineProperty(node, 'innerHTML', {
      get() { return node._html; },
      set(v) {
        node._html = v;
        /* The ids in the template literal are interpolated before assignment,
           so a plain scan finds every descendant the lookups will ask for. */
        for (const m of v.matchAll(/id="([^"]+)"/g)) {
          const child = el(m[1]);
          child.parentNode = node;
          node.children.push(child);
          byId.set(m[1], child);
        }
      },
    });
    byId.set(id, node);
    return node;
  }
  const attach = (node) => {
    node.appendChild = (child) => {
      node.children.push(child);
      child.parentNode = node;
      byId.set(child.id, child);
    };
    return node;
  };
  const document = {
    getElementById: (id) => byId.get(id) || null,
    createElement: () => attach(el('')),
  };
  const container = attach(el('gpu-container'));
  const sandbox = { document, Chart, console };
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);
  const updateGPUs = vm.runInContext('updateGPUs', sandbox);
  return {
    /* Drive a payload through the SAME expression the call sites use
       (`updateGPUs(name, sm.gpus || [])`), so a missing key, an explicit
       `undefined` and `[]` arrive as the one thing the client sees. */
    payload: (sm) => updateGPUs('nas', sm.gpus || []),
    raw: (...args) => updateGPUs('nas', ...args),
    byId,
    charts,
    container,
    registry: () => sandbox.gpuCharts,
    /* The observable surface, in the operator's terms rather than the DOM's. */
    view: () => ({
      cards: container.children.filter((c) => c.id.startsWith('gpu-'))
        .map((c) => c.id),
      scopes: Object.keys(sandbox.gpuCharts),
      built: charts.length,
      destroyed: charts.filter((c) => c.destroyed).length,
      points: Object.fromEntries(Object.entries(sandbox.gpuCharts).map(
        ([k, c]) => [k, c.data.labels.length])),
      util: Object.fromEntries(Object.entries(sandbox.gpuCharts).map(
        ([k, c]) => [k, c.data.datasets[0].data.join(',')])),
      temp: Object.fromEntries(Object.entries(sandbox.gpuCharts).map(
        ([k, c]) => [k, c.data.datasets[1].data.join(',')])),
      stale: [...byId.keys()].filter((k) => k.startsWith('gpu-stale-')
        && byId.get(k).style.display !== 'none')
        .map((k) => k.slice('gpu-stale-'.length)).sort(),
      titles: [...byId.entries()].filter(([k]) => k.startsWith('gpu-title-'))
        .map(([k, v]) => v.textContent).sort(),
      note: byId.has('no-gpu-note'),
      stamps: container.children
        .filter((c) => c.dataset.pci)
        .map((c) => `${c.id}=${c.dataset.pci}`).sort(),
    }),
  };
}

/* --- Scenarios ----------------------------------------------------------- */
/* Each returns a list of failure strings (empty = PASS). `v` is the view after
   the last step, `before` the view after the first. */
const scenarios = [
  {
    name: 'departed GPU: card down, chart destroyed, no spliced series (W33)',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: tick(amd) }); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], scopes: ['nas-0'], built: 2, destroyed: 1,
      points: { 'nas-0': 1 }, util: { 'nas-0': '11' }, temp: { 'nas-0': '44' },
      stale: [], note: false,
      titles: ['GPU 0 · AMD Radeon AI PRO R9700'],
    }),
  },
  {
    name: 'gpus: [] on a box that has GPUs holds the cards, marked stale',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [] }); return [b, r.view()]; },
    check: ([b, v]) => fail(v, {
      cards: ['gpu-nas-0', 'gpu-nas-1'], scopes: ['nas-0', 'nas-1'],
      built: 2, destroyed: 0, points: { 'nas-0': 1, 'nas-1': 1 },
      util: { 'nas-0': '42', 'nas-1': '11' }, stale: ['nas-0', 'nas-1'],
      note: false,
    }) .concat(same(v, b, 'stamps')),
  },
  {
    name: 'gpus missing from the payload holds the cards too',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({}); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0', 'gpu-nas-1'], destroyed: 0,
      points: { 'nas-0': 1, 'nas-1': 1 }, stale: ['nas-0', 'nas-1'],
      note: false,
    }),
  },
  {
    name: 'gpus: undefined holds the cards too',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: undefined }); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0', 'gpu-nas-1'], destroyed: 0,
      points: { 'nas-0': 1, 'nas-1': 1 }, stale: ['nas-0', 'nas-1'],
      note: false,
    }),
  },
  {
    name: 'a GPU gone for longer than the hold is removed, once',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) });
      for (let i = 0; i < 4; i++) r.payload({ gpus: [] });
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [], scopes: [], built: 2, destroyed: 2, stale: [], note: true,
    }),
  },
  {
    name: 'a card with no BDF at all (JetPack SoC) is stable, not a change',
    steps: (r) => { const soc = [{ index: 0, name: 'Orin', utilization_pct: 5 }];
      r.raw(soc); r.raw(soc); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], points: { 'nas-0': 2 }, built: 1, destroyed: 0,
      stale: [], stamps: ['gpu-nas-0=idx-0'],
    }),
  },
  {
    name: 'BDF present → absent → present does not clear the series (W34)',
    steps: (r) => { r.payload({ gpus: tick(nv) });
      r.payload({ gpus: [{ index: 0, name: nv.name, utilization_pct: 60 }] });
      r.payload({ gpus: tick(nv) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], points: { 'nas-0': 3 },
      util: { 'nas-0': '42,60,42' }, built: 1, destroyed: 0, stale: [],
      stamps: ['gpu-nas-0=0001:00:00.0'],
    }),
  },
  {
    name: 'pynvml\'s literal "unknown" BDF does not clear the series either',
    steps: (r) => { r.payload({ gpus: tick(nv) });
      r.payload({ gpus: [{ ...nv, pci_bus_id: 'unknown' }] });
      r.payload({ gpus: tick(nv) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], points: { 'nas-0': 3 }, built: 1, destroyed: 0,
      stamps: ['gpu-nas-0=0001:00:00.0'],
    }),
  },
  {
    name: 'one card at two domain widths is one card',
    steps: (r) => { r.payload({ gpus: [{ ...nv, index: 0 }] });
      r.payload({ gpus: tick({ ...nv, pci_bus_id: '1:00:00.0' }) });
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], points: { 'nas-0': 2 }, built: 1, destroyed: 0,
      stamps: ['gpu-nas-0=0001:00:00.0'],
    }),
  },
  {
    name: 'an uppercase BDF is the same card as a lowercase one',
    steps: (r) => { r.payload({ gpus: tick({ ...amd, pci_bus_id: '0000:E0:00.0' }) });
      r.payload({ gpus: tick(amd) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0'], points: { 'nas-0': 2 }, built: 1, destroyed: 0,
      stamps: ['gpu-nas-0=0000:e0:00.0'],
    }),
  },
  {
    name: 'function digits are kept: .1 twice is one card, .7 is another',
    steps: (r) => { const f1 = { ...amd, pci_bus_id: '0000:e0:00.1' };
      r.payload({ gpus: tick(f1) }); r.payload({ gpus: tick(f1) });
      const b = r.view();
      r.payload({ gpus: tick({ ...amd, pci_bus_id: '0000:e0:00.7' }) });
      return [b, r.view()]; },
    check: ([b, v]) => (b.points['nas-0'] === 2 ? []
      : [`the two identical .1 ticks cleared the series: ${b.points['nas-0']}`])
      .concat(fail(v, { cards: ['gpu-nas-0'], points: { 'nas-0': 1 }, built: 1,
        destroyed: 0, stamps: ['gpu-nas-0=0000:e0:00.7'] })),
  },
  {
    name: 'two entries resolving to one scope: one card, one chart, no leak',
    steps: (r) => { r.raw([{ index: 1, name: 'A', utilization_pct: 1 },
      { name: 'B', utilization_pct: 2 }]); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-1'], scopes: ['nas-1'], built: 1, destroyed: 0,
      /* W32's finding, kept honest: the second entry writes its gauges into
         the card the loop just made for the first, so the one chart carries
         both samples. Mislabelling, not a chart leak. */
      points: { 'nas-1': 2 },
    }),
  },
  {
    name: 'gpus: [null] neither throws nor takes the cards down',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [null] }); r.payload({ gpus: tick(nv, amd) });
      return [b, r.view()]; },
    check: ([b, v]) => same(v, b, 'cards').concat(fail(v, {
      cards: ['gpu-nas-0', 'gpu-nas-1'], destroyed: 0,
      points: { 'nas-0': 2, 'nas-1': 2 }, stale: [], note: false,
    })),
  },
  {
    name: 'one malformed entry among good ones holds the whole surface',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [nv, null] }); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-0', 'gpu-nas-1'], destroyed: 0,
      points: { 'nas-0': 1, 'nas-1': 1 }, stale: ['nas-0', 'nas-1'],
    }),
  },
];

/** Compare a view against the expected observable surface. Keys absent from
    *want* are not compared; a mismatch is a failure string, not an exception,
    so one run reports every scenario. */
function fail(v, want) {
  const problems = [];
  for (const [key, expected] of Object.entries(want)) {
    const got = v[key];
    const ok = JSON.stringify(got) === JSON.stringify(expected);
    if (!ok) problems.push(`${key}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(got)}`);
  }
  return problems;
}

/** Assert one sub-surface is unchanged between two views. */
function same(v, b, key) {
  return JSON.stringify(v[key]) === JSON.stringify(b[key]) ? []
    : [`${key} changed: ${JSON.stringify(b[key])} → ${JSON.stringify(v[key])}`];
}

let failed = 0;
console.log('mode:', mode || '(unmutated)');
for (const scenario of scenarios) {
  let problems;
  try {
    problems = scenario.check(scenario.steps(freshRun()));
  } catch (err) {
    problems = [`threw: ${err && err.message}`];
  }
  if (problems.length) {
    failed += 1;
    console.log(`FAIL  ${scenario.name}`);
    for (const p of problems) console.log(`        ${p}`);
  } else {
    console.log(`pass  ${scenario.name}`);
  }
}
console.log(`${scenarios.length - failed}/${scenarios.length} scenarios pass`);
console.log(failed === 0 ? 'RESULT: PASS' : 'RESULT: FAIL');
process.exit(failed === 0 ? 0 : 1);
