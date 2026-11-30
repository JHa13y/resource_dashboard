/* W34 item 4 — the executed check for the GPU card surface: the reconcile, the
   W34 hold across a degraded tick, the W35 per-SCOPE hold, the identity stamp
   that decides whether a trend line is cleared, the paths that skip
   `updateGPUs` entirely, and the fleet strip.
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
 *       node documentation/evidence/w34_gpu_reconcile_harness.mjs mutate=no-scope-hold
 *
 * The `mutate=` modes re-apply a known regression to the extracted source, and
 * each one is asserted to have matched exactly once — a replacement that
 * silently missed prints a PASS for a bug that was never re-applied. A run in a
 * mutate mode MUST print FAIL; that is this artifact's anti-vacuity check, and
 * the reason the scenarios below are worth the bytes they cost:
 *   raw-tick         reconcile against the raw tick instead of the held list
 *                    (the W34 item 1 regression) → the hold scenarios FAIL.
 *   no-hold          held scopes are never carried into the render: a degraded
 *                    tick reconciles against `[]`.
 *   always-fallback  restore the unconditional `idx-${index}` fallback (W34
 *                    item 2), both halves — the stamp guard AND the W36 scope
 *                    guard, since either one alone now covers the flap → the
 *                    BDF-flap scenarios FAIL.
 *   no-scope-hold    W35 M1: never consult the per-scope map → a device missing
 *                    from an otherwise normal answer is removed on the spot.
 *   never-expire     W35 M2: never spend a per-scope hold → a GPU that really
 *                    has left stays on the page forever.
 *   pulse-held       W35 M3: drop the `held` modifier → a held card keeps
 *                    pulsing its throttle alarm.
 *   no-age           W35 M4: no age on the held badge's title.
 *   hold-across-reset W35 M5: the reset forgets to drop the hold → returning
 *                    from Fleet renders `–`-with-badge shells.
 *   strip-raw        W35 M6: the fleet strip takes the raw tick as an answer and
 *                    the formatter loses its guard → `gpus: [null]` throws.
 *   index-scope      W36 M1: `gpuScope` back to the positional index → the
 *                    middle-drop and first-drop scenarios FAIL (the dropped
 *                    device's neighbour is held in its place, under the
 *                    neighbour's name).
 *   no-adopt         W36 item 1's guard removed: a failed BDF read is left at
 *                    its fallback identity → the W34 flap scenarios FAIL (the
 *                    card duplicates itself and its series splits).
 *   no-name-guard    W36: adoption stops requiring the name to match → an
 *                    unreadable entry rides a departed card's scope and trend
 *                    when the names disagree.
 *   no-fold-strip    W38 M3: the adoption guard compares the RAW `name` again →
 *                    the fold-carrying scenario FAILS (the guard declines on the
 *                    tick it exists for and the card duplicates itself).
 *   no-continuity    W38 M4: adoption stops requiring that the entry previously
 *                    held a readable identity → the never-readable entry adopts
 *                    a departed same-named card's BDF and trend line.
 *   strip-bound      W36 M4: the strip's bound diverges from the detail bound →
 *                    the column blanks a tick before the card comes down.
 *   strip-clock-render W36 M5: the strip's clock advances on the RENDER instead
 *                    of the tick → tab clicks burn the hold on unchanged data. */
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
  declOf(html, 'function gpuIsUnreadable('),
  declOf(html, 'function gpuIdentityFor('),
  declOf(html, 'function gpuNameKey('),
  stmtOf(html, 'let gpuLastIdentity'),
  declOf(html, 'function gpuResolveIdentities('),
  declOf(html, 'function gpuScope('),
  stmtOf(html, 'const GPU_HOLD_TICKS'),
  stmtOf(html, 'let gpuScopeHeld'),
  declOf(html, 'function gpuTickUsable('),
  declOf(html, 'function gpuReport('),
  declOf(html, 'function makeGpuChart('),
  'var gpuCharts = {};',
  declOf(html, 'function gpuBadgeClass('),
  declOf(html, 'function updateGPUs('),
  /* The two paths W34 could not reach because they never call `updateGPUs`
     (W35 item 2) and the tab-switch reset (W35 item 3). The reset is the REAL
     function, not an imitation of it — the defect is precisely that the hold
     outlives the DOM, so the scenario has to run the code that empties it. The
     four stubs are the CPU/mem/LLM half of that function, which this surface
     does not own. */
  declOf(html, 'function resetGpuHold('),
  declOf(html, 'function markGpuSurfaceDegraded('),
  'var cpuChart = null;',
  'var memChart = { data: { labels: [], datasets: [{ data: [] }] }, update() {} };',
  'var llmCards = new Map();',
  'var llmCardsOwner = null;',
  declOf(html, 'function resetDetailCharts('),
  /* The fleet strip (W35 item 4) and everything it calls. */
  declOf(html, 'function dotClass('),
  declOf(html, 'function normalizeLlms('),
  declOf(html, 'function fleetSum('),
  declOf(html, 'function reportingStatus('),
  declOf(html, 'function partialTotalTitle('),
  declOf(html, 'function partialKeyTitle('),
  stmtOf(html, 'const fleetGpuHeld'),
  declOf(html, 'function gpuColumnText('),
  declOf(html, 'function advanceFleetGpu('),
  declOf(html, 'function fleetGpuColumn('),
  declOf(html, 'function updateFleetStrip('),
].join('\n');

/** Apply one mutation, or throw. A `replace` that matched zero times (drift)
    *or* more than once (the wrong copy) would otherwise print a PASS for a
    regression that was never applied. */
function mutate(from, to) {
  const hits = source.split(from).length - 1;
  if (hits !== 1) {
    throw new Error(`mutation ${JSON.stringify(from)} matched ${hits} times, expected 1`);
  }
  source = source.replace(from, to);
}

const mode = (process.argv[2] || '').replace(/^mutate=/, '');
if (mode === 'raw-tick') {
  // The W33 shape: `present` from the raw tick, so an empty tick is a fact.
  mutate('report.gpus.map((gpu, position) => gpuScope(sysKey, gpu, position))',
    'gpus.map((gpu, position) => gpuScope(sysKey, gpu, position))');
} else if (mode === 'no-hold') {
  /* W36 re-shapes this mutation: item 2 collapsed the per-LIST hold into the
     per-scope one, so "the hold exists but never holds" is now "a held scope is
     never carried into the render" — the degraded tick reconciles against `[]`,
     which is the W34 M2 regression in the unified shape. */
  mutate('if (!answered.has(scope)) answer.push(held.gpu);',
    'if (false) answer.push(held.gpu);');
} else if (mode === 'always-fallback') {
  /* The W33 shape: whatever this tick reported IS the identity. W36 moved that
     guard from the stamp to the SCOPE (`gpuResolveIdentities`), so removing the
     stamp guard alone is now a no-op — the entry that reaches the render loop
     already carries the resolved identity. This mode therefore removes both
     halves of the guard, which is what "the fallback is unconditional" means in
     the unified shape; `no-adopt` below isolates the scope half. */
  mutate('const identity = gpuIdentityFor(card, gpu, index);',
    'const identity = gpuIdentity(gpu, index);');
  mutate('  const name = gpuNameKey(gpus[position].name);',
    '  return gpus.slice();\n  const name = gpuNameKey(gpus[position].name);');
} else if (mode === 'no-scope-hold') {
  // W35 M1: back to holding the LIST. The per-scope map is never consulted, so
  // a device missing from an otherwise normal answer is removed on the spot.
  mutate('for (const [scope, held] of gpuScopeHeld.byScope) {',
    'for (const [scope, held] of new Map()) {');
} else if (mode === 'never-expire') {
  // W35 M2: a per-scope hold that never spends — a genuinely removed GPU is
  // kept on the page for the life of the tab.
  mutate(`    if (held.ticks > GPU_HOLD_TICKS) continue;
    staleFor.set(scope, held.ticks);`, `    if (false) continue;
    staleFor.set(scope, held.ticks);`);
} else if (mode === 'pulse-held') {
  // W35 M3: held alarms keep pulsing.
  mutate("${heldTicks ? ' held' : ''}", '');
} else if (mode === 'no-age') {
  // W35 M4: the held badge says "stale" and nothing about how old.
  mutate('staleEl.title = heldTicks', 'staleEl.title = (0 && heldTicks)');
} else if (mode === 'hold-across-reset') {
  // W35 M5: the reset empties the DOM and keeps the hold, so the first tick
  // back rebuilds held cards into an emptied container.
  mutate('  resetGpuHold();\n', '');
} else if (mode === 'strip-raw') {
  // W35 M6: the pre-W35 strip — the raw tick is taken as an answer whatever it
  // carries, and with the formatter's guard gone `gpus: [null]` throws inside
  // the render that `onmessage` runs without a try/catch.
  mutate('gpuTickUsable(gpus) ? gpuResolveIdentities(s.name, gpus, known) : []',
    'gpus');
  mutate('gpus.map(g => g && g.utilization_pct != null',
    'gpus.map(g => g.utilization_pct != null');
} else if (mode === 'index-scope') {
  /* W36 M1: the defect this batch exists for — the scope is the position in
     this tick's list again, so the scope that goes unanswered is the previous
     tick's LAST entry and the dropped device is answered by its neighbour. */
  mutate('return `${sysKey}-${gpuIsUnreadable(identity) ? `idx-${index}` : identity}`;',
    'return `${sysKey}-${index}`;');
} else if (mode === 'no-adopt') {
  /* W36 item 1's guard: a failed BDF read is left on the fallback identity, so
     the card moves scope for the duration of one bad sysfs read. */
  mutate('  const name = gpuNameKey(gpus[position].name);',
    '  return gpus.slice();\n  const name = gpuNameKey(gpus[position].name);');
} else if (mode === 'no-name-guard') {
  // W36: adopt on position alone — the double fault mislabels the survivor.
  mutate('if (!name || name !== gpuNameKey(orphaned[0].name)) {',
    'if (false) {');
} else if (mode === 'no-fold-strip') {
  /* W38 item 2 / M3: compare the RAW `name` again. Every producer folds the
     board vendor into it using the card's own BDF, so the tick whose BDF read
     failed is also the tick that lost the suffix: the guard declines on exactly
     the tick it exists for and the card duplicates itself. The emptiness rule is
     left in place — this mode is the fold, not the evidence requirement. */
  mutate("    ? name.replace(/\\s*\\([^()]*\\)\\s*$/, '').trim() : '';",
    "    ? name : '';");
} else if (mode === 'no-continuity') {
  /* W38 item 3 / M4: drop the continuity precondition. An entry that was never
     readable adopts a departed same-named card's identity: it wears a gone
     card's BDF, inherits its trend line with no discontinuity marker, and the
     departed device is never marked stale. */
  mutate('if (known.some(entry => entry.identity === fallback)) return gpus.slice();',
    'if (false) return gpus.slice();');
} else if (mode === 'strip-bound') {
  // W36 M4: the strip spends its bound one tick before the detail cards do.
  mutate(`      if (held.ticks > GPU_HOLD_TICKS) continue;
      next.set(scope, held);
    }
    if (next.size) fleetGpuHeld.set(s.name, next);`,
    `      if (held.ticks >= GPU_HOLD_TICKS) continue;
      next.set(scope, held);
    }
    if (next.size) fleetGpuHeld.set(s.name, next);`);
} else if (mode === 'strip-clock-render') {
  /* W36 M5: the clock advances where the strip is RENDERED. `selectSystem`
     calls that with retained metrics, so Fleet → a box → Fleet ages a hold that
     no tick touched. */
  mutate('function updateFleetStrip(systems) {\n  const strip',
    'function updateFleetStrip(systems) {\n  advanceFleetGpu(systems);\n  const strip');
}
if (mode && !['raw-tick', 'no-hold', 'always-fallback', 'no-scope-hold',
  'never-expire', 'pulse-held', 'no-age', 'hold-across-reset', 'strip-raw',
  'index-scope', 'no-adopt', 'no-name-guard', 'no-fold-strip', 'no-continuity',
  'strip-bound', 'strip-clock-render'].includes(mode)) {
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
/* A third card, so a scenario can drop ONE device out of an otherwise normal
   answer — the shape every defect in the last three batches actually was. */
const arc = { name: 'Intel Arc B580', pci_bus_id: '0000:03:00.0',
  utilization_pct: 7, temperature_c: 38 };
const tick = (...cards) => cards.map((c, i) => ({ ...c, index: i }));
/* One fleet-strip row's payload, as `systems` carries it. */
const sysNamed = (name, metrics) => ({ name, status: 'up', metrics });
const sys = (metrics) => sysNamed('nas', metrics);

/* W38 item 2: the names a real producer emits. All five GPU producers fold the
   board vendor into `name` using the card's OWN `bus_id`
   (`_fold_board_vendor_into_name`, collectors/gpu.py:178, applied at :257, :340,
   :795, :948, :1018), so the tick whose BDF read fails is ALSO the tick that
   loses the ` (Gigabyte)` / ` (ASRock)` suffix. The fixtures above carry
   UNFOLDED names and build the bad tick as `{...nv, pci_bus_id: undefined}` —
   reusing the good tick's `name`, which the collector cannot produce, so a
   mutation reddening THOSE fixtures was evidence about a payload that does not
   exist. These carry the fold and drop it together with the BDF. */
const nvFolded = { ...nv, name: 'NVIDIA GeForce RTX 3090 (Gigabyte)' };
const amdFolded = { ...amd, name: 'AMD Radeon AI PRO R9700 (ASRock)' };
/* The same cards on a tick whose BDF read failed: no `pci_bus_id` (the AMD
   chains omit it, pynvml writes the literal `unknown`) AND no fold. */
const nvNoBdf = { name: 'NVIDIA GeForce RTX 3090', utilization_pct: 42,
  temperature_c: 71 };
const amdNoBdf = { name: 'AMD Radeon AI PRO R9700', utilization_pct: 11,
  temperature_c: 44 };

/* W38 item 1: one entry of the LOCAL fleet projection, shaped by `app.py` rather
   than by hand. The defect is server-side — the strip cannot recover an identity
   the projection never shipped — so a fixture that wrote `pci_bus_id` into the
   payload would have stayed green while `local` was still pinned to
   `idx-${position}`. `_fleet_gpu_entry` names the keys it forwards in one
   `for key in (…)` tuple; this feeds exactly those, so stripping a key there is
   a red scenario here. A renamed or deleted helper is a hard error rather than a
   silently weakened fixture. */
const appPy = fs.readFileSync(path.join(repo, 'app.py'), 'utf8');
const projectionKeys =
  (appPy.match(/def _fleet_gpu_entry[\s\S]*?for key in \(([^)]*)\)/) || [])[1];
if (projectionKeys === undefined) {
  throw new Error('W38: `_fleet_gpu_entry` no longer names its forwarded keys in '
    + 'a `for key in (…)` tuple, so the harness cannot tell what the local '
    + 'fleet projection ships — update this extraction with it');
}
const localGpus = (...cards) => cards.map(c => Object.fromEntries([
  ['utilization_pct', c.utilization_pct],
  ...projectionKeys.split(',')
    .map(k => k.trim().replace(/^["']|["']$/g, ''))
    .filter(k => c[k] !== undefined)
    .map(k => [k, c[k]]),
]));

/* W36 item 1: the scope IS the card, so the ids read as the BDFs the server
   dedupes on. Spelled out here rather than derived, so a scope that silently
   changes shape is a diff in this file, not a mystery in the output. */
const nvScope = 'nas-0001:00:00.0';
const amdScope = 'nas-0000:e0:00.0';
const arcScope = 'nas-0000:03:00.0';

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
  /** Every node under *node*, inclusive — the set an id map has to forget when
      a subtree goes away. */
  function subtreeOf(node, acc = new Set()) {
    acc.add(node);
    for (const child of node.children) subtreeOf(child, acc);
    return acc;
  }
  function forget(nodes) {
    for (const [key, value] of [...byId]) {
      if (nodes.has(value)) byId.delete(key);
    }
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
        forget(subtreeOf(node));
      },
    };
    Object.defineProperty(node, 'innerHTML', {
      get() { return node._html; },
      set(v) {
        /* The ids in the template literal are interpolated before assignment,
           so a plain scan finds every descendant the lookups will ask for —
           and replacing the markup has to UNREGISTER the old ones, the way the
           DOM does. W35 item 3 depends on it: a container emptied by
           `resetDetailCharts()` must stop answering `getElementById` for cards
           that are gone, or the scenario cannot tell a held card from a shell. */
        const gone = new Set();
        for (const child of node.children) subtreeOf(child, gone);
        forget(gone);
        node.children = [];
        node._html = v;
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
  const strip = attach(el('fleet-strip'));
  const sandbox = { document, Chart, console };
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);
  const [updateGPUs, markDegraded, resetSurface, renderStrip, advanceStrip,
    holdTicks] =
    vm.runInContext('[updateGPUs, markGpuSurfaceDegraded, resetDetailCharts, '
      + 'updateFleetStrip, advanceFleetGpu, GPU_HOLD_TICKS]', sandbox);
  /* Key-sorted, so a comparison does not depend on the order the ids happened
     to be registered in. */
  const sorted = (entries) => Object.fromEntries(
    entries.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
  return {
    /* Drive a payload through the SAME expression the call sites use
       (`updateGPUs(name, sm.gpus || [])`), so a missing key, an explicit
       `undefined` and `[]` arrive as the one thing the client sees. */
    payload: (sm) => updateGPUs('nas', sm.gpus || []),
    raw: (...args) => updateGPUs('nas', ...args),
    /* The tick that never reaches `updateGPUs` (W35 item 2): the selected
       system carried no metrics, and `onmessage` calls this instead. */
    degraded: () => markDegraded('nas'),
    /* The tab-switch reset (W35 item 3): the real `resetDetailCharts()`. */
    reset: () => resetSurface(),
    /* The fleet strip, driven the way `onmessage` drives it: the clock ages and
       THEN the row renders (W36 item 3). */
    strip: (systems) => { advanceStrip(systems); renderStrip(systems); },
    /* …and the way `selectSystem('fleet')` drives it: a re-render off retained
       metrics, which must NOT age anything. */
    render: (systems) => renderStrip(systems),
    holdTicks,
    byId,
    charts,
    container,
    registry: () => sandbox.gpuCharts,
    /* The rendered strip rows, column by column. The Active cell is appended
       rather than interpolated, so it is not part of the row's html. */
    stripCells: () => strip.children.map((row) => fleetCells(row._html)),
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
      /* The age a held badge carries (W35 item 2), and whether a held throttle
         alarm is still pulsing (W35 M3): `badge active` pulses, `badge active
         held` does not — see `.badge.active.held` in the stylesheet. */
      staleTitles: sorted([...byId.entries()]
        .filter(([k]) => k.startsWith('gpu-stale-'))
        .map(([k, v]) => [k.slice('gpu-stale-'.length), v.title])),
      badges: sorted([...byId.entries()]
        .filter(([k]) => k.startsWith('badge-hw-') || k.startsWith('badge-sw-'))
        .map(([k, v]) => [k, v.className])),
      /* What the gauges actually read — the shell check (W35 item 3) is a card
         whose title is right and whose numbers are all `–`. */
      gauges: sorted([...byId.entries()]
        .filter(([k]) => k.startsWith('gpu-util-') && !k.startsWith('gpu-util-chart-'))
        .map(([k, v]) => [k.slice('gpu-util-'.length), v.textContent])),
      titles: [...byId.entries()].filter(([k]) => k.startsWith('gpu-title-'))
        .map(([k, v]) => v.textContent).sort(),
      /* The titles of the cards whose stale badge is SHOWING. W36 item 1: with
         a positional scope the held card was the dropped device's NEIGHBOUR, so
         the card count and the badge count were both right while the badge sat
         on a card naming the wrong device — the operator's sentence "the card
         that went stale is the R9700" is only checkable through this list. */
      heldTitles: [...byId.entries()]
        .filter(([k]) => k.startsWith('gpu-title-')
          && byId.get(`gpu-stale-${k.slice('gpu-title-'.length)}`)
          && byId.get(`gpu-stale-${k.slice('gpu-title-'.length)}`)
            .style.display !== 'none')
        .map(([, v]) => v.textContent).sort(),
      note: byId.has('no-gpu-note'),
      stamps: container.children
        .filter((c) => c.dataset.pci)
        .map((c) => `${c.id}=${c.dataset.pci}`).sort(),
    }),
  };
}

/* The `fleet-val` cells of a rendered strip row, in column order
   (CPU, Mem, GPU, Gen tok/s), each as `{ attrs, text }`. */
function fleetCells(html) {
  return html.split('<span class="fleet-val"').slice(1).map((cell) => {
    const m = cell.match(/^([^>]*)>([^<]*)/);
    return m ? { attrs: m[1].trim(), text: m[2] } : { attrs: '', text: '' };
  });
}

/* The GPU column of a rendered row: the third `fleet-val` cell. */
function gpuCell(cells) {
  return cells[2] || { attrs: '', text: '(no row)' };
}

/* --- Scenarios ----------------------------------------------------------- */
/* Each returns a list of failure strings (empty = PASS). `v` is the view after
   the last step, `before` the view after the first. */
/* The age a held badge advertises, or null when it carries none (W36 item 2:
   the age is the thing the operator is told, so the scenarios assert it as a
   number rather than re-deriving it from the DOM each time). */
function badgeAge(view, scope) {
  const m = /for (\d+) of (\d+) ticks/.exec(view.staleTitles[scope] || '');
  return m ? Number(m[1]) : null;
}

const scenarios = [
  {
    name: 'departed GPU: held first, then down; chart destroyed, no spliced series',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) });
      r.payload({ gpus: tick(amd) }); const held = r.view();
      for (let i = 0; i < 3; i++) r.payload({ gpus: tick(amd) });
      return [held, r.view()]; },
    /* W35 re-timed this W33 scenario; W36 FIXES it. This payload — drop the
       FIRST device of two — is the one the positional scope got right by
       accident only in its outcome, never in its labelling: it used to produce
       two cards BOTH titled "AMD Radeon AI PRO R9700", because `_merge_gpu_lists`
       renumbered the survivor onto the departed device's scope. The held card is
       now the RTX that actually went quiet, named for the RTX, and the surviving
       R9700's series runs through the whole episode without being cleared. */
    check: ([held, v]) => fail(held, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`], destroyed: 0,
      stale: [nvScope],
      heldTitles: ['GPU 0 · NVIDIA GeForce RTX 3090'],
    }).concat(fail(v, {
      cards: [`gpu-${amdScope}`], scopes: [amdScope], built: 2, destroyed: 1,
      points: { [amdScope]: 5 }, util: { [amdScope]: '11,11,11,11,11' },
      temp: { [amdScope]: '44,44,44,44,44' },
      stale: [], note: false,
      titles: ['GPU 0 · AMD Radeon AI PRO R9700'],
    })),
  },
  {
    name: 'gpus: [] on a box that has GPUs holds the cards, marked stale',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [] }); return [b, r.view()]; },
    check: ([b, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`],
      scopes: [nvScope, amdScope],
      built: 2, destroyed: 0, points: { [nvScope]: 1, [amdScope]: 1 },
      util: { [nvScope]: '42', [amdScope]: '11' },
      stale: [amdScope, nvScope],
      note: false,
    }).concat(same(v, b, 'stamps')),
  },
  {
    name: 'gpus missing from the payload holds the cards too',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({}); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`], destroyed: 0,
      points: { [nvScope]: 1, [amdScope]: 1 }, stale: [amdScope, nvScope],
      note: false,
    }),
  },
  {
    name: 'gpus: undefined holds the cards too',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: undefined }); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`], destroyed: 0,
      points: { [nvScope]: 1, [amdScope]: 1 }, stale: [amdScope, nvScope],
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
    /* Its identity IS its position (`idx-0`), which is the fallback the W36
       comment on gpuScope names as the residual hazard, not a bug to close. */
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-idx-0'], points: { 'nas-idx-0': 2 }, built: 1,
      destroyed: 0, stale: [], stamps: ['gpu-nas-idx-0=idx-0'],
    }),
  },
  {
    name: 'BDF present → absent → present does not clear the series (W34)',
    steps: (r) => { r.payload({ gpus: tick(nv) });
      r.payload({ gpus: [{ index: 0, name: nv.name, utilization_pct: 60 }] });
      r.payload({ gpus: tick(nv) }); return [r.view(), r.view()]; },
    /* W36 item 1 keys the scope on the identity, which would move this card to
       `nas-idx-0` for the one tick its sysfs read failed — a second card for one
       device and a trend split in two. `gpuResolveIdentities` is what keeps this
       scenario's shape: ONE card, THREE points, no gap. Only the scope NAME
       changed here, and it changed for every scenario in this file. */
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`], points: { [nvScope]: 3 },
      util: { [nvScope]: '42,60,42' }, built: 1, destroyed: 0, stale: [],
      stamps: [`gpu-${nvScope}=0001:00:00.0`],
    }),
  },
  {
    name: 'pynvml\'s literal "unknown" BDF does not clear the series either',
    steps: (r) => { r.payload({ gpus: tick(nv) });
      r.payload({ gpus: [{ ...nv, pci_bus_id: 'unknown' }] });
      r.payload({ gpus: tick(nv) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`], points: { [nvScope]: 3 }, built: 1,
      destroyed: 0, stale: [],
      stamps: [`gpu-${nvScope}=0001:00:00.0`],
    }),
  },
  {
    name: 'one card at two domain widths is one card',
    steps: (r) => { r.payload({ gpus: [{ ...nv, index: 0 }] });
      r.payload({ gpus: tick({ ...nv, pci_bus_id: '1:00:00.0' }) });
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`], points: { [nvScope]: 2 }, built: 1,
      destroyed: 0, stamps: [`gpu-${nvScope}=0001:00:00.0`],
    }),
  },
  {
    name: 'an uppercase BDF is the same card as a lowercase one',
    steps: (r) => { r.payload({ gpus: tick({ ...amd, pci_bus_id: '0000:E0:00.0' }) });
      r.payload({ gpus: tick(amd) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${amdScope}`], points: { [amdScope]: 2 }, built: 1,
      destroyed: 0, stamps: [`gpu-${amdScope}=0000:e0:00.0`],
    }),
  },
  {
    name: 'function digits are kept: .1 twice is one card, .7 is another',
    steps: (r) => { const f1 = { ...amd, pci_bus_id: '0000:e0:00.1' };
      r.payload({ gpus: tick(f1) }); r.payload({ gpus: tick(f1) });
      const b = r.view();
      r.payload({ gpus: tick({ ...amd, pci_bus_id: '0000:e0:00.7' }) });
      return [b, r.view()]; },
    /* W36 re-times this one: under the positional scope `.7` landed on `.1`'s
       scope, so the scenario pinned "same card, series cleared". `.7` is a
       DIFFERENT card, so it now gets its own card and its own first point, and
       the `.1` card is held and marked like any device that stopped reporting.
       Nothing splices either way, which is what the scenario was ever for. */
    check: ([b, v]) => (b.points['nas-0000:e0:00.1'] === 2 ? []
      : [`the two identical .1 ticks cleared the series: ${b.points['nas-0000:e0:00.1']}`])
      .concat(fail(v, {
        cards: ['gpu-nas-0000:e0:00.1', 'gpu-nas-0000:e0:00.7'],
        points: { 'nas-0000:e0:00.1': 2, 'nas-0000:e0:00.7': 1 }, built: 2,
        destroyed: 0, stale: ['nas-0000:e0:00.1'],
        heldTitles: ['GPU 0 · AMD Radeon AI PRO R9700'],
        stamps: ['gpu-nas-0000:e0:00.1=0000:e0:00.1',
          'gpu-nas-0000:e0:00.7=0000:e0:00.7'],
      })),
  },
  {
    name: 'two entries resolving to one scope: one card, one chart, no leak',
    steps: (r) => { r.raw([{ index: 1, name: 'A', utilization_pct: 1 },
      { name: 'B', utilization_pct: 2 }]); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-idx-1'], scopes: ['nas-idx-1'], built: 1, destroyed: 0,
      /* W32's finding, kept honest: the second entry writes its gauges into
         the card the loop just made, so the one chart carries both samples.
         Mislabelling, not a chart leak — and with the scope keyed on the
         identity it is still reachable, because neither entry has a BDF. */
      points: { 'nas-idx-1': 2 },
    }),
  },
  {
    name: 'gpus: [null] neither throws nor takes the cards down',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [null] }); r.payload({ gpus: tick(nv, amd) });
      return [b, r.view()]; },
    check: ([b, v]) => same(v, b, 'cards').concat(fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`], destroyed: 0,
      points: { [nvScope]: 2, [amdScope]: 2 }, stale: [], note: false,
    })),
  },
  {
    name: 'one malformed entry among good ones holds the whole surface',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.payload({ gpus: [nv, null] }); return [b, r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`], destroyed: 0,
      points: { [nvScope]: 1, [amdScope]: 1 }, stale: [amdScope, nvScope],
    }),
  },
  /* ---- W35 item 1 / W36 item 1: the hold is per SCOPE, and the scope is the
     CARD. Every scenario below says which position in the list it drops,
     because dropping the last one is the only case a positional key got
     right — that is the question W35's fixture set never asked. ---- */
  {
    name: 'one of three GPUs missing from the next tick is held, not removed (W35)',
    /* Drops the LAST device — the position the positional scope handled by
       accident, kept so the accident stays visible next to the two that follow. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(nv, amd) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`],
      scopes: [nvScope, amdScope, arcScope], built: 3, destroyed: 0,
      points: { [nvScope]: 2, [amdScope]: 2, [arcScope]: 1 },
      util: { [nvScope]: '42,42', [amdScope]: '11,11', [arcScope]: '7' },
      stale: [arcScope],
      heldTitles: ['GPU 2 · Intel Arc B580'],
      note: false,
    }),
  },
  {
    name: 'the MIDDLE GPU of three dropping out is the card that is held (W36)',
    /* Drops the MIDDLE device: `[nv0, amd1, arc2]` → `[nv0, arc1]`. The
       positional scope answered `nas-2` with the Arc's own entry, so the Arc
       appeared twice — once live, once stale — the R9700 vanished with no
       marker at all, and the R9700's trend was cleared twice inside one
       one-tick hiccup. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(nv, arc) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`],
      scopes: [nvScope, amdScope, arcScope], built: 3, destroyed: 0,
      points: { [nvScope]: 2, [amdScope]: 1, [arcScope]: 2 },
      util: { [nvScope]: '42,42', [amdScope]: '11', [arcScope]: '7,7' },
      /* One card per physical device, the quiet one is the AMD, and the Arc is
         named ONCE. `titles` is asserted on THIS view — the held one — because
         the duplicate-name symptom never reached the harness while only the
         final view was read. */
      stale: [amdScope],
      heldTitles: ['GPU 1 · AMD Radeon AI PRO R9700'],
      titles: ['GPU 0 · NVIDIA GeForce RTX 3090',
        'GPU 1 · AMD Radeon AI PRO R9700', 'GPU 1 · Intel Arc B580'],
      note: false,
    }),
  },
  {
    name: 'the FIRST GPU of three dropping out is the card that is held (W36)',
    /* Drops the FIRST device, which renumbers BOTH survivors: the positional
       scope put the hold on `nas-2` (the Arc) while the RTX that actually went
       quiet was answered by the AMD's entry. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(amd, arc) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`],
      scopes: [nvScope, amdScope, arcScope], built: 3, destroyed: 0,
      points: { [nvScope]: 1, [amdScope]: 2, [arcScope]: 2 },
      util: { [nvScope]: '42', [amdScope]: '11,11', [arcScope]: '7,7' },
      stale: [nvScope],
      heldTitles: ['GPU 0 · NVIDIA GeForce RTX 3090'],
      titles: ['GPU 0 · AMD Radeon AI PRO R9700',
        'GPU 0 · NVIDIA GeForce RTX 3090', 'GPU 1 · Intel Arc B580'],
      note: false,
    }),
  },
  {
    name: 'a GPU missing past the per-scope hold is removed once (W35)',
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      for (let i = 0; i < 4; i++) r.payload({ gpus: tick(nv, amd) });
      const b = r.view();
      r.payload({ gpus: tick(nv, amd) }); return [b, r.view()]; },
    check: ([b, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`],
      scopes: [nvScope, amdScope],
      built: 3, destroyed: 1, stale: [], note: false,
      /* The two siblings were never interrupted: six samples, no gap. */
      points: { [nvScope]: 6, [amdScope]: 6 },
    }).concat(same(v, b, 'destroyed')),
  },
  {
    name: 'a held scope that reports again keeps its card and its series (W35)',
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(nv, amd) });
      r.payload({ gpus: tick(nv, amd, arc) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`],
      built: 3, destroyed: 0,
      /* Same physical device, same BDF, so the trend continues through the gap
         rather than restarting — and the marker is off everywhere again. */
      points: { [nvScope]: 3, [amdScope]: 3, [arcScope]: 2 },
      util: { [nvScope]: '42,42,42', [amdScope]: '11,11,11', [arcScope]: '7,7' },
      stale: [],
      staleTitles: { [arcScope]: '', [amdScope]: '', [nvScope]: '' },
      stamps: [`gpu-${arcScope}=0000:03:00.0`, `gpu-${amdScope}=0000:e0:00.0`,
        `gpu-${nvScope}=0001:00:00.0`],
    }),
  },
  {
    name: 'a device that returns after a gap gets one card and an unbroken series (W36)',
    /* The same return, from the MIDDLE drop — the shape whose W35 counterpart
       could not tell a reused card from a renumbered one. Exactly one card per
       physical device afterwards, and the returning card's series is the one it
       already had (2 samples across 3 ticks: the gap tick extends nothing), NOT
       a fresh line. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(nv, arc) });
      r.payload({ gpus: tick(nv, amd, arc) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`],
      scopes: [nvScope, amdScope, arcScope], built: 3, destroyed: 0,
      points: { [nvScope]: 3, [amdScope]: 2, [arcScope]: 3 },
      util: { [nvScope]: '42,42,42', [amdScope]: '11,11', [arcScope]: '7,7,7' },
      stale: [],
      stamps: [`gpu-${arcScope}=0000:03:00.0`, `gpu-${amdScope}=0000:e0:00.0`,
        `gpu-${nvScope}=0001:00:00.0`],
    }),
  },
  /* ---- W36 item 1's guard: a FAILED BDF read must not move a card, and must
     not borrow a card that is gone. ---- */
  {
    name: 'a flapping read beside a real removal names no card after a gone device (W36)',
    /* The double fault: the RTX's BDF read fails AND the Arc is genuinely gone.
       That is one unreadable entry and TWO orphaned identities, so nothing is
       adopted — the flapping device lands on its positional fallback with its
       OWN name, and the departed Arc is held and marked. What must not happen
       either way is a card whose header names a device whose numbers it is not
       showing, which is why every gauge is pinned here. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick({ ...nv, pci_bus_id: undefined, utilization_pct: 99 },
        amd) });
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, `gpu-${arcScope}`,
        'gpu-nas-idx-0'],
      stale: [arcScope, nvScope],
      heldTitles: ['GPU 0 · NVIDIA GeForce RTX 3090', 'GPU 2 · Intel Arc B580'],
      /* The Arc's card reads the Arc's last value; the held RTX reads the
         RTX's; the live RTX fallback card reads the 99 this tick reported. */
      gauges: { [arcScope]: '7%', [amdScope]: '11%', [nvScope]: '42%',
        'nas-idx-0': '99%' },
      titles: ['GPU 0 · NVIDIA GeForce RTX 3090',
        'GPU 0 · NVIDIA GeForce RTX 3090', 'GPU 1 · AMD Radeon AI PRO R9700',
        'GPU 2 · Intel Arc B580'],
    }),
  },
  {
    name: 'an unreadable entry does not adopt a DIFFERENT device\'s identity (W36)',
    /* One unreadable entry, exactly one orphaned identity — and the names
       disagree: the Orin never had a BDF and the RTX is gone. Position alone
       would ride the Orin onto the departed RTX's scope, inheriting its trend
       line and leaving the RTX unheld and unmarked. The name is the evidence,
       and it is absent here, so the Orin stays where it was. */
    steps: (r) => { r.raw([{ index: 0, name: 'Orin', utilization_pct: 5 },
      { ...nv, index: 1 }]);
      r.raw([{ index: 0, name: 'Orin', utilization_pct: 6 }]);
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-idx-0', `gpu-${nvScope}`],
      stale: [nvScope],
      heldTitles: ['GPU 1 · NVIDIA GeForce RTX 3090'],
      gauges: { [nvScope]: '42%', 'nas-idx-0': '6%' },
      /* The Orin's series is its own two samples, not the RTX's history with
         an Orin point appended. */
      points: { 'nas-idx-0': 2, [nvScope]: 1 },
      titles: ['GPU 0 · Orin', 'GPU 1 · NVIDIA GeForce RTX 3090'],
    }),
  },
  {
    name: 'two unreadable BDF reads in one tick do not collide on one scope (W36)',
    /* `unknown` is pynvml's literal for a failed read, not a BDF: two cards
       whose reads both failed would share the scope `nas-unknown` and one would
       write into the other's card. Both fall back to their own index instead.
     * W38 item 4 corrects what this scenario was said to prove: it never pinned
       a collision, because the fallback is `idx-${index}` and `_merge_gpu_lists`
       renumbers uniquely — two unreadable entries were always two scopes. What
       it actually pins is `built: 4`, and that IS the shipped outcome of a
       box-wide read failure (a shared sysfs tree, an NVML reload): FOUR cards
       for a two-GPU box, two live and two held, with identical titles, because
       `unreadable.length === 2` kills adoption. Stated as the accepted cost of
       requiring unambiguous evidence — one unreadable entry is the only count
       whose fallback can be attributed to a specific departed card without
       guessing — not as a correct rendering. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd) });
      r.payload({ gpus: [{ ...nv, pci_bus_id: 'unknown', utilization_pct: 43 },
        { ...amd, pci_bus_id: undefined, utilization_pct: 12 }] });
      return [r.view(), r.view()]; },
    check: ([, v]) => {
      const problems = v.scopes.includes('nas-unknown')
        ? ['two failed BDF reads collided on the scope nas-unknown'] : [];
      return problems.concat(fail(v, {
        cards: [`gpu-${nvScope}`, `gpu-${amdScope}`, 'gpu-nas-idx-0',
          'gpu-nas-idx-1'],
        scopes: [nvScope, amdScope, 'nas-idx-0', 'nas-idx-1'],
        built: 4, destroyed: 0,
        stale: [amdScope, nvScope],
        gauges: { [amdScope]: '11%', [nvScope]: '42%', 'nas-idx-0': '43%',
          'nas-idx-1': '12%' },
      }));
    },
  },
  /* ---- W38 items 2 and 3: the adoption guard's evidence. Every fixture below
     says which position it drops AND whether its names carry the board-vendor
     fold, because the W36 set passed on unfolded names — payloads the collector
     cannot emit — and dropped the last device, the one position a positional
     key handled by accident. ---- */
  {
    name: 'a failed BDF read on a box whose names carry the vendor fold is one card (W38 M2)',
    /* The shape the collector really emits: `nvFolded` → `nvNoBdf` is ONE card
       whose sysfs read failed, and its name lost ` (Gigabyte)` in the same tick
       it lost `pci_bus_id`, because the fold is computed FROM the BDF
       (`_fold_board_vendor_into_name`, collectors/gpu.py:178). Comparing raw
       `name` therefore sees two different devices on exactly the tick the guard
       exists for: the card falls back to `nas-idx-0` — live, titled the same,
       with an empty chart — while its own BDF scope is held and badged, two
       cards for one GPU. W38 M5: the continuity precondition must NOT block
       this card, because it did hold a readable identity until this tick. */
    steps: (r) => { r.payload({ gpus: tick(nvFolded) });
      r.payload({ gpus: tick(nvNoBdf) });
      r.payload({ gpus: tick(nvFolded) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`], scopes: [nvScope], built: 1, destroyed: 0,
      points: { [nvScope]: 3 }, util: { [nvScope]: '42,42,42' },
      temp: { [nvScope]: '71,71,71' },
      stale: [], gauges: { [nvScope]: '42%' },
      stamps: [`gpu-${nvScope}=0001:00:00.0`],
      titles: ['GPU 0 · NVIDIA GeForce RTX 3090 (Gigabyte)'],
    }),
  },
  {
    name: 'a folded-name flap does not split the fleet column either (W38)',
    /* The same tick through the strip's own clock, which resolves the payload
       with the same function off a different `known` record. With the raw-name
       comparison the cell reads the flapping device twice — once answered at
       `local-idx-0`, once held at its BDF — and marks a device unreported that
       answered. */
    steps: (r) => { r.strip([sysNamed('local',
      { gpus: localGpus(nvFolded, amdFolded) })]);
      r.strip([sysNamed('local', { gpus: localGpus(nvNoBdf, amdFolded) })]);
      return [r.stripCells(), r.stripCells()]; },
    check: ([, cells]) => {
      const problems = [];
      if (gpuCell(cells[1]).text !== '42%,11%') {
        problems.push(`folded-name flap: ${JSON.stringify(gpuCell(cells[1]))}`);
      }
      if (gpuCell(cells[1]).attrs.includes('not reported')) {
        problems.push(`the strip marks a device unreported that answered: `
          + gpuCell(cells[1]).attrs);
      }
      return problems;
    },
  },
  {
    name: 'a name that changed outside the fold is not adoption evidence (W38)',
    /* `_amd_product_name` (collectors/gpu.py:649-663) negative-caches a failed
       lookup and returns `None`, so one card is `AMD Radeon AI PRO R9700
       (ASRock)` one tick and `AMD GPU` the next with a perfectly healthy BDF.
       Stripping the fold must not quietly become fuzzy matching: the stems
       disagree, so nothing is adopted, the card that lost its BDF sits on its
       own position with its own numbers, and the departed R9700 is held and
       marked. No evidence still means no adoption. */
    steps: (r) => { r.payload({ gpus: tick(amdFolded, nv) });
      r.payload({ gpus: tick(nv, { ...amdNoBdf, name: 'AMD GPU',
        utilization_pct: 12 }) });
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${amdScope}`, `gpu-${nvScope}`, 'gpu-nas-idx-1'],
      stale: [amdScope],
      heldTitles: ['GPU 0 · AMD Radeon AI PRO R9700 (ASRock)'],
      gauges: { [amdScope]: '11%', [nvScope]: '42%', 'nas-idx-1': '12%' },
      points: { [amdScope]: 1, [nvScope]: 2, 'nas-idx-1': 1 },
    }),
  },
  {
    name: 'an entry that was never readable does not adopt a departed same-named card (W38 M4)',
    /* The hole behind item 2, and the reason the name match alone was not
       enough: two cards named `X`, only one of which has ever had a readable
       BDF. Tick 2 keeps `X` unreadable and loses the readable one — that is one
       unreadable entry, exactly one orphaned identity, and matching names, so
       W36 adopted. The survivor landed on the departed card's scope, which means
       `answered.has(e1)` discarded the departed entry instead of holding it (the
       device that actually went quiet was NEVER marked stale), and the W33
       splice guard could not fire because `card.dataset.pci` already equalled
       the adopted identity — the survivor's own samples were appended to a gone
       card's trend line with no discontinuity marker. Requiring continuity —
       adopt only what previously held a readable identity and lost it THIS tick
       — is what keeps the survivor on `idx-0` and the departed device marked. */
    steps: (r) => { r.raw([{ index: 0, name: 'X', utilization_pct: 5 },
      { index: 1, name: 'X', utilization_pct: 6, pci_bus_id: '0000:e0:00.0' }]);
      r.raw([{ index: 0, name: 'X', utilization_pct: 7 }]);
      return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: ['gpu-nas-idx-0', `gpu-${amdScope}`],
      scopes: ['nas-idx-0', amdScope], built: 2, destroyed: 0,
      stale: [amdScope],
      heldTitles: ['GPU 1 · X'],
      gauges: { [amdScope]: '6%', 'nas-idx-0': '7%' },
      points: { 'nas-idx-0': 2, [amdScope]: 1 },
      util: { 'nas-idx-0': '5,7', [amdScope]: '6' },
      stamps: ['gpu-nas-0000:e0:00.0=0000:e0:00.0', 'gpu-nas-idx-0=idx-0'],
    }),
  },
  /* ---- W35 item 2 / W36 item 2: held state is static, says how old it is,
     and says it with ONE clock. ---- */
  {
    name: 'a held throttle alarm is static, not pulsing (W35 M3)',
    steps: (r) => {
      const hot = { ...nv, throttle: { hw_thermal_slowdown: true } };
      r.payload({ gpus: tick(hot) }); const b = r.view();
      r.payload({ gpus: [] }); return [b, r.view()];
    },
    check: ([b, v]) => fail(b, {
      badges: { [`badge-hw-${nvScope}`]: 'badge active',
        [`badge-sw-${nvScope}`]: 'badge ok' },
    }).concat(fail(v, {
      /* `badge active` is `animation: pulse 1.2s infinite`; `.held` is what
         takes the pulse off. The colour stays — which throttle was lit when
         the numbers stopped arriving is still worth reading. */
      badges: { [`badge-hw-${nvScope}`]: 'badge active held',
        [`badge-sw-${nvScope}`]: 'badge ok held' },
      stale: [nvScope],
    })),
  },
  {
    name: 'a held badge carries its age in its title (W35 M4)',
    steps: (r) => { r.payload({ gpus: tick(nv) });
      r.payload({ gpus: [] }); const b = r.view();
      r.payload({ gpus: [] }); return [b, r.view(), r.holdTicks]; },
    check: ([b, v, hold]) => {
      const problems = [];
      const says = (title, n) => typeof title === 'string'
        && title.includes(`for ${n} of ${hold} ticks`);
      if (!says(b.staleTitles[nvScope], 1)) {
        problems.push(`first held tick: ${JSON.stringify(b.staleTitles[nvScope])}`);
      }
      /* The age has to ADVANCE, or "three ticks ago" and "a while ago" are the
         same sentence — the complaint the LLM card's title already answers. */
      if (!says(v.staleTitles[nvScope], 2)) {
        problems.push(`second held tick: ${JSON.stringify(v.staleTitles[nvScope])}`);
      }
      return problems.concat(fail(v, { stale: [nvScope] }));
    },
  },
  {
    name: 'a held scope ages once per tick, whichever kind of tick it was (W36 M3)',
    /* Two clocks made the badge lie. The degraded branch stamped every scope
       with the LIST-level counter and never advanced the per-scope one, so a
       scope already held on its own saw its age go DOWN across a whole-surface
       gap (`2 of 3` → `1 of 3` → `2 of 3`); and because each counter only
       counted the other's ticks, `answer, gap, answer, gap, …` kept a device
       that had stopped reporting on screen for roughly twice the bound its own
       tooltip advertises. One clock: the age advances by one per tick, and the
       tick the badge calls the bound is the tick the card comes down. */
    steps: (r) => { r.payload({ gpus: tick(nv, amd, arc) });
      r.payload({ gpus: tick(nv, amd) }); const a1 = badgeAge(r.view(), arcScope);
      r.payload({ gpus: tick(nv, amd) }); const a2 = badgeAge(r.view(), arcScope);
      r.payload({ gpus: [] }); const gap = r.view();
      const a3 = badgeAge(gap, arcScope);
      r.payload({ gpus: tick(nv, amd) }); return [a1, a2, a3, gap, r.view()]; },
    check: ([a1, a2, a3, gap, v]) => {
      const problems = [];
      if (a1 !== 1 || a2 !== 2 || a3 !== 3) {
        problems.push(`ages across answer/answer/gap: ${a1}, ${a2}, ${a3}`);
      }
      if (badgeAge(gap, arcScope) !== 3) {
        problems.push(`the gap did not age the held scope: ${badgeAge(gap, arcScope)}`);
      }
      /* Removal at the advertised bound: the 4th tick that does not answer for
         the scope is the one that takes it down, not the 6th or 7th. */
      return problems.concat(fail(v, {
        cards: [`gpu-${nvScope}`, `gpu-${amdScope}`],
        scopes: [nvScope, amdScope], built: 3, destroyed: 1, stale: [],
      }));
    },
  },
  {
    name: 'a tick that never reaches updateGPUs marks the cards stale (W35)',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); const b = r.view();
      r.degraded(); const m = r.view();
      for (let i = 0; i < 3; i++) r.degraded();
      return [b, m, r.view()]; },
    check: ([b, m, v]) => same(m, b, 'cards').concat(same(m, b, 'util'))
      .concat(same(m, b, 'points'))
      .concat(fail(m, { cards: [`gpu-${nvScope}`, `gpu-${amdScope}`],
        destroyed: 0, stale: [amdScope, nvScope], note: false }))
      /* The hold advances on ticks, not on renders — so a surface that keeps
         answering nothing still comes down, and says so. */
      .concat(fail(v, { cards: [], scopes: [], destroyed: 2, stale: [],
        note: true })),
  },
  /* ---- W35 item 3: the hold must not outlive the DOM it was rendered into ---- */
  {
    name: 'a container emptied mid-run renders the note, not shells (W35 M5)',
    steps: (r) => { r.payload({ gpus: tick(nv, amd) }); r.reset();
      const b = r.view(); r.payload({ gpus: [] }); return [b, r.view()]; },
    check: ([b, v]) => fail(b, { cards: [], scopes: [], destroyed: 2, note: false })
      /* The defect: the pre-switch list held into an emptied container — N
         cards with correct titles, every gauge `–`, an empty chart box and a
         stale badge, because the held-tick skip refuses to write to elements
         that were never written. */
      .concat(fail(v, { cards: [], scopes: [], built: 2, note: true, stale: [],
        gauges: {} })),
  },
  {
    name: 'the first tick back from Fleet renders values, not dashes (W35)',
    steps: (r) => { r.payload({ gpus: tick(nv) }); r.reset();
      r.payload({ gpus: tick(nv) }); return [r.view(), r.view()]; },
    check: ([, v]) => fail(v, {
      cards: [`gpu-${nvScope}`], built: 2, destroyed: 1, note: false, stale: [],
      gauges: { [nvScope]: '42%' }, points: { [nvScope]: 1 },
      util: { [nvScope]: '42' },
    }),
  },
  /* ---- W35 item 4 / W36 item 3: the fleet strip ---- */
  {
    name: 'gpus: [null] does not freeze the fleet strip (W35 M6)',
    steps: (r) => { r.strip([sys({ cpu: 10, gpus: tick(nv, amd) })]);
      const b = r.stripCells();
      r.strip([sys({ cpu: 11, gpus: [null] })]); const m = r.stripCells();
      r.strip([sys({ cpu: 12, gpus: tick(nv, amd) })]);
      return [b, m, r.stripCells()]; },
    check: ([b, m, v]) => {
      const problems = [];
      if (gpuCell(b[1]).text !== '42%,11%') {
        problems.push(`live tick: ${JSON.stringify(gpuCell(b[1]))}`);
      }
      /* The payload that used to throw inside `onmessage` — and the strip now
         tells the same story the detail cards do about it. */
      if (gpuCell(m[1]).text !== '42%,11%') {
        problems.push(`degraded tick held: ${JSON.stringify(gpuCell(m[1]))}`);
      }
      if (!/not reported for 1 of \d+ ticks/.test(gpuCell(m[1]).attrs)) {
        problems.push(`degraded tick marker: ${JSON.stringify(gpuCell(m[1]).attrs)}`);
      }
      /* And the view kept updating behind it: the CPU cell of the NEXT tick
         is the next tick's number, not the last one before the throw. */
      if (v[1][0].text !== '12%' || gpuCell(v[1]).text !== '42%,11%') {
        problems.push(`tick after the null entry: ${JSON.stringify(v[1])}`);
      }
      if (gpuCell(v[1]).attrs.includes('not reported')) {
        problems.push('the marker outlived the gap: ' + gpuCell(v[1]).attrs);
      }
      return problems;
    },
  },
  {
    name: 'a box that never reported GPUs shows a gap, not a held column (W35)',
    steps: (r) => { r.strip([sys({ cpu: 10, gpus: [] })]);
      r.strip([sys({ cpu: 11 })]); return [r.stripCells(), r.stripCells()]; },
    check: ([b, v]) => (gpuCell(b[1]).text === '–' && gpuCell(v[1]).text === '–'
      ? [] : [`no-GPU box: ${JSON.stringify([gpuCell(b[1]), gpuCell(v[1])])}`])
      .concat(gpuCell(v[1]).attrs.includes('not reported')
        ? ['a box with nothing to hold claims a held column'] : []),
  },
  {
    name: 'a device dropout marks the fleet strip and the detail cards alike (W36 M4)',
    /* The strip held per SYSTEM with no per-scope layer, so a device-level
       dropout was a perfectly USABLE tick: the row rendered `42%,11%` with no
       title at all — a clean-looking two-GPU box — while the detail view for the
       same box held three cards with one stale. Both surfaces now read one
       per-scope clock, and spend it on the same tick. */
    steps: (r) => { const live = [sys({ gpus: tick(nv, amd, arc) })];
      r.payload({ gpus: live[0].metrics.gpus }); r.strip(live);
      const liveCells = r.stripCells();
      const short = [sys({ gpus: tick(nv, arc) })];
      r.payload({ gpus: short[0].metrics.gpus }); r.strip(short);
      const dropped = { cells: r.stripCells(), view: r.view() };
      for (let i = 0; i < 2; i++) {
        r.payload({ gpus: short[0].metrics.gpus }); r.strip(short);
      }
      const spent = { cells: r.stripCells(), view: r.view() };
      r.payload({ gpus: short[0].metrics.gpus }); r.strip(short);
      return [liveCells, dropped, spent, r.stripCells(), r.view()]; },
    check: ([liveCells, dropped, spent, cells, v]) => {
      const problems = [];
      if (gpuCell(liveCells[1]).text !== '42%,11%,7%'
          || gpuCell(liveCells[1]).attrs.includes('not reported')) {
        problems.push(`live tick: ${JSON.stringify(gpuCell(liveCells[1]))}`);
      }
      /* Answered cards first, then the held one — the SAME order the detail
         container ends up in, and the reason the marker names the devices
         rather than pointing at a position. */
      if (gpuCell(dropped.cells[1]).text !== '42%,7%,11%') {
        problems.push(`dropout held: ${JSON.stringify(gpuCell(dropped.cells[1]))}`);
      }
      if (!/not reported for 1 of \d+ ticks/.test(gpuCell(dropped.cells[1]).attrs)) {
        problems.push(`dropout marker: ${JSON.stringify(gpuCell(dropped.cells[1]).attrs)}`);
      }
      if (!gpuCell(dropped.cells[1]).attrs.includes('AMD Radeon AI PRO R9700')) {
        problems.push(`the marker does not name the quiet device: `
          + gpuCell(dropped.cells[1]).attrs);
      }
      if (dropped.view.stale.join() !== amdScope) {
        problems.push(`detail view on the dropout tick: ${JSON.stringify(dropped.view)}`);
      }
      /* Same bound, same tick, on the way out as well as on the way in. */
      if (!/not reported for 3 of \d+ ticks/.test(gpuCell(spent.cells[1]).attrs)
          || spent.view.stale.join() !== amdScope) {
        problems.push(`bound tick: ${JSON.stringify(gpuCell(spent.cells[1]))} `
          + `${JSON.stringify(spent.view.stale)}`);
      }
      if (gpuCell(cells[1]).text !== '42%,7%'
          || gpuCell(cells[1]).attrs.includes('not reported')
          || v.stale.length) {
        problems.push(`after the bound: ${JSON.stringify(gpuCell(cells[1]))} `
          + `${JSON.stringify(v.stale)}`);
      }
      return problems;
    },
  },
  {
    name: 'the local box\'s fleet projection keeps one column per device across a dropout (W38 M1)',
    /* `local` is first in `systems` and is the box the dashboard itself runs on.
       Its projection used to ship `utilization_pct` alone, which made the strip
       positional for it and only for it: every entry resolved to
       `idx-${position}`, adoption was structurally dead (`known` is built from
       the `idx-N` scopes `gpuIsUnreadable` excludes from `orphaned`), and the
       marker always took its `name not reported` fallback. On
       `[nv42, amd11, arc7] → [nv42, arc7]` the leftover held entry was the one
       that had held the ARC, so the cell read `42%,7%,7%` — the healthy Arc
       twice — while the same box's detail view on the same tick read nv live /
       amd stale / arc live. The payload is built from `app.py`'s own forwarded
       projection keys, so stripping them there reddens this scenario. */
    steps: (r) => { r.strip([sysNamed('local',
      { gpus: localGpus(nvFolded, amdFolded, arc) })]);
      const live = r.stripCells();
      r.strip([sysNamed('local', { gpus: localGpus(nvFolded, arc) })]);
      return [live, r.stripCells()]; },
    check: ([live, cells]) => {
      const problems = [];
      if (gpuCell(live[1]).text !== '42%,11%,7%') {
        problems.push(`live tick: ${JSON.stringify(gpuCell(live[1]))}`);
      }
      /* Answered devices first, then the held one — and the held one is the
         AMD, the device that actually went quiet, not the Arc that answered. */
      if (gpuCell(cells[1]).text !== '42%,7%,11%') {
        problems.push(`local dropout: ${JSON.stringify(gpuCell(cells[1]))}`);
      }
      if (!/not reported for 1 of \d+ ticks/.test(gpuCell(cells[1]).attrs)) {
        problems.push(`local marker: ${JSON.stringify(gpuCell(cells[1]).attrs)}`);
      }
      if (!gpuCell(cells[1]).attrs.includes('AMD Radeon AI PRO R9700')) {
        problems.push('the marker does not name the quiet device: '
          + gpuCell(cells[1]).attrs);
      }
      if (gpuCell(cells[1]).attrs.includes('name not reported')) {
        problems.push('the projection still ships no name: '
          + gpuCell(cells[1]).attrs);
      }
      return problems;
    },
  },
  {
    name: 'a flapping BDF read does not split the fleet column either (W36)',
    /* The detail surface keeps ONE live card through this tick (the identity
       adoption), so the strip has to resolve the same read the same way: a cell
       showing the same device twice, with a marker claiming it was not reported,
       is the two surfaces disagreeing about a telemetry blip. */
    steps: (r) => { r.strip([sys({ gpus: tick(nv, amd) })]);
      r.strip([sys({ gpus: tick({ ...nv, pci_bus_id: undefined }, amd) })]);
      return [r.stripCells(), r.stripCells()]; },
    check: ([, cells]) => {
      const problems = [];
      if (gpuCell(cells[1]).text !== '42%,11%') {
        problems.push(`flapping read: ${JSON.stringify(gpuCell(cells[1]))}`);
      }
      if (gpuCell(cells[1]).attrs.includes('not reported')) {
        problems.push(`the strip marks a device unreported that answered: `
          + gpuCell(cells[1]).attrs);
      }
      return problems;
    },
  },
  {
    name: 're-rendering the fleet strip does not burn the hold (W36 M5)',
    /* `held.ticks += 1` used to fire on every `updateFleetStrip` CALL, and
       `selectSystem('fleet')` calls it from RETAINED metrics — so clicking
       Fleet → a box → Fleet aged the column on data no tick had touched, and
       the GPU column degraded to `–` in response to mouse clicks. The clock
       lives in `advanceFleetGpu`, which only `onmessage` drives. */
    steps: (r) => { r.strip([sys({ gpus: tick(nv, amd) })]);
      r.strip([sys({ gpus: tick(nv) })]); const one = r.stripCells();
      for (let i = 0; i < 5; i++) r.render([sys({ gpus: tick(nv) })]);
      const clicked = r.stripCells();
      r.strip([sys({ gpus: tick(nv) })]);
      return [one, clicked, r.stripCells()]; },
    check: ([one, clicked, cells]) => {
      const problems = [];
      if (!/not reported for 1 of \d+ ticks/.test(gpuCell(one[1]).attrs)) {
        problems.push(`first held tick: ${JSON.stringify(gpuCell(one[1]))}`);
      }
      if (gpuCell(clicked[1]).text !== '42%,11%'
          || !/for 1 of \d+ ticks/.test(gpuCell(clicked[1]).attrs)) {
        problems.push(`after five renders on unchanged data: `
          + JSON.stringify(gpuCell(clicked[1])));
      }
      if (!/for 2 of \d+ ticks/.test(gpuCell(cells[1]).attrs)) {
        problems.push(`the next tick: ${JSON.stringify(gpuCell(cells[1]))}`);
      }
      return problems;
    },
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
