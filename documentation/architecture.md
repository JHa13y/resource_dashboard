# Architecture

## Shape

- **Backend** — Flask app plus a background `MetricsCollector` thread that polls every
  `poll_interval` seconds (default 1 s) and publishes one snapshot.
- **Streaming** — Server-Sent Events over native browser `EventSource` (auto-reconnect).
- **Frontend** — one HTML page (`templates/index.html`) with Chart.js for live line charts
  and CSS gauges. Chart.js is vendored in `static/chart.umd.min.js` (MIT) — no CDN, so the
  dashboard works on an air-gapped LAN.
- **Collection** — `collectors/gpu.py` exposes `collect_gpu_metrics()` and runs the NVIDIA /
  AMD / JetPack chains; `collectors/llm.py` exposes `collect_llama_metrics()`,
  `collect_vllm_metrics()`, `collect_litellm_metrics()`, `collect_strata_metrics()`
  and `collect_saber_metrics()`, all
  sharing per-target state and stale-hold through `BaseLLMCollector` in
  `collectors/base.py`; `app.py` owns settings, the loops, the SSE transport and the fleet
  layer.

## Threads and cadence

| Thread | Cadence | Notes |
|---|---|---|
| Main collector | fixed rate, `next += poll_interval` | Drift-corrected (not `sleep(interval)` after work), with a drift log line when a cycle overruns. GPU identity/`lspci` work is kept off the snapshot critical path. |
| LLM scraper | its own 1 s cadence | Decoupled so the main cycle cannot widen or narrow a backend's rate window; per-target scrape in parallel. |
| One per upstream | 1 s, independent | 2 s HTTP timeout; a hung upstream never delays peers or the local cycle. |

The fixed-rate loop matters because every backend derives tokens/s from **counter deltas
over a 0.5–15 s window**: if the scrape cadence drifted with request load, the computed
rates would drift with it.

Saber's `Gen tok/s` is derived from the **live** `engine_committed_tokens_total`
counter, not from `generation_tokens_total`: the per-request counter is
completion-accounted — it only advances when a request *finishes* — so during a long
generation it reads flat while the engine commits tokens. Measured live on a 6-session
engine, the completion counter showed **0 tok/s** while the committed counter showed
**~386 tok/s**. The lifetime `gen_tokens_total` stays completion-accounted (the fleet
token totals derive from it), so the rate and the lifetime total deliberately come from
different counters. The same split applies to prefill: `prompt_tokens_per_s` is the Δ
of the **live** `engine_prefill_live_rows_total` census (rows are token positions —
prompt tokens *computed*), not of the completion-accounted `prompt_tokens_total`, which
read flat 0/s throughout the measured prefill. `prefill_tokens_per_step` divides those
rows by the **engine's own** prefill steps, a different plane from `prefill_step_ms`'
scheduler pair, on purpose.

Durable decisions that outlive the week they were made — and what each
forbids — are recorded in [DECISIONS.md](DECISIONS.md).

## Broadcast hub

`/events` used to be a single-consumer queue: one blocked browser could starve the others
and `/api/metrics`. It is now a hub — last-snapshot + monotonic sequence + per-client
subscription buffers. A new subscriber is primed with the last snapshot; a slow client
loses frames from *its own* buffer instead of blocking anyone else. `stop()` wakes and joins
all upstream threads on shutdown.

## Diagnosability

- **Stale-hold**: a failed scrape holds the last good values for 15 s (`status: "stale"`),
  then the target reports `down` with nulls.
- **Busy-latch**: a busy LLM sample produced during an over-long main cycle is latched and
  published on the next idle tick, so a short "generating" state is never lost.
- **Rate windows**: `0.5 ≤ elapsed ≤ 15 s`; a longer gap holds the last computed rate rather
  than reporting a spike or `–`.
- **Log rate limiting**: a failing target logs its exception, then repeats of the **same**
  error string are suppressed for a 60 s cooldown (one `still failing` warning per cooldown);
  a **different** error string is a new failure mode and logs its own traceback immediately.
  The recovery line runs on the same 60 s limit, on its own clock — instead of the old
  per-cycle `log.exception` flood, and instead of the flood of `recovered` lines a flapping
  key wrote while every failure line stayed suppressed.
- **`/health`** exposes the last cycle duration and per-target last errors so a wedge is
  visible without tailing logs.
- **Strata slot diagnosability**: `slots_busy`, `last_busy_ts`, `state_seen`,
  `slots_state_mismatch` distinguish a stuck slot from an idle engine.

## Fleet (multi-system) model

**Relay model:** every machine runs the same app and collects its **own** local metrics; the
aggregating dashboard fetches `GET /api/metrics` from each upstream once per second and
merges. No agents, no SSH, no new software — collection stays local where the data is.

The UI adds a tab row (**Fleet** + one tab per system) with a status dot per system (green
up / yellow stale / red down). The Fleet view shows a summary strip (per-system CPU / mem /
GPU / LLM tokens/s / **Active**) and a fleet **tokens/s chart** (total as a filled area, each system a
non-filled line over it). Per-system tabs render the full detail view from that system's own
data, and trend buffers are kept **per system**, so switching tabs restores history instead
of resetting it. Fleet aggregation sums each system's `llms` entries (`up` + `stale`),
**omitting any entry with `count_in_fleet_total: false`** (config: exclude one engine —
e.g. a proxy fronting the other targets — from the fleet tokens/s total without hiding
its own card/trend). The key is emitted only when false, so an older peer (key absent)
is always counted; a system whose targets are all excluded contributes a null gap, not
a false zero. Engines differ in time base: a request-windowed engine (litellm) **holds** its
rate between completions while wall-clock engines fall to `0` at once, so a system's
`Gen tok/s` can stay elevated for up to the 120 s hold window (`_LITELLM_RATE_HOLD_S`, a
constant) after traffic stops.

The strip's **Active** column (per-system running generations, with a muted `+N`
superscript for waiting requests) sums each system's `llms` entries'
`active_requests` the same way the tokens/s total does — `up` + `stale`, omitting
`count_in_fleet_total: false` — and **excludes proxies for the same reason**: the
litellm in-flight gauge counts all HTTP, including this dashboard's own 1 Hz `/metrics`
scrape, so it must never feed a concurrency total. A system whose engines are all
remote/proxied contributes a **gap, not a zero** (the column renders `–`, and the sum
skips it).

The per-system **detail view** shows, above the per-engine card grid, a full-width
**engine-total summary tile** (W9): total **Gen tokens/s**, **Prompt tokens/s**, **Active**
(a snapshot, not a rate), **Queued** (`requests_waiting` — work queued behind a running
slot, vLLM/strata/saber) and **Deferred** (`requests_deferred` — llama refusing a request
for insufficient context, a refusal not a queue). **Queued and Deferred are two separate
tiles and are never summed** (adding them would recreate the label-says-X-value-is-Y
defect class). The tile sums the system's `llms` entries the same way the fleet total
does — `up` + `stale`, **omitting any entry with `count_in_fleet_total: false`** (a badge
names the excluded target(s)), and with the same **null-gap semantics** (a key no engine
reports is `null`/`–`, never a false zero; a genuine all-zero set is `0`). It is derived
entirely client-side from the existing per-engine keys (no new wire key) and is hidden
when no engine contributes. A counted target that is not `up`/`stale` (e.g. a down
engine) no longer silently lowers the totals: the summary header shows `N of M
reporting` (naming the silent engines in a tooltip) and the strip's `Gen tok/s` and
`Active` cells carry a partial-total tooltip, so a partial total is surfaced as such
rather than silently lowered.

To keep the payload small, `systems[].metrics` is a **slim projection** — just what the fleet
strip needs — and the local entry's data is not re-embedded (the local detail tab reads the
top-level keys).

### Fleet engine cards

The Fleet view is not only the strip and the tokens/s chart. Below them it renders **one
engine card per configured engine of every box** — `renderFleetLlmCards` builds them into
`fleet-llm-cards-container` with the same `LLMCard` class a box's own tab uses. What keeps
the grid still is the **`${box}/${target}` key**: every tick looks the card up by that key,
so a reconnect that reorders `systems[]` updates the existing cards instead of rebuilding
them. The box-name sort fixes only the order cards are *first created in* — a card is
`appendChild`ed once, in `LLMCard`'s constructor, and never re-appended — so after a box
drops past the stale-hold and returns, or a target is renamed, its card is destroyed and
re-created **at the end** of the container and the grid is no longer in box-name order. A
box down past the stale-hold gets no card (its strip row keeps the red dot and the *System
unreachable* tooltip); a box scraped with `--no-llama` contributes none at all
(`fleetLlmEntries` reads its `llm_enabled` flag).

Two boxes can run the same model, so the card is told which box it belongs to
(`LLMCard`'s `sysLabel`): the box name goes in the header chip and `chartLabel` prefixes it
onto **every** dataset label (`nas · Gen tokens/s`, `nas · llama-3.1-8b`), because the
legend and tooltip text *is* the dataset label. The header is the click-through — it calls
`selectSystem` for that box's tab — and the target-name rule is the detail view's, so one
card reads the same in both views. The local box's own card is labelled `local`.

**No additional scraping.** Every value on a fleet card comes out of state the page's one
`EventSource('/events')` already filled: the gauges via `detailMetrics()` (the local box's
full entries are the top-level payload, a peer's are its own `systems[].metrics`
projection) and the chart from the same per-target history buffers the detail card plots.
The fleet render path issues no request of its own — a fleet view that fetched per box
would multiply scrape load against N boxes.

**The scaling limit, stated before you hit it.** **While the Fleet view is open**, cards
and Chart.js instances grow with **boxes × engines**: eight boxes with two engines each is
sixteen cards, each holding a live chart that updates on every tick. The lifetime is the
view, not the page — `selectSystem` calls `resetFleetCards()` on the way out, which
destroys every fleet card and its chart, so the set exists only while you are looking at
it. The density control changes their **size**, never their **count** — `tile-density:fleet`
is its own `localStorage` key, so the fleet view can sit on Dense while each box's tab
stays Comfortable, and the fleet cards' canvases are re-measured on a level change like
every other chart. Nothing windows, virtualises or paginates the set, so how many boxes are
worth peering is bounded by the browser rendering this page.

**Who pays for the fleet, and who does not refuse.** The collector puts **no cap** on boxes
or engines, and that is the whole of its immunity — it is not the same as the collector
being free. Every peer's `llms` and `gpus` are forwarded wholesale (`_PEER_PROJECTION_KEYS`)
and embedded in every snapshot, which is `json.dumps`ed once per cycle and handed to every
subscriber; and each upstream costs its own fetch thread (`start_upstreams`). The
collector's cost therefore grows with the fleet too — proportionally, and on every cycle —
it just never declines the work. The rendering cost lands on whichever browser has the
Fleet view open.

**What the fleet view does not show.** No GPU **cards**: the gauges, thermal/stale badges
and per-card trend charts that `updateGPUs` builds exist on the per-system path only. What
the landing view *does* carry per box is the strip's GPU column — one utilisation
percentage per reported device (`gpuColumnText`), held per scope on the same
`GPU_HOLD_TICKS` **bound** the detail cards use and marked in the cell's `title`, naming the
quiet devices, when a device stops being reported (`fleetGpuColumn`). Same *bound*, never
the same *hold*: the two surfaces run two independent clocks. The strip's
(`fleetGpuHeld`) is keyed by system and ages once per payload for every box; the detail
clock (`gpuScopeHeld`) is a **single-slot** record for the selected box, aged only while
that box's detail render runs and reset to empty whenever the selected box changes — so
opening a box's tab zeroes an age the strip had already banked, and a card can outlive the
strip's column by up to `GPU_HOLD_TICKS` ticks. The marker differs in kind as well: the
detail surface shows a stale **badge** element plus its `title`; the strip shows a
**tooltip only** — the visible cell text marks nothing — and its age is the `Math.max` over
every quiet device in the box, not one number per card. The fleet view is not
GPU-silent; it has no GPU *card*. It also has **no engine-total summary tile**:
`renderLlmSummary` is called from `renderLLMCards`, so the per-**system** totals and the
disclosures attached to them stay on a box's own tab. What that means when the same engine
reads differently in the two views is in [troubleshooting.md](troubleshooting.md#symptoms).

## Tile density

Both views share one **tile density** control — **Comfortable · Compact · Dense** — in the
header above the tab row. It sets the `minmax()` floor of every card grid (system tiles,
GPU tiles, per-engine cards, and the slot grid inside each engine card) plus the gauge
type scale, through custom properties carried by a single level class on `<body>`.

It is deliberately *not* `transform: scale()`: scaling shrinks glyphs without changing
layout boxes, so it yields a page that looks denser and still scrolls. Comfortable *is*
the layout the page had before the control existed — its floors are the literals the grids
carried then, and the per-engine card container stays a block stack instead of becoming a
grid — so nothing changes for anyone who never touches it.

The level is remembered **per view** in `localStorage`, because a fleet view across N
boxes and a single-system detail view do not want the same density. Chart.js canvases are
re-measured on every level change (and on a tab switch, which changes the level as well as
the visible section): a density change moves a container without moving the window, and
Chart.js only re-measures on a window resize.

A level changes geometry and hides nothing. The engine-total tile's exclusion badge, its
`N of M reporting` suffix, the per-engine saturation tooltip and the composed per-key tile
tooltips render identically at every level; no density rule selects a disclosure, a value
or a label. The engine-total tile stays a sibling of the engine-card grid rather than an
item in it, so it spans at every level and is never squeezed into a column beside an
engine card.

## Startup and serving

`app.py` is an app factory with a **lazy WSGI bootstrap**: importing `app` does not start
threads; the collector starts on first use, and settings are applied regardless of serve
mode. `python -m app` runs the explicit bootstrap (`main()`), which resolves
env > CLI > config and starts the collector on the resolved settings. `app:wsgi` applies the
same resolved settings at import time, so a WSGI server (e.g. `waitress-serve app:wsgi`)
never runs on built-in defaults.

Deps are pinned in `requirements.txt`; the app is served by `waitress` in production and must
be threaded for fleet use (see [deployment.md](deployment.md#production-wsgi-serving)).

## Known limitations (v1)

- No upstream authentication — trusted-network assumption.
- CPU/mem/GPU trend charts reset on tab switch (per-system buffers for those are a v2
  candidate); LLM per-target history is preserved.
- Version skew: upstreams should run the same or an older build. Older builds without
  `systems` still work but appear as a single local entry; older *single-threaded* builds
  need the deployment note in [deployment.md](deployment.md#production-wsgi-serving).
- AMD throttle badges always report *no throttle* and the sysfs tier has no clock/power
  (see [gpu-detection.md](gpu-detection.md#amd--amd-smi--rocm-smi--sysfs)).
- JetPack exposes no rail power without a persistent `tegrastats` process (deferred).
