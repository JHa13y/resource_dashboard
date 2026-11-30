# Durable decisions

Decisions that outlive the week they were made. Each entry states the
decision, the why, and what it forbids. This file records only what the
other docs do not already carry: the rate-vs-lifetime counter split and
the two-plane step rule live in
[architecture.md](architecture.md#threads-and-cadence), and the 15 s
stale-hold / `0.5–15 s` rate-window rules live there too — they are
cross-linked, not restated, so one rule keeps one source of truth.

## Exclude at sum time, never at buffer time

`count_in_fleet_total: false` removes an engine from the fleet totals at
aggregation time — the client-side sums (fleet strip, chart, W9 tile)
skip the entry — while the engine's own card and trend buffers keep its
data in full. **Why:** the exclusion is a presentation decision about
the total, not a data-deletion decision; the operator still wants to see
and trend the excluded engine, and its card and chart share the `s.llms`
history buffers. **It forbids:** dropping an excluded target from
`s.llms` or filtering the card buffer path — either blanks the engine's
own chart.

## Missing metric = omitted, never null — except where 0 is a measurement

A metric a backend does not report is ABSENT from the payload (rendered
`–`), never `null`, never a false `0`. The single exception is
`active_requests`: a true zero running generations is emitted as `0`,
because `0` there is a measurement (the gauge read zero), not an
unknown. **Why:** absent means "this backend cannot answer"; `0` means
"the answer is zero" — conflating them invents data in one direction and
hides it in the other. **It forbids:** defaulting absent metrics to
`null`/`0`, and reporting a missing rate as `0` (a litellm `0.0` means
*idle past the hold window*, not "no tokens this second").

**Known violation, recorded rather than fixed (W25, F4):** llama's
`/metrics` path ends with `out.setdefault("gen_tokens_per_s", 0.0)` /
`out.setdefault("prompt_tokens_per_s", 0.0)`
(`collectors/llm.py:518-519`), so a first scrape — or a build missing
either counter — ships a confident `0.0` for a rate that was never
measured, against this entry's own rule. It is usually overwritten in the
same tick by the windowed gauge or the slot live rate, which is why it
stays invisible; on a first scrape with no gauge it IS the shipped value.
Closing it changes what a llama first tick looks like everywhere (card,
chart, W9 tile), so it is not a docs-week change.

## A counter reset emits `0.0` only where that rate's operands exist

A counter decrease (engine restart) means "this window restarted", and
`0.0` is the repo-wide spelling for it. Since W25 (F2) vLLM emits it for
`prompt_tokens_per_s` **only when both cached operands exist**
(`collectors/llm.py:1146-1155`): on a build with no
`vllm:prompt_tokens_cached_total` the uncached delta is unknown, and a
fabricated `0` is worse than `–` because the UI counts any non-null value
as a *contributor* to a fleet total — so the reset tick suppressed the
partial-total disclosure on the one tick the sum is genuinely partial.
**The remaining exception is strata** (`collectors/llm.py:2093-2094`), which
still sets `0.0` on a decrease without consulting `reused`. **Why:** this
qualifies the rule above from the client's point of view, and it was
recorded only in a working note `.gitignore` excludes; anything that
qualifies a rule stated in `documentation/` belongs here. **It forbids:**
re-fabricating `0.0` on a vLLM reset tick, and extending the operand check
to strata (or any other backend) without an owner decision about what a
reset tick means.

## One cached operand, three missing-value policies

`cached` (vLLM, llama) and `reused` (strata) are one operand — the
KV-cache share of the prompt counter — and when it is MISSING, the
aggregate paths do three deliberately different things.

**The nesting is a premise, not a fact (W25, F9).** Every uncached path
below assumes `cached ⊂ prompt_tokens_total`, so that `prompt − cached`
is the prefill work. Nothing in this repo has ever read a live vLLM
`/metrics` that answers: the scrape attempted returns `401 missing or
wrong API key`. What would falsify it: any scrape where
`prompt_tokens_cached_total > prompt_tokens_total`, or vLLM source/docs
defining the counter as exclusive. If it EXCLUDES cached, both vLLM paths
clamp to `0` on a fully-cached engine and W20b/W24 hide a number that was
correct.

- **Counter-delta fallbacks OMIT**: vLLM's raw delta and strata's counter
  delta emit no rate key when either side of the delta lacks the operand.
  `–` means unknown (owner's option B, W20b). **vLLM's completed-request
  ring follows the same rule since W24** — it appends no sample at all. It
  used to subtract `cached` only when it happened to be present, and the
  ring mean then OVERWROTE the fallback's omission, so the rule held only
  while the ring was empty (first tick, after a reset, or an engine that
  completes nothing) — the idle case, where the rate is ~0 anyway. Since
  W25 (F1) the ring is also **drained** by a gap longer than
  `_RATE_MAX_GAP_S` or by a counter decrease, outside both gates
  (`collectors/llm.py:1130-1136`); its only drain had sat inside
  `rate_ok`, so after an outage longer than 15 s the pre-outage mean was
  published forever.
- **llama's `/metrics` counter delta emits a CACHED-INCLUSIVE rate and
  hopes to be overwritten**: `out["prompt_tokens_per_s"] =
  round(max(0.0, prompt_total - prev["prompt"]) / elapsed, 1)`
  (`collectors/llm.py:506-508`) never reads
  `llamacpp:prompt_tokens_cached_total`, and the per-request ring or the
  slot live rate replaces it **only when those produce a value**
  (`:792-794`). That is a policy of its own — "emit cached-inclusive,
  hope a later uncached path overwrites it" — and it is the shape W24
  removed from vLLM. It was undocumented until W25 and is still shipped: this
  entry records it, it does not authorise it. The asymmetry that leaves
  llama's *live* slot rate honest: `n_prompt_tokens_processed` is already
  the uncached counter (`:679-691`), so that path needs no operand at all.
- **strata's request ring OMITS too (since W29)**: an entry with no
  `reused` appends no sample, so the ring can never contribute a
  cached-inclusive numerator. It used to count a missing `reused` as
  ZERO, which overstates fresh tokens, and the argument that justified
  it — inside one ring entry `prompt_tokens` is present and
  authoritative, the entry IS one completed request, so a missing
  `reused` reads as "this request reused nothing" — is retired with the
  policy it justified. **The criterion both strata paths now share:**
  `totals` is a **capability surface** — a missing counter means the
  build does not export it; a ring entry is a **datum surface** — a
  missing field could mean the event had none. No scrape of this build
  tells the two readings apart, so neither path guesses zero and `–`
  means unknown. **What the artifact supports:** the tracked scrape
  (`documentation/evidence/strata_totals_20261129.json`, 2026-11-29)
  shows every `$.requests[].` entry carrying `reused` — 12 of 12,
  smallest 67,025, none of them zero — so the omit branch has never
  fired on the only scrape this repository holds. That counts how OFTEN
  the branch runs; it says nothing about whether the policy is right,
  and it is not verification of it. An earlier revision of this bullet
  offered the frequency count as verification of the zero-on-absent
  policy and cited a zero entry the artifact does not contain; W27
  removed the citation, W28 separated the two claims, W29 replaced the
  policy.
- **llama's per-request ring SKIPS THE SAMPLE** when
  `n_prompt_tokens_processed` is 0: a fully-cached request did no
  prefill work, so there is no rate to record. That gate is on the
  numerator, not on a missing operand.

**Why:** each path is verified against a different engine, and the one
that could invent a flattering number on a busy cached-heavy engine
(vLLM's ring) is the one that had to give up its extra sample. **It
forbids:** unifying the three without an owner decision, and any path that
emits a cached-inclusive prompt rate because the uncached one is unknown —
including a ring that samples anyway and then overwrites the omission.
Since W29 the only path in this section that still treats an ABSENT
operand as zero is llama's `/metrics` delta above: a standing exception to
the prohibition above, recorded as an owner call, exactly as its
first-scrape `setdefault` `0.0` is recorded under "Missing metric =
omitted, never null". So a reader holding the headline rule can place any
`0` this section describes: it is never the `active_requests` measurement,
and it is either one of those two recorded exceptions or the forbidden
case.

## Queued and Deferred are never summed

`requests_waiting` (work queued behind a running slot) and
`requests_deferred` (llama refusing a request for insufficient context)
are two separate tiles and are never added together, in the payload or
the UI. **Why:** a queue is work that will run; a deferral is a refusal
that will not — summing them recreates the label-says-X-value-is-Y
defect class. **It forbids:** any combined "waiting" total.

## `max_sessions` overrides an engine-reported ceiling

The per-entry `max_sessions` config key wins over any ceiling the engine
reports itself: it is an override, not a fallback. **Why:** the operator
wrote a number deliberately (Saber exports no session-cap metric at all,
and vLLM's `kv_cache_max_concurrency` is not parsed), so an
engine-reported value the operator never chose must not drive the
saturation denominator. **It forbids:** treating `max_sessions` as a
default applied only when the engine reports nothing.

## The W9 prompt aggregate is a disclosure, not a fix

The fleet "Prompt tokens/s" total sums per-engine prompt rates whose
definitions differ per backend (llama: uncached tokens per completed
request; vLLM: uncached tokens per scrape window in which requests
completed; LiteLLM: received input tokens per completed request; strata:
fresh tokens per prefill; saber: computed prefill rows per second).
The tile's tooltip says so. **Why:** the aggregate has never been one
quantity, and relabelling or splitting it is a deliberate deferral —
the owner's call. **It forbids:** presenting or documenting the total as
a single well-defined quantity, per-backend prompt tiles or dropping the
aggregate without an owner decision, and one mapping clause covering two
backends whose sampling units differ — the merged clause is what hid the
vLLM error (vLLM samples per scrape window, the proxy per completed
request).

## Agent inference is load on the measured fleet

Inference run by agents on the measured hosts counts as fleet load:
before launching any subagent, ask whether the measurement target is in
that model's serving path — the observer is inside the system. **Why:**
a worker's own reasoning traffic once crossed the same proxy as the
benchmark target and polluted the run, and a spec guard aimed at
probing missed the leak entirely. **It forbids:** launching
orchestration traffic through a path the measurement is taken on
without asking first.

## The token mask and the sentinel test defend known surfaces, not new ones

`LLMTarget` is a `NamedTuple` that carries `token`, so `json.dumps(target)`
serializes the credential as a plain list — no `TypeError`, no signal, no
failing test. W26 added two defences and neither one covers that path: the
`__repr__` mask defends the accidental log line (`log.debug("%r", target)`
prints `token=<set>`, not the value), and
`test_configured_token_never_reaches_payload_health_or_log` defends exactly
the three surfaces it enumerates — the served payload, `/health`, and the
captured log. **Why:** the invariant is a list of asserted surfaces, not a
property of the type, so a fourth surface that serializes a target object is
caught only if someone adds it to that test. Moving the secret out of the
tuple is the real fix and was declined in W26b deliberately — it touches
every construction site and the config-resolution path to close a leak that
does not exist today (W26 traced config → HTTP response clean). **It
forbids:** reading the W26 invariant as "the token cannot leak" — it means
"the token does not reach these three places". Whoever adds a surface that
renders a target (an endpoint listing configured backends, a config export,
a crash dump) either extends that test's surface list or takes the one-line
mitigation: a `token`-free projection type — a `NamedTuple` of the fields
that may travel, built by one helper — handed to the serializer instead of
the target itself.

## Chart options are a template: replace the sub-object, never mutate it

`chartDefaults` (`templates/index.html`) is a **template**. Every chart built
off it owns its `plugins` object — a spread or a deep clone, either is fine —
and **no site may assign below `chart.options.plugins.<key>`: replace the
sub-object, never mutate it.** **Why:** measured in a real browser against the
vendored Chart.js 4.5.1 (`documentation/evidence/w32_chartjs_options_probe.mjs`
— run it, that script is the evidence this entry rests on, and its header says
why the W31 probe it replaces could not have measured anything; the table it
printed on the run this entry cites is captured beside it at
`documentation/evidence/w32_chartjs_options_probe_20261129.txt`): `chart.options`
is not the object you passed and neither is `chart.options.plugins`, at any
depth, so an identity probe through `chart.options` answers "not shared"
whatever Chart.js does internally. Writes are the opposite of identity: a key
written through `chart.options.plugins.<key>` lands in the object that was
handed to the constructor, and a chart whose options share that `plugins`
object resolves it. A per-chart spread therefore contains a *replacement* of
`plugins.legend` — which is all two writers in this file have ever done — but
the spread copies the **reference** to `plugins.legend`, so a write *below* it
lands in the one legend object every chart reads; the probe saw a
`legend.display` write through one chart come back off two others.

**What excludes `Chart.defaults` is row 3d, and it is decisive on its own:**
`Chart.defaults.plugins.legend.display` still reads `true` after that write.
Row 3c — the control chart that never touched the literal — does **not**
exclude it (W33, correcting W32). Row 3c reads
`passedToD.plugins.legend.display`, the raw object passed in, which nothing
writes: it reads `D-own` **by construction**, and it would read `D-own` under a
global-registry theory too, because an own value always wins. A control that
cannot come out any other way rules out nothing.

**One shipped-shape sibling, not the shipped construction site (W33).** The
probe extracts the `chartDefaults` literal and `makeLineChart` out of the
template at run time, but the rows that read "shipped shape" (2b, 3a) measure
the probe's **own replica** — `passedToB = {plugins: {...chartDefaults.plugins}}`,
written in the probe. Delete `plugins: {...chartDefaults.plugins}` from
`makeLineChart`, or replace it with the forbidden `plugins: chartDefaults.plugins`,
and every row the probe prints is byte-identical. The probe is evidence about
Chart.js; **guarding the template is the pin's job alone.**

**It forbids:** handing
`chartDefaults` or `chartDefaults.plugins` to a chart directly; assigning to
`chart.options.plugins` wholesale; any assignment below `plugins.<key>`; and
reading an identity probe through `chart.options` as evidence about sharing.
The suite pins the **spellings** this rule forbids and nothing else: one step of
indirection (`const {legend} = chart.options.plugins; legend.display = false`),
a bracket write, `Object.assign(chart.options.plugins.legend, {…})` or a
mutation of the literal itself all stay green, so the rule lives here because it
cannot be enforced there (W33 says the same in the test docstring).
It also forbids citing a measurement that was never taken: the W31 note claimed
a probe of an options sub-object compared against a `Chart` instance — an
expression that reads false regardless of Chart.js internals — and inferred a
resolver proxy from it. What the re-measurement supports is **non-identity at
every depth plus write-through to the retained object**; W32 reached for the
word "proxy" there, and W33 drops it: non-identity alone does not establish a
proxy, and this rule needs none. The inference that produced
the original sentence was void either way.

**The invariant is `plugins`-only; the aliasing is not (W33, logged not
fixed).** `makeLineChart` and `buildCpuChart` spread `...chartDefaults` without
cloning `scales`, so `memChart` and `cpuChart` share `chartDefaults.scales`
outright, and the sites that spread one level share `scales.x`, `.x.ticks`,
`.x.grid`, `.y.ticks` and `.y.grid`. `chart.options.scales.y.max = 50` is the
identical hazard one key over, and `animation` is shared the same way. Nothing
here claims those keys are safe: a writer below `scales` or `animation` needs
the same replace-don't-mutate discipline, and the probe says nothing about
either because it never wrote to them.

**Known false claim, deleted rather than qualified (W32):** W31 also claimed
that the last `LLMCard.setSeries` of a tick retargeted the **tooltip** on every
card. Both writers in the template replace `plugins.legend` and nothing has
ever written `plugins.tooltip`; the probe compared a sibling chart's resolved
tooltip across such a replacement and found it unchanged. W33 weakens what that
row is worth: as first run it compared two **key lists**, which is not a value
comparison — two identical key lists can hide different values — and the row now
digests values (functions and cycles included) instead. Either way the
load-bearing half of the refutation is structural, not measured: **no writer of
`plugins.tooltip` exists in the file**, and a shared `legend` object cannot
change a tooltip. The sentence described an effect the shipped code cannot
produce, and it is gone from the comment, the test docstring and this file.

## Every GPU element id is scoped by system, and its card is reconciled to the payload every tick

`gpuScope(sysKey, gpu, position)` builds one scope string per
(system, index), and every id a GPU card builds or looks up — the card's own
id, its header, its gauge and badge lookups, its chart canvas, and the
`gpuCharts` registry key — interpolates it. The index behind that scope is
resolved by one helper, `gpuIndex(gpu, position)`, which is also what the
card's title prints, so the id and the label can never disagree about which
index a GPU is at. **Why:** `gpu.index` is unique *within* a
host, not within a fleet, so two boxes both reporting index 0 produce the same
`gpu-…` string. This is construction hygiene, not a repaired defect:
`#gpu-container` lives inside `#detail-sections`, `updateGPUs` is called only
with `sysState.selected`, and every detail switch runs `resetDetailCharts()`,
which empties the container — so the document has never held two boxes' GPU
cards at once and `getElementById`'s first-match rule has never had two
candidates to choose between. W31 rewrote the code comment and the test
docstring that claimed a mispairing had shipped; the mutation that goes red
(`const scope = gpu.index`) proves the scanner reads the scope, not that the
collision was reachable. **It forbids:** presenting the scoping as a fixed bug
in a changelog, review note or commit message, and letting a second GPU surface
— a GPU grid on the fleet view, a box-vs-box comparison, any renderer that puts
two boxes' cards in one document — reuse an unscoped id, because that is the
day the scoping becomes load-bearing rather than merely correct. It also
forbids deriving an id from `gpu.index` at a call site: the positional fallback
lives inside `gpuIndex`, so a payload carrying two GPUs with no `index` cannot
put both cards at `${sys}-undefined`.

**What `index` really is, and the three things that follow (W32, W33).**
`collectors/gpu.py` renumbers the merged GPU list on every scrape
(`for i, gpu in enumerate(kept): gpu["index"] = i`), so `index` is **positional,
not physical**: it shifts whenever the merged list changes shape — one vendor's
chain answers nothing on a tick, the AMD negative cache flips a mixed box, the
BDF-collision guard drops a card. Three consequences sit under THAT bullet, one
of them filed under a payload oddity until W33 read it back:

- **The header must be rewritten on the update path, not only at creation
  (W32).** A card is reused by id, so when the physical GPU behind `gpu-nas-0`
  changes, a title written once keeps naming the old card while every gauge
  below it reads the new one. `updateGPUs` therefore writes the `<h3>` on every
  tick, outside the create block.
- **A card whose GPU stopped being reported has to come down (W33).** The tick
  that drops one vendor chain hands back a shorter list — one scope, not two —
  and `updateGPUs` only ever created and updated, with nothing anywhere in the
  function removing. The departed card stayed on screen frozen at the last tick
  that reported it, no staleness marker on it, for as long as the operator
  stayed on the tab: three cards for a two-GPU box. The function now resolves
  the scopes this payload answers for and reconciles the container against them
  — destroy the chart, then drop the card — before anything is created.
- **A surviving scope whose physical card changed must not keep plotting
  (W33).** `gpuCharts['nas-0']` is the SAME handle across that tick, so the
  trend line plotted the RTX's samples followed by the R9700's as one
  continuous series with no discontinuity marker: the header honest about the
  current value while the chart beneath it spliced two physical cards — the
  label-says-X-value-is-Y class one level down, and the reason W32's header fix
  alone was not enough. `updateGPUs` now stamps `gpuIdentity(gpu, index)` on
  `card.dataset.pci` — the canonical BDF the server already computes as its
  dedupe key, `_normalize_bdf(pci_bus_id)` — and clears the series when that
  identity changes. **W34 corrects what the fallback was said to mean.** It
  falls back to the index for the one producer that structurally has no BDF
  (JetPack's single SoC GPU, index-0-stable) — and that is also the state a
  FAILED BDF read lands in on a producer that does have one: the AMD paths
  omit the key when the sysfs symlink read raises, and pynvml writes the
  literal `unknown` when `nvmlDeviceGetPciInfo` raises. So the check closes the
  splice **only for cards whose BDF was read this tick**: for the others the
  identity IS the position and the renumber splice still applies. W34 stops
  the flapping half of that — `gpuIdentityFor` keeps the previous identity when
  a card that has already carried a real BDF reports none — but it does not
  make an unread BDF into a positive identification.
- **The positional SCOPE was the defect (W36 item 1).** Keying the scope on
  `index` meant the scope that stopped being answered was always the previous
  tick's **last** entry, whoever it was, while the device that actually went
  quiet was answered by its neighbour's entry. The per-scope hold therefore
  discarded the dropped device instead of holding it, the surviving card kept the
  departed device's trend series, and one device could appear on screen twice —
  once live, once stale — under two titles. `gpuScope` is now
  `` `${sysKey}-${gpuIdentity(gpu, index)}` ``: what this file logged as "the
  real redesign" is the code, and a renumber can no longer move a card. **It
  forbids** a positional scope key for a card that reports a BDF — and it
  forbids trusting the fallback: for a card with no readable BDF the identity IS
  the position, so the renumber hazard genuinely remains there, which is why
  `gpuIsPositional` and `gpuIdentityFor` stay. A failed BDF read is resolved by
  `gpuResolveIdentities`, which adopts the orphaned identity only when there is
  exactly one unreadable entry, exactly one orphaned identity, and the two
  entries carry the **same `name`**: one-and-one is also the signature of a
  flapping read beside a genuine removal, and adopting on position alone would
  hand a surviving card the identity — and the trend line — of a device that is
  physically gone. No name is no evidence, and the entry then falls back to its
  position with its own correct title.
- **A tick that answers nothing about the GPUs is not a measurement (W34).**
  W33's reconcile read the raw tick, and the raw tick lies: both call sites
  collapse the payload with `sm.gpus || []`, so `[]`, `undefined` and a missing
  key arrive as one value, and `collectors/gpu.py` returns `[]` when NVML
  initialisation raises — falling through to the CLI path, which is empty on a
  host with the driver and `nvidia-ml-py` but no `nvidia-smi` binary. One
  transient failure therefore destroyed every chart and removed every card,
  and `gpus: [null]` did it before the throw that would have stopped the
  rebuild. That is DECISIONS' own rule inverted: a fabricated `0` is worse
  than a gap, and W33 invented ABSENCE as a fact rather than as a value. The
  surface now holds the last tick that was an answer for a bounded number of
  ticks, marks the held cards `stale` in the LLM cards' own badge language,
  and renders an explicit line in an empty container; the bound is what still
  lets a genuinely removed GPU come down. A malformed entry counts as a
  degraded tick rather than a partial answer, because a producer that threw
  part-way through its list cannot be trusted to have finished reporting the
  cards it did emit.

**It forbids:** continuing a trend line across a physical-identity change,
re-introducing a create/update-only path into `updateGPUs`, and reconciling the
GPU container against a tick that reported nothing. W36 shipped the BDF-keyed
scope this entry used to log as the redesign that had not happened, so the
identity stamp is now the guard for the no-BDF fallback rather than the
mechanism that caught a renumber.

## A degraded GPU surface has one clock, and that clock is DOM-scoped

**One clock per scope (W36).** The detail surface carried two staleness
counters: a per-LIST one advanced by the ticks that answered nothing, and a
per-scope one advanced by the ticks that answered a shorter list. For a scope
already held on its own, a whole-surface gap therefore **lowered** its reported
age — `answer(omit arc) → gap → answer(omit arc)` rendered `2 of 3` → `1 of 3`
→ `2 of 3` — and because each counter only counted the other's ticks, an
alternating answer/gap sequence kept a silent device on screen for about twice
the bound its own tooltip advertised. A badge that runs backwards is worse than
no badge: the operator reads the number as the measurement. There is one hold
now, `gpuScopeHeld`, and one age site per surface (`held.ticks += 1`, twice in
the file: the detail cards and the fleet strip), both bounded by the same
`GPU_HOLD_TICKS`, so the bound the tooltip advertises is the bound the removal
obeys. **It forbids:** a second staleness counter under any name, a bound that
differs between the two surfaces, and ageing on a RENDER — `updateFleetStrip` is
also called from `selectSystem('fleet')` with retained metrics, so a clock there
degrades the GPU column in response to mouse clicks. `advanceFleetGpu` is driven
by `onmessage` and nothing else.

**One clock per SURFACE, not one clock per page (W38, stated because "one clock"
was being read as "the two surfaces agree on age").** The detail clock is a
single-slot record for the selected box, aged only while that box's detail render
runs and discarded whenever `sysKey` changes; the strip's clock is keyed by system
and ages on every payload for every box. They share the **bound** and the identity
key, and nothing else: opening a box's tab zeroes an age the strip had already
banked for it, so a card can outlive the strip's column by up to `GPU_HOLD_TICKS`
ticks. Say "same bound", never "same hold". The markers differ in kind too — the
detail surface renders a stale **badge** element with its own `title`; the strip
carries a **tooltip only** (the visible cell text marks nothing, because the grid
columns are too narrow for a badge) whose age is `Math.max` over every quiet device
in that box rather than one number per card.

**The hold is DOM-scoped, so a tab switch discards real data (W36, stated
plainly).** `resetGpuHold()` exists because holding the pre-switch list into the
first tick back rebuilt N cards with correct titles, every gauge seeded `–`, an
empty chart box and a stale badge — the held-tick skip refusing to write to
elements that had never been written. That is the defect it closes. It is NOT a
preservation mechanism: the held values live beside the container they were
rendered into, so tabbing away during a 1–2 tick gap and back really does discard
the held cards, and the create path re-seeds `–`. Defensible — a held card whose
gauges were never written is a third rendering of "degraded" that neither
troubleshooting.md nor this file describes — but the cost is data loss on a
mouse click, and it should be read that way rather than as a reset that fixed
something.

- **The mixed `[{index: 1}, {no index}]` payload is a mislabelling defect, not
  a chart leak — and it is not reachable on this code (W33 corrects the W32
  reachability claim).** All five GPU producers set `index` and `_merge_gpu_lists`
  renumbers unconditionally, so the index is present, integral and unique;
  reproducing that payload takes a non-conforming or older peer. If one ever
  arrives: both GPUs resolve to the same scope, the second finds the card the
  same loop just created, skips construction, and writes its gauges into the
  first GPU's card. W32 checked this before writing a `destroy()` guard:
  `gpuCharts[scope] =` sits inside `if (!card)`, and `resetDetailCharts()` — the
  only thing that empties the container — destroys and deletes every handle, so
  no reachable path assigns over a live one.

## A GPU identity may be adopted only on evidence the collectors cannot destroy

**The name comparison is fold-independent (W38).** Keying the GPU scope on the BDF
means a failed BDF read moves a card, so `gpuResolveIdentities` puts a flapping
entry back on the identity it orphaned — and W36 required the two to carry the same
`name`. That evidence was unreliable in both directions. **All five producers fold
the board vendor into `name` using the card's own `bus_id`**
(`_fold_board_vendor_into_name`, `collectors/gpu.py:178`, applied at `:257`, `:340`,
`:795`, `:948`, `:1018`), so the two states that make an identity unreadable —
pynvml's `nvmlDeviceGetPciInfo` raising, the AMD chains omitting `pci_bus_id` —
ALSO drop the ` (Gigabyte)` / ` (ASRock)` suffix. The names therefore disagreed on
exactly the tick the guard existed for: it declined, the card fell back to
`idx-N`, and the operator got two cards for one GPU. `_amd_product_name`
(`:649-663`) negative-caches a failed lookup and returns `None`, so a name can also
change with a perfectly healthy BDF. The guard now compares a **fold-independent
key**: a trailing ` (Vendor)` parenthetical is stripped on both sides and nothing
else is, so `name` is only claimed stable across one card's own ticks.

**Adoption also requires continuity (W38).** An entry may adopt an orphaned identity
only if it previously held a READABLE identity that it lost this tick. Without that
precondition an entry that was never readable can wear a departed same-named card's
BDF: `[A(no BDF, 'X'), B(e1, 'X')] → [A]` is one unreadable entry, exactly one
orphaned identity and matching names, and the adoption then (a) put B's scope in
`answered`, so the device that actually went quiet was never held and never marked
stale, and (b) rewrote `card.dataset.pci`, so the W33 splice guard could not fire
and A's samples were appended to a gone card's trend line with no discontinuity
marker.

**`local` is not special (W38).** The local system's `systems[]` projection is slim
by design, and it used to ship `utilization_pct` alone — which pinned every local
entry to `idx-${position}`, made adoption structurally dead for the one box present
in every deployment, and made the strip's marker always read "name not reported".
Identity is part of what the strip needs, so `_fleet_gpu_entry` forwards
`pci_bus_id` and `name` the way the peer entries already did.

**It forbids:** comparing raw `name` as identity evidence; "names absent ⇒ adopt"
(no evidence must still mean no adoption — a missing name, a name that is nothing
but a parenthetical, and a stem that differs outside the fold all leave the entry on
its position); and letting an entry that has never been readable adopt anything at
all. **The accepted cost, stated plainly:** a box-wide read failure (a shared sysfs
tree, an NVML reload) makes both entries unreadable, `unreadable.length === 2` kills
adoption, and the operator gets four cards for a two-GPU box — two live and two
held, with identical titles. One unreadable entry is the only count whose fallback
can be attributed to a specific departed card without guessing.

## The fleet view reuses the engine card renderer

The Fleet view's engine cards are built by `renderFleetLlmCards` constructing the **same
`LLMCard` class** a box's own tab uses, with one extra constructor argument — the box name
(`sysLabel`) — which feeds the header chip and `chartLabel`. **Why:** a forked card is how
a disclosure ends up present in one view and missing in the other. Every disclosure this
build carries on an engine card — the `not in fleet total` badge, the slot-saturation
tooltip, the backend label, the stalled badge — was fixed once, inside `LLMCard`, and each
fix landed after someone found a view that lied by omission. A second implementation would
have to re-learn all of them, and it would fail silently: the label-says-X-value-is-Y class
with a longer fuse, on exactly the view where the reader is comparing boxes rather than
inspecting one. **It forbids:** a second **engine-card** implementation — engine-card
markup outside `llm-card-template` / `LLMCard`, including a "simplified" fleet engine
card — and any request issued from the fleet render path. The qualifier carries the rule:
`innerHTML` markup on some *other* surface is ordinary here (`updateGPUs` builds a whole
GPU card that way, `updateFleetStrip` builds its rows that way) and neither is a second
engine card; the structural pin looks inside `renderFleetLlmCards` for exactly that
reason. The page owns exactly one `EventSource('/events')`; a
fleet view that scraped per box multiplies load against N boxes and turns one curious
browser into a load generator. **It costs:** the per-**system** tile is not on the fleet
view. `renderLlmSummary` runs on the per-system path only, so the engine totals, their
exclusion badge, the `N of M reporting` suffix and the composed per-key titles exist on a
box's own tab and nowhere on the fleet view; a fleet card carries only the per-card
disclosures. That is a known gap, not an oversight — closing it means deciding what a
per-system total even means with several systems side by side, not lifting a full-width
tile into a grid it does not belong to. The same reuse is why the local box's fleet card
has no per-model chart lines: the card is not the thing that dropped them, the local
`systems[]` projection (`_fleet_llm_entry`) never carried them.
