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

## Every GPU element id is scoped by system

`gpuScope(sysKey, gpu, position)` builds one scope string per
(system, index), and every id a GPU card builds or looks up — the card's own
id, its gauge and badge lookups, its chart canvas, and the `gpuCharts`
registry key — interpolates it. **Why:** `gpu.index` is unique *within* a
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
lives inside `gpuScope`, so a payload carrying two GPUs with no `index` cannot
put both cards at `${sys}-undefined` and overwrite `gpuCharts[scope]`, leaking
the first chart.
