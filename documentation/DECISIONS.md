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

## One cached operand, three missing-value policies

`cached` (vLLM, llama) and `reused` (strata) are one operand — the
KV-cache subset of the prompt counter — and when it is MISSING, the
aggregate paths do three deliberately different things.

- **Counter-delta fallbacks OMIT**: llama's live-rate fallback, vLLM's
  raw delta and strata's counter delta emit no rate key when either
  side of the delta lacks the operand. `–` means unknown (owner's
  option B, W20b). **vLLM's completed-request ring follows the same
  rule since W24** — it appends no sample at all. It used to subtract
  `cached` only when it happened to be present, and the ring mean then
  OVERWROTE the fallback's omission, so the rule held only while the
  ring was empty (first tick, after a reset, or an engine that
  completes nothing) — the idle case, where the rate is ~0 anyway.
- **strata's request ring counts a missing per-entry `reused` as
  ZERO**, which overstates fresh tokens. Verified against the live
  scrape, where every ring entry carries `reused` (one of them
  `reused: 0`): absence inside a ring entry is a different situation
  from absence across a cross-scrape delta. That makes strata the odd
  one out — vLLM's fallback and ring now agree.
- **llama's per-request ring SKIPS THE SAMPLE** when
  `n_prompt_tokens_processed` is 0: a fully-cached request did no
  prefill work, so there is no rate to record. That gate is on the
  numerator, not on a missing operand.

**Why:** each path is verified against a different engine, and the one
that could invent a flattering number on a busy cached-heavy engine
(vLLM's ring) is the one that had to give up its extra sample. **It
forbids:** unifying the three without an owner decision, and any path
that emits a cached-inclusive prompt rate because the uncached one is
unknown — including a ring that samples anyway and then overwrites the
omission.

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
