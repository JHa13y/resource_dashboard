# LLM backends

The dashboard auto-detects which inference backend is running. In `auto` mode it probes
**vLLM → LiteLLM → Strata → Saber → llama.cpp**; if several answer, the first in that order wins
and a one-time log warning tells you how to pin the other. Pin explicitly with
`--llm-backend {llama|vllm|litellm|strata|saber}`.

A card shows **unreachable** when the URL is wrong, unroutable, or the server is down. If a
scrape fails, the last data is held for up to **15 s** and shown as **stale**. `--no-llama`
disables the section entirely (no scraping, card hidden); it is enabled by default.

Two rules govern a rate and they are not the same kind of rule. **Continuity** decides
*when* a rate is usable: a scrape gap outside **0.5–15 s** is not a usable window, a rate
older than the hold is dropped, and the last good rate can be held across longer gaps
(e.g. right after an outage) so the value never flashes `–`. **Basis** decides what the
number divides, and the **prompt** gauge has no shared one: per completed request
(llama.cpp, LiteLLM), per scrape window in which requests completed (vLLM), per prefill
(strata), per Δt over a counter delta (saber). That list is scoped to the prompt gauge on
purpose — it is false for `gen_tokens_per_s` on two of the five, where llama.cpp divides the
per-slot `/slots` decode delta by whatever elapsed it gets and vLLM divides
`generation_tokens_total` by Δt. Even continuity is not applied identically — the gap gate
guards the vLLM, LiteLLM, strata and saber deltas, while llama.cpp divides by whatever
elapsed it gets. The per-backend bullets below are the authority for both rules.

## llama.cpp (`llama-server --metrics`)

`/props` and `/slots` are served by default; `--metrics` is required for the token counters.

- Gen/prompt tokens/s from per-slot live decode counters in `GET /slots`.
- **Prompt tokens/s gauge**: mean over the last 5 completed requests of **uncached** prompt
  tokens / prefill duration — the same speed llama-server logs as "prompt eval time". Cache
  hits do no prefill work, so fully-cached requests don't skew it. The fallback is uncached
  too (W20b): the per-scrape live rate from `/slots` divides Δ`n_prompt_tokens_processed` by
  the scrape gap and adds no Δcached (collectors/llm.py:679-688). The honest consequence is
  that this fallback reads low or zero between prefills, and it is not a startup-only caveat
  — it is also the value after every counter reset, and it persists indefinitely for a
  fully-cached workload or a prefill shorter than `_LLAMA_MIN_PREFILL_S`. A mostly-cached
  engine therefore reads a near-zero prompt rate; that is its real prefill speed, not a bug.
  The gauge label shows the last prompt's size and cache-hit percentage, and it persists
  across scrapes — so it can read "(last 5 reqs)" while the number is the live rate.
- Per-slot context usage bars, peak context, spec-decode accept rate.
- Model name and slot count come from `GET /props` (cached 30 s).
- Uptime is derived from a local per-target usage-state file — single-host, so it is immune
  to clock skew (unlike vLLM's, see below).

## vLLM

Detected when `/metrics` responds with `vllm:*` metrics.

- Gen/prompt tokens/s from Prometheus counter deltas; the prompt gauge is the mean over the
  last 5 completed-request windows (Δuncached prompt tokens / ΣTTFT) rather than a raw
  delta. That raw-delta fallback is uncached too since W20b —
  (Δ`prompt_tokens_total` − Δ`prompt_tokens_cached_total`) / Δt, on the
  premise that cached ⊂ `prompt_tokens_total`
  (collectors/llm.py:1156-1166). **That premise is unverified**: the one
  live vLLM `/metrics` scrape attempted here answers `401 missing or wrong
  API key`, so the nesting is taken from vLLM docs, not observed. It is
  falsified by any scrape where `prompt_tokens_cached_total >
  prompt_tokens_total`, or by vLLM defining the counter as exclusive — in
  which case both vLLM paths clamp to 0 on a fully-cached engine and this
  subtraction hides a number that was correct (see
  [DECISIONS.md](DECISIONS.md#one-cached-operand-four-missing-value-policies)).
  The window mean overrides the fallback only once a sample exists
  (`if rates:` at `:1257-1259`). On a build that exports no
  `prompt_tokens_cached_total` the fallback is **omitted** (`–`) rather than
  emitted cached-inclusive: `–` means unknown here, and the alternative
  overstates prefill throughput in the flattering direction. Since W24 the
  **window mean obeys the same rule** — no cached operand, no ring sample —
  so on such a build the prompt rate is omitted outright, not just its
  fallback; before that the ring appended the bare Δprompt and `if rates:`
  overwrote the omission, which made the rule visible only while the ring
  was empty. W25 (F1) closed the other half of that hole: the ring's only
  drain had sat inside the `0.5–15 s` rate window, so after an outage longer
  than 15 s — the normal case, model load is minutes — a pre-restart mean
  was published forever. It is now drained by any gap over 15 s and by any
  counter decrease, outside both gates (`:1130-1136`), and a reset tick
  emits `0.0` only when both cached operands exist (`:1146-1155`). That
  fallback is not startup-only — it is the shipped value after every
  dashboard start and after every counter reset, and it persists for as
  long as the scrape keeps arriving inside the 15 s window whenever no
  window sample can be produced: every completion fully cached (Δuncached =
  0), ΔTTFT not advancing, or `request_success_total` / the TTFT histogram
  missing. A mostly-cached engine therefore reads a near-zero prompt rate;
  that is its real prefill speed.
- KV cache % (per-engine max), Running/Waiting (N/M), E2E latency (lifetime mean).
- TTFT / ITL (windowed means, omitted when idle), prefix-cache hit %, spec-decode accept.
- Config line: KV cache tokens, num GPU blocks, block size, cache dtype, GPU memory utilization.
- Stale-hold: last data held 15 s after a failed scrape.
- `uptime_s` is `time.time()` minus `process_start_time_seconds` — a **cross-host clock
  comparison**, so it assumes roughly NTP-synchronized clocks (clamped to 0).

## LiteLLM proxy

Detected when the proxy `/metrics` responds with `litellm_*` metrics. The proxy needs the
`prometheus` callback in `litellm_settings`.

- Gen/prompt tokens/s from `litellm_output/input_tokens_metric` counters,
  divided over the summed LLM-API request seconds of the last N completed
  requests (`litellm_rate_requests`, default 5; 1..50). The window advances
  by request completions, not wall-clock time — LiteLLM increments its token
  counters once per request at completion, so a 1 s delta is a burst of
  thousands of tok/s followed by zeros; dividing by the actual request time
  reports the sustained rate instead. The rate is recomputed on each
  completion, held between completions, and expires to `0.0` after 120 s
  idle (the 0.5–15 s scrape gap is only the continuity gate; a longer gap
  reseeds the window and holds the last rate). The LLM scrape runs on its
  own 1 s cadence, decoupled from the main collection cycle. When 2+ models
  are active, per-model gen tokens/s lines share the aggregate denominator
  and are drawn over the total area in the trend chart (single model keeps
  the plain area). Their contributions sum to the aggregate as long as every
  token series carries at least one usable model label (`requested_model`,
  `litellm_model_name`, or `model`); a series with none of the three lands
  in the aggregate but not in the per-model map, so `sum(per_model) ≤
  aggregate`. In practice the equality holds — the `model_id=""` /
  `requested_model=""` health-check series still carry a `model` label (e.g.
  `model="Qwen3.8"`), so they group correctly.
- The denominator (`litellm_llm_api_latency_metric_sum`) spans the whole
  LLM-API call, so it includes TTFT — prefill, network, provider queueing;
  the reported rate is therefore biased low versus pure decode speed.
- The rate reports completed work, never in-flight work: during one long
  request the card holds the last N completions' value.
- The rate reads near but not equal to the sum of the upstream vllm/strata
  engines (health-check and non-proxied traffic; the proxy counts the whole
  prompt while engines report processed tokens).
- `itl_ms` is not reported for LiteLLM because LiteLLM does not expose
  inter-token latency — its `litellm_deployment_latency_per_output_token` is
  a histogram whose streaming observation is `TTFT / output_tokens`, not a
  per-token decode interval.
- Requests in flight (pod queue depth), requests completed/failed (proxy counters).
- TTFT (windowed mean, streaming requests only), E2E + upstream API latency
  (lifetime means).
- Provider-side prompt-cache hit %, total spend (USD, in the usage summary line).
- The model shown is the `requested_model` label (the client-facing alias), first-seen series.
- `--litellm-token` (or `RD_LITELLM_TOKEN`) sends a `Bearer` header when the proxy sets
  `require_auth_for_metrics_endpoint`.
- Stale-hold: last data held 15 s after a failed scrape.

Docs: [docs.litellm.ai — proxy/prometheus](https://docs.litellm.ai/docs/proxy/prometheus).

## Strata

Detected when `/metrics` responds with the Strata JSON document (`engine` + `live` objects).
Default port 8080. Strata's `/metrics` is **JSON, not Prometheus text**.

- Gen tokens/s from `totals.output_tokens` counter deltas, preferring the engine's
  windowed `live.tok_s` while it is generating.
- Prompt tokens/s is the last-5-completions **prefill aggregate**: Σ fresh tokens
  (`requests[].prompt_tokens` − `reused`) / Σ `requests[].prompt_ms` over the
  `requests` ring — **not** a `totals.prompt_tokens` counter delta. The counter delta is
  only the fallback (empty ring, no live prefill), and `live.prefill_tok_s_mean` covers
  an in-flight first prefill. Since W20b the fallback is Δ(`prompt_tokens` − `reused`) / Δt
  rather than a raw Δ`prompt_tokens`, and it is omitted (`–`) when either scrape reports no
  `reused`.
- Running / queued+waiting batch requests, live tok/s and engine state
  (idle / reading / generating) from `live`.
- Per-slot context bars from `live.slots` (idle slots show the KV prefix they hold),
  free/total batch slots, spec-decode (MTP) accept rate from `totals.drafts_*`.
- KV prefix reuse %. Two nesting claims, on two objects, each cited with **its own** object's
  evidence: `$.totals.reused` ⊆ `$.totals.prompt_tokens` is **observed** on the `totals` object —
  a different object, read by a different path, from the ring pair below — and the tracked
  read-only scrape of `http://192.168.5.220:8081/metrics`,
  `documentation/evidence/strata_totals_20261129.json` (2026-11-29), reports
  `$.totals.prompt_tokens` 53,794,067 against `$.totals.reused` 49,101,324, i.e. 91.3% reuse, so
  the subset holds there. The ring-level nesting `$.requests[].reused` ⊆
  `$.requests[].prompt_tokens` is the ring object, and it was **observed** separately in the
  `requests` ring of the 2026-11-29 scrape: every `$.requests[].reused` (**12 of 12** entries,
  smallest 67,025, none of them zero) sits under its `prompt_tokens`, and `cache_n` is absent
  entirely. The objects are not interchangeable because the paths are not: the `totals` pair
  drives `prefix_cache_hit_pct`, `usage.prompt_cached_pct` and the counter-delta fallback, while
  the ring pair is the primary prompt rate. Both are evidence from one build on one date — neither
  is an invariant, and neither is borrowed from vLLM, whose cached nesting is an unverified
  **premise** (see the vLLM bullet above).
- TTFT / E2E / ITL as windowed means over newly finished entries of the `requests` ring
  buffer (`prompt_ms` / `duration_s` / `decode_tok_s`).
- Usage summary: total/gen tokens, prompt-cached %, uptime from `totals.since`.
- Slot diagnosability exposes `state_seen` / `slots_busy` / `last_busy_ts` /
  `slots_state_mismatch` so a stuck slot is distinguishable from an idle engine.
- `token` (in `llms:` entries) is sent as an `Authorization: Bearer` header;
  required when the engine has an API key set (`--api-key`, `STRATA_API_KEY`,
  or `"api_key"` in its config), optional when the engine has no key.

Strata is a separate project: [github.com/Niko1221/Strata](https://github.com/Niko1221/Strata).

## Saber

Detected when `/metrics` responds with Prometheus text-format series prefixed
`saber:` — **by body content, never by port**: Saber's default
`http://127.0.0.1:8080` collides with Strata's default port (and the same port
can also serve a vLLM server), so only the series prefix decides which
collector accepts the body.

- **Gen tokens/s** from the Δ of the **live engine counter**
  (`engine_committed_tokens_total`) over the 0.5–15 s window; **prefill
  tokens/s** from the Δ of the **live engine prefill census**
  (`engine_prefill_live_rows_total` — rows are token positions, i.e. prompt
  tokens *computed* during prefill, not *received*) over the same window.
  Both are absent on the first scrape and on a too-short gap. A
  successful scrape more than 15 s after the previous one holds the
  last in-window rate if one was computed — otherwise the key is
  omitted (there is nothing to hold); a failed scrape holds the entire
  last snapshot, rate included, as **stale** for up to 15 s. So once
  a rate has been shown, neither a long gap nor an outage flashes it
  back to `–`; the first scrape still shows `–` until a second
  in-window scrape arrives.
- **Two counter classes.** Saber's counters split into **completion-
  accounted** — `generation_tokens_total`, `prompt_tokens_total` (they
  advance when a request *finishes*) — and **live engine** —
  `engine_committed_tokens_total`, `engine_decode_steps_total`,
  `engine_prefill_live_rows_total` (they advance as the engine works). The
  **lifetime totals** (`gen_tokens_total`, `prompt_tokens_total`, the usage
  summary, and the fleet token totals) use the completion-accounted
  counters, so they lag by up to one in-flight request's output; the **Gen
  tok/s rate** uses the live committed counter, so it reads true during a
  long generation (measured: 0 vs 386 tok/s on a 6-session engine), and the
  **prefill tok/s rate** uses the live prefill rows, so it reads true during
  a prefill (measured: 0 vs 631 tok/s while the completion counter was
  flat). The rates and the lifetime totals deliberately come from
  different counters — do not "unify" them. `committed_tokens_per_step`
  divides the same committed counter by decode steps, so tok/s ÷ steps/s ≈
  tok/step reconciles on screen; `prefill_tokens_per_step` divides the same
  live rows by the engine's own prefill steps, so the prefill rate
  reconciles with `prefill_tokens_per_step × steps/s` exactly.
- **The 41% gap.** Lifetime `engine_prefill_live_rows_total` (223,418) runs
  ~41% below lifetime `prompt_tokens_total` (540,138) on the captured box.
  Rows count tokens *computed*; `prompt_tokens_total` counts tokens
  *reported per request*. The cause is not asserted here (candidates: KV
  reuse across turns on a session engine, or full-history prompts each
  turn). The prefill rate answers "how fast does it chew through prompts",
  not "how many prompt tokens did clients send".
- KV cache % = per-engine `(kv_blocks_total − kv_blocks_free) / kv_blocks_total`,
  worst (max) rank wins.
- Always present alongside: requests in flight (processing / waiting, max over
  engines), context tokens held and reserved KV tokens (max over engines), the
  cumulative counters (gen/prompt token totals, spec-decode draft/accepted token
  totals, engine-summed) and the usage summary (total / gen tokens).
- Decode / prefill step time (ms), committed tokens/step, prefill
  tokens/step and the prefill padding ratio are **windowed Δ/Δ batch
  means, not lifetime averages** — omitted on an idle engine (no step
  delta), the first scrape, and a too-short or too-long gap (never held: a
  held step ratio would be fabricated data). `prefill_tokens_per_step`
  divides live rows by the **engine's own** prefill steps — a different
  plane from `prefill_step_ms`'s scheduler pair, on purpose (a mixed step
  is counted by the scheduler and may carry no prefill rows). The padding
  ratio (`Δplan_rows / Δlive_rows`, 3 decimals) is the padding overhead:
  1.085 (8.5%) on the captured box.
- Spec-decode accept rate (lifetime) from the `spec_decode_num_*` counters, plus
  the per-position acceptance decay list.
- `engine_clean` is a warn badge: `0` (any engine dirty) flags the engine
  without changing the card's status.
- TTFT / ITL / E2E are **absent by design** — Saber exports no latency
  histograms, so there is nothing to derive them from. That is not a bug; the
  card says nothing rather than `–` for those fields.
- No per-slot context bars (Saber exposes no per-slot data), and uptime is
  unavailable (no start-time metric).
- **No session ceiling is exported** (verified live on a benchmarked
  engine: no session-cap metric anywhere in the `saber:` family dump —
  the upstream `max_seqs` exists in `saber-engine` but `saber-serve`'s
  `/metrics` does not export it). The per-entry `max_sessions` config
  key is how a Saber target gets a saturation denominator (it rides
  `total_slots`, which the card's "N of M slots busy" tooltip consumes).
- Diagnostics (`aborts_total`, `admission_refused_kv_total`,
  `admission_refused_gdn_total`, `admission_refused_batch_total`,
  `kv_lazy_preemptions_total`, `kv_lazy_recompute_tokens_total`) are emitted
  only when non-zero.

**TP>1 caveat:** when a model spans several tensor-parallel engines, counters
are summed across engines, request-count and KV-length gauges take the max,
`engine_clean` takes the min, and the KV % is computed per engine then maxed.
These rules were **inferred from a single-engine probe and are not yet verified
against a real multi-engine deployment**.

Saber is a separate project:
[github.com/GGZ14/saber-engine](https://github.com/GGZ14/saber-engine).

## Concurrency gauge (`active_requests`)

The fleet strip's **Active** column shows how many LLM generations are running
right now. Only the four engine backends expose a concurrency gauge
(`requests_processing`): llama.cpp (busy slots), vLLM
(`vllm:num_requests_running`, **summed** across engines), Strata (`live.running`)
and Saber (`saber:num_requests_running`, **max-aggregated** across engines —
frozen O1). Because vLLM sums and Saber takes the max, a TP>1 box can read
differently per backend. The **LiteLLM proxy never contributes**: its
`requests_processing` is `litellm_in_flight_requests`, which counts all HTTP
(health checks, model listing, the UI, this dashboard's own 1 Hz `/metrics`
scrape), not running generations — so a proxy-only system contributes a gap,
not a zero. vLLM's `kv_cache_max_concurrency` ceiling is **not** parsed
(deferred), so the column is a bare count, never a `n/m` fraction. The
card's saturation tooltip ("N of M slots busy") needs a denominator:
llama.cpp (`/props`) and Strata (`live.parallel`) report one, but Saber
exports none and vLLM's is unparsed — for those two, the per-entry
`max_sessions` config key supplies it (as `total_slots`; an override,
not a fallback — see `configuration.md`).
