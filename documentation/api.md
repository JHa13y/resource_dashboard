# HTTP API

All endpoints are read-only `GET`. There is no authentication — see
[deployment.md](deployment.md#security-posture--read-first).

| Endpoint | Purpose |
|---|---|
| `/` | Dashboard HTML (single page, Chart.js). Server-side renders the hostname and the configured default view. |
| `/events` | Server-Sent Events stream of the same JSON payload. |
| `/api/metrics` | One-shot JSON snapshot. `503 {"error": "no data yet"}` before the first collection cycle completes. |
| `/health` | Self-observability snapshot (not metrics). |

```bash
curl http://127.0.0.1:5000/api/metrics | python -m json.tool
curl http://127.0.0.1:5000/health | python -m json.tool
```

## `/events` (SSE)

`data: <snapshot json>\n\n` per cycle, with a `: keepalive` comment every 5 s of silence so
proxies and browsers don't time the stream out. `X-Accel-Buffering: no` is set so nginx
doesn't buffer.

Each client gets its own subscription buffer backed by a last-snapshot + sequence hub, so a
blocked or slow client cannot starve the others or `/api/metrics`. The browser uses native
`EventSource`, which auto-reconnects; the green **Live** dot in the top-right corner
indicates a healthy stream.

## `/api/metrics` payload

```jsonc
{
  "timestamp": 1760000000.0,          // unix seconds of this snapshot
  "cpu": 12.4,                        // overall %
  "cpu_per_core": [8.1, 20.3, …],     // per-core %
  "memory": { "percent": 61.2, "total_gb": 31.3, "used_gb": 19.2, "available_gb": 12.1 },
  "swap": { "used_gb": 0.4, "total_gb": 8.0, "pct": 5.0,
            "in_kb_s": 0.0, "out_kb_s": 0.0 },  // null when the host has no swap;
                                                // rates omitted on the first scrape
  "host_health": { "psi_mem_avg10": 0.0,  // null without /proc/pressure/memory
                   "d_state_procs": 0 },
  "gpus": [ { "index": 0, "name": "NVIDIA GeForce RTX 3090 (Gigabyte)", "vendor": "nvidia",
              "utilization_pct": 42, "memory_pct": 61.2,
              "memory_used_gb": 11.6, "memory_total_gb": 23.6,
              "temperature_c": 55, "graphics_clock_mhz": 1800,
              "power_w": 120.4, "power_limit_w": 300.0,
              "throttle": { "hw_thermal_slowdown": false, "sw_thermal_slowdown": false },
              "pci_bus_id": "0000:2b:00.0", "board_vendor": "Gigabyte" } ],
              // unsupported/unknown fields are absent, never 0 — the UI renders –
  "llm_enabled": true,
  "llms": [ { "name": "local", "backend": "strata", "status": "up", "…": "…" } ],
  "llm": { "name": "local", "backend": "strata", "status": "up", "…": "…" },
  "systems": [ { "name": "local", "status": "up", "metrics": { "cpu": 12.4, "memory": {…},
                                                           "gpus": […], "llms": […] } },
               { "name": "node-a", "status": "up", "metrics": { "cpu": 3.1, "memory": {…},
                                                          "gpus": […], "llms": […] } } ]
}
```

Notes:

- **`llms`** — one entry per configured target, primary first, `status` ∈ `up` / `stale` /
  `down`. Unreachable targets are present as `{name, backend, status: "down"}` placeholders,
  never missing. A placeholder's `backend` is the backend the last good scrape **resolved**,
  not the configured value (W22): the client discards a target's whole trend buffer when its
  backend string changes, and the implicit legacy target is configured `auto` while its healthy
  entries say `vllm`/`llama` — emitting `auto` would blank that engine's chart and its
  fleet-chart line on every down→up transition. A target that has never resolved a backend
  omits the key, and the client reads an absent backend as **unchanged** (W23), keeping the
  backend it already had for that target — not as `llama`. (It used to default it, which reset
  a target's history on a dashboard restart during an outage: the page's per-target state
  outlives the server process.) `count_in_fleet_total` appears **only when false** (absent = counted,
  so version skew is safe in both directions); fleet consumers (strip, chart, total)
  omit those entries — a system whose targets are all excluded sums to a null gap,
  not a zero.
- **`active_requests`** (W6) — the concurrency gauge: how many LLM generations are
  running right now, per `llms` entry. **Absent = unknown, `0` = zero running** — a
  true zero is always emitted, never omitted (deliberately the inverse of the rate-key
  rule, which omits unknowns). Only the four engine backends (`llama`, `vllm`,
  `strata`, `saber`) ever carry it; the **litellm proxy never does** — its
  `requests_processing` is `litellm_in_flight_requests`, which counts all HTTP
  (health checks, model listing, the UI, this dashboard's own 1 Hz `/metrics`
  scrape), not running generations. `down` placeholders never carry it. The slim
  fleet projection (`systems[].metrics.llms`) carries `active_requests` and
  `requests_waiting` alongside the rate keys; fleet consumers (the strip's **Active**
  column, the sums) exclude `count_in_fleet_total: false` entries and skip absent/
  `null` values — a system whose engines are all remote/proxied contributes a gap,
  not a zero. Unknown is encoded two ways on the wire for `active_requests`,
  `requests_waiting` and `gen_tokens_per_s` (the keys the projection carries)
  alike: **absent** in the top-level `llms[]` and **present with `null`** in
  `systems[].metrics.llms[]` (the projection's `e.get(...)` always inserts the
  key); `0` is always `0` on both surfaces.
- **`total_slots`** — the saturation denominator (the card's "N of M slots
  busy" tooltip consumes it; no new payload key was added). Supplied by
  the engine when it reports one (llama.cpp `/props`, Strata
  `live.parallel`) or by the per-entry `max_sessions` config key for
  engines that don't (Saber exports no session-cap metric; vLLM's
  `kv_cache_max_concurrency` is not parsed). **`max_sessions` is an
  override, not a fallback**: when set, it wins over an engine-reported
  ceiling — the operator wrote a number deliberately. `down`
  placeholders never carry it, and when neither source supplies a
  ceiling the key stays absent (absent means unknown). Unknown is
  encoded two ways on the wire, like the other projection keys: **absent**
  in the top-level `llms[]` and **present with `null`** in
  `systems[].metrics.llms[]` (the projection's `e.get(...)` always
  inserts the key); a configured `8` is `8` on both surfaces.
- **Engine-total summary tile (W9)** — the per-system detail view's full-width
  summary tile (total Gen/Prompt tokens/s, Active, Queued, Deferred) is **derived
  entirely client-side** from the existing per-engine keys above
  (`gen_tokens_per_s`, `prompt_tokens_per_s`, `active_requests`,
  `requests_waiting`, `requests_deferred`). **No new wire key is added** for it —
  do not go looking for one. It honours `count_in_fleet_total` (absent == counted)
  and the null-gap-means-unknown rule, and keeps Queued (`requests_waiting`) and
  Deferred (`requests_deferred`) as two separate tiles (never summed). The
  **Prompt tokens/s** total mixes per-backend definitions (llama counts
  uncached prompt tokens per completed request, vLLM counts uncached prompt
  tokens per scrape window in which requests completed, LiteLLM counts
  received input tokens per completed request, strata counts fresh tokens
  per prefill, saber counts computed prefill rows per second) — the tile's
  tooltip says so; it is a disclosure, not a fix. The tile's
  `· N of M reporting` suffix fires for the engines that are silent by
  **status** — not `up`/`stale` (W10). The other way an engine can be
  silent, `up` but carrying no value for one summed key (litellm reports no
  `active_requests`, llama no `requests_waiting`, an idle vLLM no
  `prompt_tokens_per_s`), is disclosed **on that tile** instead: the tile's
  value carries a `partial <key> total — K of N reporting engines
  contribute; M do not: <names>` tooltip (W25 item 4 — W24 had folded both
  reasons into the one header suffix, which made a prompt-specific count
  read as a claim about all five totals and called an `up` engine "not
  reporting"). Since W26 that value tooltip is the container's mandated
  disclosure **with** this note appended, in one string: native `title`
  resolution shows the innermost titled ancestor and does not merge, so a
  second tooltip on the value element used to hide the disclosure it is
  required to keep.
- **LLM rate keys** (`gen_tokens_per_s`, `prompt_tokens_per_s`) are omitted whenever the rate
  is unknown (in the top-level `llms[]`; in `systems[].metrics.llms[]` only
  `gen_tokens_per_s` is carried, and there it is present with `null` when unknown —
  the projection's `e.get(...)` always inserts the key) — the first scrape, a
  litellm proxy that is up but has completed nothing since process start or a
  window reseed, (for saber's `prompt_tokens_per_s`) a scrape pair where
  the engine prefill census (`engine_prefill_live_rows_total`) is absent from
  both scrapes — a build predating that counter family, (for vLLM's
  `prompt_tokens_per_s`) a scrape pair where either scrape reports no
  `vllm:prompt_tokens_cached_total` — the uncached delta is unknown, so
  **neither** the completed-request ring **nor** the raw fallback samples it
  (W24: the ring appends no sample rather than a cached-inclusive one) —
  and since W25 nothing stale can publish in its place either: the ring is
  drained by a gap longer than 15 s or by a counter decrease (F1), and a
  reset tick emits `0.0` only when both cached operands exist (F2), so on
  such a build the key is absent on **every** tick, not merely the idle
  ones, and
  (for strata's `prompt_tokens_per_s`) a scrape pair where either scrape
  reports no `totals.reused` — the counter-delta fallback only; its request
  ring treats a missing per-entry `reused` as zero, see
  `DECISIONS.md`; there is deliberately
  no fallback to the completion-accounted `prompt_tokens_total` — never
  reported as `0`. A litellm `0.0` is *nothing flowing*, never *nothing yet*,
  and it has two aggregate causes: the proxy has completed nothing for longer
  than the 120 s hold window, or its request/token counters decreased (a proxy
  restart or label churn, `collectors/llm.py:1588-1600`). The rate key carries
  no flag saying which. A per-model `0.0` has a third cause of its own — that
  model's own counter decreasing (`:1639-1647`) — and it is ambiguous too, since
  a model that merely stopped producing also computes to `0.0` on the next
  completion tick. The one distinction a reader CAN make is idle vs restarted,
  and it comes from the lifetime totals in the same entry
  (`prompt_tokens_total`, `requests_completed_total`, `spend_usd`): they move
  backwards only on a restart. Neither cause means "no tokens this second".
  For **saber**, `gen_tokens_per_s` is the Δ
  of the live `engine_committed_tokens_total` counter over Δt (not the completion-
  accounted `generation_tokens_total`); the lifetime `gen_tokens_total` stays
  completion-accounted and lags by up to one in-flight request's output while the rate
  is live. `prompt_tokens_per_s` is likewise a live rate — the Δ of
  `engine_prefill_live_rows_total` (prompt tokens *computed*, not *received*) — while
  the lifetime `prompt_tokens_total` stays completion-accounted. The windowed step
  ratios (`decode_step_ms`, `prefill_step_ms`, `committed_tokens_per_step`,
  `prefill_tokens_per_step`, `prefill_padding_ratio`) are absent whenever their window
  is invalid, like the rates.
- **`llm`** — the **primary target's entry** (or `null` when it is unreachable). It is *not*
  an aggregate; fleet consumers sum `llms`.
- **`systems`** — the local entry first, then one per upstream. The local entry's
  `metrics` is a **slim fleet projection** (`cpu`, `memory`, per-GPU utilization **and
  identity** — `pci_bus_id`, `name` — LLM gen tok/s) — the local detail tab reads the
  top-level keys instead, so the payload never re-embeds the whole local snapshot. The
  GPU identity keys are part of the slim projection because the fleet strip resolves
  each entry's per-card scope from them: shipped without them, `local` was the one box
  whose strip stayed positional (a dropout renumbered the survivors, so the cell showed
  one device twice and the marker named nothing). Keys a producer did not source are
  omitted, never sent as `null`. Upstream entries carry the sanitized projection of
  that system's payload; an upstream's own `systems` array is never nested.
- All pre-existing top-level keys are unchanged, so older UIs keep working against newer
  backends.
- GPU field names are the same across the NVIDIA, AMD and JetPack collectors
  (`index`, `utilization_pct`, `memory_pct`, `memory_used_gb`/`memory_total_gb`,
  `temperature_c`, `graphics_clock_mhz`, `power_w`/`power_limit_w`, `throttle`, `name`,
  `board_vendor`, `pci_bus_id`, `vendor`); fields a tier cannot source are omitted (rendered
  `–`), never reported as `0`. Power keys are omitted entirely when a device or VM rejects
  the power query, so old and new clients degrade the same way.

### Payload-shape history

**Breaking change (already shipped):** the per-snapshot key `llama` was replaced by `llm`
(with a `backend: "llama" | "vllm" | "litellm" | "strata" | "saber"` discriminator), and
`llama_enabled` by `llm_enabled`. The older output shape is gone.

## `/health`

```jsonc
{
  "status": "ok",                     // "degraded" when any target has a recent error
  "poll_interval": 1.0,               // configured main-cycle interval (s)
  "last_cycle_duration_s": 0.043,     // wall clock of the last _collect(); null before first
  "last_errors": {                    // per-writer last error; absent = no recent error
    "local": "ConnectionRefusedError(…, 'Connection refused')",
    "node-a": "down (http://node-a.example.com:5001 returned None)",
    "main": "…",
    "llm": "RuntimeError(\"can't start new thread\")"   // the batch LLM cycle
  },
  "upstream_removed": 0,            // upstreams dropped after N consecutive failures
  "config_warnings": [ "…" ]         // ignored llms: keys + reserved names; ABSENT when clean
}
```

Keys in `last_errors` are each LLM target's name, each upstream's name, `"main"` for the
main collection cycle, and `"llm"` for the **batch** LLM cycle — a failure of the LLM cycle
itself (the target snapshot, the executor), outside any one scrape. A value is the most recent
failure — the exception string, or `"down (…returned None)"` for a stale-hold expiry.

That namespace is flat, so a name claimed by two writers is one writer's failure erased (a
false `ok`). Both directions are checked at startup and warned about, never fatal: an `llms:`
target named `main`, `llm`, or the same as a configured upstream, and an **upstream** named
`main` (erased every successful cycle by the main loop's clear), `llm` (erased by the batch
clear) or `local` — the last is not an error key but the fleet's local *system* key, which a
peer taking that name would overwrite. Each is logged at `error` on startup and listed under
`config_warnings`. Names given to `--upstream` on the command line are not checked against
`llms:` targets at all.

Every key clears on its own recovery, and the two LLM planes are independent:

- a target's own key clears on that target's next successful scrape;
- `"main"` clears when the main collection cycle completes;
- `"llm"` clears on **any** LLM cycle that completes without raising — including a cycle in
  which one engine stayed down. Completing the cycle is the proof the batch is healthy; the
  down engine keeps reporting itself under its own name. (W21 gated this clear on "no target
  failed", which conflated the two planes and left a stale `"llm"` entry — the original
  exception, never refreshed — visible for as long as any engine was down.)

`/health` answers **HTTP 200 regardless of `degraded`**: the health is in the body only, so
status-code monitoring never would have caught a latched `last_errors` entry — poll the JSON.

`config_warnings` (additive; **absent when clean** — not an always-present empty list)
lists the config problems that are ignored at startup but must not be silent: unknown
per-entry keys in `llms:` (each with a "did you mean" suggestion when one is close) and
the reserved/colliding names above. A config warning is not a scrape failure:
it does **not** flip `status` to `"degraded"`.

`/health` never consumes or mutates the metrics snapshot, so it stays readable even when
collection is wedged.
