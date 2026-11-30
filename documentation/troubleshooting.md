# Troubleshooting

## Symptoms

| Symptom | Cause / fix |
|---|---|
| `nvidia-ml-py` install fails | Harmless: the dashboard falls back to parsing `nvidia-smi` CLI output automatically. To fix the root cause, install the NVIDIA driver development headers (`nvidia-driver-dev` on Ubuntu). |
| No GPU data shown | Check `nvidia-smi` in a terminal on the dashboard host. If it errors, the drivers are missing or not loaded. On JetPack, run the smoke script in [gpu-detection.md](gpu-detection.md#on-device-smoke-script) to check the sysfs inputs. |
| JetPack shows `–` for utilization | Expected for a few seconds after boot: the nvgpu devfreq node appears late and fills in automatically. On Thor, verify `nvidia-smi --query-gpu=utilization.gpu` returns a number rather than `N/A`. |
| AMD card missing clock/power | You are on the sysfs tier (tier 3) — install/enable `amd-smi` (ships with ROCm 6.x+) or `rocm-smi`. See the tier table in [gpu-detection.md](gpu-detection.md#amd--amd-smi--rocm-smi--sysfs). |
| AMD temperature reads `–` | `edge` is `N/A` on many datacenter cards; the collector prefers `hotspot`. If both are `N/A`, the driver is newer than the installed AMD-SMI release's `gpu_metrics` layout — update `amd-smi-lib`. |
| A GPU shows `N/A` fields that should have values | `N/A` is treated as **unknown**, never 0 — the UI renders `–`. That is intentional: a fabricated 0 is worse than a gap. |
| One GPU card reads **stale** while its neighbours are live | Normal, and it is the device, not the box. GPUs fail one at a time — one vendor's chain answers one card short, a driver skips the handle that errored, the collision guard drops an entry — so the card that stopped being reported is held for a few ticks with its last numbers and a **stale** badge carrying its age (`N of 3 ticks`, counted in ticks, not seconds). It returns on the next tick that reports it; outlast the bound and the card comes down once. The fleet strip's GPU cell says the same thing in its tooltip and names the device, so the two views agree about which card is quiet. |
| A GPU card disappeared on its own | Usually not a removed GPU. A tick that reports nothing for the GPU section — NVML failing to initialise, a driver busy, a scrape that answered without the GPU key — holds the existing cards for a few ticks with a **stale** badge and their last numbers. Outlast that hold and the cards come down and the section reads **No GPU reported on this tick**; they return on the first tick that reports the hardware again. Cards that come and go every few seconds mean the GPU collector on that host is flapping — check its log. A card that stays gone is the GPU genuinely no longer being reported: confirm with `nvidia-smi` / `amd-smi` on the host. |
| The GPU trend restarted mid-line | The trend belongs to one physical card, so it is cleared rather than continued when the card behind that tile changes. The tile is keyed on the card's PCI address, so a renumbered list can no longer put a different card under the same tile: if the line restarted, the address behind the tile changed — on a box whose addresses read correctly that is slot-, driver- or firmware-level news, so check the host's dmesg and the collector log. A card that never reports an address (JetPack's SoC GPU, or a collector that has lost it on every tick) is identified by its position in the list instead, and for those a restart is what a renumbered list looks like: the header names the new card and the line starts again. That restart is deliberate — one continuous line through two cards would plot the departed card's history bending into the new one's. |
| LLM card shows **unreachable** | Wrong/unroutable URL or the server isn't exporting metrics: `curl <url>/metrics` from the dashboard host, confirm the server runs with metrics enabled (llama.cpp needs `--metrics`; LiteLLM needs the `prometheus` callback), and check the firewall. See [llm-backends.md](llm-backends.md). |
| LLM card shows **stale** | A scrape failed within the last 15 s; values are held while the scraper retries. Beyond 15 s the target reports `down`. |
| LiteLLM metrics are empty | The proxy needs the `prometheus` callback in `litellm_settings`, and if `require_auth_for_metrics_endpoint` is set you must pass `--litellm-token` / `RD_LITELLM_TOKEN`. |
| Strata shows **down** after you enable its auth | Strata was started with `--api-key`, but its `llms:` entry has no `token:` — add `token:` to that entry. Note the resulting `401` is **not** surfaced distinctly: it appears as `down (scrape returned None)`, exactly like a dead endpoint. |
| Auto-detect picked the wrong backend | More than one backend answered. Probe order is vLLM → LiteLLM → Strata → Saber → llama.cpp; pin with `--llm-backend`. A one-time log warning names the runner-up — "one-time" is per process, so restarting the dashboard re-warns. |
| LLM card is **unreachable** and auto cycles look slow | A blackholed `--saber-url` (or `--strata-url`) port costs one ~2 s probe timeout per auto cycle while the top three backends (vLLM, LiteLLM, Strata) are down, before the chain falls through to llama.cpp (same shape as Strata — both default to port 8080). Pin `--llm-backend` to skip the probes. |
| `vllm` uptime looks wrong / negative-ish | vLLM `uptime_s` compares two hosts' clocks (`process_start_time_seconds` vs local `time.time()`, clamped to 0). Sync both hosts with NTP. |
| Charts stop updating | Look for SSE errors in the browser console. The green **Live** dot (top-right) means the stream is healthy; if it's gone, check the proxy buffering `/events` (`X-Accel-Buffering: no` is sent, but an intermediary may still buffer). |
| A fleet system is permanently **stale** or **down** | That upstream likely runs a single-threaded server: it returns `503`/queues `/api/metrics` while a browser holds `/events`. Redeploy it on a threaded server — see [deployment.md](deployment.md#production-wsgi-serving). |
| A fleet system disappeared | After 30 consecutive failures its fetch thread exits (`upstream_removed` on `/health`); the interval doubles per failure up to 60 s first. Fix reachability and restart the dashboard. |
| Two cards for the same model show different numbers | On the Fleet view they are different **boxes**: every box's engines get a card there, and the header chip names which one (`local` is the host you are reading). The chart legend and tooltip carry the same name, prefixed (`nas · Gen tokens/s`); click the card header to open that box's tab and compare like with like. One asymmetry is real rather than a bad comparison: the **local** box's card cannot draw per-model lines. Those lines are built from exactly one key, `gen_tokens_per_s_by_model` — LiteLLM is the only backend that emits it — and the local box's `systems[]` projection (`_fleet_llm_entry`) does not carry it. That projection emits `status`, `name`, `gen_tokens_per_s`, `backend`, `active_requests`, `requests_waiting`, `total_slots`, plus `count_in_fleet_total` when an engine is excluded from the fleet total (absent means counted). A peer's `llms` are forwarded in full (`_PEER_PROJECTION_KEYS`), so a peer's card can grow per-model lines. The trend buffers are fed from `systems[].metrics` for every box (`updateSystemEntry`), so this is local-vs-peer, not fleet-vs-detail: the same local card on the local box's own tab is a flat total line too. The Fleet view just puts both kinds on one screen for the first time. **The projection reaches the chart only.** The card's gauges read `detailMetrics()`, which for the local box is the full top-level payload, so the local card's Prompt tokens/s is the scraped figure — a `–` there means the backend reports no prompt rate, not that the projection dropped it. |
| A card on the Fleet view says something my box's own tab doesn't (or the reverse) | The two views disclose different things, and neither is complete. The per-**system** disclosures live on the engine-total summary tile, which is rendered on a box's own tab only: the tile itself, its `· excludes N targets from totals` badge, the `N of M reporting` suffix with the silent engine names in its tooltip, the per-key contributor counts and the composed per-key tile titles. The per-**card** disclosures render in **both** views, because the same `LLMCard` renders them: the `· not in fleet total` badge on an excluded engine and the slot-saturation tooltip (`N of M slots busy`). So a partial total that is disclosed on the box's tab is not disclosed on that box's fleet card — read the box's tab for the completeness story. |
| A card heading reads **Local LLM** on a box that is not this one | It does, on every card. The words are static markup in `llm-card-template`; the box name is a separate span that `LLMCard` fills and reveals only when it was constructed with a `sysLabel`. On the Fleet view it is, so a peer's card reads `nas Local LLM` and the chip is what names the box. On a box's **own** tab the detail path constructs `LLMCard` with no `sysLabel`, so the span stays hidden and a peer's tab reads bare **Local LLM** with nothing on the card naming the box — the tab row is what says which box you are on. Known cosmetic defect, in both views: the heading asserts a locality the card does not have. |
| Startup exits with `llms: configured; drop the legacy LLM settings …` | `llms:` and a legacy key (`llm_backend`, `llama_url`, `vllm_url`, `litellm_url`, `litellm_token`, `strata_url`, `saber_url`) were both set. `llms:` replaces them — remove the legacy keys. |
| Startup exits on a config value | Validation is strict: wrong type, unknown backend, non-positive `poll_interval`, bad target name, duplicate name, or two `primary:` entries all fail loudly. Unknown *keys* are only warned about. |
| Fleet `tok/s` looks ≈2× what the engines report | An unknown per-entry key in `llms:` was silently ignored — typically a typo of `count_in_fleet_total` (e.g. `count_in_fleet: false`), which leaves the target counted in the fleet total. Check `config_warnings` on `/health` (or the startup log, which logs it at `error`). |
| `/api/metrics` returns `503 {"error": "no data yet"}` | Normal before the first collection cycle completes. Persistent 503 means the collector never completed a cycle — check `/health`. |

## Reading the logs

- A persistently failing target logs its exception **once**, then is suppressed for a 60 s
  cooldown (at most one `still failing` warning per cooldown); the recovery is logged once,
  on the same 60 s limit. A target that fails with a **different error string** logs a fresh
  traceback immediately: the shape follows whether the error *changed*, so a flap (which
  repeats the string) stays quiet while a new failure mode is not swallowed by an old one's
  cooldown. Before that, a key logged a traceback exactly once for the life of the process —
  `/health` would say `down (raised ValueError('unclosed brace'))` with no traceback anywhere.
  The cooldown clock belongs to the key, not to the current failure — a recovery does not reset
  it, so a flapping target (an engine whose `/metrics` is intermittently malformed) still logs
  one traceback rather than one per flap. So a silent log usually means "still failing", not
  "fixed" — confirm with `/health`.
- GPU identity / `lspci` work happens off the snapshot critical path; the CPU/memory/LLM
  numbers keep flowing while a slow tool resolves.
- On Thor a wedged `nvidia-smi` can stall one snapshot by up to its 2 s timeout; SSE keeps
  serving the last good payload meanwhile.

## Self-observability

```bash
curl -s http://127.0.0.1:5000/health | python -m json.tool
```

`status: "degraded"` plus a `last_errors` entry names what is failing: an LLM target's name, an
upstream's name, `"main"` for the main collection cycle, or `"llm"` for the **batch** LLM cycle
(a failure of the LLM cycle itself, outside any one scrape). Each key clears on its own
recovery, and the two LLM planes are independent — `"llm"` clears on any LLM cycle that
completes without raising, even while an engine stays down and keeps reporting under its own
name.
`/health` returns **HTTP 200 whatever `status` says**, so `curl -f` and status-code monitors
never see a degraded dashboard; read the body.
`last_cycle_duration_s` tells you whether the main loop is overrunning `poll_interval`.
Field-by-field detail is in [api.md](api.md#health).

## Reporting a problem

Open an issue with: the dashboard version (`git rev-parse --short HEAD`), OS/distro, the
output of `/health`, which collector you suspect (GPU vendor/tier, LLM backend), and the
relevant `journalctl -u resource-dashboard` lines. Please redact hostnames and tokens.
