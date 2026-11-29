# Configuration

Precedence is always **environment > CLI flags > `config.yaml` > built-in defaults**
(the one exception being `RD_LITELLM_TOKEN`, which outranks everything for that single
key — see [Environment variables](#environment-variables)).

## Config file discovery

| How | Behaviour |
|---|---|
| `config.yaml` in the working directory | **Auto-detected.** Missing is fine — defaults are used. |
| `--config PATH` | Explicit. If the path does not exist the process **exits with an error**. |

Unknown keys are warned about and ignored. Invalid values (wrong type, unknown backend,
non-positive interval) cause a startup error rather than a silent fallback.

Copy [`config.example.yaml`](../config.example.yaml) to `config.yaml` to start.

## Keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `host` | str | `0.0.0.0` | Bind address. `0.0.0.0` exposes the dashboard to the network (see the security note in [deployment.md](deployment.md)). |
| `port` | int | `5000` | Listen port. |
| `poll_interval` | float | `1.0` | Seconds between collection cycles. Must be `> 0`. |
| `llm_backend` | str | `auto` | `auto` \| `llama` \| `vllm` \| `litellm` \| `strata` \| `saber`. Auto-detect probes vLLM → LiteLLM → Strata → Saber → llama.cpp. |
| `llama_url` | str | `http://127.0.0.1:5001` | llama.cpp `llama-server` base URL. |
| `vllm_url` | str | `http://127.0.0.1:5001` | vLLM base URL (`/metrics`). |
| `litellm_url` | str | `http://127.0.0.1:4000` | LiteLLM proxy base URL. |
| `litellm_token` | str | — | Bearer token for a proxy with `require_auth_for_metrics_endpoint`. |
| `litellm_rate_requests` | int | `5` | LiteLLM tok/s is `Σ gen tokens ÷ Σ LLM-API request seconds` over the last N **completed** requests (1..50). The window advances by request completions, not wall-clock time; the rate is recomputed on each completion, held between completions, and expires to `0.0` after 120 s idle. |
| `strata_url` | str | `http://127.0.0.1:8080` | Strata inference engine (JSON `/metrics`). |
| `saber_url` | str | `http://127.0.0.1:8080` | Saber inference engine (Prometheus text `/metrics`, `saber:` prefix). The default port **collides with `strata_url`** — on one host only one of the two can answer on 8080; pin `--llm-backend` when both run there (pass a remote URL otherwise). |
| `llama_enabled` | bool | `true` | `false` is equivalent to `--no-llama` (the CLI flag wins when passed). |
| `llms` | list | — | Multiple inference targets. **Replaces** all single-backend keys above — see [Multiple LLM servers](#multiple-llm-servers-llms). |
| `default_view` | str | `local` | System tab shown on load: `local` \| `fleet`. |
| `upstreams` | list | — | Other dashboards to aggregate — see [Upstream dashboards](#upstream-dashboards-upstreams). |

## Environment variables

| Variable | Effect |
|---|---|
| `RD_LITELLM_TOKEN` | When set and non-empty, overrides **both** `--litellm-token` and `litellm_token`, so the token stays out of config files and process lists. An empty value is treated as unset. |

## CLI reference

```bash
python app.py [options]
```

| Flag | Meaning |
|---|---|
| `--config PATH` | Explicit config file (exits if absent). |
| `--host ADDR` | Bind address (default `0.0.0.0`). |
| `--port N` | Port (default `5000`). |
| `--poll-interval SEC` | Collection interval in seconds (default `1.0`). |
| `--llama-url URL` | llama.cpp server URL. |
| `--vllm-url URL` | vLLM server URL. |
| `--litellm-url URL` | LiteLLM proxy URL. |
| `--litellm-token TOKEN` | Bearer token for the LiteLLM metrics endpoint (prefer `RD_LITELLM_TOKEN`). |
| `--strata-url URL` | Strata engine URL. |
| `--saber-url URL` | Saber engine URL (Prometheus text `/metrics`, `saber:` prefix; default port collides with Strata). |
| `--llm-backend {auto,llama,vllm,litellm,strata,saber}` | Pin the backend, skip auto-detect. |
| `--default-view {local,fleet}` | Tab shown on page load. |
| `--no-llama` | Disable the LLM section entirely (no scraping, card hidden). |
| `--upstream name=url` | Aggregate another dashboard; repeatable. Merged with `upstreams:` by name, CLI wins on duplicates. |

Examples:

```bash
python app.py                                        # 0.0.0.0:5000, auto-detect LLM
python app.py --host 127.0.0.1 --port 8080           # local-only
python app.py --vllm-url http://192.168.1.10:8000    # remote vLLM
python app.py --llm-backend strata                   # pin backend, skip auto-detect
python app.py --llm-backend saber                    # pin backend, skip auto-detect
python app.py --poll-interval 2 --no-llama           # slower cycle, no LLM card
python app.py --default-view fleet                   # open on the Fleet tab
python app.py --upstream node-a=http://node-a.example.com:5001 \
              --upstream node-b=http://192.168.1.20:5001
```

## Multiple LLM servers (`llms:`)

Scrape any number of inference servers at once. Each target gets its own card, its own
trend history, and its own stale-hold; targets are scraped in parallel, so one slow or
down server cannot delay the others.

```yaml
llms:
  - name: local           # [A-Za-z0-9._-], unique, max 64 chars
    backend: strata       # llama | vllm | litellm | strata | saber (no auto per target)
    url: http://127.0.0.1:8080
  - name: gpu-1
    backend: vllm
    url: http://192.168.1.30:8000
  - name: proxy
    backend: litellm
    url: http://127.0.0.1:4000
    token: sk-...         # optional; Bearer header (litellm, strata)
    primary: true         # optional; at most one (default: first entry)
    count_in_fleet_total: false  # optional; default true (see below)
  - name: saber-1
    backend: saber
    url: http://192.168.1.30:8080
    max_sessions: 8       # optional; concurrency ceiling (see below)
```

Rules:

- `llms:` **replaces** the single-backend settings. Any legacy key (`llm_backend`,
  `llama_url`, `vllm_url`, `litellm_url`, `litellm_token`, `strata_url`,
  `saber_url`) present
  alongside `llms:` exits at startup with
  `llms: configured; drop the legacy LLM settings (…) or remove llms`. Without `llms:`
  the single-backend mode behaves exactly as before (one implicit target named
  `primary`, auto-detect allowed).
- Validation is **strict**: bad names, unknown/missing backends, empty URLs, duplicate
  names, two `primary:` entries, a non-boolean `count_in_fleet_total`, or a
  non-integer-`>= 1` `max_sessions` exit with an error
  (unlike `upstreams:`, which warns
  and skips).
- **Per-entry keys**: the valid keys are `name`, `backend`, `url`, `token`,
  `primary`, `count_in_fleet_total`, `max_sessions`; the annotation keys `comment`, `_comment`,
  `note`, `_note`, `owner` are also accepted (case-sensitive) so you can
  annotate your config without tripping validation. Unknown keys are
  **ignored — not fatal** (a fleet-wide dashboard must not refuse to boot
  over one typo'd key) but are **logged at `error` at startup** and listed
  in `/health`'s `config_warnings` (absent when clean). A typo in
  `count_in_fleet_total` is therefore dangerous: it is silently ignored, the
  target keeps its `true` default, and a proxy that fronts the other targets
  **double-counts the fleet `tok/s` (≈2× reality)** with nothing saying so:

  ```yaml
  llms:
    - name: proxy
      backend: litellm
      url: http://127.0.0.1:4000
      count_in_fleet: false      # typo — the real key is count_in_fleet_total
  ```

  Known remaining gap: unknown *top-level* config keys are only warned about
  (not surfaced in `config_warnings`).
- `token` (default: unset): a Bearer credential for the target's metrics
  endpoint, sent only by the backends whose collector takes one — **litellm
  and strata**. On any other backend it was accepted by validation, ignored
  by the scrape and never mentioned; since W24 it warns the same W5 way as
  an unknown key — logged at `error` at startup and listed in `/health`'s
  `config_warnings`, naming the backend (never the value). **The warning is
  the only effect**: since W25 the value is retained rather than dropped,
  because nulling it made a warn-only feature a data-plane change — if the
  AST-derived backend set ever came back empty or wrong, the warning fired
  on litellm and strata and their working credential went with it (two
  healthy targets, two 401s). Retention is inert: the dispatch never hands
  `target.token` to a collector outside that set, and `collect_vllm_metrics`
  / `collect_llama_metrics` / `collect_saber_metrics` take no token
  parameter and build no header from one. A vLLM behind an API key answers
  `401 missing or wrong API key` and the target reads `down`: **vLLM bearer
  support is not implemented** (owner decision pending).
- `count_in_fleet_total` (default `true`): when `false`, the target is excluded from the
  fleet aggregation — the fleet strip's `Gen tok/s` column, its system's line in the
  Fleet tokens/s chart, and the chart's `Total` — while its own card, trend chart,
  `/api/metrics` entry, the `llm` legacy alias, per-model rates, and `usage` are
  unchanged. The payload carries the key **only when false** (absent = counted), so
  older peers/clients treat the target as counted; a system whose targets are all
  excluded shows `–` in the strip and a gap (not a zero) in the chart. Use it for a
  proxy that fronts the other targets (its tokens would otherwise count twice).
- `max_sessions` (default: unset): an explicit concurrency ceiling for the target —
  an integer `>= 1` (`0`, negatives, floats, strings, and booleans are rejected
  with a startup error; a silently-ignored ceiling is the failure mode this key
  exists to eliminate). It rides the existing `total_slots` payload key and is
  what the card's saturation tooltip ("3 of 8 slots busy") uses as its
  denominator. **It is an override, not a fallback**: when set, it wins over
  whatever ceiling the engine reports (e.g. strata's `live.parallel`) — the
  operator wrote a number deliberately, and a measured value that contradicts
  it should be visible, not silently preferred. It applies to any backend, but
  its reason to exist is **saber** (which exports no session-cap metric) and
  **vLLM** (whose `kv_cache_max_concurrency` ceiling is not parsed). `down`
  placeholders never carry it, and when neither the engine nor the config
  supplies a ceiling the key stays absent (absent means unknown).
- Payload: `/api/metrics` gains an `llms` array (primary first), each entry with `name`,
  `backend`, `status` (`up`/`stale`/`down`) plus the backend fields. Unreachable targets
  appear as `{name, backend, status: "down"}` placeholders, never missing. The legacy
  `llm` key is the **primary target's entry** (or `null`), not an aggregate.
- Fleet aggregation sums each system's `llms` entries (`up` + `stale`, omitting any
  `count_in_fleet_total: false`) for the tokens/s strip and chart, so a system draws
  one line regardless of how many servers it hosts.
- Per-target histories reset independently when a target's backend changes (auto mode
  only; `llms:` targets are pinned).
- **Process attribution**: the `process` field (RSS/CPU of the `llama-server` process) is
  attached only when the dashboard's *sole* target is a llama server on the dashboard's
  own host. With several targets it is omitted rather than pointing at the wrong server.
- `--no-llama` / `llm_enabled: false` disable all targets at once (`llms: []` in the payload).
- Per-target llama.cpp usage-state files are named `.llama_usage_state.<name>.json`
  (the implicit single target keeps `.llama_usage_state.json`). These files are local
  state and are gitignored.

## Upstream dashboards (`upstreams:`)

```yaml
upstreams:
  - name: node-a
    url: http://node-a.example.com:5001
  - name: node-b
    url: http://192.168.1.20:5001
```

- One daemon thread per upstream, independent 1 s cadence, 2 s HTTP timeout — a hung
  upstream never delays the others.
- Per-upstream stale-hold: the last good metrics are held for 15 s, after which the
  system shows as **down** with null metrics.
- Upstream payloads are sanitized to a strict key set; an upstream's own `systems` array
  is never nested and unknown app-level keys are dropped.
- The snapshot gains a `systems` array: `[{name: "local", status, metrics}, …]` with the
  local entry first and its metrics matching the top-level keys exactly. All existing
  top-level keys are unchanged, so older UIs keep working.
- A failing upstream's fetch interval doubles per consecutive failure (capped at 60 s), and
  after **30 consecutive failures** its thread exits and the name is counted in
  `upstream_removed` on `/health`. A success resets the backoff to `poll_interval`.
- **Auth is not supported** — trusted-network assumption. Put upstream instances on a
  private network.
