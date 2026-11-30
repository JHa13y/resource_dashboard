#!/usr/bin/env python3
"""Resource & GPU Utilization Dashboard.

A lightweight Flask-based web dashboard that streams real-time CPU, memory,
and GPU metrics (NVIDIA pynvml/nvidia-smi, AMD amd-smi/rocm-smi/sysfs,
JetPack sysfs) via Server-Sent Events (SSE).

Usage:
    pip install -r requirements.txt
    python app.py
    open http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import ast
import difflib
import inspect
import json
import logging
import os
import platform
import queue
import re
import sys
import textwrap
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Generator, NamedTuple

import psutil
from flask import Flask, Response, render_template

import collectors.llm as llm
from collectors.gpu import collect_gpu_metrics
from collectors.llm import (
    DEFAULT_LITELLM_URL,
    DEFAULT_LLAMA_URL,
    DEFAULT_SABER_URL,
    DEFAULT_STRATA_URL,
    DEFAULT_VLLM_URL,
    _UPSTREAM_BACKOFF_CAP_S,
    _UPSTREAM_DORMANT_PROBE_S,
    _UPSTREAM_REMOVAL_AFTER_FAILURES,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# Configuration (config.yaml + CLI resolution)
# ---------------------------------------------------------------------------

# Built-in defaults (used when neither CLI nor config provides a value).
_CONFIG_DEFAULTS = {
    "host": "0.0.0.0",
    "port": 5000,
    "poll_interval": 1.0,
    "llm_backend": "auto",
    "llama_enabled": True,
    "llama_url": DEFAULT_LLAMA_URL,
    "vllm_url": DEFAULT_VLLM_URL,
    "litellm_url": DEFAULT_LITELLM_URL,
    "litellm_token": None,
    "litellm_rate_requests": 5,
    "strata_url": DEFAULT_STRATA_URL,
    "saber_url": DEFAULT_SABER_URL,
    "default_view": "local",
    "llms": None,
}
_CONFIG_BACKENDS = ("auto", "llama", "vllm", "litellm", "strata", "saber")
_CONFIG_VIEWS = ("local", "fleet")

# Backend set for named multi-LLM targets (no auto: auto is probe-chain
# sugar for the implicit single "primary" target only).
_CONFIG_TARGET_BACKENDS = ("llama", "vllm", "litellm", "strata", "saber")
# Backends whose `requests_processing` is a genuine concurrency gauge
# (busy slots / in-batch requests, instantaneous). litellm is
# deliberately EXCLUDED: its `requests_processing` is
# `litellm_in_flight_requests`, which counts ALL HTTP the proxy is
# handling — /health, /v1/models, the proxy UI, and this dashboard's
# own 1 Hz /metrics scrape (measured: reported = engine_concurrency +
# poller_count) — so it must never feed a concurrency total. A future
# 6th backend must not contribute an unverified meaning either.
_ACTIVE_GAUGE_BACKENDS = ("llama", "vllm", "strata", "saber")
_LLM_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}$")
# W22: `/health` ``last_errors`` is ONE flat namespace, written by the LLM
# targets (their own names), the upstreams (their names), ``"main"`` (the
# main collection cycle) and ``"llm"`` (the batch LLM cycle). A target
# named like another writer's key silently breaks that writer: an upstream
# sharing a name blocks the batch clear, and a target's success clear can
# erase a genuine upstream or ``main`` failure (a false ``ok``).
_LLM_RESERVED_ERROR_KEYS = frozenset({"main", "llm"})
# W23: the upstream side reserves one name MORE than the target side.
# "main"/"llm" are /health last_errors keys owned by the collection
# cycles; "local" is not an error key but the fleet's local SYSTEM key
# (``metrics.systems[0]``), which the client keys its per-system state
# (tab, cards, trend buffers) by — a peer named "local" replaces the
# machine's own row with the peer's.
_UPSTREAM_RESERVED_NAMES = _LLM_RESERVED_ERROR_KEYS | {"local"}

# Legacy single-backend settings keys; `llms` conflicts with any of them
# (checked by RAW presence — config key present / CLI arg not None — not
# via pick(), which cannot distinguish unset from defaulted).
_LLM_LEGACY_KEYS = ("llm_backend", "llama_url", "vllm_url", "litellm_url",
                    "litellm_token", "strata_url", "saber_url")


# W5: the per-entry keys _validate_llms actually reads. A new entry key
# MUST be added here too — the drift guard in tests/test_metrics.py
# fails otherwise.
_LLM_ENTRY_KEYS = {"name", "backend", "url", "token", "primary",
                  "count_in_fleet_total", "max_sessions"}
# W5: annotation keys allowed in an llms: entry without tripping the
# unknown-key error (case-sensitive): people may annotate their config
# (e.g. `owner: joshua`) without that being a typo.
_LLM_ENTRY_ANNOTATION_KEYS = {"comment", "_comment", "note", "_note",
                             "owner"}
# W5: unknown per-entry llms: keys are ignored (not fatal — a fleet
# dashboard must not refuse to boot over one typo'd key) but must be
# loud. Collected here (reset by load_config per config load) and served
# by /health as config_warnings (absent when clean, so a clean config's
# payload stays byte-identical).
_LLM_CONFIG_WARNINGS: list[str] = []


def _llm_key_suggestion(key: str) -> str | None:
    """W5: a 'did you mean' suggestion for an unknown llms: entry key —
    the closest valid/annotation key within edit distance ~1–2
    (difflib's cutoff 0.6 approximates that for key-length strings);
    None when nothing is close (e.g. an unrelated 'zzz')."""
    close = difflib.get_close_matches(
        key, sorted(_LLM_ENTRY_KEYS | _LLM_ENTRY_ANNOTATION_KEYS), n=1)
    return close[0] if close else None


class LLMTarget(NamedTuple):
    """One LLM scrape target (multi-LLM).

    ``backend`` may be ``"auto"`` only for the implicit legacy target
    ``"primary"``, which probes the per-type collector URLs; named
    targets from ``llms:`` are always pinned. ``url`` is unused for the
    auto target. ``state_key`` for the scrape-state dicts is ``name``.
    """

    name: str
    backend: str
    url: str | None
    token: str | None = None
    # W2: exclude this target from the fleet tokens/s total (strip +
    # chart line + chart Total) while keeping its own card/trend.
    # Defaulted so the positional 3/4-arg constructions still compile.
    count_in_fleet_total: bool = True
    # W11: config-supplied concurrency ceiling (denominator for the
    # saturation tooltip). Defaulted so the positional 3/4/5-arg
    # constructions (legacy implicit target, _targets_snapshot, test
    # helpers) keep working.
    max_sessions: int | None = None

    def __repr__(self) -> str:
        """W26: the default NamedTuple repr prints ``token`` verbatim, and
        W25 made that field populated for backends whose collectors ignore
        it — so the accidental ``repr(target)`` in a debug or error line
        now ships a credential where the same line used to print ``None``
        for a vllm target. Mask it: the field stays visible (its presence
        and shape are diagnostic), the value does not.

        W27: the mask tests TRUTHINESS, the way every collector tests it
        (``collectors/llm.py:1976``: ``Authorization`` sent ``if token else
        {}``), because ``_validate_llms`` accepts ``token: ""``. The old
        ``value is not None`` rendered an empty credential as ``<set>``, so
        an operator debugging a 401 read a configured credential in the
        debug line while the wire carried no ``Authorization`` header at
        all. ``<set>`` now means "a header will be sent", which is the only
        thing the line can usefully claim.

        The mask is defence in depth, not the guarantee. ``json.dumps``
        still serializes a NamedTuple as a plain list — no ``TypeError``,
        no signal — so the invariant lives in ``tests/test_metrics.py``:
        a sentinel token on every backend must not appear in the payload,
        in ``/health``, or in the captured log.
        """
        parts = []
        for key, value in self._asdict().items():
            if key == "token":
                parts.append("token=None" if value is None else
                             "token=<set>" if value else "token=<empty>")
            else:
                parts.append(f"{key}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


_CONFIG_KNOWN_KEYS = frozenset(set(_CONFIG_DEFAULTS) | {"upstreams"})


def _config_warning(msg: str) -> None:
    """W5 style: a config problem that is ignored at load but must be
    loud — logged at ``error`` and collected into ``_LLM_CONFIG_WARNINGS``
    (served by ``/health`` as ``config_warnings``)."""
    log.error(msg)
    _LLM_CONFIG_WARNINGS.append(msg)


def _config_warning_once(msg: str) -> None:
    """``_config_warning`` for a warning a single validation pass can
    produce more than once: ``/health`` shows the list to an operator, so
    the same line twice is noise that hides the other warnings.

    ``load_config`` clears the list per load, so this only dedupes
    repeated ``_validate_llms`` calls over the same entries."""
    if msg not in _LLM_CONFIG_WARNINGS:
        _config_warning(msg)


def _config_upstream_names(data: dict[str, Any]) -> set[str]:
    """The names declared by the config file's ``upstreams:`` block.

    As defensively as possible: malformed entries are reported by
    ``merge_upstreams`` later in the load, and a collision *warning* must
    not turn one into a crash. CLI ``--upstream`` names are not visible
    here (they are merged after ``load_config``) and a target colliding
    with a CLI-only upstream is NOT checked: nothing else compares the
    two planes, at startup or at runtime.
    """
    entries = data.get("upstreams")
    if not isinstance(entries, list):
        return set()
    return {e["name"] for e in entries
            if isinstance(e, dict) and isinstance(e.get("name"), str)}


def _check_upstream_names(data: dict[str, Any]) -> None:
    """W23: the upstream-side reserved-name check — the other direction
    of W22's, which polices ``llms:`` names against these keys.

    An upstream named ``main`` has its error erased every successful
    cycle by the main loop's ``_clear_error("main")``, and one named
    ``llm`` is erased by the unconditional batch clear: the same
    false-``ok`` hazard W22 warns about for a *target* named ``main`` or
    ``llm``, left open on the upstream side. ``local`` is a different
    namespace — the fleet's local system key — and a peer taking it
    overwrites the local machine's row, tab and card state.

    Warn-only, exactly like the target-side check: a collision degrades
    reporting, it does not mis-scope a scrape.

    An upstream sharing a name with an ``llms:`` target is reported once,
    by ``_validate_llms``, which names the ``llms[i]`` index the operator
    has to edit; checking it here too would emit the same collision
    twice. CLI ``--upstream`` names are not visible at load time and are
    not checked (see ``_config_upstream_names``).
    """
    entries = data.get("upstreams")
    if not isinstance(entries, list):
        return
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue  # reported by merge_upstreams (warn + skip)
        name = entry.get("name")
        if isinstance(name, str) and name in _UPSTREAM_RESERVED_NAMES:
            _config_warning(
                f"upstreams[{i}].name {name!r} is reserved "
                f"(\"llm\" is the batch LLM cycle, \"main\" is the main "
                f"collection cycle, \"local\" is the fleet's local "
                f"system); the two write that key every cycle, so this "
                f"peer's errors would be erased (a false ok) and its "
                f"fleet state merged - rename it")


@lru_cache(maxsize=1)
def _token_backends() -> frozenset[str]:
    """The backends whose ``_collect_one`` branch hands ``target.token``
    to its collector — the only ones a configured ``token:`` can mean
    anything for.

    Read off the dispatch instead of a hand-kept list (W24): a hand-kept
    list is what let ``token:`` be accepted by validation, ignored by
    ``collect_vllm_metrics`` (which takes no token parameter at all) and
    never mentioned on a vLLM entry — the W5 defect class. Wiring a token
    through another collector changes this set by itself; the drift guard
    in ``tests/test_metrics.py`` pins the current answer, so the change
    still surfaces as a failing test instead of a quietly stale warning.

    Two limits an operator of the guard must know (W25):

    * It matches a branch that *mentions* ``target.token``, not one that
      plumbs the value into a request. A branch that logs the token, or
      compares it, would join this set without sending a credential — the
      warning would then stay silent about a target that ignores the key.
      That errs towards silence, which is the safe direction now that the
      warning has no data-plane effect (see ``_validate_llms``).
    * When the drift guard goes red, the reflex is "fix the dispatch
      analysis", NOT "update the pin". The pin is the only thing that
      notices the dispatch moved; editing it to match a broken analysis is
      how this function starts lying.

    Returns an EMPTY set when the source cannot be read or parsed
    (source-less deployment: frozen/optimized install, missing ``.py``).
    A fleet dashboard must not refuse to boot over a config warning, and
    ``load_config`` calls ``_validate_llms`` with no ``try`` — so the
    failure degrades to "no derivation", which ``_validate_llms`` reads as
    "say nothing".
    """
    try:
        # `inspect.getsource` of a method keeps the class-body indentation.
        tree = ast.parse(
            textwrap.dedent(inspect.getsource(MetricsCollector._collect_one)))
    except (OSError, TypeError, SyntaxError, ValueError):
        # OSError: source unavailable. TypeError: unparsable object.
        # SyntaxError/ValueError: the source that was found does not parse.
        return frozenset()

    def _branch_backend(test: ast.expr) -> str | None:
        """The name in a ``target.backend == "<name>"`` dispatch test."""
        if (isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Attribute)
                and test.left.attr == "backend"
                and isinstance(test.left.value, ast.Name)
                and test.left.value.id == "target"
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and isinstance(test.comparators[0], ast.Constant)
                and isinstance(test.comparators[0].value, str)):
            return str(test.comparators[0].value)
        return None

    def _sends_token(body: list[ast.stmt]) -> bool:
        """Whether that branch reads ``target.token`` anywhere — see the
        outer docstring: *mentions* it, which is not the same as sending
        it."""
        return any(isinstance(node, ast.Attribute)
                   and node.attr == "token"
                   and isinstance(node.value, ast.Name)
                   and node.value.id == "target"
                   for stmt in body
                   for node in ast.walk(stmt))

    # `ast.walk` covers the whole if/elif chain (each elif is an `If` in
    # the previous branch's `orelse`), so no manual recursion here.
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            backend = _branch_backend(node.test)
            if backend is not None and _sends_token(node.body):
                found.add(backend)
    return frozenset(found)


# W26: the sanity floor the derived set must reach before the `token
# ignored` warning may be trusted. NOT a restatement of the dispatch — the
# drift guard pins the derived set itself, and a backend that gains a token
# joins it without touching this floor. It is the minimum a trustworthy
# derivation must contain, so a deliberate change to WHO takes a token
# updates this floor together with the drift pin: that coupling is the
# point, it must not happen quietly. See `_validate_llms`.
_TOKEN_BACKEND_FLOOR = frozenset({"litellm", "strata"})


def _validate_llms(entries: Any, fail,
                   upstream_names: set[str] = frozenset()) -> list[dict[str, Any]]:
    """Validate + sanitize an ``llms:`` config block (multi-LLM targets).

    Strict by design (hard exit via ``fail``): a mis-scoped scrape target
    would silently produce wrong data, unlike an unreachable upstream
    which self-reports ``down`` in the UI (hence upstreams stay warn+skip).

    ``upstream_names`` (the config file's upstream names) feeds the W22
    reserved-name check, which is warn-only: a collision degrades
    ``/health`` reporting, it does not mis-scope a scrape.

    The W24 ``token:`` warning below is WARN-ONLY IN FACT, not just in
    wording (W25 / F7). It used to also drop the value, which made a
    feature that only *warns* a data-plane change: if the AST-derived
    backend set ever came back empty or wrong without CI noticing, the
    warning fired on **litellm and strata** and their working credential
    went out with it — two healthy targets turned into 401s. Passing the
    token through to a backend that ignores it is inert instead: the
    ``vllm`` / ``llama`` / ``saber`` branches of ``_collect_one`` never
    receive ``target.token``, and those three collectors take no token
    parameter and build no header from one (only
    ``collect_litellm_metrics`` and ``collect_strata_metrics`` do).
    """
    if not isinstance(entries, list) or not entries:
        fail("llms must be a non-empty list of {name, backend, url} "
             "entries (use llama_enabled: false to disable scraping)")
    seen: set[str] = set()
    primaries = 0
    clean: list[dict[str, Any]] = []
    # W25 (F7): the derived set, read once per validation pass, and a
    # sanity gate on it. An empty set is the signal that the derivation
    # itself broke (source-less deployment, or a dispatch refactor plus a
    # pinned-empty-set edit to the drift test). Trusting it would render
    # `… takes no Bearer token (only ), so this target is scraped without
    # credentials` about the two backends that DO send it.
    #
    # W26: the gate is a SUPERSET test, not a membership test. `"litellm"
    # in token_backends` only caught a set that had lost litellm; a set of
    # `{"litellm"}` — strata's branch losing its `target.token` mention in
    # a refactor — passed it, and the warning then told the operator, at
    # error level and in `/health`'s `config_warnings`, to `remove the key`
    # from a WORKING strata entry sitting beside a card reading `up`. A
    # wrong warning of that shape does no damage in the code (the token is
    # retained); the damage happens when a human obeys it, which is the F7
    # failure mode re-entering through the operator instead of the code.
    # So anything below the floor means the derivation broke: say nothing.
    # The cost is asymmetric — a suppressed warning loses one hint, a wrong
    # one loses a working credential.
    token_backends = _token_backends()
    derivation_ok = _TOKEN_BACKEND_FLOOR <= token_backends
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            fail(f"llms[{i}] must be a mapping")
        # W5: an unknown per-entry key is ignored (not fatal — a fleet
        # dashboard must not refuse to boot over one typo'd key) but
        # must be loud: a typo'd count_in_fleet_total silently
        # double-counts the fleet tok/s. Key names only — never echo a
        # token value.
        # Alternative: fail(...) here instead — one line, hard-fails startup; not chosen (see W5 spec).
        for key in sorted(set(entry) - _LLM_ENTRY_KEYS
                         - _LLM_ENTRY_ANNOTATION_KEYS):
            msg = (f"llms[{i}] has unknown key {key!r} (ignored); "
                   f"valid keys: "
                   f"{', '.join(sorted(_LLM_ENTRY_KEYS | _LLM_ENTRY_ANNOTATION_KEYS))}")
            suggestion = _llm_key_suggestion(key)
            if suggestion:
                msg += f"; did you mean {suggestion!r}?"
            _config_warning(msg)
        name = entry.get("name")
        if not isinstance(name, str) or not _LLM_NAME_RE.fullmatch(name):
            fail(f"llms[{i}].name must match [A-Za-z0-9._-]{{1,64}}")
        if name in seen:
            fail(f"llms[{i}].name {name!r} duplicated")
        seen.add(name)
        # W22: reserved-name collision (see _LLM_RESERVED_ERROR_KEYS).
        # Loud and non-fatal, like the unknown-key warning above: the
        # target still scrapes correctly, only its /health reporting is
        # entangled with another writer's key.
        if name in _LLM_RESERVED_ERROR_KEYS:
            _config_warning(
                f"llms[{i}].name {name!r} is reserved for /health "
                f"last_errors (\"llm\" is the batch LLM cycle, \"main\" "
                f"is the main collection cycle); rename this target")
        elif name in upstream_names:
            _config_warning(
                f"llms[{i}].name {name!r} is also a configured upstream "
                f"name; /health last_errors is one flat namespace, so "
                f"the two would overwrite each other's errors - rename "
                f"one")
        backend = entry.get("backend")
        if backend not in _CONFIG_TARGET_BACKENDS:
            fail(f"llms[{i}].backend must be one of "
                 f"{', '.join(_CONFIG_TARGET_BACKENDS)}")
        url = entry.get("url")
        if not isinstance(url, str) or not url:
            fail(f"llms[{i}].url must be a non-empty string")
        token = entry.get("token")
        if token is not None and not isinstance(token, str):
            fail(f"llms[{i}].token must be a string")
        if token is not None and derivation_ok \
                and backend not in token_backends:
            # W24 (the W5 class, one key narrower): `token` is a valid
            # entry key, so validation ACCEPTED it on e.g. a vLLM entry
            # and the scrape then went out without credentials —
            # `collect_vllm_metrics` takes no token parameter at all, and
            # a live vLLM ``/metrics`` answered HTTP 401 `missing or wrong
            # API key`. Warn (non-fatal), naming the backend; key names
            # only, never the token value.
            #
            # W25 (F7): the value is RETAINED. Dropping it here was the
            # side effect that made a warn-only feature dangerous, and it
            # changed nothing on the wire for these backends anyway — the
            # dispatch never hands `target.token` to a collector that is
            # not in `token_backends`.
            _config_warning_once(
                f"llms[{i}].token ignored: backend {backend!r} takes no "
                f"Bearer token (only "
                f"{' and '.join(sorted(token_backends))}), so this "
                f"target is scraped without credentials — remove the key, "
                f"or expect a 401 from an engine that requires one")
        primary = entry.get("primary", False)
        if not isinstance(primary, bool):
            fail(f"llms[{i}].primary must be a boolean")
        if primary:
            primaries += 1
            if primaries > 1:
                fail("llms: at most one entry may set primary: true")
        count_in_fleet_total = entry.get("count_in_fleet_total", True)
        if not isinstance(count_in_fleet_total, bool):
            fail(f"llms[{i}].count_in_fleet_total must be a boolean")
        # W11: optional concurrency ceiling. Integer >= 1; a boolean is
        # rejected explicitly (True is an int in Python — same rule as
        # `primary`), and 0/negative/float/string are rejected. A
        # silently-ignored ceiling is the failure mode this key exists
        # to eliminate, so invalid values hard-fail startup.
        max_sessions = entry.get("max_sessions")
        if max_sessions is not None and (
                isinstance(max_sessions, bool)
                or not isinstance(max_sessions, int) or max_sessions < 1):
            fail(f"llms[{i}].max_sessions must be an integer >= 1")
        clean.append({"name": name, "backend": backend, "url": url,
                      "token": token, "primary": primary,
                      "count_in_fleet_total": count_in_fleet_total,
                      "max_sessions": max_sessions})
    urls = [e["url"] for e in clean]
    for u in sorted({u for u in urls if urls.count(u) > 1}):
        log.warning("llms: url %s is configured for more than one target", u)
    return clean


def load_config(path: str | None = None,
                explicit: bool = False) -> dict[str, Any]:
    """Load a YAML config file into a dict.

    * auto-detected (``path is None``): ``./config.yaml`` is used only
      when present; absent -> ``{}`` (silent).
    * explicit ``--config PATH`` absent -> log error + ``sys.exit(1)``
      (user intent - fail fast).
    * malformed YAML / wrong top-level type -> log error + exit 1.
    * unknown keys -> warn + ignore (forward compatibility).
    * invalid known keys -> log error + exit 1.
    """
    # W5: each config load replaces the unknown-key warnings (they
    # reflect the most recent load_config call).
    _LLM_CONFIG_WARNINGS.clear()
    if path is None:
        if not os.path.isfile("config.yaml"):
            return {}
        path = "config.yaml"
    if not os.path.isfile(path):
        if explicit:
            log.error("Config file not found: %s", path)
            sys.exit(1)
        return {}
    try:
        import yaml
    except ImportError:
        if explicit:
            log.error("PyYAML is required to read %s "
                     "(pip install PyYAML)", path)
            sys.exit(1)
        log.warning("PyYAML not installed - ignoring config file %s",
                    path)
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        log.error("Malformed YAML in %s: %s", path, exc)
        sys.exit(1)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        log.error("Config file %s must be a YAML mapping", path)
        sys.exit(1)
    for key in data:
        if key not in _CONFIG_KNOWN_KEYS:
            log.warning("Unknown config key %r in %s - ignoring", key, path)

    def _fail(msg: str) -> None:
        log.error("Invalid config in %s: %s", path, msg)
        sys.exit(1)

    if "port" in data and (
            isinstance(data["port"], bool)
            or not isinstance(data["port"], int)):
        _fail("port must be an integer")
    if "poll_interval" in data:
        pi = data["poll_interval"]
        if (isinstance(pi, bool) or not isinstance(pi, (int, float))
                or pi <= 0):
            _fail("poll_interval must be a number > 0")
    if "llm_backend" in data and data["llm_backend"] not in _CONFIG_BACKENDS:
        _fail(f"llm_backend must be one of {', '.join(_CONFIG_BACKENDS)}")
    if ("default_view" in data
            and data["default_view"] not in _CONFIG_VIEWS):
        _fail(f"default_view must be one of {', '.join(_CONFIG_VIEWS)}")
    if "llms" in data:
        data["llms"] = _validate_llms(data["llms"], _fail,
                                      _config_upstream_names(data))
    # W23: the reverse direction (an upstream stealing a cycle error key
    # or the local system key), which _validate_llms cannot see.
    _check_upstream_names(data)
    for key in ("host", "llama_url", "vllm_url", "litellm_url"):
        if key in data and not isinstance(data[key], str):
            _fail(f"{key} must be a string")
    if "llama_enabled" in data and not isinstance(
            data["llama_enabled"], bool):
        _fail("llama_enabled must be true/false")
    if "litellm_token" in data and data["litellm_token"] is not None \
            and not isinstance(data["litellm_token"], str):
        _fail("litellm_token must be a string or null")
    if "litellm_rate_requests" in data:
        r = data["litellm_rate_requests"]
        if (isinstance(r, bool) or not isinstance(r, int)
                or not 1 <= r <= 50):
            _fail("litellm_rate_requests must be an integer in 1..50")
    if "upstreams" in data and not isinstance(data["upstreams"], list):
        _fail("upstreams must be a list of {name, url} entries")
    return data


def merge_upstreams(config_upstreams: list | None,
                    cli_upstreams: list[str] | None) -> list[dict[str, str]]:
    """Merge config + CLI upstream entries.

    Malformed entries (missing/empty ``name`` or ``url``) -> warn + skip;
    duplicate names within one source -> warn, last wins; a CLI entry
    overrides a config entry with the same name. Order: config order,
    then CLI-only names in CLI order.
    """
    def _clean(entries: list | None,
               source: str) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for e in entries or []:
            name = e.get("name") if isinstance(e, dict) else None
            url = e.get("url") if isinstance(e, dict) else None
            if (not isinstance(name, str) or not name
                    or not isinstance(url, str) or not url):
                log.warning("Skipping malformed upstream entry %r (%s)",
                            e, source)
                continue
            if name in out:
                log.warning("Duplicate upstream name %r (%s) - last wins",
                            name, source)
            out[name] = {"name": name, "url": url.rstrip("/")}
        return out

    cfg = _clean(config_upstreams, "config")
    cli: dict[str, dict[str, str]] = {}
    cli_order: list[str] = []
    for spec in cli_upstreams or []:
        if "=" not in spec:
            log.warning("Skipping malformed --upstream %r "
                       "(expected name=url)", spec)
            continue
        name, url = spec.split("=", 1)
        name, url = name.strip(), url.strip()
        if not name or not url:
            log.warning("Skipping malformed --upstream %r "
                       "(empty name or url)", spec)
            continue
        if name in cli:
            log.warning("Duplicate --upstream name %r - last wins", name)
        cli[name] = {"name": name, "url": url.rstrip("/")}
        if name not in cli_order:
            cli_order.append(name)

    merged = {**cfg, **cli}
    seen: list[str] = []
    for n in list(cfg.keys()) + cli_order:
        if n not in seen:
            seen.append(n)
    return [merged[n] for n in seen]


def resolve_settings(args: argparse.Namespace,
                    config: dict[str, Any]) -> dict[str, Any]:
    """Resolve CLI > config > built-in defaults into a settings dict.

    ``litellm_token`` additionally honors ``RD_LITELLM_TOKEN``: when the
    env var is set and non-empty it wins over both the CLI flag and
    the config value.
    """
    def pick(key: str, cli_value: Any) -> Any:
        return cli_value if cli_value is not None else config.get(
            key, _CONFIG_DEFAULTS[key])

    def pick_token(key: str, cli_value: Any) -> Any:
        env_token = os.environ.get("RD_LITELLM_TOKEN")
        return env_token if env_token else pick(key, cli_value)

    llama_enabled = config.get("llama_enabled", True)
    if args.no_llama:
        llama_enabled = False  # flag wins when present

    llms_cfg = config.get("llms")
    if llms_cfg is not None:
        clash = {k for k in _LLM_LEGACY_KEYS
                 if getattr(args, k, None) is not None}
        clash |= {k for k in _LLM_LEGACY_KEYS if k in config}
        if clash:
            log.error("llms: configured; drop the legacy LLM settings "
                      "(%s) or remove llms", ", ".join(sorted(clash)))
            sys.exit(1)
        targets = [LLMTarget(e["name"], e["backend"], e["url"], e["token"],
                             e.get("count_in_fleet_total", True),
                             e.get("max_sessions"))
                   for e in llms_cfg]
        primary_name = next((e["name"] for e in llms_cfg if e["primary"]),
                            None)
        if primary_name:
            # stable sort: the primary entry leads the list (its snapshot
            # becomes the legacy `llm` alias)
            targets.sort(key=lambda t: t.name != primary_name)
    else:
        backend = pick("llm_backend", args.llm_backend)
        url_map = {"llama": pick("llama_url", args.llama_url),
                   "vllm": pick("vllm_url", args.vllm_url),
                   "litellm": pick("litellm_url", args.litellm_url),
                   "strata": pick("strata_url", args.strata_url),
                   "saber": pick("saber_url", args.saber_url)}
        # W7b: the legacy token is a credential named for the litellm
        # backend — attach it to the implicit primary target only for
        # that backend (mirrors _validate_llms' per-entry policy); a
        # pinned strata/other backend must never receive it.
        targets = [LLMTarget("primary", backend, url_map.get(backend),
                             pick_token("litellm_token", args.litellm_token)
                             if backend == "litellm" else None)]

    return {
        "host": pick("host", args.host),
        "port": pick("port", args.port),
        "poll_interval": pick("poll_interval", args.poll_interval),
        "llama_url": pick("llama_url", args.llama_url),
        "vllm_url": pick("vllm_url", args.vllm_url),
        "litellm_url": pick("litellm_url", args.litellm_url),
        "litellm_token": pick_token("litellm_token", args.litellm_token),
        "litellm_rate_requests": pick("litellm_rate_requests", None),
        "strata_url": pick("strata_url", args.strata_url),
        "saber_url": pick("saber_url", args.saber_url),
        "llm_backend": pick("llm_backend", args.llm_backend),
        "default_view": pick("default_view", args.default_view),
        "llama_enabled": llama_enabled,
        "llm_targets": targets,
        "upstreams": merge_upstreams(config.get("upstreams"),
                                    args.upstream),
    }


# ---------------------------------------------------------------------------
# Swap usage + I/O rate (T6)
# ---------------------------------------------------------------------------

# Previous swap I/O counters (cumulative bytes) + monotonic ts, used to
# compute swap in/out rates from per-scrape deltas.
_swap_prev: dict[str, float] | None = None


def collect_swap_metrics() -> dict[str, Any] | None:
    """Collect swap usage and I/O rates. Never raises.

    Returns ``None`` only when the host has no swap (total == 0) — the
    sole platform guard; psutil's sin/sout counters are present on both
    Linux and macOS. ``in_kb_s`` / ``out_kb_s`` are per-scrape deltas of
    the cumulative sin/sout counters (omitted on the first scrape, when
    there is no previous reading) and clamped to >= 0 so a counter reset
    (swapon/off, reboot) never yields a negative rate.
    """
    global _swap_prev
    try:
        sw = psutil.swap_memory()
    except Exception:  # noqa: BLE001 – collector must never raise
        return None
    if not sw.total:
        return None
    out: dict[str, Any] = {
        "used_gb": round(sw.used / 2**30, 1),
        "total_gb": round(sw.total / 2**30, 1),
        "pct": round(sw.percent, 1),
    }
    now = time.monotonic()
    prev = _swap_prev
    if prev is not None:
        elapsed = now - prev["ts"]
        if elapsed > 0:
            out["in_kb_s"] = round(
                max(0.0, sw.sin - prev["sin"]) / elapsed / 1024.0, 1
            )
            out["out_kb_s"] = round(
                max(0.0, sw.sout - prev["sout"]) / elapsed / 1024.0, 1
            )
    _swap_prev = {"ts": now, "sin": sw.sin, "sout": sw.sout}
    return out


# ---------------------------------------------------------------------------
# Host health: PSI memory pressure + D-state processes (T7)
# ---------------------------------------------------------------------------

# Linux Pressure Stall Information file for memory. Absent on macOS and on
# Linux kernels without CONFIG_PSI — the metric is simply None there.
_PSI_MEMORY_PATH = "/proc/pressure/memory"


def _read_psi_mem_avg10(path: str = _PSI_MEMORY_PATH) -> float | None:
    """Parse the ``some avg10=`` value (percent) from a PSI pressure file.

    The file format is::

        some avg10=0.05 avg60=0.02 avg300=0.01 total=123456789
        full avg10=0.00 avg60=0.00 avg300=0.00 total=0

    Only the ``some`` line's avg10 is used (10 s window, any stall). Returns
    ``None`` when the file is missing (non-Linux host) or unparseable.
    """
    try:
        with open(path) as f:
            text = f.read()
    except OSError:  # no /proc (macOS), PSI disabled, or permission error
        return None
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] != "some":
            continue
        for tok in parts[1:]:
            if tok.startswith("avg10="):
                try:
                    return round(float(tok[len("avg10="):]), 2)
                except ValueError:
                    return None
    return None


def collect_host_health_metrics(
    psi_mem_path: str = _PSI_MEMORY_PATH,
) -> dict[str, Any]:
    """Collect host health: PSI memory pressure + D-state process count.

    Never raises. ``psi_mem_avg10`` is None on hosts without
    ``/proc/pressure/memory`` (macOS, kernels without CONFIG_PSI); the
    D-state count degrades to 0 if the process table cannot be read.
    ``psi_mem_path`` is injectable for tests.
    """
    try:
        d_state = sum(
            1
            for p in psutil.process_iter(["status"])
            if p.info.get("status") == psutil.STATUS_DISK_SLEEP
        )
    except Exception:  # noqa: BLE001 – collector must never raise
        d_state = 0
    return {
        "psi_mem_avg10": _read_psi_mem_avg10(psi_mem_path),
        "d_state_procs": d_state,
    }


# ---------------------------------------------------------------------------
# Metrics Collector Thread
# ---------------------------------------------------------------------------

def _url_host_is_local(url: str | None) -> bool:
    """True when a target URL points at this host (process-card gate)."""
    if not url:
        return False
    try:
        host = urllib.parse.urlparse(url).hostname or ""
    except ValueError:
        return False
    return (host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
            or host == platform.node() or host.endswith(".local"))


def _llm_entries_busy(entries: list[dict[str, Any]] | None) -> bool:
    """True when any non-down LLM entry shows activity (a busy tick).

    Backend-agnostic: a target is busy when it reports a running request
    count, a generating/reading engine state, or a processing slot. Used
    by the LLM thread's busy-latch so a short request / busy tick the
    slower main loop misses is not discarded.
    """
    for e in entries or []:
        if not isinstance(e, dict) or e.get("status") == "down":
            continue
        if (e.get("requests_processing") or 0) > 0:
            return True
        if e.get("state") in ("reading", "generating"):
            return True
        for s in e.get("slots") or []:
            if isinstance(s, dict) and s.get("is_processing"):
                return True
    return False


def _down_entry(target: LLMTarget,
                resolved_backend: str | None = None) -> dict[str, Any]:
    """The placeholder entry for a target that failed this cycle.

    One shape for every per-target failure path — a scrape returning
    ``None`` past the stale-hold, and a scrape that raises (W21) — so
    names stay stable in the UI instead of vanishing.

    ``backend`` is the backend the client ALREADY SEES, not the backend
    the config happens to name (W22). The client discards a target's
    whole trend buffer when its backend string changes
    (``templates/index.html``: ``if (t.backend !== null && t.backend
    !== backend) t.hist = freshHist();``), and for the implicit legacy
    target the configured value is ``auto`` while healthy entries carry
    the RESOLVED ``vllm``/``llama`` — emitting the configured value
    would blank that engine's chart and its fleet-chart line on every
    down→up transition. So: a PINNED target emits its own backend
    (config is authoritative for a pinned target — a stale map entry
    must not override it, W23); an ``auto`` target emits
    ``resolved_backend`` (what the last good scrape measured); a
    never-resolved ``auto`` target emits no ``backend`` key at all
    (absent == unknown, the standing wire rule).

    An absent backend means UNCHANGED to the client, not ``llama``
    (W23): ``updateSystemEntry`` resolves it against the backend the
    target already had. The old ``entry.backend || 'llama'`` default
    could NOT "only reset a buffer that holds nothing but down ticks",
    because ``sysState`` is module-level JS that outlives the process —
    restarting the dashboard during an outage handed a fabricated
    ``llama`` to a target the client still held as ``vllm``, and that
    target's chart and fleet line emptied.

    The card does NOT show this value while down: its ``status ===
    'down'`` branch blanks the backend label and hides every
    per-backend sub-line, so carrying a resolved backend forward can
    never render a stale badge.

    W2: the exclusion flag rides the placeholder too. No metric keys: a
    down placeholder never carries a measurement (absent == unknown).
    """
    backend = (target.backend if target.backend != "auto"
               else resolved_backend)
    entry: dict[str, Any] = {"name": target.name}
    if backend is not None:
        entry["backend"] = backend
    entry["status"] = "down"
    if not target.count_in_fleet_total:
        entry["count_in_fleet_total"] = False
    return entry


def _fleet_gpu_entry(gpu: dict[str, Any]) -> dict[str, Any]:
    """Slim per-GPU fleet projection (the fleet strip's GPU column only).

    W38 item 1: ``utilization_pct`` is what the cell RENDERS, and it used to be
    the only key shipped — but the strip resolves every entry's scope through
    ``gpuScope``/``gpuResolveIdentities`` (templates/index.html), which need
    ``pci_bus_id`` and ``name``. Without them every local entry is pinned to
    ``idx-${position}``, so a dropout renumbers the survivors: the cell showed
    one device twice, the device that actually went quiet appeared nowhere, the
    marker read "name not reported", and identity adoption was structurally
    impossible for ``local`` — the one box present in every deployment. Peers
    already forward both keys, so this makes ``local`` match rather than special.

    Keys the producer did not report are OMITTED rather than emitted as ``null``,
    the contract the peer entries follow (``documentation/api.md``: fields a tier
    cannot source are omitted, never fabricated).
    """
    entry: dict[str, Any] = {"utilization_pct": gpu.get("utilization_pct")}
    for key in ("pci_bus_id", "name"):
        if gpu.get(key) is not None:
            entry[key] = gpu[key]
    return entry


def _fleet_llm_entry(e: dict[str, Any]) -> dict[str, Any]:
    """Slim per-llm fleet projection (the fleet strip + chart only).

    W2: ``count_in_fleet_total`` is carried **only when false** — the
    wire contract is absent == counted (the JS reads ``!== false`` as
    counted, so version skew is safe in both directions).

    W6 contract extension: the projection also carries the two
    measurement keys the fleet strip consumes (``active_requests``,
    ``requests_waiting``). W11 contract extension: it also carries the
    saturation denominator (``total_slots``), so a PEER system's saber
    card gets the config-supplied ceiling too — without it the
    ``max_sessions`` override would only work on the host that scraped
    it.

    ``e.get(...)`` keeps the value semantics, but the key is ALWAYS
    present: an absent source value is emitted as a present key with
    ``None`` (unknown — the top-level ``llms[]`` instead omits the key
    entirely), and ``0`` is carried as ``0`` (a true zero, not
    unknown). Version skew stays safe: an older peer's entry lacks the
    keys, the JS treats missing and ``null`` alike (renders ``–`` and
    the sum skips it), so a system whose engines are all remote/proxied
    contributes a gap, not a zero.
    """
    entry = {"status": e.get("status"),
             "name": e.get("name"),
             "gen_tokens_per_s": e.get("gen_tokens_per_s"),
             "backend": e.get("backend"),
             "active_requests": e.get("active_requests"),
             "requests_waiting": e.get("requests_waiting"),
             "total_slots": e.get("total_slots")}
    if e.get("count_in_fleet_total") is False:
        entry["count_in_fleet_total"] = False
    return entry


class MetricsCollector(threading.Thread):
    """Background thread that polls system + GPU metrics and broadcasts each
    JSON snapshot to every subscriber, plus a cached last-snapshot for
    one-shot readers (``/api/metrics``).

    A per-client bounded buffer carries the fan-out; when one is full the
    *oldest* entry is dropped so a blocked/slow client cannot grow unbounded
    or starve the other clients or the producer.
    """

    def __init__(
        self,
        poll_interval: float = 1.0,
        llama_url: str = DEFAULT_LLAMA_URL,
        llama_enabled: bool = True,
        vllm_url: str = DEFAULT_VLLM_URL,
        llm_backend: str = "auto",
        litellm_url: str = DEFAULT_LITELLM_URL,
        litellm_token: str | None = None,
        litellm_rate_requests: int = 5,
        strata_url: str = DEFAULT_STRATA_URL,
        saber_url: str = DEFAULT_SABER_URL,
        llm_targets: list[LLMTarget] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.poll_interval = poll_interval
        self.llama_url = llama_url
        self.llama_enabled = llama_enabled
        self.vllm_url = vllm_url
        self.llm_backend = llm_backend
        self.litellm_url = litellm_url
        self.litellm_token = litellm_token
        self.litellm_rate_requests = litellm_rate_requests
        self.strata_url = strata_url
        self.saber_url = saber_url
        # Multi-LLM: ordered LLMTarget list; None = implicit single
        # "primary" target built from the legacy per-type attributes
        # above (rebuilt per tick, so __main__'s attribute writes and an
        # atomic llm_targets rebind both take effect on the next scrape).
        self.llm_targets = llm_targets
        # Broadcast hub: the last serialized snapshot + a monotonic
        # sequence, fanned out to every subscriber. Replaces the old
        # single-consumer queue.Queue — each snapshot is now broadcast
        # (not distributed to one consumer), a blocked/slow client cannot
        # starve the others or the producer, and /api/metrics reads the
        # cached snapshot without consuming it.
        self._hub = threading.Condition()
        self._last_payload: str | None = None
        self._sequence = 0
        self._subscribers: list[queue.Queue[str]] = []
        self.running = True
        # The LLM scrape runs on its own 1 s cadence, decoupled from
        # the main cycle (which includes GPU/health probes that can
        # make the cycle exceed the rate window). This keeps the
        # token-rate window ~poll_interval even when the main cycle
        # is slow.
        self._llm_latest: list[dict[str, Any]] | None = None
        # Busy-latch: the most recent BUSY LLM sample, retained so a slow
        # main loop does not discard a short request / busy tick it
        # missed. `_llm_busy_latch_id` increments per new busy sample;
        # `_llm_busy_latch_published_id` is the id the main loop last
        # published (so a busy sample is published once, not repeatedly).
        self._llm_busy_latch: list[dict[str, Any]] | None = None
        self._llm_busy_latch_id = 0
        self._llm_busy_latch_published_id = 0
        self._llm_ready = threading.Event()
        self._llm_stop = threading.Event()
        self._llm_thread = threading.Thread(target=self._llm_loop,
                                           daemon=True,
                                           name=f"rd-llm-{id(self):x}")
        # Scrape threads of this instance carry the same prefix so tests
        # can attribute HTTP calls to a specific collector (the module
        # global starts at import and outlives any single test).
        self._llm_thread_prefix = f"rd-llm-{id(self):x}"
        # Upstream dashboard aggregation: one fetch thread per upstream
        # (started from __main__ via start_upstreams; the collector is
        # already running by then). _upstream_latest is initialized here
        # because _collect() runs from import time, before start_upstreams.
        self._upstream_latest: dict[str, dict[str, Any] | None] = {}
        self._upstream_names: list[str] = []
        self._upstream_stop = threading.Event()
        self._upstream_threads: list[threading.Thread] = []
        # Names removed after N consecutive failures (T8): the fetch loop
        # stops hammering them; the UI keeps showing "down" via the
        # last-good/placeholder path.
        self._upstream_removed: set[str] = set()
        # Self-observability (T7): the wall-clock duration of the last main
        # collection cycle, and a per-target last-error map (keyed by each
        # LLM target's name, each upstream's name, and "main" for the main
        # metrics collection). A target with no recent error is absent.
        # `_last_error_log_ts` drives the log rate limiting (a persistently
        # failing target logs the exception once, then is suppressed for
        # `_error_cooldown_s` rather than flooding the log every cycle).
        self._last_cycle_duration: float | None = None
        self._last_errors: dict[str, str] = {}
        self._last_error_log_ts: dict[str, float] = {}
        # W23: the error STRING that was last LOGGED for each key. The
        # log shape turns on whether the error CHANGED, so a repeat (a
        # flap) stays suppressed while a different failure mode gets its
        # own traceback. Like the timestamp, it survives _clear_error.
        self._last_error_logged: dict[str, str] = {}
        # W23: the recovery line's own throttle clock (see _clear_error).
        self._last_recovery_log_ts: dict[str, float] = {}
        self._error_cooldown_s: float = 60.0
        # The backend each target last MEASURED, keyed by target name
        # (W22). A down placeholder carries this instead of the
        # configured backend, so the string the client sees does not
        # change across a down tick — see _down_entry.
        self._resolved_backends: dict[str, str] = {}

        # Seed psutil (first cpu_percent call returns 0.0 and must be discarded)
        psutil.cpu_percent()

    # -- public API ----------------------------------------------------------

    def get_latest(self, timeout: float | None = None) -> str | None:
        """Return the most recent metrics JSON string (non-destructive: reads
        the cached snapshot, does not consume it). Blocks up to *timeout*
        waiting for the first snapshot if none exists yet."""
        with self._hub:
            if self._last_payload is None and timeout is not None:
                self._hub.wait(timeout)
            return self._last_payload

    # -- internal ------------------------------------------------------------

    def publish(self, payload: str) -> None:
        """Publish one serialized snapshot to the hub (broadcast to every
        subscriber; the producer never blocks on a slow consumer)."""
        with self._hub:
            self._last_payload = payload
            self._sequence += 1
            self._hub.notify_all()
            subscribers = list(self._subscribers)
        for q in subscribers:
            # Per-client bounded buffer with drop-oldest: a blocked/slow
            # client cannot grow unbounded or starve the producer.
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass  # dropped for this slow client only

    def subscribe(self, maxsize: int = 30) -> queue.Queue[str]:
        """Return a per-client bounded queue that receives every future
        snapshot (and the current one immediately, if any — a mid-stream
        subscriber does not wait a cycle)."""
        q: queue.Queue[str] = queue.Queue(maxsize=maxsize)
        with self._hub:
            last = self._last_payload
            self._subscribers.append(q)
            # Seed under the lock (atomic with the append) so a concurrent
            # publish() cannot interleave and put a newer snapshot ahead of
            # the seeded (older) one — that would break frame ordering.
            if last is not None:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(last)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        """Detach a per-client buffer (e.g. when its SSE client leaves)."""
        with self._hub:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    # -- self-observability (T7) ------------------------------------------------

    def _record_error(self, key: str, error: str, *,
                     exc: Exception | None = None,
                     log_msg: str | None = None) -> None:
        """Record a per-target last error and log it, rate-limited.

        A persistently failing target would otherwise log an exception
        every cycle (the every-cycle ``log.exception`` flood). Instead:
        a failure whose error string DIFFERS from the last one logged
        for this key is a new failure mode and logs immediately, with
        the traceback; a repeat of the same string is suppressed for
        ``_error_cooldown_s``, and after the cooldown a single ``still
        failing`` warning is logged (at most once per cooldown). The
        error string is always recorded in ``_last_errors`` regardless
        of the log suppression, so ``/health`` always reflects the
        latest failure.

        W23: the shape is chosen by whether the ERROR CHANGED, not by
        whether the key has ever logged. It used to be chosen by
        ``last_log is not None``, and since W22 the timestamp survives
        ``_clear_error``, so a key logged a traceback exactly once for
        the life of the process: a ``ConnectionRefused`` followed a week
        later by ``ValueError: unclosed brace`` put the new string on
        /health with no traceback anywhere, and for a parser bug the
        traceback is the whole diagnosis. Keying on the string keeps a
        flap (which repeats the string) suppressed.
        """
        self._last_errors[key] = error
        now = time.monotonic()
        last_log = self._last_error_log_ts.get(key)
        logged = self._last_error_logged.get(key)
        if (logged == error and last_log is not None
                and (now - last_log) < self._error_cooldown_s):
            return  # the same failure, inside the cooldown (suppressed)
        self._last_error_log_ts[key] = now
        self._last_error_logged[key] = error
        msg = log_msg or f"Error: {key}"
        if logged is None:
            if exc is not None:
                log.exception(msg)
            else:
                log.warning(msg)
        elif logged != error:
            # A different failure mode on a key that has failed before:
            # the traceback is the diagnosis, and naming the previous
            # error makes the transition readable.
            if exc is not None:
                log.exception("%s — new failure mode (was: %s)",
                              msg, logged)
            else:
                log.warning("%s — new failure mode (was: %s)", msg, logged)
        else:
            log.warning("%s — still failing, suppressing for %.0fs",
                        msg, self._error_cooldown_s)

    def _clear_error(self, key: str, *, log_msg: str | None = None) -> None:
        """Clear a per-target last error (the target recovered). Log the
        recovery once if it was previously failing.

        W22 removes two hazards from this path:

        * It used to be an unlocked check-then-act (``if key in ...``
          then ``del``). Two threads clearing the same key could both
          pass the check and the loser raised ``KeyError`` — and the
          ``_upstream_loop`` call sits OUTSIDE its ``try``, so that one
          exception killed the peer fetch thread and froze that system at
          its last published sample until restart. ``pop`` with a
          sentinel default is atomic under the GIL and idempotent; the
          sentinel means an empty-string error still counts as "was
          failing".
        * The rate-limiter timestamp (``_last_error_log_ts``) now
          SURVIVES the clear. Popping it reset the 60 s suppression clock
          on every recovery, so a flapping target (an intermittently
          malformed ``/metrics``) logged a fresh ``log.exception``
          traceback per failure/recovery pair, up to 1 Hz. The throttle
          bounds how often a key may LOG, which is orthogonal to whether
          it is currently failing; ``_record_error`` still logs the first
          failure after a cooldown as ``still failing``.

        * W23 throttles the recovery line. ``_record_error`` was
          rate-limited and this was not, so a key flapping at poll rate
          logged ZERO failure lines and a ``recovered`` line at up to
          1 Hz indefinitely — a log that appears to recover continuously
          from invisible failures. It runs on its OWN clock
          (``_last_recovery_log_ts``), not ``_last_error_log_ts``: the
          failure and the recovery are different messages, and sharing
          one stamp would suppress the FIRST recovery after any logged
          failure (both the T7 and W22 T3 contracts are that a recovery
          is logged once).
        """
        missing = object()
        if self._last_errors.pop(key, missing) is not missing:
            now = time.monotonic()
            last_recovery = self._last_recovery_log_ts.get(key)
            if (last_recovery is not None
                    and (now - last_recovery) < self._error_cooldown_s):
                return  # a recovery was already logged in this cooldown
            self._last_recovery_log_ts[key] = now
            log.info("%s recovered", log_msg or key)

    def health(self) -> dict[str, Any]:
        """Self-observability snapshot for ``GET /health``: the last main
        cycle duration, the per-target last-error map, and a few sensible
        extras. A target with no recent error is absent from
        ``last_errors``."""
        return {
            "status": "ok" if not self._last_errors else "degraded",
            "poll_interval": self.poll_interval,
            "last_cycle_duration_s": self._last_cycle_duration,
            "last_errors": dict(self._last_errors),
            "upstream_removed": len(self._upstream_removed),
        }

    def _llm_loop(self) -> None:
        """LLM scrape on its own cadence (decoupled from the main
        cycle, which includes GPU/health probes). Keeps the token-rate
        window ~poll_interval even when the main cycle is slow.

        Multi-LLM: every configured target is scraped per tick.
        Several targets run concurrently so one slow target (llama
        worst case is three 2 s-timeout calls) cannot stretch the other
        targets' 0.5-15 s rate windows or the 15 s stale-holds."""
        while self.running:
            try:
                if self.llama_enabled:
                    targets = self._targets_snapshot()
                    if len(targets) <= 1:
                        self._llm_latest = (
                            [self._collect_guarded(targets[0])]
                            if targets else [])
                    else:
                        with ThreadPoolExecutor(
                                max_workers=len(targets),
                                thread_name_prefix=self._llm_thread_prefix,
                        ) as ex:
                            self._llm_latest = list(
                                ex.map(self._collect_guarded, targets))
                else:
                    self._llm_latest = None
                # W21: a cycle that completed without raising clears
                # the batch-level error. Nothing else ever clears that
                # key (_clear_error is only called with target,
                # upstream or "main" names), so without this a single
                # batch failure latches /health at "degraded" for the
                # life of the process.
                #
                # W22: the clear is UNCONDITIONAL. Reaching this line
                # already proves the batch cycle completed without
                # raising; a target that is down owns a separate key,
                # recorded and cleared by _collect_one on its own
                # schedule. Gating this on "no target failed" conflated
                # the two planes: one engine staying down skipped the
                # clear forever, and since nothing else refreshes the
                # "llm" entry, the operator kept reading the ORIGINAL
                # failure (e.g. RuntimeError("can't start new thread"))
                # as a live batch bug in exactly the dead-engine
                # profile that triggered it.
                #
                # W23: it also sits OUTSIDE the ``llama_enabled`` branch,
                # for the same reason one level up — the branch's own
                # success is the proof. Inside it, a scraping tier that
                # failed and then got disabled (``llama_enabled`` ever
                # flipping off after a batch failure) left the "llm"
                # entry latched with nothing left to clear it. Not
                # reachable today: nothing rebinds ``llama_enabled``
                # after startup.
                self._clear_error("llm", log_msg="LLM collection")
            except Exception as e:  # noqa: BLE001
                # Batch-level (not per-target) failure — something outside
                # _collect_one (the target snapshot, the executor). Kept as
                # the last resort so an unexpected failure is still caught
                # and cannot kill the loop; rate-limit the log so a
                # persistently failing LLM loop does not flood the log
                # every cycle (T7).
                self._record_error("llm", repr(e), exc=e,
                                  log_msg="Error collecting LLM metrics")
            # Busy-latch: retain the most recent BUSY sample so a slow
            # main loop does not discard a short request / busy tick it
            # missed (an idle sample does NOT clear the latch).
            if _llm_entries_busy(self._llm_latest):
                self._llm_busy_latch = list(self._llm_latest or [])
                self._llm_busy_latch_id += 1
            self._llm_ready.set()
            self._llm_stop.wait(self.poll_interval)

    def _collect_guarded(self, target: LLMTarget) -> dict[str, Any]:
        """Per-target containment (W21): a scrape that raises yields a down
        entry for THIS target only.

        Without it one sick engine takes the whole tier with it: ``ex.map``
        re-raises on consumption, so the batch assignment is skipped and
        every target keeps the previous sample (or, on the first cycle,
        has none) — and because the ``_llm_latest`` assignment lives inside
        the ``try``, a permanently dead endpoint keeps publishing its last
        good values. The root trigger is ``_parse_prometheus_labeled``
        raising on a malformed response, which the collectors call outside
        their fetch ``try``; parsing stays unwrapped by owner decision, so
        this is where the failure gets contained.

        Recorded under the target's own name (not the batch key ``"llm"``)
        so /health names the offending engine and the existing
        ``_clear_error(target.name)`` in ``_collect_one`` recovers it on the
        next good scrape. Logged rate-limited, like the batch handler.
        """
        try:
            return self._collect_one(target)
        except Exception as e:  # noqa: BLE001
            self._record_error(target.name, f"down (raised {e!r})", exc=e,
                               log_msg=f"LLM target {target.name} raised")
            return _down_entry(
                target, self._resolved_backends.get(target.name))

    def _targets_snapshot(self) -> list[LLMTarget]:
        """Current target list (rebuilt per tick so a mid-run rebind of
        ``llm_targets`` — or of the legacy attributes before any rebind —
        takes effect on the next scrape)."""
        targets = self.llm_targets
        if targets is None:
            url = {"llama": self.llama_url, "vllm": self.vllm_url,
                   "litellm": self.litellm_url,
                   "strata": self.strata_url,
                   "saber": self.saber_url}.get(self.llm_backend)
            # W7b: same scoping as build_settings — the legacy token
            # rides the implicit primary target only when the backend
            # is litellm; never forwarded to a pinned strata/other.
            targets = [LLMTarget("primary", self.llm_backend, url,
                                 self.litellm_token
                                 if self.llm_backend == "litellm" else None)]
        return list(targets)

    def _collect_one(self, target: LLMTarget) -> dict[str, Any]:
        """Scrape a single target into its snapshot entry.

        Failed scrape (None past the stale-hold) still yields an entry:
        ``{name, backend, status: "down"}`` — names stay stable in the UI
        instead of vanishing. The chart does NOT gap-tick over it: the
        card freezes its buffers on a ``down`` entry (index.html
        ``continue``s on ``entry.status === 'down'``), so the trend line
        holds its last value for the whole outage and rejoins as if
        continuous. Gap ticks (labels advance, values null) happen only
        when the whole SYSTEM is down, i.e. no payload at all.
        """
        if target.backend == "auto":
            data = self._collect_llm(state_key=target.name)
        elif target.backend == "llama":
            data = llm.collect_llama_metrics(target.url,
                                         state_key=target.name)
            if data is not None:
                data["backend"] = "llama"
        elif target.backend == "vllm":
            data = llm.collect_vllm_metrics(target.url, state_key=target.name)
            if data is not None:
                data["backend"] = "vllm"
        elif target.backend == "litellm":
            data = llm.collect_litellm_metrics(target.url, target.token,
                                           state_key=target.name,
                                           rate_requests=self
                                           .litellm_rate_requests)
            if data is not None:
                data["backend"] = "litellm"
        elif target.backend == "strata":
            data = llm.collect_strata_metrics(target.url, target.token,
                                          state_key=target.name)
            if data is not None:
                data["backend"] = "strata"
        elif target.backend == "saber":
            data = llm.collect_saber_metrics(target.url,
                                          state_key=target.name)
            if data is not None:
                data["backend"] = "saber"
        else:
            data = None
        if data is None:
            # Per-target failure (the scrape returned None past the
            # stale-hold): record it in the per-target last-error map and log
            # it rate-limited so a persistently-down target does not flood
            # the log every cycle (T7).
            self._record_error(target.name, "down (scrape returned None)",
                              log_msg=f"LLM target {target.name} down")
            return _down_entry(
                target, self._resolved_backends.get(target.name))
        # Success: clear any prior last error for this target (recovery is
        # logged once by _clear_error) (T7).
        self._clear_error(target.name,
                          log_msg=f"LLM target {target.name}")
        # W22: remember the RESOLVED backend (on the auto path this is the
        # probe winner, not the configured "auto") so the next down
        # placeholder can carry it instead of changing the string the
        # client sees.
        if data.get("backend"):
            self._resolved_backends[target.name] = data["backend"]
        # llama process-card attribution: the local biggest-RSS
        # llama-server can only be tied to a llama target when the URL is
        # local AND that target is the dashboard's only llama server
        # (behavior change vs. the single-backend builds; see README).
        if data.get("backend") == "llama":
            url = (target.url if target.backend == "llama"
                   else self.llama_url)
            llama_count = sum(1 for t in self._targets_snapshot()
                              if t.backend == "llama")
            if target.backend == "auto":
                llama_count += 1  # the auto winner is a llama server too
            if llama_count > 1 or not _url_host_is_local(url):
                data.pop("process", None)
        data["name"] = target.name
        # W2: emit the wire key ONLY when false (absent == counted, so
        # version skew is safe in both directions; the slim local
        # projection's exact-key-set contract relies on this).
        if not target.count_in_fleet_total:
            data["count_in_fleet_total"] = False
        # W11: the config-supplied concurrency ceiling rides the existing
        # total_slots key (no new payload key). max_sessions is an
        # OVERRIDE, not a fallback: when set, it wins over whatever the
        # engine reports (e.g. strata's live.parallel), because the
        # operator wrote a number deliberately — a measured value that
        # contradicts it should be visible, not silently preferred.
        # Applies to any backend; its reason to exist is saber (no
        # session-cap metric exported) and vLLM (ceiling unparsed). A
        # down placeholder returns before this line, so it never carries
        # total_slots; absent means unknown (engine and config both
        # silent -> key omitted).
        if target.max_sessions is not None:
            data["total_slots"] = target.max_sessions
        # W6: the fleet concurrency gauge. Gate on the CONCRETE backend
        # (data["backend"]): on the auto path target.backend is the
        # literal "auto" and gating on it would silently drop every
        # auto-resolved engine from the total.
        #
        # Semantics that are load-bearing: emit `0` when the engine
        # reports 0 — absent means UNKNOWN, never "zero". This
        # deliberately diverges from W2's emit-only-when-false rule:
        # that rule is right for a policy flag (absent == default) and
        # wrong for a measurement (absent == unknown). Omitted for
        # litellm (see _ACTIVE_GAUGE_BACKENDS), for any backend not in
        # the tuple, and when the source key is missing. round():
        # requests_processing is round(x, 1); a concurrency count must
        # be an int, rounded to nearest (not truncated).
        if (data.get("backend") in _ACTIVE_GAUGE_BACKENDS
                and data.get("requests_processing") is not None):
            data["active_requests"] = round(data["requests_processing"])
        return data

    def stop(self, timeout: float = 2.0) -> None:
        """Shut all loops down promptly (the LLM thread and the upstream
        fetch threads otherwise sleep out their whole poll interval before
        noticing ``running`` flipped) — used by tests and shutdown paths.
        Sets ``_upstream_stop`` (wakes the ``_upstream_stop.wait()`` in
        ``_upstream_loop``) and joins the upstream threads, so shutdown is
        prompt and clean rather than leaving daemon fetch threads running
        (T8)."""
        self.running = False
        self._llm_stop.set()
        self._upstream_stop.set()
        if self._llm_thread.is_alive():
            self._llm_thread.join(timeout=timeout)
        for t in self._upstream_threads:
            if t.is_alive():
                t.join(timeout=timeout)

    def start_upstreams(self, entries: list[dict[str, str]]) -> None:
        """Spawn one daemon fetch thread per configured upstream (a no-op
        for an empty list; names already started are skipped). Called
        from __main__ after config resolution; the collector is already
        running."""
        for entry in entries:
            name, url = entry["name"], entry["url"]
            if name in self._upstream_names:
                continue
            t = threading.Thread(target=self._upstream_loop,
                                args=(name, url), daemon=True)
            self._upstream_threads.append(t)
            self._upstream_names.append(name)
            t.start()

    def _upstream_loop(self, name: str, url: str) -> None:
        """Fetch one upstream's /api/metrics on the main poll cadence.
        No ready-wait: upstreams may be slow to come up; the UI shows
        "down" until the first fetch lands. A failing upstream (a
        ``None`` return — the 15 s stale-hold expired) backs off
        exponentially (double per failure, capped at
        ``_UPSTREAM_BACKOFF_CAP_S``) so a dead peer is not hammered every
        cycle; a success (an ``up`` or ``stale`` entry) resets to the poll
        cadence. After ``_UPSTREAM_REMOVAL_AFTER_FAILURES`` consecutive
        failures the upstream is "removed": it is marked in
        ``_upstream_removed`` (the UI keeps showing "down" via the
        last-good/placeholder path) and the loop demotes to a slow
        dormant probe every ``_UPSTREAM_DORMANT_PROBE_S`` instead of
        exiting. A successful dormant probe re-adds the upstream and
        restores the poll cadence, so a peer that returns after a long
        outage recovers without a process restart (T8)."""
        backoff = self.poll_interval
        failures = 0
        while self.running:
            upstream_exc: Exception | None = None
            try:
                out = llm.collect_upstream_metrics(url, name)
            except Exception as e:  # noqa: BLE001
                upstream_exc = e
                out = None
            # Always store the result (a None marks the upstream "down").
            self._upstream_latest[name] = out
            if out is None:
                # A failure (exception or down): record the most specific
                # error and log it rate-limited so a persistently failing
                # upstream does not flood the log every cycle (T7).
                if upstream_exc is not None:
                    self._record_error(name, repr(upstream_exc),
                                      exc=upstream_exc,
                                      log_msg=f"Error collecting upstream {name}")
                else:
                    self._record_error(name, "down (fetch returned None)",
                                      log_msg=f"Upstream {name} down")
                failures += 1
                if failures >= _UPSTREAM_REMOVAL_AFTER_FAILURES:
                    if name not in self._upstream_removed:
                        log.warning("Upstream %s removed after %d "
                                   "consecutive failures - probing every "
                                   "%.0fs", name, failures,
                                   _UPSTREAM_DORMANT_PROBE_S)
                        self._upstream_removed.add(name)
                    backoff = _UPSTREAM_DORMANT_PROBE_S
                else:
                    backoff = min(backoff * 2, _UPSTREAM_BACKOFF_CAP_S)
            else:
                # Success: clear any prior last error for this upstream
                # (recovery is logged once by _clear_error) (T7). If the
                # upstream had been removed (dormant), a successful probe
                # re-adds it at the normal cadence.
                if name in self._upstream_removed:
                    log.info("Upstream %s recovered after removal - "
                             "re-added", name)
                    self._upstream_removed.discard(name)
                self._clear_error(name, log_msg=f"Upstream {name}")
                failures = 0
                backoff = self.poll_interval
            self._upstream_stop.wait(backoff)

    def _collect_llm(self, state_key: str = "primary") -> dict[str, Any] | None:
        """Auto-mode LLM backend selection over the legacy per-type URLs
        (re-evaluated every cycle; used for the implicit "auto" target).

        auto semantics: try vLLM first, then the LiteLLM proxy, then
        Strata, then Saber, fall through to llama.cpp. The per-collector 15 s stale-hold IS the
        hysteresis: a <15 s blip keeps the current backend flagged
        stale; a real outage falls through to the next backend, and
        recovery flips back on the next cycle. A pinned backend skips
        the other branches entirely.
        """
        if not self.llama_enabled:
            return None
        if self.llm_backend in ("auto", "vllm"):
            data = llm.collect_vllm_metrics(self.vllm_url, state_key=state_key)
            if data is not None:
                data["backend"] = "vllm"
                # Warn once: vLLM is silently preferred in auto mode. We
                # do not probe the llama server here (keeps the cycle cheap),
                # so this fires the first time vLLM is active in auto mode
                # even if llama is down - the accepted approximation.
                if self.llm_backend == "auto" and not llm._llm_tie_warned:
                    llm._llm_tie_warned = True
                    log.warning(
                        "LLM auto mode: using vLLM at %s. If llama.cpp is "
                        "also reachable and you want it instead, pin "
                        "--llm-backend llama (logged once).",
                        self.vllm_url)
                return data
        if self.llm_backend in ("auto", "litellm"):
            data = llm.collect_litellm_metrics(self.litellm_url,
                                           self.litellm_token,
                                           state_key=state_key,
                                           rate_requests=self
                                           .litellm_rate_requests)
            if data is not None:
                data["backend"] = "litellm"
                if self.llm_backend == "auto" and not llm._litellm_tie_warned:
                    llm._litellm_tie_warned = True
                    log.warning(
                        "LLM auto mode: using LiteLLM proxy at %s. If "
                        "llama.cpp is also reachable and you want it "
                        "instead, pin --llm-backend llama (logged once).",
                        self.litellm_url)
                return data
        if self.llm_backend in ("auto", "strata"):
            data = llm.collect_strata_metrics(self.strata_url,
                                          state_key=state_key)
            if data is not None:
                data["backend"] = "strata"
                if self.llm_backend == "auto" and not llm._strata_tie_warned:
                    llm._strata_tie_warned = True
                    log.warning(
                        "LLM auto mode: using Strata at %s. If llama.cpp "
                        "is also reachable and you want it instead, pin "
                        "--llm-backend llama (logged once).",
                        self.strata_url)
                return data
        if self.llm_backend in ("auto", "saber"):
            data = llm.collect_saber_metrics(self.saber_url,
                                          state_key=state_key)
            if data is not None:
                data["backend"] = "saber"
                if self.llm_backend == "auto" and not llm._saber_tie_warned:
                    llm._saber_tie_warned = True
                    log.warning(
                        "LLM auto mode: using Saber at %s. If llama.cpp "
                        "is also reachable and you want it instead, pin "
                        "--llm-backend llama (logged once).",
                        self.saber_url)
                return data
        if self.llm_backend in ("auto", "llama"):
            data = llm.collect_llama_metrics(self.llama_url,
                                         state_key=state_key)
            if data is not None:
                data["backend"] = "llama"
                return data
        return None

    def _collect(self) -> dict[str, Any]:
        """Snapshot all metrics once (non-blocking)."""
        cpu_overall = psutil.cpu_percent(percpu=False)
        cpu_per_core = psutil.cpu_percent(percpu=True)

        vm = psutil.virtual_memory()

        metrics = {
            "timestamp": time.time(),
            "cpu": round(cpu_overall, 1),
            "cpu_per_core": [round(c, 1) for c in cpu_per_core],
            "memory": {
                "percent": round(vm.percent, 1),
                "total_gb": round(vm.total / (1024**3), 1),
                "used_gb": round(vm.used / (1024**3), 1),
                "available_gb": round(vm.available / (1024**3), 1),
            },
            "gpus": collect_gpu_metrics(),
            "swap": collect_swap_metrics(),
            "host_health": collect_host_health_metrics(),
            # Stable signal for the frontend: the LLM section is on by
            # default; --no-llama skips scraping entirely and hides the card.
            "llm_enabled": self.llama_enabled,
        }
        # Multi-LLM: ordered entries, one per configured target (down
        # placeholders included). The legacy `llm` key is the PRIMARY
        # (first) target's entry — None when it is unreachable, exactly
        # the old single-backend contract. It is NOT an aggregate across
        # targets: fleet consumers sum `llms`.
        entries = ((self._llm_latest or []) if self.llama_enabled else [])
        # Busy-latch: if the current sample is idle but a newer busy
        # sample was latched (a busy tick the slow main loop missed),
        # publish the latched busy sample so the busy state is not lost.
        # If the current sample is itself busy, it is published directly
        # and the (redundant) latch watermark is advanced so the latched
        # sample is not re-published after the current goes idle.
        if self.llama_enabled and self._llm_busy_latch is not None:
            if _llm_entries_busy(entries):
                self._llm_busy_latch_published_id = self._llm_busy_latch_id
            elif self._llm_busy_latch_id > self._llm_busy_latch_published_id:
                entries = self._llm_busy_latch
                self._llm_busy_latch_published_id = self._llm_busy_latch_id
        metrics["llms"] = entries
        primary = entries[0] if entries else None
        metrics["llm"] = (primary
                          if primary is not None
                          and primary.get("status") != "down"
                          else None)
        # Multi-system consolidation: the local system first, then one
        # entry per configured upstream. `list()` snapshot: start_upstreams
        # may still be appending.
        #
        # The local system's data is already in the top-level keys, so its
        # systems[].metrics is a SLIM fleet projection (cpu, memory, gpu
        # utilization + gpu identity, llm gen) — just what the fleet strip
        # needs, and W38 item 1 is what "needs" turned out to include: the
        # strip's per-card scope IS the gpu identity, so identity is part of
        # this projection or the strip is still positional for `local`. The
        # local detail tab reads the top-level payload (templates/index.html),
        # so the redundant full re-embedding is gone. Built before
        # metrics["systems"] is assigned, so it can never self-nest `systems`.
        local_projection = {
            "cpu": metrics["cpu"],
            "memory": metrics["memory"],
            "gpus": [_fleet_gpu_entry(g)
                     for g in metrics.get("gpus", [])],
            "llms": [_fleet_llm_entry(e)
                    for e in metrics.get("llms", [])],
        }
        systems = [{"name": "local", "status": "up",
                   "metrics": local_projection}]
        for name in list(self._upstream_names):
            entry = self._upstream_latest.get(name)
            systems.append(entry if entry is not None else
                           {"name": name, "status": "down",
                            "metrics": None})
        metrics["systems"] = systems
        return metrics

    def run(self) -> None:
        self._llm_thread.start()
        # Wait for the first LLM cycle so the first snapshot is
        # complete (matches the previous inline behavior); capped so a
        # hanging probe cannot stall startup forever.
        self._llm_ready.wait(timeout=10)
        # Fixed-rate scheduling: cycle k is due at epoch + k * interval,
        # independent of how long the previous _collect() took (the old
        # sleep-after-collect made period = interval + collect cost).
        next_ts = time.monotonic()
        while self.running:
            slot_start = next_ts
            cycle_start = time.monotonic()
            metrics: dict[str, Any] | None = None
            try:
                metrics = self._collect()
            except Exception as e:  # noqa: BLE001
                # Rate-limit the log so a persistently failing main
                # collection does not flood the log every cycle (T7).
                self._record_error("main", repr(e), exc=e,
                                  log_msg="Error collecting metrics")
            t_end = time.monotonic()
            collect_s = t_end - cycle_start
            # Record the wall-clock duration of the last main collection
            # cycle for /health (T7).
            self._last_cycle_duration = collect_s
            # On success, clear any prior "main" last error (recovery is
            # logged once by _clear_error) (T7).
            if metrics is not None:
                self._clear_error("main", log_msg="main metrics collection")
            # Advance the schedule from the fixed epoch, not from now.
            next_ts += self.poll_interval
            # A cycle that overruns the next slot does not burst-
            # catch-up: missed slots are skipped and the next cycle
            # starts at the next due slot.
            skipped = 0
            while next_ts < t_end:
                next_ts += self.poll_interval
                skipped += 1
            if skipped:
                log.warning(
                    "cycle overran the schedule by %.2fs; skipping %d "
                    "slot(s) (no burst catch-up)",
                    t_end - (slot_start + self.poll_interval), skipped)
            # Per-cycle duration + drift vs schedule: one DEBUG line per
            # cycle (no flood at the default INFO level); a cycle that
            # finishes well past its slot is surfaced at INFO.
            drift = t_end - (slot_start + self.poll_interval)
            log.debug("cycle: collect=%.2fs drift=%+.2fs",
                      collect_s, drift)
            if drift > max(0.1, self.poll_interval * 0.25):
                log.info("cycle late: collect=%.2fs, %.2fs past its "
                         "slot", collect_s, drift)
            if metrics is not None:
                self.publish(json.dumps(metrics))
            time.sleep(max(0.0, next_ts - time.monotonic()))


# ---------------------------------------------------------------------------
# Flask Application
# ---------------------------------------------------------------------------

app = Flask(__name__)
# Created (NOT started) at module level; started by apply_settings() so
# the collector runs on the resolved settings, not built-in defaults.
collector = MetricsCollector(poll_interval=1.0)
# True once the settings have been applied (by main() for a direct serve,
# or by the lazy before_request hook for a WSGI/import-based serve).
# Prevents re-resolving/re-applying the settings on every request, and
# keeps the collector from starting at import time (which would do real
# scrape work during tests / before the app is actually served).
_settings_applied = False


# Initial system tab shown on page load ("local" | "fleet"); set from
# settings in apply_settings() before the server starts.
_default_view = "local"


@app.route("/")
def index() -> str:
    """Serve the dashboard HTML page."""
    return render_template("index.html", hostname=platform.node(),
                           default_view=_default_view)


@app.route("/events")
def events() -> Response:
    """SSE endpoint – streams JSON metrics to connected clients. Each client
    gets its own per-client buffer (broadcast), so a blocked client cannot
    starve the others or /api/metrics."""
    def generate() -> Generator[str, None, None]:
        q = collector.subscribe()
        try:
            while True:
                try:
                    data = q.get(timeout=5.0)
                except queue.Empty:
                    # Keepalive comment – prevents proxy / browser timeout
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {data}\n\n"
        finally:
            collector.unsubscribe(q)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@app.route("/api/metrics")
def api_metrics() -> Response:
    """One-shot JSON endpoint (useful for testing / non-SSE clients)."""
    data = collector.get_latest(timeout=2.0)
    if data is None:
        return Response(
            json.dumps({"error": "no data yet"}),
            status=503,
            mimetype="application/json",
        )
    return Response(data, mimetype="application/json")


@app.route("/health")
def health() -> Response:
    """Self-observability endpoint (T7): the last main cycle duration, the
    per-target last-error map (a target with no recent error is absent),
    and a few sensible extras. Read-only; does not consume or mutate the
    metrics snapshot."""
    payload = collector.health()
    # W5: unknown llms: config keys are surfaced additively. They are
    # NOT scrape failures — they must not flip status to "degraded" —
    # and the key is absent when clean (a clean config's payload stays
    # byte-identical; it is not an always-present empty list).
    if _LLM_CONFIG_WARNINGS:
        payload["config_warnings"] = list(_LLM_CONFIG_WARNINGS)
    return Response(json.dumps(payload),
                    mimetype="application/json")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (shared by main() and the WSGI entry
    point so the no-CLI namespace matches the real defaults)."""
    parser = argparse.ArgumentParser(description="Resource & GPU Utilization Dashboard")
    parser.add_argument("--config", default=None,
                        help="YAML config file (default: ./config.yaml when "
                             "present). CLI arguments override config values, "
                             "which override built-in defaults.")
    parser.add_argument("--host", default=None, help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Port number (default: 5000)")
    parser.add_argument("--poll-interval", type=float, default=None,
                        help="Poll interval in seconds (default: 1.0)")
    parser.add_argument("--llama-url", default=None,
                        help="Base URL of llama.cpp llama-server "
                             "(expects /metrics enabled via --metrics). "
                             "The default http://127.0.0.1:5001 works when the dashboard and "
                             "llama-server run on the same host; pass a remote URL otherwise, "
                             "e.g. http://<llama-host>:5001")
    parser.add_argument("--vllm-url", default=None,
                        help="Base URL of a vLLM server (expects /metrics). "
                             "The default http://127.0.0.1:5001 works when the dashboard and "
                             "vLLM run on the same host; pass a remote URL otherwise, "
                             "e.g. http://<vllm-host>:8000")
    parser.add_argument("--litellm-url", default=None,
                        help="Base URL of a LiteLLM proxy (expects /metrics with the "
                             "prometheus callback enabled). "
                             "The default http://127.0.0.1:4000 works when the dashboard and "
                             "the proxy run on the same host; pass a remote URL otherwise, "
                             "e.g. http://<litellm-host>:4000")
    parser.add_argument("--litellm-token", default=None,
                        help="Bearer token for the LiteLLM /metrics endpoint "
                             "(only needed when require_auth_for_metrics_endpoint is set)")
    parser.add_argument("--strata-url", default=None,
                        help="Base URL of a Strata inference engine "
                             "(expects its JSON /metrics endpoint). "
                             "The default http://127.0.0.1:8080 works when the dashboard and "
                             "Strata run on the same host; pass a remote URL otherwise, "
                             "e.g. http://<strata-host>:8080")
    parser.add_argument("--saber-url", default=None,
                        help="Base URL of a Saber inference engine "
                             "(expects a Prometheus text-format /metrics with the "
                             "`saber:` metric prefix). The default "
                             "http://127.0.0.1:8080 collides with Strata's "
                             "default, so pin --llm-backend when both run on "
                             "one host; pass a remote URL otherwise, e.g. "
                             "http://<saber-host>:8080")
    parser.add_argument("--llm-backend", default=None,
                        choices=["auto", "llama", "vllm", "litellm",
                                 "strata", "saber"],
                        help="LLM backend selection (default: auto). "
                             "auto tries vLLM first, then the LiteLLM proxy, "
                             "then Strata, then Saber, then llama.cpp; pin to "
                             "'llama', 'vllm', 'litellm', 'strata' or 'saber' "
                             "to skip the others.")
    parser.add_argument("--default-view", default=None,
                        choices=["local", "fleet"],
                        help="System tab shown on page load (default: local). "
                             "'fleet' opens the multi-system summary view.")
    parser.add_argument("--no-llama", action="store_true",
                        help="disable the LLM section (enabled by default)")
    parser.add_argument("--upstream", action="append", default=[],
                        metavar="NAME=URL",
                        help="Upstream dashboard to consolidate (repeatable; also "
                             "available as config.yaml `upstreams`). Each upstream "
                             "runs this same app, e.g. NAME=http://host:5000")
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args (defaults to sys.argv[1:]). Passing [] yields the
    no-CLI namespace (all defaults) used by the WSGI entry point."""
    return _build_parser().parse_args(argv)


def apply_settings(settings: dict[str, Any]) -> None:
    """Apply every resolved setting to the module-level collector and start
    it. This is the single place settings are applied, so the collector
    runs on the resolved settings regardless of how the app is served
    (direct `python app.py` or WSGI/import-based). Idempotent: a second
    call re-applies the settings (a no-op) but does not re-start the
    already-running collector."""
    global _default_view, _settings_applied
    collector.poll_interval = settings["poll_interval"]
    collector.llama_url = settings["llama_url"]
    collector.llama_enabled = settings["llama_enabled"]
    collector.vllm_url = settings["vllm_url"]
    collector.litellm_url = settings["litellm_url"]
    collector.litellm_token = settings["litellm_token"]
    collector.litellm_rate_requests = settings.get("litellm_rate_requests", 5)
    collector.strata_url = settings["strata_url"]
    collector.saber_url = settings["saber_url"]
    collector.llm_backend = settings["llm_backend"]
    # Multi-LLM: atomic rebind of the target list (single attribute
    # assignment; the scrape loop snapshots it per tick). The legacy
    # attributes above stay meaningful for the implicit auto target.
    collector.llm_targets = settings["llm_targets"]
    collector.start_upstreams(settings["upstreams"])
    _default_view = settings["default_view"]  # module scope; read by index()
    # Guard against double-start: MetricsCollector is a threading.Thread,
    # whose start() raises RuntimeError if already started (e.g. apply_
    # settings called twice). A second call is a no-op.
    try:
        collector.start()
    except RuntimeError:
        pass
    _settings_applied = True


def _ensure_bootstrap() -> None:
    """Lazy bootstrap for a WSGI/import-based serve: on the first request,
    if the settings have not yet been applied (i.e. the app was imported by
    a WSGI server rather than run via main()), resolve the settings from the
    config (no CLI) and apply them (starting the collector on the resolved
    settings). Subsequent calls are a no-op. This keeps the collector from
    starting at import time (which would do real scrape work during tests /
    before the app is actually served)."""
    if _settings_applied:
        return
    config = load_config(None)
    args = _parse_args([])
    settings = resolve_settings(args, config)
    apply_settings(settings)


@app.before_request
def _lazy_bootstrap() -> None:
    _ensure_bootstrap()


def main() -> None:
    """Explicit bootstrap for a direct serve (`python app.py`): resolve the
    settings (CLI > config > defaults), apply them (starting the collector
    on the resolved settings), and run the dev server."""
    args = _parse_args()
    config = load_config(args.config, explicit=args.config is not None)
    settings = resolve_settings(args, config)
    apply_settings(settings)
    llm_status = "disabled" if not settings["llama_enabled"] else (
        "targets=" + ", ".join(
            f"{t.name}:{t.backend}" + (f"@{t.url}" if t.url else "")
            for t in settings["llm_targets"]))
    up_status = (f", upstreams={', '.join(u['name'] for u in settings['upstreams'])}"
                if settings["upstreams"] else "")
    log.info("Starting Resource Dashboard on http://%s:%d (LLM: %s%s)",
             settings["host"], settings["port"], llm_status, up_status)
    # waitress is a production WSGI server (a thread per connection), so a
    # client holding the long-lived SSE /events stream does not block other
    # requests (incl. /api/metrics from an aggregating dashboard).
    from waitress import serve
    serve(app, host=settings["host"], port=settings["port"], threads=20)


def _bootstrap_wsgi() -> Flask:
    """Eager WSGI/import-based bootstrap (optional): resolve the settings
    from the config (no CLI) and apply them (starting the collector on the
    resolved settings). NOT called at import time (see the lazy
    before_request hook above); kept for an eager bootstrap if desired."""
    config = load_config(None)
    args = _parse_args([])
    settings = resolve_settings(args, config)
    apply_settings(settings)
    return app


# WSGI entry point (e.g. `waitress-serve app:wsgi`, T10). `wsgi` is the Flask
# app (a WSGI callable); the settings are applied lazily on the first request
# (via the before_request hook) so the collector does not start at import time.
# When run directly (`python app.py`), `main()` applies the settings explicitly
# before `app.run(...)` and the before_request hook is a no-op.
wsgi = app


if __name__ == "__main__":
    main()
