"""Unit tests for the resource dashboard metrics collectors.

Run:
    pytest tests/ -v
"""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil
import pytest
import collectors.gpu as gpu_mod
import collectors.llm as llm


# ---------------------------------------------------------------------------
# GPU CLI parser tests
# ---------------------------------------------------------------------------

def _fake_nvidia_smi(output: str) -> None:
    """Side-effect to make subprocess.run return *output*."""
    mock = MagicMock()
    mock.stdout = output
    raise SystemExit(mock)  # never reached – used as patch return_value


@pytest.fixture(autouse=True)
def no_real_nvidia():
    """Ensure real nvidia-smi / pynvml are never called during tests."""
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(stdout="")  # default: no GPUs
        yield mock_run


def test_gpu_cli_parses_single_gpu(no_real_nvidia):
    from collectors.gpu import _gpu_cli

    no_real_nvidia.return_value = MagicMock(
        stdout="85, 4096, 8192, 72, 1410, Active, Not Active, 0000:01:00.0, NVIDIA A100-SXM4-80GB, 0x1EB810DE, 42.5, 400.00\n",
    )
    result = _gpu_cli()

    assert len(result) == 1
    gpu = result[0]
    assert gpu["index"] == 0
    assert gpu["utilization_pct"] == 85
    assert gpu["memory_used_gb"] == 4.0
    assert gpu["memory_total_gb"] == 8.0
    assert gpu["memory_pct"] == pytest.approx(50.0)
    assert gpu["temperature_c"] == 72
    assert gpu["graphics_clock_mhz"] == 1410
    assert gpu["throttle"]["hw_thermal_slowdown"] is True
    assert gpu["throttle"]["sw_thermal_slowdown"] is False
    assert gpu["name"] == "NVIDIA A100-SXM4-80GB"
    assert gpu["pci_bus_id"] == "0000:01:00.0"
    # lspci not available in test → falls back to raw hex from device_id
    assert gpu["board_vendor"] is not None
    assert gpu["power_w"] == 42.5
    assert gpu["power_limit_w"] == 400.0


def test_gpu_cli_parses_multiple_gpus(no_real_nvidia):
    from collectors.gpu import _gpu_cli

    no_real_nvidia.return_value = MagicMock(
        stdout=(
            "30, 2048, 8192, 55, 1200, Not Active, Not Active, 0000:01:00.0, NVIDIA A100-SXM4-80GB, 0x1EB810DE, 120.3, 400.00\n"
            "92, 7000, 8192, 88, 1650, Active, Active, 0000:02:00.0, GeForce RTX 4090, 0x268410DE, [Not Supported], [Not Supported]\n"
        ),
    )
    result = _gpu_cli()

    assert len(result) == 2
    assert result[0]["utilization_pct"] == 30
    assert result[0]["name"] == "NVIDIA A100-SXM4-80GB"
    assert result[0]["pci_bus_id"] == "0000:01:00.0"
    assert result[1]["throttle"]["hw_thermal_slowdown"] is True
    assert result[1]["throttle"]["sw_thermal_slowdown"] is True
    assert result[1]["name"] == "GeForce RTX 4090"
    assert result[1]["pci_bus_id"] == "0000:02:00.0"
    assert result[1]["board_vendor"] is not None
    assert result[0]["power_w"] == 120.3
    assert result[0]["power_limit_w"] == 400.0
    # "[Not Supported]" power columns → keys omitted entirely
    assert "power_w" not in result[1]
    assert "power_limit_w" not in result[1]


def test_gpu_cli_empty_output(no_real_nvidia):
    from collectors.gpu import _gpu_cli

    no_real_nvidia.return_value = MagicMock(stdout="")
    result = _gpu_cli()
    assert result == []


def test_gpu_cli_not_found():
    with patch("subprocess.run", side_effect=FileNotFoundError()):
        from collectors.gpu import _gpu_cli
        result = _gpu_cli()
        assert result == []


# ---------------------------------------------------------------------------
# PCI vendor-ID → name map tests (pci.ids-independent board/GPU vendor)
# ---------------------------------------------------------------------------

def test_vendor_id_name_maps_known_ids():
    from collectors.gpu import _vendor_id_name

    # Known GPU vendor IDs map to their names.
    assert _vendor_id_name("0x10de") == "NVIDIA"
    assert _vendor_id_name("0x1002") == "AMD"
    # Known board vendor IDs map to their names.
    assert _vendor_id_name("0x1028") == "Gigabyte"
    assert _vendor_id_name("0x1043") == "Dell"
    assert _vendor_id_name("0x1458") == "MSI"
    assert _vendor_id_name("0x144d") == "ASRock"
    # Case-insensitive (sysfs reports lowercase hex).
    assert _vendor_id_name("0x10DE") == "NVIDIA"
    # Absent / empty ID → "unknown".
    assert _vendor_id_name(None) == "unknown"
    assert _vendor_id_name("") == "unknown"
    # Unknown ID → the raw ID string (deterministic, pci.ids-independent).
    assert _vendor_id_name("0x9999") == "0x9999"


def test_sysfs_pci_vendor_name_missing_device():
    """A BDF with no sysfs device node (non-Linux host, or a device that
    isn't present) resolves to ``unknown`` — the sysfs read fails cleanly
    and the fallback kicks in. Never raises."""
    from collectors.gpu import _sysfs_pci_vendor_name

    # A BDF that doesn't correspond to a real device node.
    assert _sysfs_pci_vendor_name("0000:ff:ff.0") == "unknown"
    # A malformed BDF also resolves to ``unknown``.
    assert _sysfs_pci_vendor_name("not-a-bdf") == "unknown"
    assert _sysfs_pci_vendor_name("") == "unknown"


# ---------------------------------------------------------------------------
# pynvml tests (mocked)
# ---------------------------------------------------------------------------

def test_gpu_pynvml_basic():
    mock_nvml = MagicMock()
    mock_nvml.nvmlInit.return_value = 0
    mock_nvml.nvmlDeviceGetCount.return_value = 1
    mock_nvml.nvmlDeviceGetUtilizationRates.return_value = MagicMock(gpu=73)
    mock_nvml.nvmlDeviceGetMemoryInfo.return_value = MagicMock(used=4_000_000_000, total=8_000_000_000)
    mock_nvml.nvmlDeviceGetTemperature.return_value = 67
    mock_nvml.nvmlDeviceGetClockInfo.return_value = 1500
    mock_nvml.nvmlDeviceGetCurrentClocksThrottleReasons.return_value = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_HW_THERMAL_SLOWDOWN = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_SW_THERMAL_SLOWDOWN = 0x80
    mock_nvml.nvmlDeviceGetPciInfo.return_value = MagicMock(
        busId=b"0000:01:00.0\x00",
        pciDeviceId=0x1EB810DE,
        pciSubSystemId=0x12A210DE,
    )
    mock_nvml.nvmlDeviceGetName.return_value = b"NVIDIA A100-SXM4-80GB"

    with patch.dict("sys.modules", {"pynvml": mock_nvml}):
        if "app" in sys.modules:
            del sys.modules["app"]
        # Mock the sysfs vendor-ID read so the board vendor is resolved
        # from the hardcoded map (pci.ids-independent).
        with patch.object(gpu_mod, "_sysfs_pci_vendor_id",
                         return_value="0x10de"):
            result = gpu_mod._gpu_pynvml()

    assert len(result) == 1
    gpu = result[0]
    assert gpu["utilization_pct"] == 73
    assert gpu["memory_used_gb"] == pytest.approx(3.7, rel=0.05)
    assert gpu["temperature_c"] == 67
    assert gpu["graphics_clock_mhz"] == 1500
    assert gpu["throttle"]["hw_thermal_slowdown"] is True
    assert gpu["name"] == "NVIDIA A100-SXM4-80GB"
    assert gpu["pci_bus_id"] == "0000:01:00.0"
    assert gpu["board_vendor"] == "NVIDIA"


def test_gpu_pynvml_not_installed():
    from collectors.gpu import _gpu_pynvml

    with patch.dict("sys.modules", {"pynvml": None}):
        result = _gpu_pynvml()
        assert result == []


# ---------------------------------------------------------------------------
# MetricsCollector tests
# ---------------------------------------------------------------------------

def test_collector_produces_data():
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.2)
    collector.start()
    try:
        # Wait for at least one cycle
        data = collector.get_latest(timeout=3.0)
        assert data is not None
        metrics = json.loads(data)
        assert "cpu" in metrics
        assert "memory" in metrics
        assert "gpus" in metrics
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_collector_queue_bounded():
    """A slow subscriber's per-client buffer is bounded: when full, the
    *oldest* snapshot is dropped (drop-oldest) so a blocked client cannot
    grow unbounded or starve the producer."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    # Shrink the per-client buffer for a fast test.
    q = collector.subscribe(maxsize=3)
    collector.start()
    try:
        time.sleep(0.6)  # let it publish ~6 snapshots (buffer max is 3)
        # Drain the subscriber's bounded buffer.
        items = []
        while True:
            try:
                items.append(q.get_nowait())
            except queue.Empty:
                break
        assert len(items) <= 3
        # Drop-oldest: the retained items are the most recent, in order.
        if len(items) >= 2:
            ts = [json.loads(x)["timestamp"] for x in items]
            assert ts == sorted(ts)
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_collector_llm_disabled_performs_no_llm_calls():
    """llama_enabled=False (--no-llama): no LLM HTTP calls, flag in snapshot."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    # The module-global collector (started at import) keeps probing in
    # the background; count only calls made by THIS collector's scrape
    # threads (named per instance in MetricsCollector.__init__).
    own_thread = collector._llm_thread.name
    own_prefix = collector._llm_thread_prefix
    own_calls = []

    def fake_urlopen(*args, **kwargs):
        t = threading.current_thread().name
        if t == own_thread or t.startswith(own_prefix):
            own_calls.append(t)
        raise ConnectionRefusedError("LLM must not be scraped")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        collector.start()
        try:
            data = collector.get_latest(timeout=3.0)
            assert data is not None
            metrics = json.loads(data)
            assert metrics["llm_enabled"] is False
            assert metrics.get("llm") is None
            assert metrics.get("llms") == []
        finally:
            collector.stop()
            collector.join(timeout=2)
        assert not own_calls


def test_collector_llm_enabled_by_default():
    """Default (no flag): llama_enabled True and llama scraped as before."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    assert collector.llama_enabled is True
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    })):
        collector.start()
        try:
            data = collector.get_latest(timeout=3.0)
            assert data is not None
            metrics = json.loads(data)
            assert metrics["llm_enabled"] is True
            assert metrics["llm"]["status"] == "up"
            assert metrics["llm"]["model"] == "x.gguf"
        finally:
            collector.stop()
            collector.join(timeout=2)


def test_collector_llm_thread_populates_latest():
    """The LLM scrape runs on its own thread; _llm_latest is populated
    and the first main snapshot is complete (run() waits for the first
    LLM cycle)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    })):
        collector.start()
        try:
            data = collector.get_latest(timeout=3.0)
            assert data is not None
            metrics = json.loads(data)
            assert metrics["llm"]["status"] == "up"
            assert collector._llm_latest is not None
            assert collector._llm_latest[0]["status"] == "up"
        finally:
            collector.stop()
            collector.join(timeout=2)


def test_two_subscribers_receive_same_snapshot():
    """Two /events clients both receive the SAME snapshot (broadcast, not
    distribution): the old single-consumer queue gave each client a
    disjoint frame."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    q1 = collector.subscribe()
    q2 = collector.subscribe()
    collector.start()
    try:
        # Both subscribers receive the first published snapshot.
        p1 = q1.get(timeout=5.0)
        p2 = q2.get(timeout=5.0)
        assert p1 is not None and p2 is not None
        m1 = json.loads(p1)
        m2 = json.loads(p2)
        # Identical payload (same timestamp + content) = broadcast.
        assert m1["timestamp"] == m2["timestamp"]
        assert m1 == m2
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_api_metrics_200_while_subscriber_attached(monkeypatch):
    """/api/metrics returns 200 (the cached snapshot) while a subscriber is
    attached — the old destructive get_latest() let a blocked SSE client
    win the only frame, so /api/metrics timed out (503)."""
    import app as app_mod
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start()
    try:
        # A snapshot exists.
        assert collector.get_latest(timeout=5.0) is not None
        # Attach a subscriber (a /events client).
        q = collector.subscribe()
        try:
            monkeypatch.setattr(app_mod, "collector", collector)
            resp = app_mod.app.test_client().get("/api/metrics")
            assert resp.status_code == 200
            body = resp.get_json()
            assert "cpu" in body and "systems" in body
        finally:
            collector.unsubscribe(q)
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_midstream_subscriber_gets_current_snapshot_without_waiting():
    """A client subscribing mid-stream gets the current snapshot
    immediately (seeded on subscribe), without waiting a full cycle."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.2)
    collector.llama_enabled = False
    collector.start()
    try:
        # Wait until a snapshot exists (mid-stream = after production began).
        assert collector.get_latest(timeout=5.0) is not None
        # A new client subscribes now.
        q = collector.subscribe()
        # It must get the current snapshot well under one 0.2 s cycle.
        t0 = time.monotonic()
        data = q.get(timeout=0.1)  # 0.1 s < 0.2 s cycle
        elapsed = time.monotonic() - t0
        assert data is not None
        m = json.loads(data)
        assert "cpu" in m
        # Delivered without waiting a cycle.
        assert elapsed < 0.19
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_systems_metrics_no_self_nesting():
    """T5: the local system's systems[].metrics is a slim fleet projection,
    not the full top-level re-embedding. The absolute invariant holds:
    `systems` must not self-nest inside systems[0].metrics. The pre-T5
    "equals the top-level minus systems" equality is intentionally relaxed
    (the projection is a subset); the local detail data is available at
    the top level."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start()
    try:
        data = collector.get_latest(timeout=5.0)
        assert data is not None
        m = json.loads(data)
        # Top-level keys are frozen.
        top = {"timestamp", "cpu", "cpu_per_core", "memory", "gpus",
               "swap", "host_health", "llm_enabled", "llm", "llms",
               "systems"}
        assert set(m.keys()) == top
        # systems[0] is the local entry.
        local = m["systems"][0]
        assert local["name"] == "local"
        # Slim fleet projection: just what the fleet strip needs.
        assert set(local["metrics"].keys()) == {"cpu", "memory", "gpus",
                                              "llms"}
        # The self-nesting trap: `systems` must NOT appear inside
        # systems[0].metrics.
        assert "systems" not in local["metrics"]
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_w38_local_fleet_projection_carries_gpu_identity():
    """W38 item 1: the local projection ships GPU IDENTITY, not utilization alone.

    ``systems[0].metrics.gpus`` used to be ``[{"utilization_pct": …}]``, but the
    strip resolves every entry's scope through ``gpuScope``/
    ``gpuResolveIdentities``, so for ``local`` — and only for ``local`` — each
    entry was ``idx-${position}``. A dropout then renumbered the survivors: on
    ``[nv 42, amd 11, arc 7] → [nv 42, arc 7]`` the leftover held entry was the one
    that had held the ARC, so the cell read ``42%,7%,7%`` — the healthy Arc twice,
    with the device that actually went quiet nowhere — while the same box's detail
    view on the same tick read nv live / amd stale / arc live. Adoption was
    structurally dead for the box the dashboard runs on (``known`` is built from
    the ``idx-N`` scopes ``gpuIsUnreadable`` excludes from ``orphaned``), and the
    marker always took its ``name not reported`` fallback.

    Pinned: both identity keys are forwarded when the producer reported them, and
    OMITTED — never a fabricated ``null`` — when it did not, the contract the peer
    entries follow. Peers already forwarded both, so this is ``local`` matching,
    not ``local`` being special. ``index`` stays out: the projection preserves the
    merged list's order, so the array position IS the number ``_merge_gpu_lists``
    assigned, and ``gpuIndex`` falls back to it.

    **W38 M1:** drop ``"pci_bus_id"``/``"name"`` from the tuple in
    ``_fleet_gpu_entry`` → FAIL here, and FAIL in the GPU harness's ``local``
    scenario, which builds its payload from that same tuple rather than from a
    hand-written fixture that would stay green while the server stripped identity.
    """
    from app import MetricsCollector

    cards = [
        {"index": 0, "utilization_pct": 42, "temperature_c": 71,
         "pci_bus_id": "00000001:00:00.0",
         "name": "NVIDIA GeForce RTX 3090 (Gigabyte)"},
        # A tier that could not source an identity (JetPack's SoC GPU, a failed
        # sysfs BDF read): the keys are absent upstream, so they stay absent.
        {"index": 1, "utilization_pct": 11},
    ]
    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    with patch("app.collect_gpu_metrics", return_value=cards):
        collector.start()
        try:
            data = collector.get_latest(timeout=5.0)
            assert data is not None
            m = json.loads(data)
            gpus = m["systems"][0]["metrics"]["gpus"]
            assert gpus[0]["utilization_pct"] == 42
            assert gpus[0]["pci_bus_id"] == "00000001:00:00.0"
            assert gpus[0]["name"] == "NVIDIA GeForce RTX 3090 (Gigabyte)"
            # What the strip does not read stays out of the projection.
            assert "temperature_c" not in gpus[0]
            assert "index" not in gpus[0]
            assert set(gpus[1]) == {"utilization_pct"}
        finally:
            collector.stop()
            collector.join(timeout=2)


def test_fleet_projection_local_not_reembedded():
    """T5: the local system's systems[].metrics is a slim fleet projection,
    not the full top-level re-embedding. The heavy/redundant fields are
    dropped; the local detail data is available at the top level."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start()
    try:
        data = collector.get_latest(timeout=5.0)
        assert data is not None
        m = json.loads(data)
        local = m["systems"][0]
        lm = local["metrics"]
        # Slim projection: just what the fleet strip needs.
        assert set(lm.keys()) == {"cpu", "memory", "gpus", "llms"}
        # The heavy/redundant fields are NOT re-embedded.
        for k in ("cpu_per_core", "swap", "host_health", "timestamp",
                  "llm"):
            assert k not in lm
        # The local detail data is available at the top level.
        for k in ("cpu", "memory", "gpus", "swap", "host_health",
                  "llm_enabled", "llms"):
            assert k in m
        # gpus in the projection are slimmed to utilization_pct only.
        for g in lm["gpus"]:
            assert set(g.keys()) == {"utilization_pct"}
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_fleet_projection_local_llms_carry_name():
    """T5 CHANGES r1: the local projection's llms entries carry `name`
    (the UI keys the per-target trend buffers by name; a nameless entry
    would key the buffer by JS `undefined` and leave the local LLM card
    chart permanently empty).

    W6 CONTRACT EXTENSION (intentional, not collateral to get green):
    the slim projection now also carries the two measurement keys the
    fleet strip consumes (`active_requests`, `requests_waiting`), so the
    counted entries' exact key set grows from 4 to 6 keys. The values
    are `None` here because the fixture entries carry no measurement
    keys — in the projection, unknown is a PRESENT key with `null`
    (the top-level `llms[]` omits the key instead), and a true 0
    would be carried as 0.
    """
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = True
    # Populate _llm_latest the way the LLM thread would (this test calls
    # _collect() directly without starting the threads).
    collector._llm_latest = [
        {"name": "primary", "status": "up", "backend": "llama",
         "gen_tokens_per_s": 100.0},
        {"name": "second", "status": "up", "backend": "strata",
         "gen_tokens_per_s": 50.0},
    ]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    local = snapshot["systems"][0]
    lm = local["metrics"]
    # The local projection's llms entries carry name (so the UI keys the
    # per-target trend buffers by the real target name, not `undefined`).
    assert len(lm["llms"]) == 2
    assert [e["name"] for e in lm["llms"]] == ["primary", "second"]
    # W6 contract extension (intentional): the slim projection now also
    # carries the two measurement keys the fleet strip consumes
    # (active_requests, requests_waiting). The counted entries keep the
    # exact slim key set — now six keys — with None values here (the
    # fixture entries carry no measurement keys; in the projection,
    # unknown is a PRESENT key with null — the top-level llms[] omits
    # the key instead; a true 0 would be carried as 0).
    # W11 contract extension (intentional, not collateral to get green):
    # the projection now also carries the saturation denominator
    # (total_slots), so a peer system's saber card gets the
    # max_sessions ceiling too — the counted entries' exact key set
    # grows from 6 to 7 keys.
    for e in lm["llms"]:
        assert set(e.keys()) == {"status", "name", "gen_tokens_per_s",
                                 "backend", "active_requests",
                                 "requests_waiting", "total_slots"}


def test_fleet_projection_local_carries_count_flag_only_when_excluded():
    """W2: the slim local projection carries `count_in_fleet_total`
    ONLY when false. A counted entry must keep the exact slim key set
    (the UI keys its buffers by name; an unconditional key would break
    the exact-key-set contract and make default payloads non-
    byte-identical). W6 contract extension: the exact set now
    includes the two measurement keys the fleet strip consumes
    (active_requests, requests_waiting) — the same intentional
    extension as test_fleet_projection_local_llms_carry_name."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = True
    collector._llm_latest = [
        {"name": "primary", "status": "up", "backend": "strata",
         "gen_tokens_per_s": 100.0},
        {"name": "excluded", "status": "up", "backend": "litellm",
         "gen_tokens_per_s": 50.0, "count_in_fleet_total": False},
    ]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    local = snapshot["systems"][0]
    lm = local["metrics"]
    by_name = {e["name"]: e for e in lm["llms"]}
    # Excluded: the flag is present and false.
    assert by_name["excluded"]["count_in_fleet_total"] is False
    # Counted: the key is ABSENT (absent == counted on the wire).
    assert "count_in_fleet_total" not in by_name["primary"]
    # The counted entry keeps the exact slim key set (backward compat).
    # W6 contract extension (same intentional extension as
    # test_fleet_projection_local_llms_carry_name): the set now
    # includes the two measurement keys the fleet strip consumes
    # (active_requests, requests_waiting).
    # W11 contract extension (same intentional extension): the set now
    # also includes the saturation denominator (total_slots).
    assert set(by_name["primary"].keys()) == {"status", "name",
                                             "gen_tokens_per_s",
                                             "backend", "active_requests",
                                             "requests_waiting",
                                             "total_slots"}


def test_fleet_projection_peer_full():
    """T5: a peer system's systems[].metrics is a full projection
    sufficient for the detail tab (cpu, memory, gpus, llms, llm_enabled,
    swap, host_health), dropping the fields the UI never reads from a
    peer (timestamp, cpu_per_core, legacy llm). A peer's own `systems`
    is dropped by the sanitizer (not in the projection key set)."""

    fake_payload = {
        "timestamp": 1234.5,
        "cpu": 10.0,
        "cpu_per_core": [1.0, 2.0],
        "memory": {"percent": 50.0, "total_gb": 16.0,
                   "used_gb": 8.0, "available_gb": 8.0},
        "gpus": [{"index": 0, "utilization_pct": 5.0, "name": "fake"}],
        "swap": {"used_gb": 0.0, "total_gb": 4.0, "pct": 0.0},
        "host_health": {"d_state_procs": 0},
        "llm_enabled": False,
        "llm": None,
        "llms": [],
        "systems": [{"name": "should-not-appear"}],
    }

    class FakeResponse:
        def read(self):
            return json.dumps(fake_payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with patch("urllib.request.urlopen", return_value=FakeResponse()):
        entry = llm.collect_upstream_metrics("http://fake:5000", "fakepeer")
    assert entry is not None
    assert entry["name"] == "fakepeer"
    assert entry["status"] == "up"
    pm = entry["metrics"]
    # Full projection for the detail tab.
    for k in ("cpu", "memory", "gpus", "llms", "llm_enabled", "swap",
             "host_health"):
        assert k in pm
    # Dropped fields the UI never reads from a peer.
    for k in ("timestamp", "cpu_per_core", "llm"):
        assert k not in pm
    # No self-nesting: the peer's own `systems` is dropped by the
    # sanitizer (not in the projection key set).
    assert "systems" not in pm
    # Full gpus/llms are kept (the peer detail tab renders them).
    assert pm["gpus"] == fake_payload["gpus"]
    assert pm["llms"] == fake_payload["llms"]


def test_fleet_projection_no_self_nesting():
    """T5: for both the local system and a peer, systems[].metrics does
    not contain `systems` (the section-2 trap, asserted in the
    projection context)."""
    from app import MetricsCollector

    # Local system: the projection is built before metrics["systems"]
    # is assigned, so it can never self-nest.
    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start()
    try:
        data = collector.get_latest(timeout=5.0)
        assert data is not None
        m = json.loads(data)
        for s in m["systems"]:
            assert "systems" not in s["metrics"]
    finally:
        collector.stop()
        collector.join(timeout=2)

    # Peer system: the sanitizer drops the peer's own `systems`.
    fake_payload = {"cpu": 1.0, "memory": {"percent": 1.0},
                   "gpus": [], "llms": [], "llm_enabled": False,
                   "swap": None, "host_health": None,
                   "systems": [{"name": "nested"}]}

    class FakeResponse:
        def read(self):
            return json.dumps(fake_payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with patch("urllib.request.urlopen", return_value=FakeResponse()):
        entry = llm.collect_upstream_metrics("http://fake:5000", "fakepeer")
    assert entry is not None
    assert "systems" not in entry["metrics"]


# ---------------------------------------------------------------------------
# collect_gpu_metrics integration (prefers pynvml, falls back to CLI)
# ---------------------------------------------------------------------------

def test_collect_gpu_falls_back_to_cli():
    from collectors.gpu import collect_gpu_metrics

    with (
        patch("collectors.gpu._gpu_pynvml", return_value=[]),
        patch("collectors.gpu._gpu_cli") as mock_cli,
    ):
        mock_cli.return_value = [{"index": 0}]
        result = collect_gpu_metrics()
        assert len(result) == 1
        mock_cli.assert_called_once()


def test_collect_gpu_prefers_pynvml():
    from collectors.gpu import collect_gpu_metrics

    with (
        patch("collectors.gpu._gpu_pynvml") as mock_nv,
        patch("collectors.gpu._gpu_cli") as mock_cli,
    ):
        mock_nv.return_value = [{"index": 0}]
        result = collect_gpu_metrics()
        assert len(result) == 1
        mock_cli.assert_not_called()


# ---------------------------------------------------------------------------
# llama.cpp collector tests
# ---------------------------------------------------------------------------

LLAMA_METRICS_SAMPLE = (
    "# HELP llamacpp:tokens_predicted_total Number of generation tokens processed\n"
    "# TYPE llamacpp:tokens_predicted_total counter\n"
    "llamacpp:tokens_predicted_total 123456\n"
    "llamacpp:predicted_tokens_seconds 52.94\n"
    "llamacpp:prompt_tokens_seconds 32.3\n"
    "llamacpp:requests_processing 1\n"
    "llamacpp:requests_deferred 0\n"
    "llamacpp:n_tokens_max 4096\n"
    "llamacpp:prompt_tokens_cached_total 2048\n"
    'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 5\n'
)


@pytest.fixture(autouse=True)
def no_real_llama():
    """Ensure llama-server HTTP endpoints are never actually reached."""
    with patch(
        "collectors.llm.urllib.request.urlopen",
        side_effect=ConnectionRefusedError("no llama-server in tests"),
    ):
        yield


@pytest.fixture(autouse=True)
def reset_llama_props_cache():
    """Reset the module-level /props cache around every test."""

    original = llm._llama_props_cache
    llm._llama_props_cache = {}
    yield
    llm._llama_props_cache = original


@pytest.fixture(autouse=True)
def reset_llama_prev():
    """Reset module-level llama scrape history around every test.

    Multi-LLM: all scrape-state containers are target-name-keyed dicts;
    swapping in fresh dicts is the reset."""

    keys = (
        "_llama_prev", "_llama_last_good", "_llama_slot_prev",
        "_llama_decode_history",
    )
    # Clear in-place so the BaseLLMCollector aliases stay valid.
    for k in keys:
        getattr(llm, k).clear()
    # Clear the per-key rate deques inside the collector.
    if hasattr(llm, "_llama_collector"):
        for dq in llm._llama_collector._req_rates.values():
            dq.clear()
    yield
    # No restore needed – state is per-test and cleared in-place.


@pytest.fixture(autouse=True)
def isolate_llama_usage_state(tmp_path, monkeypatch):
    """Point the T3 usage-state file at a per-test tmp path.

    Without this, every llama scrape in the suite would write the default
    ``<app dir>/.llama_usage_state.json`` into the repo.
    """
    monkeypatch.setenv(
        "RD_LLAMA_USAGE_STATE", str(tmp_path / "llama_usage_state.json")
    )
    yield


@pytest.fixture(autouse=True)
def reset_llama_proc():
    """Reset the T5 process handle; default: no local llama-server.

    ``psutil.process_iter`` is patched to return no processes by default so
    tests never depend on (or slow down on) the host's real process table.
    Tests that need a fake server re-patch it.
    """

    original = llm._llama_proc
    llm._llama_proc = {}
    with patch("collectors.llm.psutil.process_iter", return_value=[]):
        yield
    llm._llama_proc = original


def _fake_llama_proc(name="llama-server", rss_gb=21.0, cpu=340.0,
                     threads=64, cmdline=None):
    """A MagicMock standing in for the local llama-server process."""
    rss = int(rss_gb * 2**30)
    p = MagicMock()
    p.info = {
        "name": name,
        "cmdline": (cmdline if cmdline is not None
                    else ["/opt/llama.cpp/build/bin/llama-server",
                          "--model", "x.gguf"]),
        "memory_info": MagicMock(rss=rss),
    }
    p.memory_info.return_value = MagicMock(rss=rss)
    p.cpu_percent.return_value = cpu
    p.num_threads.return_value = threads
    return p


class _FakeClock:
    """A manually advanced stand-in for time.monotonic."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _http_response(body: bytes):
    """A context-manager mock standing in for urllib's response object."""
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def make_llama_server(routes: dict, calls: list | None = None):
    """Build a side_effect for ``llm.urllib.request.urlopen``.

    *routes* maps a URL path suffix (e.g. ``"/metrics"``) to either a
    bytes body or an exception instance to raise.
    """
    def fake_urlopen(url, timeout=None):
        if calls is not None:
            calls.append(url)
        for suffix, body in routes.items():
            if url.endswith(suffix):
                if isinstance(body, Exception):
                    raise body
                return _http_response(body)
        raise ConnectionRefusedError(f"no route for {url}")

    return fake_urlopen


def test_collect_llama_ok():
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "up"
    assert result["gen_tokens_per_s"] == 52.9
    assert result["prompt_tokens_per_s"] == 32.3
    assert result["gen_tokens_total"] == 123456.0
    assert result["prompt_tokens_cached_total"] == 2048.0
    assert result["requests_processing"] == 1.0
    assert result["requests_deferred"] == 0.0
    assert result["context_tokens_max"] == 4096.0
    assert result["model"] == "x.gguf"
    assert result["slots"] == []
    # labeled series must be dropped by the parser
    assert "spec_decode" not in json.dumps(result)


def test_collect_llama_unreachable():
    from collectors.llm import collect_llama_metrics

    # no_real_llama fixture makes urlopen raise ConnectionRefusedError
    assert collect_llama_metrics("http://127.0.0.1:9999") is None


def test_collect_llama_json_escaped_body():
    """2025 builds JSON-escaped the whole /metrics body (PR #17386)."""
    from collectors.llm import collect_llama_metrics

    escaped = json.dumps(LLAMA_METRICS_SAMPLE)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": escaped.encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["gen_tokens_per_s"] == 52.9
    assert result["gen_tokens_total"] == 123456.0


def test_collect_llama_no_llamacpp_metrics():
    from collectors.llm import collect_llama_metrics

    for body in ("", "some:other_metric 1\n# HELP foo bar\n"):
        with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": body.encode(),
            "/props": b"{}",
            "/slots": b"[]",
        })):
            assert collect_llama_metrics("http://127.0.0.1:9999") is None


def test_collect_llama_stale_hold():
    """A failed scrape within the hold window returns last data as stale."""
    from collectors.llm import collect_llama_metrics

    routes = {
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    }
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server(routes)):
        first = collect_llama_metrics("http://127.0.0.1:9999")
    assert first is not None and first["status"] == "up"

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        held = collect_llama_metrics("http://127.0.0.1:9999")
        held_again = collect_llama_metrics("http://127.0.0.1:9999")
    assert held is not None
    assert held["status"] == "stale"
    assert held["gen_tokens_total"] == 123456.0
    assert held["model"] == "x.gguf"
    # the held dict is copied, so repeated failures still report "stale"
    assert held_again is not None and held_again["status"] == "stale"


def test_collect_llama_stale_expiry():
    """A failed scrape after the 15 s hold window returns None again."""
    from collectors.llm import collect_llama_metrics

    clock = _FakeClock()
    routes = {
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b"{}",
        "/slots": b"[]",
    }
    with patch.object(llm.time, "monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server(routes)):
        assert collect_llama_metrics("http://127.0.0.1:9999")["status"] == "up"

    clock.advance(16.0)
    with patch.object(llm.time, "monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_llama_metrics("http://127.0.0.1:9999") is None


def test_collect_llama_recover_after_stale():
    """A successful scrape after a stale period restores status "up"."""
    from collectors.llm import collect_llama_metrics

    routes = {
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b"{}",
        "/slots": b"[]",
    }
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server(routes)):
        collect_llama_metrics("http://127.0.0.1:9999")
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_llama_metrics("http://127.0.0.1:9999")["status"] == "stale"
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server(routes)):
        assert collect_llama_metrics("http://127.0.0.1:9999")["status"] == "up"


def test_parse_prometheus_skips_labels_and_comments():
    from collectors.llm import _parse_prometheus

    text = (
        "# HELP llamacpp:tokens_predicted_total desc\n"
        "# TYPE llamacpp:tokens_predicted_total counter\n"
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 5\n'
        "llamacpp:tokens_predicted_total 42\n"
    )
    assert _parse_prometheus(text) == {"llamacpp:tokens_predicted_total": 42.0}


def test_collect_llama_props_and_slots():
    from collectors.llm import collect_llama_metrics

    props = {"model_path": "/models/qwen3.8-q6.gguf", "total_slots": 2,
             "is_sleeping": False}
    slots = [
        {"id": 0, "n_ctx": 8192, "n_prompt_tokens": 4096, "is_processing": True,
         "next_token": {"n_decoded": 512, "n_remain": 10}},
        {"id": 1, "n_ctx": 8192, "n_prompt_tokens": 0, "is_processing": False,
         "next_token": {"n_decoded": 0, "n_remain": 0}},
    ]
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": json.dumps(props).encode(),
        "/slots": json.dumps(slots).encode(),
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["model"] == "qwen3.8-q6.gguf"
    assert result["model_path"] == "/models/qwen3.8-q6.gguf"
    assert result["total_slots"] == 2
    assert result["sleeping"] is False

    s0, s1 = result["slots"]
    assert s0["id"] == 0
    assert s0["context_used"] == 4608
    assert s0["context_pct"] == round(100 * 4608 / 8192, 1)
    assert s0["is_processing"] is True
    assert s0["decoded"] == 512
    # n_prompt_tokens_processed absent in the fixture -> 0
    assert s0["prompt_processed"] == 0
    assert s1["id"] == 1
    assert s1["context_used"] == 0
    assert s1["context_pct"] == 0.0
    assert s1["is_processing"] is False
    # free_slots = total_slots (props: 2) - requests_processing (sample: 1)
    assert result["free_slots"] == 1


def test_parse_llama_slots_next_token_shapes():
    """next_token arrives as a dict (classic builds) or a LIST of dicts
    (e.g. the LM Studio build); both must parse to a decoded total."""
    from collectors.llm import _parse_llama_slots

    # dict shape
    d = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "n_prompt_tokens_processed": 7,
        "next_token": {"n_decoded": 512},
    }])
    assert d[0]["decoded"] == 512
    assert d[0]["prompt_processed"] == 7
    # new keys: cache hits, total prompt size, task id (absent -> None)
    assert d[0]["cached"] == 0
    assert d[0]["prompt_total"] == 10
    assert d[0]["id_task"] is None

    # list shape: total n_decoded, skip non-dict items
    slots = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "n_prompt_tokens_processed": 3,
        "next_token": [
            {"has_next_token": True, "has_new_line": False,
             "n_remain": 16374, "n_decoded": 10},
            {"n_decoded": 5},
            "garbage",
        ],
    }])
    assert slots[0]["decoded"] == 15
    assert slots[0]["prompt_processed"] == 3
    # context = prompt + decoded
    assert slots[0]["context_used"] == 25


def test_parse_llama_slots_remain():
    """n_remain (tokens left to generate) is summed over the next_token
    items; -1 (idle) or absent -> None."""
    from collectors.llm import _parse_llama_slots

    # list shape: sum positive n_remain over the items
    slots = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "next_token": [
            {"n_decoded": 10, "n_remain": 16000},
            {"n_decoded": 5, "n_remain": 374},
        ],
    }])
    assert slots[0]["remain"] == 16374
    assert slots[0]["decoded"] == 15

    # dict shape (classic builds)
    d = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "next_token": {"n_decoded": 512, "n_remain": 10},
    }])
    assert d[0]["remain"] == 10

    # idle marker: -1 wins -> None
    i = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "next_token": [{"n_decoded": 0, "n_remain": -1}],
    }])
    assert i[0]["remain"] is None

    # absent next_token / empty list / no n_remain field -> None
    a = _parse_llama_slots([{"id": 0, "n_ctx": 100, "n_prompt_tokens": 10}])
    assert a[0]["remain"] is None
    b = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10, "next_token": [],
    }])
    assert b[0]["remain"] is None
    c = _parse_llama_slots([{
        "id": 0, "n_ctx": 100, "n_prompt_tokens": 10,
        "next_token": [{"n_decoded": 42}],
    }])
    assert c[0]["remain"] is None
    assert c[0]["decoded"] == 42


def test_collect_llama_free_slots():
    """free_slots = total_slots (props) - requests_processing (metrics);
    the key is omitted when either side is unknown."""
    from collectors.llm import collect_llama_metrics

    def run(props: str, metrics: str):
        # Bypass the 30 s /props cache so each run sees its own props body.
        llm._llama_props_cache = {}
        with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": metrics.encode(),
            "/props": props.encode(),
            "/slots": b"[]",
        })):
            return collect_llama_metrics("http://127.0.0.1:9999")

    # known: 3 slots, 1 processing -> 2 free
    r = run('{"total_slots": 3}', "llamacpp:requests_processing 1\n")
    assert r["free_slots"] == 2

    # props without total_slots -> key omitted
    r = run('{}', "llamacpp:requests_processing 1\n")
    assert "free_slots" not in r

    # metrics without requests_processing -> key omitted
    r = run('{"total_slots": 3}', "llamacpp:n_tokens_max 100\n")
    assert "free_slots" not in r


def test_collect_llama_spec_accept_rate():
    """spec_accept_pct = 100 * accepted / draft (lifetime), rounded to 0.1;
    omitted when spec decode is off (counters absent) or draft == 0."""
    from collectors.llm import collect_llama_metrics

    def run(metrics: str):
        with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": metrics.encode(),
            "/props": b'{"total_slots": 1}',
            "/slots": b"[]",
        })):
            return collect_llama_metrics("http://127.0.0.1:9999")

    # both counters present (live reference-server values: 6050/7717)
    r = run(
        "llamacpp:spec_decode_num_draft_tokens_total 7717\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 6050\n"
    )
    assert r["spec_decode_draft_tokens_total"] == 7717.0
    assert r["spec_decode_accepted_tokens_total"] == 6050.0
    assert r["spec_accept_pct"] == 78.4

    # draft == 0 -> key omitted (no division by zero)
    r = run(
        "llamacpp:spec_decode_num_draft_tokens_total 0\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 0\n"
    )
    assert "spec_accept_pct" not in r

    # counters absent (spec decode off) -> rate key omitted
    r = run("llamacpp:requests_processing 0\n")
    assert "spec_decode_draft_tokens_total" not in r
    assert "spec_decode_accepted_tokens_total" not in r
    assert "spec_accept_pct" not in r


def test_collect_llama_live_rate_from_slots():
    """Live tokens/s from per-slot decode counters: the /metrics counters
    only advance on request completion on some builds (e.g. LM Studio),
    while n_decoded / n_prompt_tokens_processed update per token."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [{"id": 0, "n_ctx": 8192, "n_prompt_tokens": 100,
                   "n_prompt_tokens_processed": 0, "is_processing": True,
                   "next_token": [{"n_decoded": 0}]}],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        first = collect_llama_metrics("http://127.0.0.1:9999")
        # No previous scrape yet -> counter-delta fallback (0 here)
        assert first["gen_tokens_per_s"] == 0.0

        # 67 tokens decoded + 120 prompt tokens processed over 2 s. The two
        # axes move by DIFFERENT amounts on purpose: with equal deltas the two
        # numerators are interchangeable and swapping them stays undetected.
        # No n_prompt_tokens_cache in this fixture, so the cached term of
        # d_prompt stays 0 and the prompt rate is 120 / 2 = 60.0.
        clock.advance(2.0)
        state["slots"][0]["n_prompt_tokens_processed"] = 120
        state["slots"][0]["next_token"] = [{"n_decoded": 67}]
        second = collect_llama_metrics("http://127.0.0.1:9999")

    assert second["gen_tokens_per_s"] == 33.5
    assert second["prompt_tokens_per_s"] == 60.0


def test_collect_llama_live_rate_task_reset_clamp():
    """n_decoded / n_prompt_tokens_processed reset per task: a drop between
    scrapes must clamp to 0, never a negative rate."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [{"id": 0, "n_ctx": 8192, "n_prompt_tokens": 100,
                   "n_prompt_tokens_processed": 500, "is_processing": True,
                   "next_token": [{"n_decoded": 875}]}],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        collect_llama_metrics("http://127.0.0.1:9999")

        # A new task took the slot: counters dropped (875 -> 10, 500 -> 12)
        clock.advance(2.0)
        state["slots"][0]["n_prompt_tokens_processed"] = 12
        state["slots"][0]["next_token"] = [{"n_decoded": 10}]
        second = collect_llama_metrics("http://127.0.0.1:9999")

    assert second["gen_tokens_per_s"] == 0.0
    assert second["prompt_tokens_per_s"] == 0.0


def test_collect_llama_live_prompt_rate_excludes_cached():
    """W20b INVERTS what this test proves (owner-authorized behaviour change,
    not a routed-around failure).

    Before W20b this was `..._includes_cached` and asserted 400.0 from the
    same fixture: 10 uncached + 790 cached prompt tokens over 2 s, because
    the live numerator added Δcached to Δprocessed. The premise was that the
    rate should match llama-server's own prompt t/s. W20b rejects it —
    `n_prompt_tokens_processed` is already the uncached counter, so adding
    Δcached counted KV-cache reads as prefill work and inflated the fallback
    80x on this fixture.

    The fixture is unchanged and is exactly the discriminating one A1 needs:
    `is_processing: True` with `n_decoded: 0` keeps the prefill in flight
    (collectors/llm.py:754-755), so no per-request sample is recorded, the
    `if rates:` override at :792 never fires, and the value under test IS
    the live rate. Same fixture, same assertion shape, opposite number:
    10 uncached tokens / 2 s = 5.0, and the 790 cache hits contribute 0.
    A build that re-adds the Δcached term reads 400.0 and fails (M1)."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [{"id": 0, "n_ctx": 8192, "n_prompt_tokens": 800,
                   "n_prompt_tokens_processed": 0,
                   "n_prompt_tokens_cache": 0, "id_task": 100,
                   "is_processing": True, "next_token": [{"n_decoded": 0}]}],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        collect_llama_metrics("http://127.0.0.1:9999")

        # 10 uncached + 790 cached prompt tokens over 2 s. The cached half
        # must NOT reach the numerator: 10 / 2 = 5.0, not (10+790) / 2.
        clock.advance(2.0)
        state["slots"][0]["n_prompt_tokens_processed"] = 10
        state["slots"][0]["n_prompt_tokens_cache"] = 790
        second = collect_llama_metrics("http://127.0.0.1:9999")

    assert second["prompt_tokens_per_s"] == 5.0
    assert second["gen_tokens_per_s"] == 0.0


def test_collect_llama_live_rate_cached_reset_clamp():
    """n_prompt_tokens_cache resets per task like n_decoded: a drop between
    scrapes must clamp to 0, never a negative rate."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [{"id": 0, "n_ctx": 8192, "n_prompt_tokens": 800,
                   "n_prompt_tokens_processed": 100,
                   "n_prompt_tokens_cache": 790, "id_task": 100,
                   "is_processing": True, "next_token": [{"n_decoded": 50}]}],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    def set_task(task, processed, cached, decoded):
        slot = state["slots"][0]
        slot["id_task"] = task
        slot["n_prompt_tokens_processed"] = processed
        slot["n_prompt_tokens_cache"] = cached
        slot["next_token"] = [{"n_decoded": decoded}]

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        collect_llama_metrics("http://127.0.0.1:9999")

        # New task took the slot: cached dropped 790 -> 0 (clamped)
        clock.advance(2.0)
        set_task(101, 0, 0, 0)
        second = collect_llama_metrics("http://127.0.0.1:9999")

        # Same task: cached 0 -> 800, processed 0 -> 20 over 2 s.
        # Generation started (decoded 30 > 0): prefill done. The per-
        # request rate counts UNCACHED tokens only: 20 tok / 2 s = 10 t/s
        # (the 800 cache hits did no prefill work).
        clock.advance(2.0)
        set_task(101, 20, 800, 30)
        third = collect_llama_metrics("http://127.0.0.1:9999")

    assert second["prompt_tokens_per_s"] == 0.0
    assert second["gen_tokens_per_s"] == 0.0
    assert third["prompt_tokens_per_s"] == 10.0
    assert third["gen_tokens_per_s"] == 15.0


def _llama_slot_fixture(task, total, processed, cached, decoded=0,
                        processing=True):
    return {"id": 0, "n_ctx": 8192, "n_prompt_tokens": total,
            "n_prompt_tokens_processed": processed,
            "n_prompt_tokens_cache": cached, "id_task": task,
            "is_processing": processing,
            "next_token": [{"n_decoded": decoded}]}


def test_collect_llama_prompt_rate_averages_completed_requests():
    """prompt tokens/s is the mean of the last 5 completed prefills
    (uncached prompt tokens / prefill duration; the fixtures here are
    fully uncached): a large prefill must not spike for one scrape and
    then drop to 0, and the window must evict the oldest sample after
    5 requests."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    def run_request(task, total, per_step, steps):
        """Run a request whose prefill reaches *total* after *steps*
        scrapes of 1 s; returns the snapshot from the completing scrape.
        Per-request rate is total / steps t/s."""
        state["slots"] = [_llama_slot_fixture(task, total, 0, 0)]
        collect_llama_metrics("http://127.0.0.1:9999")
        r = None
        for i in range(1, steps + 1):
            clock.advance(1.0)
            # On the completing scrape generation has started (decoded > 0):
            # that is what marks the prefill done.
            state["slots"] = [
                _llama_slot_fixture(task, total, min(per_step * i, total), 0,
                                    decoded=1 if i == steps else 0)
            ]
            r = collect_llama_metrics("http://127.0.0.1:9999")
        return r

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        # Req 1: 4000 tok over 4 s -> 1000 t/s
        r = run_request(1, 4000, 1000, 4)
        assert r["prompt_tokens_per_s"] == 1000.0
        # Slot goes idle: the rate HOLDS (mean of 1 sample) instead of
        # dropping to 0 for the rest of the idle period.
        clock.advance(1.0)
        state["slots"] = [
            _llama_slot_fixture(1, 4000, 4000, 0, processing=False)
        ]
        r = collect_llama_metrics("http://127.0.0.1:9999")
        assert r["prompt_tokens_per_s"] == 1000.0

        # Req 2: 8000 tok over 4 s -> 2000 t/s; mean(1000, 2000) = 1500
        r = run_request(2, 8000, 2000, 4)
        assert r["prompt_tokens_per_s"] == 1500.0
        # Reqs 3-5: 300, 50, 1000 t/s
        r = run_request(3, 1200, 300, 4)
        r = run_request(4, 200, 50, 4)
        r = run_request(5, 4000, 1000, 4)
        # mean(1000, 2000, 300, 50, 1000) = 870
        assert r["prompt_tokens_per_s"] == pytest.approx(870.0)
        # Req 6: 2000 t/s; window evicts req 1 -> mean(2000, 300, 50,
        # 1000, 2000) = 1070
        r = run_request(6, 8000, 2000, 4)
        assert r["prompt_tokens_per_s"] == pytest.approx(1070.0)


def test_collect_llama_prompt_rate_skips_unmeasurable_prefills():
    """Prefills that finish between scrapes (fast or fully cached) cannot
    be timed: no sample is recorded and the gauge falls back to the
    per-scrape live rate.

    W20b re-values the second assertion (owner-authorized behaviour change,
    same class as the inverted `..._excludes_cached` above): this fixture is
    a FULLY-CACHED request — 800 prompt tokens, 0 processed, 800 cached — so
    its uncached prefill work in the window is zero and the fallback now
    reads 0.0, not 800.0. `0.0` here is a measurement, not an unknown: there
    was no uncached prefill to time. The consequence stated plainly — a
    mostly-cached engine shows a near-zero prompt tok/s, which will look like
    a regression to anyone who doesn't know the gauge excludes cache."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        # Fast prefill: already complete at first sight
        "slots": [_llama_slot_fixture(1, 100, 100, 0)],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        first = collect_llama_metrics("http://127.0.0.1:9999")
        # Fully cached request: complete at first sight, no sample, and the
        # live-rate fallback counts only UNCACHED tokens — 0 for this one.
        clock.advance(1.0)
        state["slots"] = [_llama_slot_fixture(2, 800, 0, 800)]
        second = collect_llama_metrics("http://127.0.0.1:9999")

    assert first["prompt_tokens_per_s"] == 0.0
    assert second["prompt_tokens_per_s"] == 0.0


def test_collect_llama_prompt_rate_lmstudio_idle_counters():
    """LM Studio's llama.cpp never advances n_prompt_tokens_processed
    (stays 0 even for 12k-token prompts) and resets it when the slot goes
    idle: completion must be detected via n_decoded > 0 (generation start)
    and the sample must not be skipped."""
    from collectors.llm import collect_llama_metrics

    def lm_slot(task, processing, decoded, processed=0):
        return {"id": 0, "n_ctx": 131072, "n_prompt_tokens": 4000,
                "n_prompt_tokens_processed": processed,
                "n_prompt_tokens_cache": 0,
                "id_task": task, "is_processing": processing,
                "next_token": [{"n_decoded": decoded,
                                "n_remain": -1 if decoded == 0 else 9}]}

    state = {"metrics": ("llamacpp:tokens_predicted_total 0\n"
                         "llamacpp:prompt_tokens_total 0\n"),
             "slots": [lm_slot(1, True, 0)]}

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        collect_llama_metrics("http://127.0.0.1:9999")  # t0: task starts
        # t1: still mid-prefill (decoded 0) -> no sample yet
        clock.advance(1.0)
        state["slots"] = [lm_slot(1, True, 0, processed=2000)]
        r = collect_llama_metrics("http://127.0.0.1:9999")
        # t2: first generated token -> prefill done: 4000 tok / 2 s
        clock.advance(1.0)
        state["slots"] = [lm_slot(1, True, 7, processed=4000)]
        r = collect_llama_metrics("http://127.0.0.1:9999")
        assert r["prompt_tokens_per_s"] == 2000.0
        # t3: slot idle (counters reset to 0) -> rate holds
        clock.advance(1.0)
        state["slots"] = [lm_slot(1, False, 0)]
        r = collect_llama_metrics("http://127.0.0.1:9999")
        assert r["prompt_tokens_per_s"] == 2000.0


def test_collect_llama_prompt_rate_idle_slot_at_first_sight():
    """A slot that is idle at first sight (showing a finished task) must
    not produce a bogus 1-scrape-interval sample."""
    from collectors.llm import collect_llama_metrics

    state = {"metrics": ("llamacpp:tokens_predicted_total 0\n"
                         "llamacpp:prompt_tokens_total 0\n"),
             "slots": [_llama_slot_fixture(9, 12844, 0, 0, processing=False)]}

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        collect_llama_metrics("http://127.0.0.1:9999")
        clock.advance(1.0)
        r = collect_llama_metrics("http://127.0.0.1:9999")

    # No sample recorded; gauge falls back to the (zero) live rate
    assert r["prompt_tokens_per_s"] == 0.0


def test_collect_llama_prompt_rate_cleared_on_counter_reset():
    """A server restart (cumulative counters decrease) clears the
    per-request history: the gauge falls back to the live rate."""
    from collectors.llm import collect_llama_metrics

    llm._llama_req_rates["primary"] = [1000.0]  # pretend a request completed
    llm._llama_prev["primary"] = {"ts": 1000.0, "gen": 1000.0,
                                      "prompt": 1000.0}
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": ("llamacpp:tokens_predicted_total 100\n"
                     "llamacpp:prompt_tokens_total 50\n").encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    # Restart detected (prev 1000 -> now 100): history cleared, no mean
    assert list(llm._llama_req_rates["primary"]) == []
    assert result["prompt_tokens_per_s"] == 0.0


def test_collect_llama_prompt_last_new_task():
    """A new id_task on a slot records that prompt's size + cache share;
    the value is absent until a task has been seen, then persists."""
    from collectors.llm import collect_llama_metrics

    state = {
        "metrics": ("llamacpp:tokens_predicted_total 0\n"
                    "llamacpp:prompt_tokens_total 0\n"),
        "slots": [{"id": 0, "n_ctx": 8192, "n_prompt_tokens": 100,
                   "n_prompt_tokens_processed": 100,
                   "n_prompt_tokens_cache": 0, "id_task": 100,
                   "is_processing": True, "next_token": [{"n_decoded": 0}]}],
    }

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["metrics"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(json.dumps(state["slots"]).encode())

    def set_task(task, total, processed, cached, decoded):
        slot = state["slots"][0]
        slot["id_task"] = task
        slot["n_prompt_tokens"] = total
        slot["n_prompt_tokens_processed"] = processed
        slot["n_prompt_tokens_cache"] = cached
        slot["next_token"] = [{"n_decoded": decoded}]

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.llm.time.monotonic", clock):
        first = collect_llama_metrics("http://127.0.0.1:9999")
        assert "prompt_last" not in first  # no previous scrape to compare

        # Same task continues: still no new task
        clock.advance(1.0)
        set_task(100, 100, 100, 0, 20)
        second = collect_llama_metrics("http://127.0.0.1:9999")
        assert "prompt_last" not in second

        # New task: 800 prompt tokens, 790 of them cache hits
        clock.advance(1.0)
        set_task(101, 800, 10, 790, 0)
        third = collect_llama_metrics("http://127.0.0.1:9999")
        assert third["prompt_last"] == {
            "total": 800, "cached": 790, "pct_cached": 98.8,
        }

        # No new task: the value persists and is re-emitted
        clock.advance(1.0)
        set_task(101, 800, 10, 790, 40)
        fourth = collect_llama_metrics("http://127.0.0.1:9999")
        assert fourth["prompt_last"] == {
            "total": 800, "cached": 790, "pct_cached": 98.8,
        }


def test_collect_llama_slots_failure():
    """/slots down must not break the metrics/props data."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf"}',
        "/slots": ConnectionRefusedError("nope"),
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "up"
    assert result["gen_tokens_per_s"] == 52.9
    assert result["model"] == "x.gguf"
    assert result["slots"] == []


def test_collect_llama_props_cached():
    """/props is fetched once per 30 s TTL, then re-fetched when stale."""
    from collectors.llm import collect_llama_metrics

    calls: list[str] = []
    props_body = b'{"model_path": "/models/x.gguf"}'

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        if url.endswith("/metrics"):
            return _http_response(b"llamacpp:tokens_predicted_total 1\n")
        if url.endswith("/props"):
            return _http_response(props_body)
        return _http_response(b"[]")  # /slots

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        collect_llama_metrics("http://127.0.0.1:9999")
        collect_llama_metrics("http://127.0.0.1:9999")
    assert calls.count("http://127.0.0.1:9999/props") == 1

    # Age the cache past the 30 s TTL -> must be re-fetched
    llm._llama_props_cache["primary"] = (
        time.monotonic() - 31.0, {"model_path": "/models/x.gguf"}
    )
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        collect_llama_metrics("http://127.0.0.1:9999")
    assert calls.count("http://127.0.0.1:9999/props") == 2


def _llama_fake_server_with_body(state: dict):
    """side_effect serving a mutable ``state["body"]`` on /metrics."""
    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return _http_response(state["body"].encode())
        if url.endswith("/props"):
            return _http_response(b"{}")
        return _http_response(b"[]")  # /slots

    return fake_urlopen


def test_collect_llama_rate_from_counter_deltas():
    """tokens/s must come from per-scrape counter deltas — the windowed
    gauges read 0 permanently on some builds (e.g. LM Studio's)."""
    from collectors.llm import collect_llama_metrics

    state = {"body": (
        "llamacpp:tokens_predicted_total 100\n"
        "llamacpp:prompt_tokens_total 50\n"
        "llamacpp:prompt_tokens_cached_total 40\n"
        "llamacpp:predicted_tokens_seconds 0\n"
        "llamacpp:prompt_tokens_seconds 0\n"
    )}
    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=_llama_fake_server_with_body(state)), \
         patch("collectors.llm.time.monotonic", clock):
        first = collect_llama_metrics("http://127.0.0.1:9999")
        # First scrape has no previous state -> gauge fallback (0.0 here)
        assert first["gen_tokens_per_s"] == 0.0
        assert first["prompt_tokens_per_s"] == 0.0

        state["body"] = (
            "llamacpp:tokens_predicted_total 160\n"
            "llamacpp:prompt_tokens_total 80\n"
            "llamacpp:prompt_tokens_cached_total 70\n"
            "llamacpp:predicted_tokens_seconds 0\n"
            "llamacpp:prompt_tokens_seconds 0\n"
        )
        clock.advance(1.0)
        second = collect_llama_metrics("http://127.0.0.1:9999")

    # 60 gen tokens, 30 new prompt tokens and 30 cached prompt tokens over 1.0 s
    assert second["gen_tokens_per_s"] == 60.0
    assert second["prompt_tokens_per_s"] == 30.0
    assert second["prompt_cached_tokens_per_s"] == 30.0


def test_collect_llama_counter_reset():
    """A decreasing counter (server restart) must yield 0, not a negative rate."""
    from collectors.llm import collect_llama_metrics

    llm._llama_prev["primary"] = {
        "ts": time.monotonic(), "gen": 1000.0, "prompt": 1000.0,
    }
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": ("llamacpp:tokens_predicted_total 100\n"
                     "llamacpp:prompt_tokens_total 50\n").encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["gen_tokens_per_s"] == 0.0
    assert result["prompt_tokens_per_s"] == 0.0


def test_collect_llama_first_scrape_fallback_to_gauge():
    """With no previous scrape, rates fall back to the server's windowed
    gauges, or 0.0 when those are absent."""
    from collectors.llm import collect_llama_metrics

    # LLAMA_METRICS_SAMPLE carries gauges 52.94 / 32.3 (and no
    # prompt_tokens_total, so no previous state is recorded).
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")
    assert result["gen_tokens_per_s"] == 52.9
    assert result["prompt_tokens_per_s"] == 32.3

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": ("llamacpp:tokens_predicted_total 10\n"
                     "llamacpp:prompt_tokens_total 5\n").encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")
    assert result["gen_tokens_per_s"] == 0.0
    assert result["prompt_tokens_per_s"] == 0.0


# ---------------------------------------------------------------------------
# T3: cumulative usage summary + persistent server uptime
# ---------------------------------------------------------------------------

def _usage_metrics_body(predicted=1000, prompt=5000, cached=4000,
                        predicted_s=40.0, prompt_s=10.0,
                        include_cached=True, include_seconds=True):
    lines = [
        f"llamacpp:tokens_predicted_total {predicted}",
        f"llamacpp:prompt_tokens_total {prompt}",
    ]
    if include_cached:
        lines.append(f"llamacpp:prompt_tokens_cached_total {cached}")
    if include_seconds:
        lines.append(f"llamacpp:tokens_predicted_seconds_total {predicted_s}")
        lines.append(f"llamacpp:prompt_seconds_total {prompt_s}")
    return ("\n".join(lines) + "\n").encode()


def _usage_routes(predicted=1000, prompt=5000, cached=4000,
                  predicted_s=40.0, prompt_s=10.0, **kw):
    return {
        "/metrics": _usage_metrics_body(
            predicted, prompt, cached, predicted_s, prompt_s, **kw
        ),
        "/props": b"{}",
        "/slots": b"[]",
    }


def _usage_state_file() -> Path:
    """The per-test state file installed by isolate_llama_usage_state."""
    return Path(os.environ["RD_LLAMA_USAGE_STATE"])


def test_llama_usage_summary_math_and_state_roundtrip(tmp_path):
    from collectors.llm import collect_llama_metrics, _llama_load_usage_state

    # The autouse fixture points RD_LLAMA_USAGE_STATE at this test's tmp
    # dir – which also exercises the env override (the default lives in
    # the app dir).
    state_file = _usage_state_file()
    assert state_file.parent == tmp_path

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(_usage_routes())):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    usage = result["usage"]
    assert usage["total_tokens"] == 1000 + 5000 + 4000
    assert usage["gen_tokens"] == 1000
    # 1000 tokens / 40.0 s of generation time = 25.0 t/s avg (idle excluded)
    assert usage["gen_avg_tps"] == 25.0
    assert usage["prompt_cached_pct"] == 44.4  # 4000 / (4000 + 5000)
    assert usage["uptime_s"] >= 0
    # State persisted (survives dashboard restarts/deployments)
    state = _llama_load_usage_state(str(state_file))
    assert state is not None
    assert state["first_seen"] == state["last_reset"]
    # Second scrape: state re-read from file, no re-init
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(_usage_routes())):
        result2 = collect_llama_metrics("http://127.0.0.1:9999")
    assert result2["usage"]["uptime_s"] >= usage["uptime_s"]


def test_llama_usage_restart_detection_rebaselines_uptime():
    """A cumulative counter decrease (server restart/reload) re-baselines
    last_reset while keeping first_seen."""
    from collectors.llm import collect_llama_metrics, _llama_load_usage_state

    state_file = _usage_state_file()
    old = time.time() - 100_000
    state_file.write_text(json.dumps({"first_seen": old, "last_reset": old}))

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(
                   _usage_routes(predicted=5000, prompt=9000, cached=8000)
               )):
        first = collect_llama_metrics("http://127.0.0.1:9999")
    assert first["usage"]["uptime_s"] >= 99_000  # long-running server

    # Server restarts/reloads: cumulative counters drop.
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(
                   _usage_routes(predicted=10, prompt=100, cached=50)
               )):
        second = collect_llama_metrics("http://127.0.0.1:9999")
    assert second["usage"]["uptime_s"] < 5  # re-baselined at restart

    state = _llama_load_usage_state(str(state_file))
    assert state is not None
    assert state["last_reset"] > state["first_seen"]


def test_llama_usage_corrupt_state_file_reinitializes():
    from collectors.llm import collect_llama_metrics, _llama_load_usage_state

    state_file = _usage_state_file()
    state_file.write_text("not-json{{{")

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(_usage_routes())):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["usage"]["uptime_s"] >= 0
    # Corrupt file was rewritten with valid stamps
    state = _llama_load_usage_state(str(state_file))
    assert state is not None
    assert state["first_seen"] == state["last_reset"]


def test_llama_usage_missing_counters_yield_none():
    """No generation seconds yet → gen_avg_tps None; no cached counter →
    prompt_cached_pct None and total excludes it."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(
                   _usage_routes(predicted_s=0.0)
               )):
        result = collect_llama_metrics("http://127.0.0.1:9999")
    assert result["usage"]["gen_avg_tps"] is None

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(
                   _usage_routes(include_cached=False)
               )):
        result = collect_llama_metrics("http://127.0.0.1:9999")
    assert result["usage"]["prompt_cached_pct"] is None
    assert result["usage"]["total_tokens"] == 1000 + 5000


def test_llama_usage_state_path_default_and_env_override(tmp_path, monkeypatch):
    import app as app_mod

    monkeypatch.delenv("RD_LLAMA_USAGE_STATE", raising=False)
    default = llm._llama_usage_state_path()
    assert default.endswith(".llama_usage_state.json")
    assert os.path.dirname(default) == os.path.dirname(
        os.path.abspath(app_mod.__file__)
    )
    override = str(tmp_path / "custom_state.json")
    monkeypatch.setenv("RD_LLAMA_USAGE_STATE", override)
    assert llm._llama_usage_state_path() == override


# ---------------------------------------------------------------------------
# T4: /health loading status, build_info, decode-stall flag
# ---------------------------------------------------------------------------

def _http_error_503(body: bytes) -> urllib.error.HTTPError:
    """A urllib HTTPError(503) carrying *body*, as llama-server sends it
    while a model is loading."""
    return urllib.error.HTTPError(
        "http://127.0.0.1:9999/health", 503, "Service Unavailable",
        {}, io.BytesIO(body),
    )


def test_collect_llama_health_loading():
    """/health 503 (model loading) -> status "loading"; /metrics is not
    even consulted while the model loads."""
    from collectors.llm import collect_llama_metrics

    calls: list = []
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/health": _http_error_503(b'{"status":"loading model"}'),
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
    }, calls=calls)):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "loading"
    # Body parsed generically (JSON "status" field), not matched exactly.
    assert result["health_detail"] == "loading model"
    # Early return: only /health was fetched.
    assert all("/health" in c for c in calls)
    assert result.get("gen_tokens_per_s") is None


def test_collect_llama_health_loading_plain_text_body():
    """A non-JSON 503 body is still surfaced (trimmed raw text)."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/health": _http_error_503(b"  Loading model \n"),
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["status"] == "loading"
    assert result["health_detail"] == "Loading model"


def test_collect_llama_health_ok_keeps_metrics_logic():
    """/health 200 -> normal /metrics flow, status stays "up"."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/health": b'{"status":"ok"}',
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "up"
    assert "health_detail" not in result


def test_collect_llama_health_unreachable_keeps_metrics_logic():
    """The /health fetch itself failing (timeout/down) must not disturb
    the existing up/stale/unreachable /metrics logic."""
    from collectors.llm import collect_llama_metrics

    # no /health route -> health fetch raises -> /metrics decides
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "up"


def test_collect_llama_build_info():
    """/props build_info passes through; omitted when absent."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": (b'{"model_path": "/models/x.gguf", '
                   b'"build_info": "b10450-ece963f41"}'),
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["build_info"] == "b10450-ece963f41"

    # Drop the 30 s /props cache so the second scrape re-fetches props.
    llm._llama_props_cache = {}
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf"}',
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert "build_info" not in result


# --- decode-stall flag ------------------------------------------------------

def _decode_metrics_body(n_decode: int) -> bytes:
    return (
        f"llamacpp:n_decode_total {n_decode}\n"
        f"llamacpp:tokens_predicted_total 100\n"
    ).encode()


# Slot mid-generation: is_processing with tokens already decoded.
_ACTIVE_SLOT = (b'[{"id": 0, "n_ctx": 1000, "n_prompt_tokens": 10, '
                b'"is_processing": true, '
                b'"next_token": {"n_decoded": 5, "n_remain": 50}}]')
# Slot in a long prefill: is_processing but nothing decoded yet (no
# llama_decode calls -> n_decode_total legitimately frozen).
_PREFILL_SLOT = (b'[{"id": 0, "n_ctx": 1000, "n_prompt_tokens": 500, '
                 b'"is_processing": true, '
                 b'"next_token": {"n_decoded": 0, "n_remain": -1}}]')


def _seed_decode_history(app_mod, value: float, n: int = 9):
    llm._llama_decode_history = {
        "primary": [(1000.0 + i, value) for i in range(n)]
    }


def test_collect_llama_stall_flag_when_decode_frozen():
    """n_decode_total frozen across 10 consecutive successful scrapes
    while a slot is mid-generation -> stalled."""
    import app as app_mod
    from collectors.llm import collect_llama_metrics

    _seed_decode_history(app_mod, 5000.0)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": _decode_metrics_body(5000),
        "/props": b"{}",
        "/slots": _ACTIVE_SLOT,
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["stalled"] is True
    assert len(llm._llama_decode_history["primary"]) == 10


def test_collect_llama_no_stall_during_prefill():
    """Frozen counter while a slot is still in prefill (decoded == 0) is
    NOT a stall: long prefills call no llama_decode."""
    import app as app_mod
    from collectors.llm import collect_llama_metrics

    _seed_decode_history(app_mod, 5000.0)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": _decode_metrics_body(5000),
        "/props": b"{}",
        "/slots": _PREFILL_SLOT,
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert "stalled" not in result


def test_collect_llama_no_stall_when_decode_advances():
    """Any movement of n_decode_total in the 10-scrape window clears the
    stall condition."""
    import app as app_mod
    from collectors.llm import collect_llama_metrics

    _seed_decode_history(app_mod, 5000.0)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": _decode_metrics_body(5001),
        "/props": b"{}",
        "/slots": _ACTIVE_SLOT,
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert "stalled" not in result


def test_collect_llama_no_stall_before_history_full():
    """The flag needs 10 consecutive scrapes; a fresh history never fires
    (avoids a false flag right after startup)."""
    from collectors.llm import collect_llama_metrics

    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": _decode_metrics_body(5000),
        "/props": b"{}",
        "/slots": _ACTIVE_SLOT,
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert "stalled" not in result


def test_collect_llama_stall_history_window_bounded():
    """History never grows past 10 entries."""
    import app as app_mod
    from collectors.llm import collect_llama_metrics

    _seed_decode_history(app_mod, 5000.0, n=10)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": _decode_metrics_body(5001),
        "/props": b"{}",
        "/slots": b"[]",
    })):
        collect_llama_metrics("http://127.0.0.1:9999")

    assert len(llm._llama_decode_history["primary"]) == 10


# ---------------------------------------------------------------------------
# T5: llama-server process card
# ---------------------------------------------------------------------------

def test_llama_process_name_match():
    """psutil name match is identified; model_size_gb guarded (no file)."""
    from collectors.llm import collect_llama_metrics

    proc = _fake_llama_proc(rss_gb=21.0, cpu=340.0, threads=64)
    with patch("collectors.llm.psutil.process_iter", return_value=[proc]), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": LLAMA_METRICS_SAMPLE.encode(),
            "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
            "/slots": b"[]",
        })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["process"] == {"rss_gb": 21.0, "cpu_pct": 340.0,
                                 "threads": 64}
    assert llm._llama_proc["primary"] is proc
    proc.cpu_percent.assert_called_with(None)  # primed on identification
    # /models/x.gguf does not exist on this host -> key omitted
    assert "model_size_gb" not in result


def test_llama_process_multiple_matches_largest_rss_wins():
    from collectors.llm import collect_llama_metrics

    small = _fake_llama_proc(rss_gb=5.0)
    big = _fake_llama_proc(rss_gb=30.0)
    with patch("collectors.llm.psutil.process_iter", return_value=[small, big]), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": LLAMA_METRICS_SAMPLE.encode(),
            "/props": b"{}",
            "/slots": b"[]",
        })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["process"]["rss_gb"] == 30.0
    assert llm._llama_proc["primary"] is big
    small.cpu_percent.assert_not_called()


def test_llama_process_cmdline_fallback():
    """No exact name match: a cmdline argument containing llama-server."""
    from collectors.llm import collect_llama_metrics

    other = _fake_llama_proc(name="python3", rss_gb=1.0,
                             cmdline=["python3", "-c", "pass"])
    server = _fake_llama_proc(
        name="llama-server-bin", rss_gb=21.0,
        cmdline=["/opt/llama/build/bin/llama-server", "--model", "x.gguf"],
    )
    with patch("collectors.llm.psutil.process_iter", return_value=[other, server]), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": LLAMA_METRICS_SAMPLE.encode(),
            "/props": b"{}",
            "/slots": b"[]",
        })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["process"]["rss_gb"] == 21.0
    assert llm._llama_proc["primary"] is server


def test_llama_process_reidentify_after_death():
    """A dead retained handle (model reload = new PID) is re-found."""
    import psutil
    from collectors.llm import collect_llama_metrics

    dead = _fake_llama_proc(rss_gb=21.0)
    dead.memory_info.side_effect = psutil.NoSuchProcess(0, "")
    fresh = _fake_llama_proc(rss_gb=22.0)
    with patch("collectors.llm.psutil.process_iter", return_value=[fresh]), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": LLAMA_METRICS_SAMPLE.encode(),
            "/props": b"{}",
            "/slots": b"[]",
        })):
        llm._llama_proc["primary"] = dead
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["process"]["rss_gb"] == 22.0
    assert llm._llama_proc["primary"] is fresh


def test_llama_process_none_when_absent():
    """No local llama-server (remote/dev mode) -> process null, no red."""
    from collectors.llm import collect_llama_metrics

    # reset_llama_proc fixture: process_iter yields no processes
    with patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
        "/metrics": LLAMA_METRICS_SAMPLE.encode(),
        "/props": b'{"model_path": "/models/x.gguf", "total_slots": 1}',
        "/slots": b"[]",
    })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["process"] is None


def test_llama_process_model_size(tmp_path):
    """model_size_gb from os.path.getsize on the co-located host."""
    from collectors.llm import collect_llama_metrics

    model = tmp_path / "x.gguf"
    with open(model, "wb") as f:  # sparse: 19.8 GB without writing it
        f.seek(int(19.8 * 2**30))
        f.write(b"\0")
    with patch("collectors.llm.psutil.process_iter",
               return_value=[_fake_llama_proc()]), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=make_llama_server({
            "/metrics": LLAMA_METRICS_SAMPLE.encode(),
            "/props": json.dumps(
                {"model_path": str(model), "total_slots": 1}).encode(),
            "/slots": b"[]",
        })):
        result = collect_llama_metrics("http://127.0.0.1:9999")

    assert result["model_size_gb"] == 19.8


# ---------------------------------------------------------------------------
# T6: swap usage + swap I/O rate card
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_swap_prev():
    """Reset the module-level swap I/O history around every test."""
    import app as app_mod

    original = app_mod._swap_prev
    app_mod._swap_prev = None
    yield
    app_mod._swap_prev = original


def _fake_swap(used_gb=1.5, total_gb=4.0, percent=37.5, sin=0, sout=0):
    """A MagicMock standing in for psutil's swap_memory result."""
    return MagicMock(
        used=int(used_gb * 2**30),
        total=int(total_gb * 2**30),
        percent=percent,
        sin=sin,
        sout=sout,
    )


def test_swap_basic_fields_and_first_scrape():
    """Usage fields map straight through; rate keys are omitted on the
    first scrape (no previous counters) and the counters are retained."""
    import app as app_mod
    from app import collect_swap_metrics

    with patch("app.psutil.swap_memory",
               return_value=_fake_swap(sin=1024, sout=2048)):
        result = collect_swap_metrics()

    assert result is not None
    assert result["used_gb"] == 1.5
    assert result["total_gb"] == 4.0
    assert result["pct"] == 37.5
    assert "in_kb_s" not in result
    assert "out_kb_s" not in result
    assert app_mod._swap_prev == {"ts": app_mod._swap_prev["ts"],
                                   "sin": 1024, "sout": 2048}


def test_swap_rates_from_counter_deltas():
    """in/out kB/s = cumulative delta / elapsed, over a 2 s scrape gap."""
    from app import collect_swap_metrics

    clock = _FakeClock()
    with patch("app.psutil.swap_memory", side_effect=[
        _fake_swap(sin=0, sout=0),
        _fake_swap(sin=1_048_576, sout=524_288),  # +1 MiB in, +0.5 MiB out
    ]), patch("app.time.monotonic", clock):
        first = collect_swap_metrics()
        assert "in_kb_s" not in first
        clock.advance(2.0)
        second = collect_swap_metrics()

    assert second["in_kb_s"] == 512.0   # 1 MiB / 2 s
    assert second["out_kb_s"] == 256.0  # 0.5 MiB / 2 s
    assert second["used_gb"] == 1.5
    assert second["pct"] == 37.5


def test_swap_rate_clamped_on_counter_reset():
    """A counter decrease (swapon/off, reboot) clamps the rate to 0."""
    from app import collect_swap_metrics

    clock = _FakeClock()
    with patch("app.psutil.swap_memory", side_effect=[
        _fake_swap(sin=10_000_000, sout=10_000_000),
        _fake_swap(sin=100, sout=0),
    ]), patch("app.time.monotonic", clock):
        collect_swap_metrics()
        clock.advance(1.0)
        second = collect_swap_metrics()

    assert second["in_kb_s"] == 0.0
    assert second["out_kb_s"] == 0.0


def test_swap_none_when_total_zero():
    """No swap on the host (total == 0) -> None; no history retained."""
    import app as app_mod
    from app import collect_swap_metrics

    with patch("app.psutil.swap_memory",
               return_value=_fake_swap(used_gb=0.0, total_gb=0.0,
                                       percent=0.0)):
        result = collect_swap_metrics()

    assert result is None
    assert app_mod._swap_prev is None


def test_swap_collector_error_returns_none():
    """psutil.swap_memory raising (host without counters) -> None."""
    import app as app_mod
    from app import collect_swap_metrics

    with patch("app.psutil.swap_memory", side_effect=OSError("no swap")):
        result = collect_swap_metrics()

    assert result is None
    assert app_mod._swap_prev is None


def test_collector_snapshot_includes_swap():
    """The collector's per-tick snapshot carries the top-level swap key."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    with patch("app.psutil.swap_memory",
               return_value=_fake_swap(sin=1024, sout=2048)):
        collector.start()
        try:
            data = collector.get_latest(timeout=3.0)
            assert data is not None
            metrics = json.loads(data)
            assert metrics["swap"]["used_gb"] == 1.5
            assert metrics["swap"]["total_gb"] == 4.0
            assert metrics["swap"]["pct"] == 37.5
            assert "in_kb_s" not in metrics["swap"]
        finally:
            collector.stop()
            collector.join(timeout=2)


# ---------------------------------------------------------------------------
# T7: host health card (PSI memory pressure, D-state processes)
# ---------------------------------------------------------------------------

_PSI_MEMORY_BODY = (
    "some avg10=0.05 avg60=0.02 avg300=0.01 total=123456789\n"
    "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
)


def _fake_status_proc(status: str) -> MagicMock:
    """A MagicMock process exposing only the 'status' info field."""
    p = MagicMock()
    p.info = {"status": status}
    return p


def test_host_health_psi_parse_and_d_state_count(tmp_path):
    """PSI 'some avg10=' is parsed from a real file; D-state procs are
    counted via the (fake) process table."""
    from app import collect_host_health_metrics

    psi_file = tmp_path / "memory"
    psi_file.write_text(_PSI_MEMORY_BODY)
    procs = [
        _fake_status_proc(psutil.STATUS_DISK_SLEEP),
        _fake_status_proc(psutil.STATUS_DISK_SLEEP),
        _fake_status_proc(psutil.STATUS_RUNNING),
        _fake_status_proc(psutil.STATUS_SLEEPING),
        _fake_status_proc(psutil.STATUS_ZOMBIE),
    ]
    with patch("collectors.llm.psutil.process_iter", return_value=procs):
        result = collect_host_health_metrics(psi_mem_path=str(psi_file))

    assert result["psi_mem_avg10"] == 0.05
    assert result["d_state_procs"] == 2


def test_host_health_psi_missing_file_returns_none(tmp_path):
    """No /proc/pressure/memory (macOS) -> psi None; D-state still counted."""
    from app import collect_host_health_metrics

    procs = [_fake_status_proc(psutil.STATUS_DISK_SLEEP)]
    with patch("collectors.llm.psutil.process_iter", return_value=procs):
        result = collect_host_health_metrics(
            psi_mem_path=str(tmp_path / "does-not-exist")
        )

    assert result["psi_mem_avg10"] is None
    assert result["d_state_procs"] == 1


def test_host_health_psi_unparseable_returns_none(tmp_path):
    """A 'some' line with a malformed avg10, or no 'some' line at all,
    both yield None (the 'full' line's avg10 must not be used)."""
    from app import collect_host_health_metrics

    bad = tmp_path / "bad"
    bad.write_text("some avg10=garbage avg60=0.02 total=1\nfull avg10=9.99 total=0\n")
    with patch("collectors.llm.psutil.process_iter", return_value=[]):
        assert (
            collect_host_health_metrics(psi_mem_path=str(bad))["psi_mem_avg10"]
            is None
        )

    no_some = tmp_path / "no_some"
    no_some.write_text("full avg10=9.99 avg60=0.1 avg300=0.0 total=1\n")
    with patch("collectors.llm.psutil.process_iter", return_value=[]):
        assert (
            collect_host_health_metrics(psi_mem_path=str(no_some))["psi_mem_avg10"]
            is None
        )


def test_host_health_process_iter_error_degrades_to_zero(tmp_path):
    """A process-table failure degrades D-state to 0 (never raises)."""
    from app import collect_host_health_metrics

    with patch("collectors.llm.psutil.process_iter", side_effect=OSError("boom")):
        result = collect_host_health_metrics(psi_mem_path=str(tmp_path / "x"))

    assert result["d_state_procs"] == 0
    assert result["psi_mem_avg10"] is None


def test_collector_snapshot_includes_host_health():
    """The collector's per-tick snapshot carries the top-level key with the
    spec'd shape (psi float|None, d_state int)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    procs = [
        _fake_status_proc(psutil.STATUS_DISK_SLEEP),
        _fake_status_proc(psutil.STATUS_RUNNING),
    ]
    with patch("collectors.llm.psutil.process_iter", return_value=procs):
        collector.start()
        try:
            data = collector.get_latest(timeout=3.0)
            assert data is not None
            metrics = json.loads(data)
        finally:
            collector.stop()
            collector.join(timeout=2)

    hh = metrics["host_health"]
    assert hh["d_state_procs"] == 1
    assert hh["psi_mem_avg10"] is None or isinstance(hh["psi_mem_avg10"], float)


# ---------------------------------------------------------------------------
# vLLM collector tests
# ---------------------------------------------------------------------------

# Trimmed fixture mirroring probe_vllm_metrics.txt (single engine "0",
# model "Qwen3.8_NVFP"). Only the metrics the collector reads are included.
VLLM_METRICS_SAMPLE = (
    '# HELP vllm:num_requests_running Number of requests in model execution batches.\n'
    '# TYPE vllm:num_requests_running gauge\n'
    'vllm:num_requests_running{engine="0",model_name="Qwen3.8_NVFP"} 7.0\n'
    'vllm:num_requests_waiting{engine="0",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.\n'
    '# TYPE vllm:kv_cache_usage_perc gauge\n'
    'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen3.8_NVFP"} 0.09575835475578409\n'
    '# HELP vllm:engine_sleep_state Engine sleep state.\n'
    '# TYPE vllm:engine_sleep_state gauge\n'
    'vllm:engine_sleep_state{engine="0",model_name="Qwen3.8_NVFP",sleep_state="awake"} 1.0\n'
    'vllm:engine_sleep_state{engine="0",model_name="Qwen3.8_NVFP",sleep_state="weights_offloaded"} 0.0\n'
    'vllm:engine_sleep_state{engine="0",model_name="Qwen3.8_NVFP",sleep_state="discard_all"} 0.0\n'
    '# HELP vllm:generation_tokens_total Number of generation tokens processed.\n'
    '# TYPE vllm:generation_tokens_total counter\n'
    'vllm:generation_tokens_total{engine="0",model_name="Qwen3.8_NVFP"} 85077.0\n'
    '# HELP vllm:prompt_tokens_total Number of prefill tokens processed.\n'
    '# TYPE vllm:prompt_tokens_total counter\n'
    'vllm:prompt_tokens_total{engine="0",model_name="Qwen3.8_NVFP"} 1722879.0\n'
    '# HELP vllm:prompt_tokens_cached_total Number of cached prompt tokens (local + external).\n'
    '# TYPE vllm:prompt_tokens_cached_total counter\n'
    'vllm:prompt_tokens_cached_total{engine="0",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:prefix_cache_queries_total Prefix cache queries.\n'
    '# TYPE vllm:prefix_cache_queries_total counter\n'
    'vllm:prefix_cache_queries_total{engine="0",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:prefix_cache_hits_total Prefix cache hits.\n'
    '# TYPE vllm:prefix_cache_hits_total counter\n'
    'vllm:prefix_cache_hits_total{engine="0",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:num_preemptions_total Cumulative number of preemption.\n'
    '# TYPE vllm:num_preemptions_total counter\n'
    'vllm:num_preemptions_total{engine="0",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:request_success_total Count of successfully processed requests.\n'
    '# TYPE vllm:request_success_total counter\n'
    'vllm:request_success_total{engine="0",finished_reason="stop",model_name="Qwen3.8_NVFP"} 91.0\n'
    'vllm:request_success_total{engine="0",finished_reason="length",model_name="Qwen3.8_NVFP"} 0.0\n'
    'vllm:request_success_total{engine="0",finished_reason="abort",model_name="Qwen3.8_NVFP"} 0.0\n'
    'vllm:request_success_total{engine="0",finished_reason="error",model_name="Qwen3.8_NVFP"} 0.0\n'
    'vllm:request_success_total{engine="0",finished_reason="repetition",model_name="Qwen3.8_NVFP"} 0.0\n'
    '# HELP vllm:spec_decode_num_draft_tokens_total Number of draft tokens.\n'
    '# TYPE vllm:spec_decode_num_draft_tokens_total counter\n'
    'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen3.8_NVFP"} 62928.0\n'
    '# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens.\n'
    '# TYPE vllm:spec_decode_num_accepted_tokens_total counter\n'
    'vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen3.8_NVFP"} 53617.0\n'
    '# HELP vllm:time_to_first_token_seconds Histogram of TTFT.\n'
    '# TYPE vllm:time_to_first_token_seconds histogram\n'
    'vllm:time_to_first_token_seconds_count{engine="0",model_name="Qwen3.8_NVFP"} 98.0\n'
    'vllm:time_to_first_token_seconds_sum{engine="0",model_name="Qwen3.8_NVFP"} 1631.9596149921417\n'
    '# HELP vllm:inter_token_latency_seconds Histogram of ITL.\n'
    '# TYPE vllm:inter_token_latency_seconds histogram\n'
    'vllm:inter_token_latency_seconds_count{engine="0",model_name="Qwen3.8_NVFP"} 31464.0\n'
    'vllm:inter_token_latency_seconds_sum{engine="0",model_name="Qwen3.8_NVFP"} 8031.58660459629\n'
    '# HELP vllm:e2e_request_latency_seconds Histogram of e2e request latency.\n'
    '# TYPE vllm:e2e_request_latency_seconds histogram\n'
    'vllm:e2e_request_latency_seconds_count{engine="0",model_name="Qwen3.8_NVFP"} 91.0\n'
    'vllm:e2e_request_latency_seconds_sum{engine="0",model_name="Qwen3.8_NVFP"} 8604.979218482971\n'
    '# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n'
    '# TYPE vllm:cache_config_info gauge\n'
    'vllm:cache_config_info{block_size="1600",cache_dtype="fp8",enable_prefix_caching="False",engine="0",gpu_memory_utilization="0.88",kv_cache_size_tokens="2242627",num_gpu_blocks="1557"} 1.0\n'
    '# HELP process_start_time_seconds Start time of the process since unix epoch.\n'
    '# TYPE process_start_time_seconds gauge\n'
    'process_start_time_seconds 1.78725719225e+09\n'
)


@pytest.fixture(autouse=True)
def reset_vllm_state():
    """Reset module-level vLLM scrape history around every test."""

    # Clear in-place so the BaseLLMCollector aliases stay valid.
    llm._vllm_prev.clear()
    llm._vllm_last_good.clear()
    llm._vllm_config_cache.clear()
    if hasattr(llm, "_vllm_collector"):
        for dq in llm._vllm_collector._req_rates.values():
            dq.clear()
    yield
    # No restore needed – state is per-test and cleared in-place.


def make_vllm_server(body: bytes, calls: list | None = None):
    """Build a side_effect for ``llm.urllib.request.urlopen`` that serves
    a vLLM /metrics endpoint. Unknown URL suffixes raise
    ConnectionRefusedError (auto-mode tests exploit this for "other backend
    down")."""
    def fake_urlopen(url, timeout=None):
        if calls is not None:
            calls.append(url)
        if url.endswith("/metrics"):
            return _http_response(body)
        raise ConnectionRefusedError(f"no route for {url}")
    return fake_urlopen


# --- _parse_prometheus_labeled tests ----------------------------------------

def test_parse_prometheus_labeled_basic():
    from collectors.llm import _parse_prometheus_labeled

    text = (
        '# HELP vllm:num_requests_running desc\n'
        '# TYPE vllm:num_requests_running gauge\n'
        'vllm:num_requests_running{engine="0",model_name="Model"} 7.0\n'
        'vllm:num_requests_waiting{engine="0",model_name="Model"} 2.0\n'
        'process_start_time_seconds 1234.5\n'
        'python_info{implementation="CPython"} 1.0\n'
    )
    result = _parse_prometheus_labeled(text, "vllm:")

    assert "vllm:num_requests_running" in result
    assert "vllm:num_requests_waiting" in result
    assert "process_start_time_seconds" in result
    # Unprefixed non-companion metric must NOT be captured
    assert "python_info" not in result

    entry = result["vllm:num_requests_running"]
    # Key is a tuple of (k, v) pairs, sorted by label name
    key = (("engine", "0"), ("model_name", "Model"))
    assert entry["series"][key] == 7.0
    assert entry["labels"]["engine"] == {"0"}
    assert entry["labels"]["model_name"] == {"Model"}

    # process_start_time_seconds: unlabeled
    pst = result["process_start_time_seconds"]
    assert pst["series"][()] == 1234.5
    assert pst["labels"] == {}


def test_parse_prometheus_labeled_multi_engine():
    from collectors.llm import _parse_prometheus_labeled

    text = (
        'vllm:kv_cache_usage_perc{engine="0",model_name="M"} 0.5\n'
        'vllm:kv_cache_usage_perc{engine="1",model_name="M"} 0.3\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 3.0\n'
        'vllm:num_requests_running{engine="1",model_name="M"} 5.0\n'
    )
    result = _parse_prometheus_labeled(text, "vllm:")

    # Sum across engines
    from collectors.llm import _vllm_sum
    running = _vllm_sum(result.get("vllm:num_requests_running"))
    assert running == 8.0

    # Max across engines
    from collectors.llm import _vllm_max
    kv = _vllm_max(result.get("vllm:kv_cache_usage_perc"))
    assert kv == 0.5


def test_parse_prometheus_labeled_garbage_tolerant():
    from collectors.llm import _parse_prometheus_labeled

    text = (
        "# comment\n"
        "\n"
        "malformed line without value\n"
        "vllm:bad{engine=0} not_a_number\n"
        "vllm:good{engine=\"0\"} 42.0\n"
    )
    result = _parse_prometheus_labeled(text, "vllm:")
    assert "vllm:good" in result
    assert "vllm:bad" not in result


# --- collect_vllm_metrics tests ----------------------------------------------

def test_collect_vllm_happy_path():
    from collectors.llm import collect_vllm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(VLLM_METRICS_SAMPLE.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["status"] == "up"
    assert result["model"] == "Qwen3.8_NVFP"
    assert result["requests_processing"] == 7.0
    assert result["requests_waiting"] == 0.0
    assert result["kv_cache_usage_pct"] == round(0.09575835475578409 * 100, 1)  # 9.6
    assert result["gen_tokens_total"] == 85077.0
    assert result["prompt_tokens_total"] == 1722879.0
    assert result["requests_completed_total"] == 91.0  # sum across finished_reason
    assert result["preemptions_total"] == 0.0
    assert result["sleeping"] is False
    # E2E latency: lifetime mean
    assert result["e2e_latency_seconds"] == round(8604.979218482971 / 91.0, 1)
    # Spec decode accept rate
    assert result["spec_accept_pct"] == round(100.0 * 53617 / 62928, 1)
    # Config parsed
    assert result["config"]["kv_cache_size_tokens"] == 2242627
    assert result["config"]["num_gpu_blocks"] == 1557
    assert result["config"]["block_size"] == 1600
    assert result["config"]["cache_dtype"] == "fp8"
    assert result["config"]["gpu_memory_utilization"] == 0.88
    # Usage (nested counters: total = prompt + gen, NOT + cached)
    assert result["usage"]["total_tokens"] == 1722879 + 85077
    assert result["usage"]["gen_tokens"] == 85077
    assert result["usage"]["uptime_s"] >= 0


def test_collect_vllm_no_vllm_metrics_returns_none():
    from collectors.llm import collect_vllm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(b"some:other_metric 1.0\n")):
        assert collect_vllm_metrics("http://127.0.0.1:9999") is None


def test_collect_vllm_unreachable():
    from collectors.llm import collect_vllm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_vllm_metrics("http://127.0.0.1:9999") is None


def test_collect_vllm_stale_hold():
    """A failed scrape within the hold window returns last data as stale."""
    from collectors.llm import collect_vllm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(VLLM_METRICS_SAMPLE.encode())):
        first = collect_vllm_metrics("http://127.0.0.1:9999")
    assert first is not None and first["status"] == "up"

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        held = collect_vllm_metrics("http://127.0.0.1:9999")
    assert held is not None
    assert held["status"] == "stale"
    assert held["model"] == "Qwen3.8_NVFP"


def test_collect_vllm_stale_expiry():
    """A failed scrape after the 15 s hold window returns None."""
    from collectors.llm import collect_vllm_metrics

    clock = _FakeClock()
    with patch.object(llm.time, "monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(VLLM_METRICS_SAMPLE.encode())):
        assert collect_vllm_metrics("http://127.0.0.1:9999")["status"] == "up"

    clock.advance(16.0)
    with patch.object(llm.time, "monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_vllm_metrics("http://127.0.0.1:9999") is None


def test_collect_vllm_rates_across_two_scrapes():
    """gen/prompt tokens/s from counter deltas over a 1 s gap.

    W20b re-values the prompt assertion (owner-authorized behaviour change):
    the raw fallback is now UNCACHED, so the fixture carries
    `vllm:prompt_tokens_cached_total` and the two counters move by DIFFERENT
    amounts — Δprompt 80 with Δcached 40 over 1 s gives 40.0, not 80.0. Equal
    deltas would make the two numerators interchangeable and leave the
    subtraction untested; a build that drops it reads 80.0 and fails."""
    from collectors.llm import collect_vllm_metrics

    body1 = (
        'vllm:generation_tokens_total{engine="0",model_name="M"} 100.0\n'
        'vllm:prompt_tokens_total{engine="0",model_name="M"} 500.0\n'
        'vllm:prompt_tokens_cached_total{engine="0",model_name="M"} 200.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    body2 = (
        'vllm:generation_tokens_total{engine="0",model_name="M"} 160.0\n'
        'vllm:prompt_tokens_total{engine="0",model_name="M"} 580.0\n'
        'vllm:prompt_tokens_cached_total{engine="0",model_name="M"} 240.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body1.encode())), \
         patch("app.time.monotonic", clock):
        first = collect_vllm_metrics("http://127.0.0.1:9999")
    assert first is not None
    assert "gen_tokens_per_s" not in first  # first scrape: no prev

    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body2.encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    assert second["gen_tokens_per_s"] == 60.0  # 60 tokens / 1 s
    # (Δprompt 80 - Δcached 40) / 1 s: the cached half did no prefill work.
    assert second["prompt_tokens_per_s"] == 40.0


def test_collect_vllm_raw_prompt_rate_excludes_cached():
    """W20b: the raw Δprompt fallback is UNCACHED — Δ`prompt_tokens_total`
    minus Δ`prompt_tokens_cached_total`, mirroring the subset rule of the
    per-request sample (cached ⊂ prompt_tokens_total).

    `rates` must stay empty or the windowed mean overwrites the value under
    test (the `rates` gate, `if rates:` at collectors/llm.py:1261), and a
    fixture that lets a completion sample fire passes on unmutated HEAD. So
    `request_success_total` is held flat at 5 → Δreq == 0 → no sample, and
    the emitted gauge IS the raw fallback: (400 − 390) / 2 s = 5.0. Drop the
    cached subtraction and it reads 200.0 (M2)."""
    from collectors.llm import collect_vllm_metrics

    def body(prompt, cached):
        lines = [
            'vllm:generation_tokens_total{engine="0",model_name="M"} 100.0\n',
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n',
            'vllm:request_success_total{engine="0",model_name="M"} 5.0\n',
            'vllm:time_to_first_token_seconds_sum{engine="0",model_name="M"} 9.0\n',
            'vllm:time_to_first_token_seconds_count{engine="0",model_name="M"} 5.0\n',
        ]
        if cached is not None:
            lines.append(
                'vllm:prompt_tokens_cached_total'
                '{engine="0",model_name="M"} ' + str(cached) + '\n')
        return "".join(lines)

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(500, 0).encode())), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    clock.advance(2.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(900, 390).encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    assert second["prompt_tokens_per_s"] == 5.0


def test_collect_vllm_raw_prompt_rate_omitted_without_cached_counter():
    """W20b (owner decision, option B): on a vLLM build that exposes no
    `vllm:prompt_tokens_cached_total`, the raw prompt rate is OMITTED rather
    than emitted cached-inclusive.

    `–` means unknown everywhere else in this dashboard; the alternative is
    a number that overstates prefill throughput in the flattering direction
    — here 200.0 tok/s for work that was 390/400 KV-cache reads. The pin is
    the prompt key alone: the gen rate from the same scrape must still be
    reported, so a blanket "no rates at all" cannot satisfy this."""
    from collectors.llm import collect_vllm_metrics

    def body(prompt, gen):
        return (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
        )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(500, 100).encode())), \
         patch("app.time.monotonic", clock):
        first = collect_vllm_metrics("http://127.0.0.1:9999")
    assert "prompt_tokens_per_s" not in first  # no prev at all

    clock.advance(2.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(900, 140).encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "prompt_tokens_per_s" not in second
    assert second["gen_tokens_per_s"] == 20.0


def test_collect_vllm_prompt_rate_averages_completed_requests():
    """prompt tokens/s is the mean of the last 5 completed-request windows
    (uncached Δprompt tokens / ΣTTFT), not the spiky per-scrape delta.
    TTFT ≈ prefill + queue time, so a window's sample is that window's
    effective prompt rate.

    W24: the fixture now carries `vllm:prompt_tokens_cached_total` on
    every scrape, because the ring refuses to sample without it (the same
    rule W20b put on the fallback). That is a fixture change, not a
    change to what the test proves — it still pins the ring AVERAGE by
    value. Prompt and cached deliberately move by DIFFERENT amounts every
    window (600/200, then 700/350), so a fixture that ignored the cached
    counter could not reproduce these numbers: 1000.0 is 400 uncached
    tokens over 0.4 s, not 600 over 0.6 s."""
    from collectors.llm import collect_vllm_metrics

    def body(gen, prompt, cached, req, ttft_sum, ttft_count):
        return (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
            f'vllm:prompt_tokens_cached_total{{engine="0",model_name="M"}} {cached}\n'
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(
                   body(0, 0, 0, 0, 0.0, 0).encode())), \
         patch("app.time.monotonic", clock):
        first = collect_vllm_metrics("http://127.0.0.1:9999")
    # First scrape: no prev -> rate omitted
    assert "prompt_tokens_per_s" not in first

    # Window 1: 3 requests, 600 prompt tokens of which 200 cached -> 400
    # uncached, ΣTTFT 0.4 s -> 1000 t/s (the raw cached-inclusive delta
    # would read 600, the uncached one 400 — neither is 1000).
    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(
                   body(10, 600, 200, 3, 0.4, 3).encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")
    assert second["prompt_tokens_per_s"] == 1000.0

    # Window 2: 2 requests, 700 prompt tokens of which 350 cached -> 350
    # uncached, ΣTTFT 0.7 s -> 500 t/s; gauge = mean(1000, 500) = 750
    # (the raw delta would read 700 cached-inclusive, 350 uncached).
    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(
                   body(30, 1300, 550, 5, 1.1, 5).encode())), \
         patch("app.time.monotonic", clock):
        third = collect_vllm_metrics("http://127.0.0.1:9999")
    assert third["prompt_tokens_per_s"] == 750.0


def test_collect_vllm_prompt_rate_ring_omitted_without_cached_counter():
    """W24 (F1): the RING path obeys the same rule as the fallback — with
    no `vllm:prompt_tokens_cached_total` there is no uncached delta, so no
    sample is appended and the key stays omitted even though every window
    completed requests.

    Before W24 the ring appended the bare Δprompt and `if rates:`
    overwrote the omission, so the W20b rule held only while the ring was
    empty — the idle case, where the rate is ~0 anyway. Here the engine
    is busy and cache-heavy: the leak read 1000.0 (and kept reading it on
    the next tick, from the ring) for work that is entirely KV-cache
    reads.

    Pins ABSENCE, not zero: a mutation that appends the sample regardless
    of `d_prompt > 0` must still pass this test, because the rule is
    "unknown", not "no work"."""
    from collectors.llm import collect_vllm_metrics

    def body(prompt, req, ttft_sum, ttft_count):
        # No prompt_tokens_cached_total line anywhere: a build without
        # the counter is the situation this test is about.
        return (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} 10.0\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(0, 0, 0.0, 0).encode())), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    # Window 1: 3 completions, 600 prompt tokens, ΣTTFT 0.4 s. The ring
    # sample would be 1000.0; the raw fallback 600.0. Neither may appear.
    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(
                   body(600, 3, 0.4, 3).encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")
    assert "prompt_tokens_per_s" not in second
    # The rest of the scrape is unaffected: the engine is up, busy and
    # reporting, so a blanket "emit nothing" cannot satisfy this test.
    assert second["status"] == "up"
    assert second["requests_completed_total"] == 3.0
    assert second["ttft_seconds"] == 0.1

    # A second busy window: the ring never fills, so the omission is
    # permanent rather than a first-tick artifact.
    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(
                   body(1200, 6, 0.8, 6).encode())), \
         patch("app.time.monotonic", clock):
        third = collect_vllm_metrics("http://127.0.0.1:9999")
    assert "prompt_tokens_per_s" not in third
    assert third["requests_completed_total"] == 6.0


def test_collect_vllm_counter_reset_rebaselines():
    """A decreasing counter (server restart) yields 0 rate.

    W25 (item 3 / F2) RE-VALUES the prompt assertion DELIBERATELY, under
    the standing authorization — not as collateral. This fixture has no
    ``prompt_tokens_cached_total`` line, so the uncached delta is unknown
    and the reset tick must not fabricate ``0.0`` for a rate it cannot
    compute: the UI counts any non-null value as a contributor, so that
    invented ``0`` suppressed the partial-total disclosure on the one tick
    the sum is genuinely partial. ``gen_tokens_per_s`` keeps its ``0.0``
    (it has no cached operand that could be missing), and the
    cached-present reset below is what now pins the ``0.0`` itself.
    """
    from collectors.llm import collect_vllm_metrics

    llm._vllm_prev["primary"] = {"ts": 1000.0, "gen": 10000.0,
                                     "prompt": 10000.0}
    body = (
        'vllm:generation_tokens_total{engine="0",model_name="M"} 100.0\n'
        'vllm:prompt_tokens_total{engine="0",model_name="M"} 200.0\n'
    )
    clock = _FakeClock(start=1001.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())), \
         patch("app.time.monotonic", clock):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result is not None
    assert result["gen_tokens_per_s"] == 0.0
    assert "prompt_tokens_per_s" not in result, (
        "W25 (F2, M4): a reset on a build with no cached operand omits the "
        "prompt rate; the reset tick's 0.0 is only a measurement when that "
        "rate's operands exist")

    # The same reset with BOTH cached operands present: the operands for
    # the rate exist, so `0.0` ("this window restarted") is still emitted.
    llm._vllm_prev["primary"] = {"ts": 1000.0, "gen": 10000.0,
                                     "prompt": 10000.0, "cached": 4000.0}
    body_cached = body + (
        'vllm:prompt_tokens_cached_total{engine="0",model_name="M"} 80.0\n'
    )
    clock = _FakeClock(start=1001.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body_cached.encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    assert second is not None
    assert second["prompt_tokens_per_s"] == 0.0, (
        "W25: with both cached operands the reset tick's 0.0 stays — the "
        "operand check must not turn the reset path into a blanket omission")


def test_collect_vllm_ring_drained_by_a_stale_gap_on_a_no_cached_build():
    """W25 (F1) — the reproduction shipped as a real test. (It grew out of
    a throwaway script that lived in the gitignored scratch directory and
    fails on W24; that script is not in the repository, so the case lives
    here and nowhere else.)

    W24's chain was "no cached operand ⇒ no sample ⇒ ring empties ⇒ rate
    omitted", and the middle step is false: the ring's only drain sat behind
    ``rate_ok``, so after an outage longer than ``_RATE_MAX_GAP_S`` — the
    NORMAL case, model load is minutes — the clear never ran, ``set_prev``
    then stored the restarted engine's low counters so the decrease
    condition could never fire again, and the unconditional ``if rates:``
    published the pre-outage mean forever, still labelled "last 5 windows".

    Shape: fill the ring on a cached-present build, advance past
    ``_RATE_MAX_GAP_S``, then scrape a restarted engine with no cached
    counter and assert the rate is ABSENT (not a number, not ``0.0``).
    RED when the clear moves back inside ``rate_ok`` (M1)."""
    from collectors.llm import collect_vllm_metrics

    def body(gen, prompt, cached, req, ttft_sum, ttft_count):
        lines = (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
        )
        if cached is not None:
            lines += (f'vllm:prompt_tokens_cached_total{{engine="0",'
                      f'model_name="M"}} {cached}\n')
        lines += (
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        )
        return lines.encode()

    def scrape(clock, payload):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_vllm_server(payload)), \
                patch("app.time.monotonic", clock):
            return collect_vllm_metrics("http://127.0.0.1:9999")

    clock = _FakeClock()
    # 1. a cached-present build, two busy windows: the ring fills.
    scrape(clock, body(0, 0, 0, 0, 0.0, 0))
    clock.advance(1.0)
    second = scrape(clock, body(10, 600, 200, 3, 0.4, 3))
    clock.advance(1.0)
    third = scrape(clock, body(20, 1300, 550, 5, 0.9, 5))
    # The premise of the rest of the test: the ring really did fill.
    assert second["prompt_tokens_per_s"] == 1000.0
    assert third["prompt_tokens_per_s"] == 850.0

    # 2. the engine is down for 60 s (> _RATE_MAX_GAP_S) and comes back
    #    RESTARTED (counters low) on a build with no cached counter.
    clock.advance(60.0)
    after = scrape(clock, body(1, 50, None, 1, 0.1, 1))
    assert "prompt_tokens_per_s" not in after, (
        "W25 (F1): the stale gap must drain the ring; the pre-outage mean "
        f"{after.get('prompt_tokens_per_s')} describes a process that is gone")

    # 3. keep ticking on the no-cached build: the omission is permanent,
    #    not a first-tick artifact (this is the loop that published 850.0
    #    on every tick for the whole life of the dashboard before W25).
    for i in range(4):
        clock.advance(1.0)
        tick = scrape(clock, body(2 + i, 60 + i, None, 1, 0.1, 1))
        assert "prompt_tokens_per_s" not in tick, (
            f"W25 (F1): tick {i} published the pre-outage mean "
            f"{tick.get('prompt_tokens_per_s')} on a build that can no "
            "longer sample")


def test_collect_vllm_ring_drained_by_a_counter_decrease_without_cached():
    """W25 (F1), the other side of the gate: a counter decrease drains the
    ring even on a tick where the cached-operand gate skips the whole rate
    block. On the W24 code the clear lived inside
    ``if prompt_total < prev["prompt"]`` — inside ``rate_ok``, and reached
    only because that branch emitted its own ``0.0``; moving the drain next
    to the cached operand check (the other gate this week opens) would
    silently keep pre-restart history."""
    from collectors.llm import collect_vllm_metrics

    def body(gen, prompt, cached, req, ttft_sum, ttft_count):
        lines = (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
        )
        if cached is not None:
            lines += (f'vllm:prompt_tokens_cached_total{{engine="0",'
                      f'model_name="M"}} {cached}\n')
        lines += (
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        )
        return lines.encode()

    def scrape(clock, payload):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_vllm_server(payload)), \
                patch("app.time.monotonic", clock):
            return collect_vllm_metrics("http://127.0.0.1:9999")

    clock = _FakeClock()
    scrape(clock, body(0, 0, 0, 0, 0.0, 0))
    clock.advance(1.0)
    scrape(clock, body(10, 600, 200, 3, 0.4, 3))
    clock.advance(1.0)
    assert scrape(clock, body(20, 1300, 550, 5, 0.9, 5))["prompt_tokens_per_s"] == 850.0

    # Restart INSIDE the rate window (no stale gap to blame) on a build
    # that has since lost the cached counter: nothing may be published.
    clock.advance(1.0)
    after = scrape(clock, body(1, 40, None, 1, 0.1, 1))
    assert "prompt_tokens_per_s" not in after, (
        "W25 (F1): the counter decrease must drain the ring outside the "
        "cached-operand gate")


def test_collect_vllm_ring_holds_its_mean_across_a_short_idle_gap():
    """W25 scopes the drain, so that the F1 fix cannot "pass" by clearing
    on every non-sampling tick: an engine that is simply idle produces no
    sample and keeps publishing the last mean, which is the behaviour
    ``documentation/llm-backends.md`` documents ("persists indefinitely
    whenever no window sample can be produce"). Only a gap longer than
    ``_RATE_MAX_GAP_S`` or a counter decrease drains it."""
    from collectors.llm import collect_vllm_metrics

    def body(gen, prompt, cached, req, ttft_sum, ttft_count):
        return (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
            f'vllm:prompt_tokens_cached_total{{engine="0",model_name="M"}} {cached}\n'
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        ).encode()

    def scrape(clock, payload):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_vllm_server(payload)), \
                patch("app.time.monotonic", clock):
            return collect_vllm_metrics("http://127.0.0.1:9999")

    clock = _FakeClock()
    scrape(clock, body(0, 0, 0, 0, 0.0, 0))
    clock.advance(1.0)
    scrape(clock, body(10, 600, 200, 3, 0.4, 3))
    clock.advance(1.0)
    scrape(clock, body(20, 1300, 550, 5, 0.9, 5))

    # Idle windows, scraped inside the rate window: no new sample, and the
    # ring's mean survives.
    for _ in range(3):
        clock.advance(1.0)
        idle = scrape(clock, body(20, 1300, 550, 5, 0.9, 5))
        assert idle["prompt_tokens_per_s"] == 850.0


def test_collect_vllm_ring_clamps_a_backwards_cached_counter():
    """W25 (F6): the ring subtracts the cached delta with the SAME clamp as
    the raw fallback. Without the inner `max(0.0, ...)` a cached counter
    that steps backwards while prompt grows makes the subtraction ADD
    tokens, and the outer clamp cannot catch it — it only floors the
    result at 0. Here prompt grows by 100 while cached drops by 400: the
    sample is 100 uncached tokens over 0.4 s = 250.0, not 500/0.4 = 1250.0
    (which is what the unclamped subtraction yields)."""
    from collectors.llm import collect_vllm_metrics

    def body(gen, prompt, cached, req, ttft_sum, ttft_count):
        return (
            f'vllm:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
            f'vllm:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
            f'vllm:prompt_tokens_cached_total{{engine="0",model_name="M"}} {cached}\n'
            f'vllm:request_success_total{{engine="0",model_name="M"}} {req}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0",model_name="M"}} {ttft_sum}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0",model_name="M"}} {ttft_count}\n'
        ).encode()

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(0, 1000, 500, 1, 0.5, 1))), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body(10, 1100, 100, 2, 0.9, 2))), \
         patch("app.time.monotonic", clock):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result["prompt_tokens_per_s"] == 250.0, (
        "W25 (F6): the ring must clamp the cached delta at 0 like the "
        "fallback does")


def test_collect_vllm_rate_window_too_short():
    """elapsed < 0.5 s: rate is omitted."""
    from collectors.llm import collect_vllm_metrics

    body1 = 'vllm:generation_tokens_total{engine="0",model_name="M"} 100.0\n'
    body2 = 'vllm:generation_tokens_total{engine="0",model_name="M"} 160.0\n'

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body1.encode())), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    clock.advance(0.2)  # < 0.5 s
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body2.encode())), \
         patch("app.time.monotonic", clock):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "gen_tokens_per_s" not in result


def test_collect_vllm_rate_window_too_long():
    """elapsed > 15 s: rate is omitted (gauges still present)."""
    from collectors.llm import collect_vllm_metrics

    body1 = 'vllm:generation_tokens_total{engine="0",model_name="M"} 100.0\n'
    body2 = 'vllm:generation_tokens_total{engine="0",model_name="M"} 160.0\n'

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body1.encode())), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    clock.advance(16.0)  # > 15 s
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body2.encode())), \
         patch("app.time.monotonic", clock):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "gen_tokens_per_s" not in result
    assert result["gen_tokens_total"] == 160.0  # gauge still present


def test_collect_vllm_prefix_cache_omitted_at_zero():
    """prefix_cache_hit_pct omitted when queries == 0."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:prefix_cache_queries_total{engine="0",model_name="M"} 0.0\n'
        'vllm:prefix_cache_hits_total{engine="0",model_name="M"} 0.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "prefix_cache_hit_pct" not in result


def test_collect_vllm_prefix_cache_populated():
    """prefix_cache_hit_pct = 100 * hits / queries when queries > 0."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:prefix_cache_queries_total{engine="0",model_name="M"} 1000.0\n'
        'vllm:prefix_cache_hits_total{engine="0",model_name="M"} 250.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result["prefix_cache_hit_pct"] == 25.0


def test_collect_vllm_ttft_windowed_mean():
    """TTFT windowed mean = Δsum/Δcount; omitted when Δcount ≤ 0."""
    from collectors.llm import collect_vllm_metrics

    body1 = (
        'vllm:time_to_first_token_seconds_sum{engine="0",model_name="M"} 100.0\n'
        'vllm:time_to_first_token_seconds_count{engine="0",model_name="M"} 10.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    body2 = (
        'vllm:time_to_first_token_seconds_sum{engine="0",model_name="M"} 200.0\n'
        'vllm:time_to_first_token_seconds_count{engine="0",model_name="M"} 15.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body1.encode())), \
         patch("app.time.monotonic", clock):
        first = collect_vllm_metrics("http://127.0.0.1:9999")
    assert "ttft_seconds" not in first  # no prev

    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body2.encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    # Δsum = 100, Δcount = 5 → mean = 20.0 s
    assert second["ttft_seconds"] == 20.0


def test_collect_vllm_ttft_no_lifetime_fallback():
    """No TTFT on first scrape (no lifetime fallback)."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:time_to_first_token_seconds_sum{engine="0",model_name="M"} 100.0\n'
        'vllm:time_to_first_token_seconds_count{engine="0",model_name="M"} 10.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "ttft_seconds" not in result


def test_collect_vllm_itl_windowed_mean():
    """ITL windowed mean × 1000 → ms; omitted when Δcount ≤ 0."""
    from collectors.llm import collect_vllm_metrics

    body1 = (
        'vllm:inter_token_latency_seconds_sum{engine="0",model_name="M"} 1000.0\n'
        'vllm:inter_token_latency_seconds_count{engine="0",model_name="M"} 100.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    body2 = (
        'vllm:inter_token_latency_seconds_sum{engine="0",model_name="M"} 3000.0\n'
        'vllm:inter_token_latency_seconds_count{engine="0",model_name="M"} 200.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body1.encode())), \
         patch("app.time.monotonic", clock):
        collect_vllm_metrics("http://127.0.0.1:9999")

    clock.advance(1.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body2.encode())), \
         patch("app.time.monotonic", clock):
        second = collect_vllm_metrics("http://127.0.0.1:9999")

    # Δsum = 2000, Δcount = 100 → mean = 20.0 s → 20000 ms
    assert second["itl_ms"] == 20000.0


def test_collect_vllm_sleep_state_omitted_when_absent():
    """engine_sleep_state absent → sleeping key omitted."""
    from collectors.llm import collect_vllm_metrics

    body = 'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "sleeping" not in result


def test_collect_vllm_sleep_state_weights_offloaded():
    """engine_sleep_state with weights_offloaded=1 → sleeping=True."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:num_requests_running{engine="0",model_name="M"} 0.0\n'
        'vllm:engine_sleep_state{engine="0",model_name="M",sleep_state="awake"} 0.0\n'
        'vllm:engine_sleep_state{engine="0",model_name="M",sleep_state="weights_offloaded"} 1.0\n'
        'vllm:engine_sleep_state{engine="0",model_name="M",sleep_state="discard_all"} 0.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result["sleeping"] is True


def test_collect_vllm_spec_accept_omitted_when_draft_zero():
    """spec_accept_pct omitted when draft == 0."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="M"} 0.0\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="M"} 0.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert "spec_accept_pct" not in result


def test_collect_vllm_config_none_values_omitted():
    """cache_config_info label values that are the literal string "None"
    are omitted from the config dict."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
        'vllm:cache_config_info{block_size="1600",cache_dtype="fp8",'
        'enable_prefix_caching="False",engine="0",'
        'gpu_memory_utilization="None",kv_cache_size_tokens="1000",'
        'num_gpu_blocks="100"} 1.0\n'
    )
    llm._vllm_config_cache = {}  # bypass 30s cache
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result["config"]["block_size"] == 1600
    assert result["config"]["num_gpu_blocks"] == 100
    assert result["config"]["kv_cache_size_tokens"] == 1000
    assert result["config"]["cache_dtype"] == "fp8"
    assert "gpu_memory_utilization" not in result["config"]


def test_collect_vllm_usage_nested_counters():
    """vLLM usage: total = prompt + gen (nested: cached ⊂ prompt)."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:prompt_tokens_total{engine="0",model_name="M"} 10000.0\n'
        'vllm:generation_tokens_total{engine="0",model_name="M"} 5000.0\n'
        'vllm:prompt_tokens_cached_total{engine="0",model_name="M"} 3000.0\n'
        'process_start_time_seconds 1000000.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())), \
         patch("app.time.time", return_value=1001000.0):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    usage = result["usage"]
    assert usage["total_tokens"] == 15000  # prompt + gen (NOT + cached)
    assert usage["gen_tokens"] == 5000
    assert usage["prompt_cached_pct"] == 30.0  # 3000/10000
    assert usage["uptime_s"] == 1000


def test_collect_vllm_version_skew_aliases():
    """Legacy metric names are used when current names are absent."""
    from collectors.llm import collect_vllm_metrics

    body = (
        'vllm:gpu_cache_usage_perc{engine="0",model_name="M"} 0.5\n'
        'vllm:num_prompt_tokens{engine="0",model_name="M"} 1000.0\n'
        'vllm:num_generation_tokens{engine="0",model_name="M"} 500.0\n'
        'vllm:num_requests_running{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_vllm_server(body.encode())):
        result = collect_vllm_metrics("http://127.0.0.1:9999")

    assert result["kv_cache_usage_pct"] == 50.0  # 0.5 × 100
    assert result["prompt_tokens_total"] == 1000.0
    assert result["gen_tokens_total"] == 500.0


# --- _collect_llm fallback matrix (oracle R2) --------------------------------

def test_collect_llm_both_up_vllm_wins():
    """auto mode: both vLLM and llama up → vLLM wins, llama not scraped."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")

    vllm_body = VLLM_METRICS_SAMPLE.encode()
    llama_body = LLAMA_METRICS_SAMPLE.encode()
    calls: list[str] = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        if url.endswith("/metrics"):
            if "9998" in url:
                return _http_response(vllm_body)
            return _http_response(llama_body)
        if url.endswith("/props"):
            return _http_response(b'{"model_path": "/models/x.gguf", "total_slots": 1}')
        if url.endswith("/slots"):
            return _http_response(b"[]")
        if url.endswith("/health"):
            return _http_response(b'{"status":"ok"}')
        raise ConnectionRefusedError(f"no route for {url}")

    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "vllm"
    assert data["model"] == "Qwen3.8_NVFP"
    # llama was NOT scraped (only vllm /metrics called)
    assert not any("9999" in c for c in calls)


def test_collect_llm_only_vllm_up():
    """auto mode: only vLLM up → vLLM returned."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    vllm_body = VLLM_METRICS_SAMPLE.encode()

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics") and "9998" in url:
            return _http_response(vllm_body)
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "vllm"


def test_collect_llm_only_llama_up():
    """auto mode: vLLM down, llama up → llama returned."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    llama_body = LLAMA_METRICS_SAMPLE.encode()

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics") and "9999" in url:
            return _http_response(llama_body)
        if url.endswith("/props") and "9999" in url:
            return _http_response(b'{"model_path": "/models/x.gguf", "total_slots": 1}')
        if url.endswith("/slots") and "9999" in url:
            return _http_response(b"[]")
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "llama"
    assert data["model"] == "x.gguf"


def test_collect_llm_both_down_returns_none():
    """auto mode: both down → None."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("both down")):
        data = collector._collect_llm()

    assert data is None


def test_collect_llm_vllm_stale_stays_vllm():
    """vLLM within stale-hold returns non-None → stays vLLM (stale)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    vllm_body = VLLM_METRICS_SAMPLE.encode()

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics") and "9998" in url:
            return _http_response(vllm_body)
        raise ConnectionRefusedError("down")

    # First: vLLM up
    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()
    assert data["backend"] == "vllm" and data["status"] == "up"

    # Second: vLLM down, within stale-hold → still vLLM (stale)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        data = collector._collect_llm()
    assert data is not None
    assert data["backend"] == "vllm"
    assert data["status"] == "stale"


def test_collect_llm_vllm_recovers_returns_to_vllm():
    """vLLM down >15 s → llama; vLLM recovers → selection flips back to vLLM."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    vllm_body = VLLM_METRICS_SAMPLE.encode()
    llama_body = LLAMA_METRICS_SAMPLE.encode()

    def up_vllm_down_llama(url, timeout=None):
        if url.endswith("/metrics") and "9998" in url:
            return _http_response(vllm_body)
        raise ConnectionRefusedError("down")

    def down_vllm_up_llama(url, timeout=None):
        if "9998" in url:
            raise ConnectionRefusedError("vLLM down")
        if url.endswith("/metrics"):
            return _http_response(llama_body)
        if url.endswith("/props"):
            return _http_response(
                b'{"model_path": "/models/x.gguf", "total_slots": 1}')
        if url.endswith("/slots"):
            return _http_response(b"[]")
        raise ConnectionRefusedError(f"no route for {url}")

    clock = _FakeClock()
    # 1. vLLM up
    with patch("collectors.llm.urllib.request.urlopen", side_effect=up_vllm_down_llama), \
         patch("app.time.monotonic", clock):
        data = collector._collect_llm()
    assert data is not None
    assert data["backend"] == "vllm"

    # 2. vLLM down beyond the 15 s stale-hold → fall through to llama
    clock.advance(16.0)
    with patch("collectors.llm.urllib.request.urlopen", side_effect=down_vllm_up_llama), \
         patch("app.time.monotonic", clock):
        data = collector._collect_llm()
    assert data is not None
    assert data["backend"] == "llama"

    # 3. vLLM recovers → selection flips back to vLLM
    with patch("collectors.llm.urllib.request.urlopen", side_effect=up_vllm_down_llama), \
         patch("app.time.monotonic", clock):
        data = collector._collect_llm()
    assert data is not None
    assert data["backend"] == "vllm"


def test_collect_llm_pinned_llama_ignores_vllm():
    """Pinned --llm-backend llama: vLLM URL is never scraped."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="llama")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    llama_body = LLAMA_METRICS_SAMPLE.encode()
    calls: list[str] = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        if url.endswith("/metrics") and "9999" in url:
            return _http_response(llama_body)
        if url.endswith("/props") and "9999" in url:
            return _http_response(b'{"model_path": "/models/x.gguf", "total_slots": 1}')
        if url.endswith("/slots") and "9999" in url:
            return _http_response(b"[]")
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "llama"
    # vLLM was NOT scraped
    assert not any("9998" in c for c in calls)


def test_collect_llm_pinned_vllm_ignores_llama():
    """Pinned --llm-backend vllm: llama URL is never scraped."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="vllm")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.llama_url = "http://127.0.0.1:9999"

    vllm_body = VLLM_METRICS_SAMPLE.encode()
    calls: list[str] = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        if url.endswith("/metrics") and "9998" in url:
            return _http_response(vllm_body)
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "vllm"
    # llama was NOT scraped
    assert not any("9999" in c for c in calls)


def test_collect_llm_disabled_returns_none():
    """--no-llama: _collect_llm returns None without any scraping."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)

    with patch("collectors.llm.urllib.request.urlopen") as fake_urlopen:
        fake_urlopen.side_effect = ConnectionRefusedError("must not be called")
        data = collector._collect_llm()

    assert data is None
    assert fake_urlopen.call_count == 0


# --- Snapshot schema tests ---------------------------------------------------

def test_snapshot_schema_llm_key_singular():
    """Exactly one backend in llm; no llama key; llm_enabled present."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="vllm")
    collector.vllm_url = "http://127.0.0.1:9998"

    vllm_body = VLLM_METRICS_SAMPLE.encode()

    def fake_urlopen(url, timeout=None):
        if url.endswith("/metrics") and "9998" in url:
            return _http_response(vllm_body)
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
         patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics", return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        # Populate _llm_latest the way the LLM thread would (this test
        # calls _collect() directly without starting the threads).
        collector._llm_latest = [
            collector._collect_one(collector._targets_snapshot()[0])]
        snapshot = collector._collect()

    assert "llm" in snapshot
    assert "llama" not in snapshot
    assert "llm_enabled" in snapshot
    assert snapshot["llm"]["backend"] == "vllm"
    assert "backend" in snapshot["llm"]


# ---------------------------------------------------------------------------
# JetPack platform detection + integrated-GPU collection
# ---------------------------------------------------------------------------

_MEMINFO_16GB = (
    "MemTotal:        16777216 kB\n"
    "MemFree:         2000000 kB\n"
    "MemAvailable:     8388608 kB\n"
)


@pytest.fixture
def platform_env(tmp_path, monkeypatch):
    """Point all platform-detection inputs at an empty tmp tree, reset the
    lazy platform globals, and pin a deterministic non-tegra kernel."""

    monkeypatch.setattr(gpu_mod, "_PLATFORM", None)
    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", None)
    dt = tmp_path / "dt"
    dt.mkdir()
    monkeypatch.setattr(gpu_mod, "_DT_MODEL_PATHS", (str(dt / "model"),))
    monkeypatch.setattr(gpu_mod, "_DT_COMPATIBLE_PATHS", (str(dt / "compatible"),))
    monkeypatch.setattr(gpu_mod, "_NV_TEGRA_RELEASE_PATH", str(tmp_path / "nv_tegra_release"))
    monkeypatch.setattr("platform.release", lambda: "6.8.0-test")
    return SimpleNamespace(
        model=dt / "model",
        compatible=dt / "compatible",
        nv_tegra_release=tmp_path / "nv_tegra_release",
    )


@pytest.fixture
def jetson_env(tmp_path, monkeypatch):
    """Reset jetson globals to a known state; provide empty fake sysfs dirs
    and a 16 GiB unified-pool meminfo (8 GiB available → 50 % used)."""

    monkeypatch.setattr(gpu_mod, "_PLATFORM", "jetson")
    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "orin")
    monkeypatch.setattr(gpu_mod, "_jetson_devfreq_cache", None)
    monkeypatch.setattr(gpu_mod, "_jetson_mode_logged", True)  # keep logs quiet
    devfreq = tmp_path / "devfreq"
    devfreq.mkdir()
    thermal = tmp_path / "thermal"
    thermal.mkdir()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(_MEMINFO_16GB)

    def args():
        return dict(
            devfreq_dir=str(devfreq),
            meminfo_path=str(meminfo),
            thermal_dir=str(thermal),
        )

    return SimpleNamespace(devfreq=devfreq, thermal=thermal, meminfo=meminfo, args=args)


def _add_gpu_node(env, name="17000000.gpu", load=None, cur_freq=None):
    node = env.devfreq / name
    node.mkdir()
    if cur_freq is not None:
        (node / "cur_freq").write_text(f"{cur_freq}\n")
    if load is not None:
        (node / "device").mkdir()
        (node / "device" / "load").write_text(f"{load}\n")
    return node


def _add_zone(env, idx, ztype, temp):
    zone = env.thermal / f"thermal_zone{idx}"
    zone.mkdir()
    (zone / "type").write_text(f"{ztype}\n")
    (zone / "temp").write_text(f"{temp}\n")
    return zone


# -- platform detection ------------------------------------------------------


def test_platform_desktop_no_signals(platform_env):

    assert gpu_mod._init_platform() == "desktop"
    assert gpu_mod._JETSON_SOC == "unknown"


def test_platform_model_jetson(platform_env):

    platform_env.model.write_bytes(b"NVIDIA Jetson AGX Orin Developer Kit\x00")
    assert gpu_mod._init_platform() == "jetson"


def test_platform_model_orin_nx_without_jetson_word(platform_env):
    """Vendor-board model string without the literal "Jetson" (oracle m5)."""

    platform_env.model.write_bytes(b"NVIDIA Orin NX Developer Kit\x00")
    assert gpu_mod._init_platform() == "jetson"


def test_platform_model_thor_without_nvidia_is_desktop(platform_env):
    """Custom board with "thor" in the model but no nvidia co-occurrence →
    desktop (oracle m1 false-positive guard)."""

    platform_env.model.write_bytes(b"Acme Thor Developer Board\x00")
    assert gpu_mod._init_platform() == "desktop"


def test_platform_compatible_only(platform_env):

    platform_env.compatible.write_bytes(
        b"nvidia,p4071-0000+p3834-0008\x00nvidia,tegra264\x00"
    )
    assert gpu_mod._init_platform() == "jetson"
    assert gpu_mod._JETSON_SOC == "thor"


def test_platform_nv_tegra_release_fallback(platform_env):

    platform_env.nv_tegra_release.write_text(
        "# R38 (release), REVISION: 2.1, GCID: 1234567, EABI: aarch64\n"
    )
    assert gpu_mod._init_platform() == "jetson"
    assert gpu_mod._JETSON_SOC == "unknown"


def test_platform_tegra_kernel_fallback(platform_env, monkeypatch):

    monkeypatch.setattr("platform.release", lambda: "6.8.12-1021-tegra")
    assert gpu_mod._init_platform() == "jetson"


def test_platform_unreadable_model_file_skipped(platform_env):
    """An unreadable model path (a directory) is an OSError → skipped."""

    platform_env.model.mkdir()  # open() raises IsADirectoryError
    assert gpu_mod._init_platform() == "desktop"


def test_platform_result_cached(platform_env):
    """Detection runs once; later file changes do not re-detect."""

    assert gpu_mod._init_platform() == "desktop"
    platform_env.model.write_bytes(b"NVIDIA Jetson AGX Orin Developer Kit\x00")
    assert gpu_mod._init_platform() == "desktop"
    assert gpu_mod._JETSON_SOC == "unknown"


# -- SoC parse + board label ---------------------------------------------------


def test_soc_from_compatible_tegra264_is_thor():
    from collectors.gpu import _soc_from_compatible

    assert _soc_from_compatible(b"nvidia,p4071+p3834\x00nvidia,tegra264\x00") == "thor"


def test_soc_from_compatible_tegra234_is_orin():
    from collectors.gpu import _soc_from_compatible

    assert _soc_from_compatible(b"nvidia,orin-nx-nv\x00nvidia,tegra234\x00") == "orin"


def test_soc_from_compatible_garbage_is_unknown():
    from collectors.gpu import _soc_from_compatible

    assert _soc_from_compatible(b"nvidia,tegra210\x00") == "unknown"
    assert _soc_from_compatible(b"") == "unknown"


def test_board_label_soc_names(platform_env, monkeypatch):

    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "thor")
    assert gpu_mod._jetson_board_label() == "NVIDIA Thor"
    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "orin")
    assert gpu_mod._jetson_board_label() == "NVIDIA Orin"
    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "unknown")
    platform_env.model.write_bytes(b"NVIDIA Jetson AGX Thor Developer Kit\x00")
    assert gpu_mod._jetson_board_label() == "NVIDIA Jetson AGX Thor Developer Kit"
    platform_env.model.write_bytes(b"")
    assert gpu_mod._jetson_board_label() == "NVIDIA Jetson"


# -- jetson collector ----------------------------------------------------------


def test_jetson_orin_happy_path(jetson_env):
    from collectors.gpu import collect_jetson_gpu_metrics

    _add_gpu_node(jetson_env, load=420, cur_freq=1_365_000_000)
    _add_zone(jetson_env, 1, "gpu-thermal", 54_500)
    result = collect_jetson_gpu_metrics(**jetson_env.args())

    assert len(result) == 1
    gpu = result[0]
    assert gpu["index"] == 0
    assert gpu["name"] == "NVIDIA Orin"
    assert gpu["memory_unified"] is True
    assert gpu["utilization_pct"] == 42.0
    assert gpu["memory_total_gb"] == 16.0
    assert gpu["memory_used_gb"] == 8.0
    assert gpu["memory_pct"] == 50.0
    assert gpu["temperature_c"] == 54.5
    assert gpu["graphics_clock_mhz"] == 1365.0
    # Intentionally absent on JetPack (renderer-tolerated)
    for key in ("pci_bus_id", "board_vendor", "throttle", "power_w",
                "power_limit_w"):
        assert key not in gpu


def test_jetson_util_prefers_load_file_over_smi(jetson_env, no_real_nvidia,
                                                monkeypatch):
    """Capability rule: a devfreq node with device/load wins even on Thor."""

    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "thor")
    _add_gpu_node(jetson_env, name="gpu-gpc-0", load=330, cur_freq=1_500_000_000)
    no_real_nvidia.return_value = MagicMock(stdout="99\n")
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert gpu["utilization_pct"] == 33.0
    assert gpu["name"] == "NVIDIA Thor"
    no_real_nvidia.assert_not_called()


def test_jetson_thor_util_from_nvidia_smi(jetson_env, no_real_nvidia,
                                          monkeypatch):
    """Thor without device/load falls back to nvidia-smi (tolerant parse)."""

    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "thor")
    _add_gpu_node(jetson_env, name="gpu-gpc-0", cur_freq=1_500_000_000)
    no_real_nvidia.return_value = MagicMock(stdout="73\n")
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert gpu["utilization_pct"] == 73.0
    assert gpu["graphics_clock_mhz"] == 1500.0
    no_real_nvidia.assert_called_once()


def test_jetson_thor_nvidia_smi_na_omits_util(jetson_env, no_real_nvidia,
                                              monkeypatch):

    monkeypatch.setattr(gpu_mod, "_JETSON_SOC", "thor")
    _add_gpu_node(jetson_env, name="gpu-gpc-0", cur_freq=1_500_000_000)
    _add_zone(jetson_env, 1, "gpu-thermal", 49_000)
    no_real_nvidia.return_value = MagicMock(stdout="N/A\n")
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert "utilization_pct" not in gpu
    # Everything else still present
    assert gpu["graphics_clock_mhz"] == 1500.0
    assert gpu["temperature_c"] == 49.0
    assert gpu["memory_pct"] == 50.0


def test_jetson_orin_no_node_omits_util_not_zero(jetson_env, no_real_nvidia):
    """Late-boot Orin (no devfreq node yet): util omitted, never 0, never CLI."""

    _add_zone(jetson_env, 1, "gpu-thermal", 45_000)
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert "utilization_pct" not in gpu
    assert "graphics_clock_mhz" not in gpu
    assert gpu["temperature_c"] == 45.0
    no_real_nvidia.assert_not_called()


def test_jetson_devfreq_late_boot_not_cached_absent(jetson_env):
    """Node absent on tick 1, present on tick 2 → picked up (no cached
    absence)."""

    first = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]
    assert "utilization_pct" not in first

    _add_gpu_node(jetson_env, load=500, cur_freq=1_000_000_000)
    second = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]
    assert second["utilization_pct"] == 50.0
    assert second["graphics_clock_mhz"] == 1000.0
    assert gpu_mod._jetson_devfreq_cache == "17000000.gpu"


def test_jetson_devfreq_strict_pattern(jetson_env):
    """Non-matching devfreq names are ignored (no loose 'contains gpu')."""

    _add_gpu_node(jetson_env, name="foo-gpu-bar", cur_freq=1_000_000_000)
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert "graphics_clock_mhz" not in gpu
    assert "utilization_pct" not in gpu
    assert gpu_mod._jetson_devfreq_cache is None


def test_jetson_thermal_max_and_filtering(jetson_env):

    _add_zone(jetson_env, 0, "tj-thermal", 90_000)      # wrong type
    _add_zone(jetson_env, 1, "gpu-thermal", -256_000)   # no sensor
    _add_zone(jetson_env, 2, "gpu-thermal", 50_000)
    _add_zone(jetson_env, 3, "gpu-thermal", 61_000)
    _add_zone(jetson_env, 4, "cpu-thermal", 99_000)     # wrong type
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert gpu["temperature_c"] == 61.0


def test_jetson_thermal_zone_missing_temp_skipped(jetson_env):

    zone = jetson_env.thermal / "thermal_zone5"
    zone.mkdir()
    (zone / "type").write_text("gpu-thermal\n")  # no temp file
    _add_zone(jetson_env, 6, "gpu-thermal", 44_000)
    gpu = gpu_mod.collect_jetson_gpu_metrics(**jetson_env.args())[0]

    assert gpu["temperature_c"] == 44.0


def test_jetson_meminfo_missing_omits_mem_keys(jetson_env):

    gpu = gpu_mod.collect_jetson_gpu_metrics(
        devfreq_dir=str(jetson_env.devfreq),
        meminfo_path=str(jetson_env.meminfo.parent / "no_meminfo"),
        thermal_dir=str(jetson_env.thermal),
    )[0]

    for key in ("memory_total_gb", "memory_used_gb", "memory_pct"):
        assert key not in gpu
    assert gpu["memory_unified"] is True


def test_jetson_all_absent_never_raises(jetson_env):

    gpu = gpu_mod.collect_jetson_gpu_metrics(
        devfreq_dir=str(jetson_env.devfreq),  # empty dir
        meminfo_path=str(jetson_env.meminfo.parent / "no_meminfo"),
        thermal_dir=str(jetson_env.thermal),  # empty dir
    )[0]

    assert gpu == {"index": 0, "name": "NVIDIA Orin", "memory_unified": True}


# -- collect_gpu_metrics gate --------------------------------------------------


def test_gpu_metrics_gate_jetson_skips_desktop_paths(jetson_env, no_real_nvidia,
                                                    monkeypatch):
    """Platform "jetson" ⇒ _gpu_pynvml and _gpu_cli are never called."""

    calls = []
    monkeypatch.setattr(gpu_mod, "_gpu_pynvml",
                        lambda: calls.append("pynvml") or [{"index": 9}])
    monkeypatch.setattr(gpu_mod, "_gpu_cli",
                        lambda: calls.append("cli") or [{"index": 9}])
    # The no-arg call inside collect_gpu_metrics() binds the path defaults at
    # def-time, so re-pointing the module constants is inert - patch the
    # function's __defaults__ instead (keeps the test hermetic: the fake
    # meminfo below is what feeds the assertions, not the host's /sys).
    monkeypatch.setattr(
        gpu_mod.collect_jetson_gpu_metrics, "__defaults__",
        (str(jetson_env.devfreq), str(jetson_env.meminfo),
         str(jetson_env.thermal)))
    result = gpu_mod.collect_gpu_metrics()

    assert calls == []
    no_real_nvidia.assert_not_called()
    assert len(result) == 1
    assert result[0]["name"] == "NVIDIA Orin"
    assert result[0]["memory_unified"] is True
    # Fake 16 GiB pool, 8 GiB available -> proves the fixture paths are live.
    assert result[0]["memory_pct"] == 50.0


def test_gpu_metrics_gate_desktop_unchanged(platform_env, no_real_nvidia,
                                            monkeypatch):

    assert gpu_mod._init_platform() == "desktop"
    monkeypatch.setattr(gpu_mod, "_gpu_pynvml", lambda: [{"index": 0, "name": "fake"}])
    result = gpu_mod.collect_gpu_metrics()

    # Desktop path now tags each card with its vendor
    assert result == [{"index": 0, "name": "fake", "vendor": "nvidia"}]
    no_real_nvidia.assert_not_called()


def test_gpu_metrics_jetson_mode_logged_once(jetson_env, monkeypatch, caplog):

    monkeypatch.setattr(gpu_mod, "_jetson_mode_logged", False)
    with caplog.at_level(logging.INFO):
        gpu_mod.collect_gpu_metrics()
        gpu_mod.collect_gpu_metrics()

    msgs = [r.getMessage() for r in caplog.records]
    assert sum("GPU mode: jetson (SoC: orin)" in m for m in msgs) == 1


# ---------------------------------------------------------------------------
# LiteLLM collector tests
# ---------------------------------------------------------------------------

# Trimmed fixture mirroring a real LiteLLM proxy /metrics body (prometheus
# callback enabled). Counters carry the prometheus_client `_total` suffix;
# two label series exercise the sum-across-deployments path.
LITELLM_METRICS_SAMPLE = (
    '# HELP litellm_in_flight_requests Number of HTTP requests currently in-flight.\n'
    '# TYPE litellm_in_flight_requests gauge\n'
    'litellm_in_flight_requests 3.0\n'
    '# HELP litellm_output_tokens_metric Total output tokens.\n'
    '# TYPE litellm_output_tokens_metric counter\n'
    'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0\n'
    'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0\n'
    '# HELP litellm_input_tokens_metric Total input tokens.\n'
    '# TYPE litellm_input_tokens_metric counter\n'
    'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0\n'
    '# HELP litellm_input_cached_tokens_metric Provider-reported cached input tokens.\n'
    '# TYPE litellm_input_cached_tokens_metric counter\n'
    'litellm_input_cached_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 9876.5\n'
    '# HELP litellm_proxy_total_requests_metric Total requests made to the proxy.\n'
    '# TYPE litellm_proxy_total_requests_metric counter\n'
    'litellm_proxy_total_requests_metric_total{requested_model="llama-3.1-8b",status_code="200"} 42.0\n'
    '# HELP litellm_proxy_failed_requests_metric Failed responses from the proxy.\n'
    '# TYPE litellm_proxy_failed_requests_metric counter\n'
    'litellm_proxy_failed_requests_metric_total{exception_class="Timeout",requested_model="llama-3.1-8b"} 2.0\n'
    '# HELP litellm_spend_metric Total spend.\n'
    '# TYPE litellm_spend_metric counter\n'
    'litellm_spend_metric_total{requested_model="llama-3.1-8b"} 0.123456\n'
    '# HELP litellm_llm_api_time_to_first_token_metric Time to first token (streaming).\n'
    '# TYPE litellm_llm_api_time_to_first_token_metric histogram\n'
    'litellm_llm_api_time_to_first_token_metric_sum{requested_model="llama-3.1-8b"} 12.5\n'
    'litellm_llm_api_time_to_first_token_metric_count{requested_model="llama-3.1-8b"} 10.0\n'
    '# HELP litellm_request_total_latency_metric End-to-end request latency.\n'
    '# TYPE litellm_request_total_latency_metric histogram\n'
    'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0\n'
    'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0\n'
    '# HELP litellm_llm_api_latency_metric LLM API call latency.\n'
    '# TYPE litellm_llm_api_latency_metric histogram\n'
    'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0\n'
    'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0\n'
    '# HELP process_start_time_seconds Start time of the process since unix epoch.\n'
    '# TYPE process_start_time_seconds gauge\n'
    'process_start_time_seconds 1.78725719225e+09\n'
)


@pytest.fixture(autouse=True)
def reset_litellm_state():
    """Reset module-level LiteLLM scrape history around every test."""

    # Clear in-place so the BaseLLMCollector aliases stay valid.
    llm._litellm_prev.clear()
    llm._litellm_last_good.clear()
    yield
    # No restore needed – state is per-test and cleared in-place.


def make_litellm_server(body: bytes, calls: list | None = None):
    """Side_effect for ``llm.urllib.request.urlopen`` serving a LiteLLM
    /metrics endpoint. The collector passes a urllib Request object, so
    resolve ``full_url`` and capture headers (token tests)."""
    import urllib.request as _ur

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        if calls is not None:
            headers = dict(req.header_items()) if isinstance(req, _ur.Request) else {}
            calls.append((url, headers))
        if url.endswith("/metrics"):
            return _http_response(body)
        raise ConnectionRefusedError(f"no route for {url}")
    return fake_urlopen


def _litellm_gen_body(gen: float, api_sum: float, api_count: float,
                      m2: float = 345.0) -> str:
    """LiteLLM body with chosen gen + LLM-API latency sums/counters,
    advanced in lockstep (a completion advances gen, api_sum, api_count;
    e2e tracks api with a fixed +5.0 s offset)."""
    return LITELLM_METRICS_SAMPLE.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"}} {gen}',
    ).replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"}} {m2}',
    ).replace(
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
        f'litellm_llm_api_latency_metric_sum{{requested_model="llama-3.1-8b"}} {api_sum}',
    ).replace(
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        f'litellm_llm_api_latency_metric_count{{requested_model="llama-3.1-8b"}} {api_count}',
    ).replace(
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        f'litellm_request_total_latency_metric_sum{{requested_model="llama-3.1-8b"}} {api_sum + 5.0}',
    ).replace(
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        f'litellm_request_total_latency_metric_count{{requested_model="llama-3.1-8b"}} {api_count}',
    )


def test_collect_litellm_happy_path():
    from collectors.llm import collect_litellm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())):
        result = collect_litellm_metrics("http://127.0.0.1:9997")

    assert result is not None
    assert result["status"] == "up"
    assert result["model"] == "llama-3.1-8b"
    assert result["requests_processing"] == 3.0
    # Counters summed across label series
    assert result["gen_tokens_total"] == 12345.0
    assert result["prompt_tokens_total"] == 98765.0
    assert result["requests_completed_total"] == 42.0
    assert result["requests_failed_total"] == 2.0
    assert result["spend_usd"] == 0.1235
    # Provider-side prompt-cache hit rate (lifetime ratio)
    assert result["prefix_cache_hit_pct"] == round(100.0 * 9876.5 / 98765.0, 1)
    # Lifetime means
    assert result["e2e_latency_seconds"] == round(55.0 / 40.0, 1)  # 1.4
    assert result["llm_api_latency_seconds"] == round(50.0 / 40.0, 1)  # 1.25
    # First scrape: no Δ-window rates yet
    assert "gen_tokens_per_s" not in result
    assert "prompt_tokens_per_s" not in result
    assert "ttft_seconds" not in result
    # Usage (disjoint counters: total = input + output)
    usage = result["usage"]
    assert usage["total_tokens"] == 98765 + 12345
    assert usage["gen_tokens"] == 12345
    assert usage["prompt_cached_pct"] == round(100.0 * 9876.5 / 98765.0, 1)
    assert usage["total_spend_usd"] == 0.1235
    assert usage["uptime_s"] >= 0


def test_collect_litellm_rates_and_ttft_from_deltas():
    """Second scrape: rate = Δtokens / Δ LLM-API request seconds (the
    window advances by request completions, not wall-clock); TTFT is the
    unchanged windowed mean."""
    from collectors.llm import collect_litellm_metrics

    # One completion: +250 gen, +1000 prompt, +5.0 s of LLM-API request
    # time (api_count 40 -> 41). The wall-clock gap is 2 s, so the
    # wall-clock rate would be 250/2 = 125.0 — the request-windowed
    # rate is 250/5 = 50.0 instead.
    body = _litellm_gen_body(12250.0, 55.0, 41.0).replace(
        "litellm_input_tokens_metric_total{api_provider=\"openai\",model_id=\"m1\",requested_model=\"llama-3.1-8b\"} 98765.0",
        "litellm_input_tokens_metric_total{api_provider=\"openai\",model_id=\"m1\",requested_model=\"llama-3.1-8b\"} 99765.0",
    ).replace(
        "litellm_llm_api_time_to_first_token_metric_sum{requested_model=\"llama-3.1-8b\"} 12.5",
        "litellm_llm_api_time_to_first_token_metric_sum{requested_model=\"llama-3.1-8b\"} 18.5",
    ).replace(
        "litellm_llm_api_time_to_first_token_metric_count{requested_model=\"llama-3.1-8b\"} 10.0",
        "litellm_llm_api_time_to_first_token_metric_count{requested_model=\"llama-3.1-8b\"} 14.0",
    )

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        first = collect_litellm_metrics("http://127.0.0.1:9997")
        assert "gen_tokens_per_s" not in first
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # gen: Δgen / Δapi_sum = 250 / 5 = 50.0 (NOT 250/2 = 125.0 wall-clock)
    assert second["gen_tokens_per_s"] == 50.0
    # prompt: Δprompt / Δapi_sum = 1000 / 5 = 200.0 (NOT 1000/2 = 500.0)
    assert second["prompt_tokens_per_s"] == 200.0
    # TTFT: windowed mean (18.5-12.5)/(14-10) = 1.5 s (path unchanged)
    assert second["ttft_seconds"] == 1.5


def test_collect_litellm_counter_reset_clamps_rate():
    """A gen counter reset (a decrease vs the PREVIOUS SCRAPE) emits 0.0 —
    the reset branch wins before the denominator branch (the denominator is
    valid here, so this is the reset, not a zero-denominator hold)."""
    from collectors.llm import collect_litellm_metrics

    # gen m1 resets 12000 -> 1.0 (a decrease vs the previous scrape);
    # api_sum/api_count advance (50 -> 55, 40 -> 41) so the denominator is
    # valid — the 0.0 is the reset branch, not a hold.
    reset_body = _litellm_gen_body(1.0, 55.0, 41.0)

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(reset_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    assert second["gen_tokens_per_s"] == 0.0  # counter reset -> 0.0


def _two_model_body() -> str:
    """LiteLLM body with two distinct requested_model aliases.

    The shared fixture labels both deployments as llama-3.1-8b; rename
    m2 so per-model grouping has two distinct models.
    """
    return LITELLM_METRICS_SAMPLE.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0',
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 345.0',
    )


def test_collect_litellm_per_model_rates():
    """Per-model gen tokens/s share the aggregate denominator (2 models),
    so they sum to the aggregate."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(_two_model_body().encode())), \
         patch("app.time.monotonic", clock):
        first = collect_litellm_metrics("http://127.0.0.1:9997")
        assert "gen_tokens_per_s_by_model" not in first  # no baseline yet
        clock.advance(2.0)
        # One completion: +100 (llama), +40 (gpt), +5.0 s of LLM-API
        # request time (api_count 40 -> 41). Per-model rates share the
        # aggregate denominator (5.0 s).
        second_body = _two_model_body().replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12100.0',
        ).replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 345.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 385.0',
        ).replace(
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        ).replace(
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        ).replace(
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
        ).replace(
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    pm = second["gen_tokens_per_s_by_model"]
    assert pm == {
        "llama-3.1-8b": 20.0,  # 100 tok / 5.0 s (shared denominator)
        "gpt-4o-mini": 8.0,    # 40 tok / 5.0 s (shared denominator)
    }
    # Aggregate total = sum of per-model (shared denominator)
    assert second["gen_tokens_per_s"] == 28.0
    # sum(per_model) == aggregate (shared denominator identity)
    assert sum(pm.values()) == second["gen_tokens_per_s"]


def test_collect_litellm_per_model_counter_reset_clamps():
    """A per-model counter reset clamps only that model's rate to 0.0 —
    the per-model reset branch wins before the denominator branch; the
    other model's rate is its healthy shared-denominator value."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(_two_model_body().encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        # gpt resets 345 -> 1.0 (a decrease vs the previous scrape); llama
        # advances +200; api_sum/api_count advance (50 -> 55, 40 -> 41) so
        # the denominator is valid.
        reset_body = _two_model_body().replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12200.0',
        ).replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 345.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 1.0',
        ).replace(
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        ).replace(
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        ).replace(
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
        ).replace(
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(reset_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    pm = second["gen_tokens_per_s_by_model"]
    assert pm["gpt-4o-mini"] == 0.0   # reset -> 0.0 (reset branch)
    assert pm["llama-3.1-8b"] == 40.0  # 200 tok / 5.0 s, unaffected


def test_collect_litellm_per_model_new_model_omitted():
    """A model with no previous baseline is omitted from per-model rates."""
    from collectors.llm import collect_litellm_metrics

    only_m1 = "\n".join(
        line for line in LITELLM_METRICS_SAMPLE.splitlines()
        if 'model_id="m2"' not in line
    )
    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(only_m1.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        # One completion: gpt appears (345 tok, new model — no baseline),
        # api_sum/api_count advance (50 -> 55, 40 -> 41) so a completion tick
        # fires and the per-model map is computed.
        second_body = _two_model_body().replace(
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        ).replace(
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        ).replace(
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
        ).replace(
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    pm = second["gen_tokens_per_s_by_model"]
    assert "gpt-4o-mini" not in pm  # new model: no baseline yet
    assert pm["llama-3.1-8b"] == 0.0  # (12000 - 12000) / 5.0 s = 0


def test_collect_litellm_rate_gap_within_widened_window():
    """A 12 s gap (within the 0.5–15 s continuity gate) still yields a
    rate — the gate is unchanged; the rate is over the request window
    (Δgen / Δapi_sum), not the wall-clock gap."""
    from collectors.llm import collect_litellm_metrics

    body = LITELLM_METRICS_SAMPLE.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12300.0',
    ).replace(
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
    ).replace(
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
    ).replace(
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
    ).replace(
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
    )
    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(12.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    assert second["gen_tokens_per_s"] == 60.0  # 300 tok / 5.0 s (Δapi_sum)


def test_collect_litellm_rate_hold_after_long_gap():
    """A gap > 15 s (e.g. right after an outage) holds the last
    computed rate instead of omitting it — the UI never flashes '–'."""
    from collectors.llm import collect_litellm_metrics

    body = LITELLM_METRICS_SAMPLE.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12250.0',
    ).replace(
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
    ).replace(
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
    ).replace(
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
    ).replace(
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
    )
    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")
        assert second["gen_tokens_per_s"] == 50.0  # 250 tok / 5.0 s (Δapi_sum)
        # 20 s outage (> 15 s), then recovery with the same (unchanged) body:
        # no new completion (api_count unchanged), so the rate is held.
        clock.advance(20.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body.encode())):
            third = collect_litellm_metrics("http://127.0.0.1:9997")

    assert third["gen_tokens_per_s"] == 50.0  # held, not omitted
    assert third["gen_tokens_per_s_by_model"]["llama-3.1-8b"] == 50.0  # per-model map held too


def test_collect_litellm_bearer_token_sent():
    """A configured token is sent as an Authorization: Bearer header."""
    from collectors.llm import collect_litellm_metrics

    calls: list = []
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode(),
                                               calls=calls)):
        result = collect_litellm_metrics("http://127.0.0.1:9997", token="sk-123")

    assert result is not None
    url, headers = calls[0]
    assert url == "http://127.0.0.1:9997/metrics"
    # urllib capitalizes header names (e.g. "Authorization")
    auth = [v for k, v in headers.items() if k.lower() == "authorization"]
    assert auth == ["Bearer sk-123"]

    # No token → no Authorization header
    calls.clear()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode(),
                                               calls=calls)):
        collect_litellm_metrics("http://127.0.0.1:9997")
    url, headers = calls[0]
    assert all(k.lower() != "authorization" for k in headers)


def test_collect_litellm_no_litellm_metrics_returns_none():
    from collectors.llm import collect_litellm_metrics

    other_body = b'up 1.0\npython_info{implementation="CPython"} 1.0\n'
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(other_body)):
        result = collect_litellm_metrics("http://127.0.0.1:9997")

    assert result is None


def test_collect_litellm_unreachable():
    from collectors.llm import collect_litellm_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_litellm_metrics("http://127.0.0.1:9997") is None


def test_collect_litellm_stale_hold_then_expiry():
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        good = collect_litellm_metrics("http://127.0.0.1:9997")
        assert good["status"] == "up"
        clock.advance(1.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=ConnectionRefusedError("down")):
            stale = collect_litellm_metrics("http://127.0.0.1:9997")
        assert stale is not None and stale["status"] == "stale"
        clock.advance(20.0)  # beyond the 15 s hold
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=ConnectionRefusedError("down")):
            assert collect_litellm_metrics("http://127.0.0.1:9997") is None


def _multi_litellm_router(bodies: dict):
    """urlopen side_effect routing several LiteLLM servers by host:port."""
    def fake_urlopen(req, timeout=None):
        u = str(getattr(req, "full_url", req))
        if not u.endswith("/metrics"):
            raise ConnectionRefusedError(f"no route for {u}")
        for hostport, body in bodies.items():
            if hostport in u:
                if body is None:
                    raise ConnectionRefusedError(f"{hostport} down")
                return _http_response(body)
        raise ConnectionRefusedError(f"no route for {u}")
    return fake_urlopen


def test_collect_litellm_rate_over_last_x_completions():
    """The rate is Σgen/Σapi_sum over the LAST X completions: as the window
    advances, older completions fall out of the window."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # Batch 1: 5 completions, +250 tokens / +5.0 s of LLM-API time.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 45.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        # Batch 2: another 5 completions, +100 tokens / +10.0 s. The window
        # (the last 5 completions) now covers only batch 2.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12350.0, 65.0, 50.0).encode())):
            third = collect_litellm_metrics("http://127.0.0.1:9997")

    # Batch 1: 250 tokens / 5.0 s = 50.0 (not wall-clock 250/2 = 125.0)
    assert second["gen_tokens_per_s"] == 50.0
    # Batch 2: 100 tokens / 10.0 s = 10.0 — not 23.3 "all since baseline"
    # (350/15) and not wall-clock 100/2 = 50.0: the window is the last X
    # completions, not all-time or wall-clock.
    assert third["gen_tokens_per_s"] == 10.0


def test_collect_litellm_rate_window_advances_by_request_not_time():
    """Cold-start proof: even though wall-clock advances a lot, the rate
    tracks the LLM-API request span. A 1040-token / 30 s batch of requests
    completing on the first scrape after a restart reads 34.7 (1040/30),
    not 1040.0 (the old wall-clock cold-start spike)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(
                   _litellm_gen_body(0.0, 0.0, 0.0, m2=0.0).encode())), \
         patch("app.time.monotonic", clock):
        first = collect_litellm_metrics("http://127.0.0.1:9997")  # fresh baseline
        assert "gen_tokens_per_s" not in first
        # 12 s of wall-clock (a lot for 1 Hz scraping); exactly X=5
        # completions finish, totalling 1040 tokens over 30 s of LLM-API time.
        clock.advance(12.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(1040.0, 30.0, 5.0, m2=0.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # 1040 tokens / 30 s of LLM-API time = 34.7 — not wall-clock 1040/12 =
    # 86.7 and not the old cold-start 1040.0.
    assert second["gen_tokens_per_s"] == 34.7
    assert second["gen_tokens_per_s"] != 86.7  # not wall-clock
    assert second["gen_tokens_per_s"] != 1040.0  # not the old cold-start spike


def test_collect_litellm_window_state_never_reaches_payload():
    """The per-scrape snapshot deque (prev["snaps"]) is state only: it must
    not appear on the emitted payload (app.py forwards `llms` wholesale to
    peers, so a leak would ship internal monotonic timestamps to every
    federated dashboard)."""
    from collectors.llm import collect_litellm_metrics

    def _assert_no_snaps(obj):
        if isinstance(obj, dict):
            assert "snaps" not in obj, "snaps leaked into the payload"
            for v in obj.values():
                _assert_no_snaps(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _assert_no_snaps(v)

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # The state (prev) holds the snapshot deque…
    assert llm._litellm_prev["primary"]["snaps"]  # populated in state
    # …but it never reaches the emitted payload (top-level or nested).
    assert "snaps" not in second
    _assert_no_snaps(second)


def test_collect_litellm_rate_zero_denominator_holds_not_zero():
    """A completion tick with a zero window denominator (Δcnt>=1,
    Δapi_sum==0) holds the previous rate — never 0.0 (undefined ≠ no
    throughput)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997", rate_requests=1)
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics(
                "http://127.0.0.1:9997", rate_requests=1)
        assert second["gen_tokens_per_s"] == 50.0  # 250/5.0
        clock.advance(2.0)
        # A completion (api_count 41 -> 42) but the window's api_sum is flat
        # (55 -> 55): a zero denominator.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12500.0, 55.0, 42.0).encode())):
            third = collect_litellm_metrics(
                "http://127.0.0.1:9997", rate_requests=1)

    # Zero denominator -> hold the previous rate (50.0), never 0.0.
    assert third["gen_tokens_per_s"] == 50.0
    assert third["gen_tokens_per_s"] != 0.0


def test_collect_litellm_rate_expires_to_zero_when_idle():
    """When the last completion is older than the 120 s hold window (with
    scrapes still within the 15 s gate), the rate expires to 0.0 — present,
    not omitted."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")
        assert second["gen_tokens_per_s"] == 50.0  # last completion at t=2
        # Idle: scrape every 15 s (within the gate) with no completion, until
        # now - last_completion(2) > 120.
        t = 2.0
        held_at_122 = None
        last = second
        for _ in range(9):
            t += 15.0
            clock.advance(15.0)
            with patch("collectors.llm.urllib.request.urlopen",
                       side_effect=make_litellm_server(
                           _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
                last = collect_litellm_metrics("http://127.0.0.1:9997")
            if t == 122.0:
                held_at_122 = last
    # Still held at t=122 (122-2=120, not > 120)…
    assert held_at_122["gen_tokens_per_s"] == 50.0
    # …and expired to 0.0 at t=137 (137-2=135 > 120), present not omitted.
    assert "gen_tokens_per_s" in last
    assert last["gen_tokens_per_s"] == 0.0


def test_collect_litellm_rate_holds_rate_between_completion_ticks():
    """An off-tick scrape (Δcnt == 0, not idle) re-emits the previous rate
    unchanged — including the per-model map."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(_two_model_body().encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # One completion: +100 (llama), +40 (gpt), +5.0 s of LLM-API time.
        second_body = _two_model_body().replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12100.0',
        ).replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 345.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 385.0',
        ).replace(
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        ).replace(
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        ).replace(
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 60.0',
        ).replace(
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")
        assert second["gen_tokens_per_s"] == 28.0
        # Off-tick: no new completion (api_count stays 41), not idle.
        clock.advance(2.0)
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            third = collect_litellm_metrics("http://127.0.0.1:9997")

    # The previous rate is re-emitted unchanged (aggregate + per-model).
    assert third["gen_tokens_per_s"] == 28.0
    assert third["gen_tokens_per_s_by_model"] == {
        "llama-3.1-8b": 20.0, "gpt-4o-mini": 8.0}


def test_collect_litellm_per_model_sums_to_aggregate():
    """Per-model rates share the aggregate denominator, so their sum equals
    the aggregate (within one rounding step)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(_two_model_body().encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # One completion over a 3.0 s LLM-API window: +100 (llama), +40 (gpt).
        # 100/3 = 33.3, 40/3 = 13.3, 140/3 = 46.7 — the per-model sum (46.6)
        # trails the aggregate (46.7) by one rounding step.
        second_body = _two_model_body().replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12100.0',
        ).replace(
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 345.0',
            'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="gpt-4o-mini"} 385.0',
        ).replace(
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
            'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 53.0',
        ).replace(
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        ).replace(
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
            'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 58.0',
        ).replace(
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
            'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 41.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    pm = second["gen_tokens_per_s_by_model"]
    assert pm == {"llama-3.1-8b": 33.3, "gpt-4o-mini": 13.3}
    assert second["gen_tokens_per_s"] == 46.7
    # Shared denominator: the per-model contributions sum to the aggregate
    # within one rounding step (0.1), allowing for float error.
    assert abs(sum(pm.values()) - second["gen_tokens_per_s"]) <= 0.1 + 1e-6


def _litellm_fallthrough_body(gen_a: float, gen_b: float,
                              api_sum: float, api_count: float) -> str:
    """A LiteLLM body with a health-check series whose ``requested_model``
    is empty (and ``model_id`` empty) that falls through to the ``model``
    label for per-model grouping — the production ``requested_model=""``
    shape."""
    return LITELLM_METRICS_SAMPLE.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"}} {gen_a}',
    ).replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="",model="Qwen3.8",requested_model=""}} {gen_b}',
    ).replace(
        'litellm_llm_api_latency_metric_sum{requested_model="llama-3.1-8b"} 50.0',
        f'litellm_llm_api_latency_metric_sum{{requested_model="llama-3.1-8b"}} {api_sum}',
    ).replace(
        'litellm_llm_api_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        f'litellm_llm_api_latency_metric_count{{requested_model="llama-3.1-8b"}} {api_count}',
    ).replace(
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        f'litellm_request_total_latency_metric_sum{{requested_model="llama-3.1-8b"}} {api_sum + 5.0}',
    ).replace(
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        f'litellm_request_total_latency_metric_count{{requested_model="llama-3.1-8b"}} {api_count}',
    )


def test_collect_litellm_per_model_label_fallthrough():
    """A health-check series with an empty ``requested_model`` (and empty
    ``model_id``) falls through to the ``model`` label for per-model
    grouping; the per-model map still reconciles with the aggregate."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(
                   _litellm_fallthrough_body(1000.0, 500.0, 50.0, 40.0).encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # One completion over a 5.0 s LLM-API window: +100 (llama, via
        # requested_model), +50 (Qwen3.8, via the model-label fallthrough).
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_fallthrough_body(1100.0, 550.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    pm = second["gen_tokens_per_s_by_model"]
    # The empty-requested_model series is grouped under its model label.
    assert "Qwen3.8" in pm
    assert pm == {"llama-3.1-8b": 20.0, "Qwen3.8": 10.0}
    # Shared denominator: the per-model contributions reconcile with the
    # aggregate (100/5 = 20.0, 50/5 = 10.0, 150/5 = 30.0).
    assert second["gen_tokens_per_s"] == 30.0
    assert abs(sum(pm.values()) - second["gen_tokens_per_s"]) <= 0.1 + 1e-6


def test_multi_litellm_state_keyed_per_target():
    """Two same-type LiteLLM targets keep independent rate windows and stale
    holds (no cross-target window contamination)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    body_a1 = _litellm_gen_body(12000.0, 50.0, 40.0, m2=0.0).encode()
    body_b1 = _litellm_gen_body(10000.0, 50.0, 40.0, m2=0.0).encode()
    router = _multi_litellm_router({"h1": body_a1, "h2": body_b1})

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router):
        a1 = collect_litellm_metrics("http://h1:9997", state_key="litellm-a")
        b1 = collect_litellm_metrics("http://h2:9998", state_key="litellm-b")
    assert "gen_tokens_per_s" not in a1  # first scrape per key, independent
    assert "gen_tokens_per_s" not in b1

    clock.advance(2.0)
    # A: +250 tokens / +5.0 s = 50.0. B: +100 tokens / +5.0 s = 20.0.
    body_a2 = _litellm_gen_body(12250.0, 55.0, 41.0, m2=0.0).encode()
    body_b2 = _litellm_gen_body(10100.0, 55.0, 41.0, m2=0.0).encode()
    router2 = _multi_litellm_router({"h1": body_a2, "h2": body_b2})
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router2):
        a2 = collect_litellm_metrics("http://h1:9997", state_key="litellm-a")
        b2 = collect_litellm_metrics("http://h2:9998", state_key="litellm-b")
    assert a2["gen_tokens_per_s"] == 50.0
    assert b2["gen_tokens_per_s"] == 20.0

    # h1 down: stale-hold for litellm-a only; litellm-b unaffected.
    clock.advance(2.0)
    router3 = _multi_litellm_router({"h1": None, "h2": body_b2})
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router3):
        a3 = collect_litellm_metrics("http://h1:9997", state_key="litellm-a")
        b3 = collect_litellm_metrics("http://h2:9998", state_key="litellm-b")
    assert a3["status"] == "stale"
    assert b3["status"] == "up"


def test_collect_litellm_per_field_reset_isolation():
    """A prompt-only counter reset clears only the prompt rate (0.0); the
    healthy gen rate is untouched (per-field reset flags)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # prompt resets 98765 -> 1.0 (a decrease vs the previous scrape); gen
        # advances +250; api_sum/api_count advance (50 -> 55, 40 -> 41) so the
        # denominator is valid.
        reset_body = _litellm_gen_body(12250.0, 55.0, 41.0).replace(
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0',
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 1.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(reset_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    assert second["prompt_tokens_per_s"] == 0.0  # prompt reset -> 0.0
    assert second["gen_tokens_per_s"] == 50.0  # gen healthy, untouched


def test_collect_litellm_reset_above_base_still_reports_zero():
    """A counter that drops below the PREVIOUS SCRAPE but stays above the
    window base is still a reset (the reset is detected against the previous
    scrape, not the base) -> 0.0 for that field only."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline: gen 12000
        clock.advance(2.0)
        body2 = _litellm_gen_body(12250.0, 55.0, 41.0).replace(
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0',
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 99765.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body2.encode())):
            collect_litellm_metrics("http://127.0.0.1:9997")  # gen 12250
        clock.advance(2.0)
        # gen drops 12250 -> 12100: below the previous scrape (12250) but above
        # the window base (12000). prompt advances +1000 more.
        body3 = _litellm_gen_body(12100.0, 60.0, 42.0).replace(
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0',
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 100765.0',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(body3.encode())):
            third = collect_litellm_metrics("http://127.0.0.1:9997")

    # gen: reset (vs the previous scrape) -> 0.0, even though 12100 > base 12000
    assert third["gen_tokens_per_s"] == 0.0
    # prompt: healthy (2000 over the 10.0 s window) -> 200.0, untouched
    assert third["prompt_tokens_per_s"] == 200.0


def test_collect_litellm_recovers_after_proxy_restart():
    """A proxy restart (the window counter decreases) reseeds the snapshot
    deque: the reset scrape reports 0.0, and the NEXT scrape with a
    completion recomputes from the post-reset base (a non-zero rate) instead
    of holding at 0.0 against a stale pre-restart base."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline: gen 12000
        clock.advance(2.0)
        # Establish the rate: one completion, +250 tokens / +5.0 s of LLM-API
        # request time.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")
        assert second["gen_tokens_per_s"] == 50.0  # rate established
        clock.advance(2.0)
        # Proxy restart: api_count/api_sum/token counters drop to near zero.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(0.0, 0.0, 0.0, m2=0.0).encode())):
            third = collect_litellm_metrics("http://127.0.0.1:9997")
        assert third["gen_tokens_per_s"] == 0.0  # reset -> 0.0
        clock.advance(2.0)
        # Recovery: one completion after the restart, +250 tokens / +5.0 s.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(250.0, 5.0, 1.0, m2=0.0).encode())):
            fourth = collect_litellm_metrics("http://127.0.0.1:9997")

    # The recovery rate must be non-zero (the whole point of the fix): the
    # window was reseeded, so the base is the post-reset snapshot and the
    # rate recomputes from scratch (250 / 5.0 = 50.0) instead of holding at
    # 0.0 against a stale pre-restart base.
    assert fourth["gen_tokens_per_s"] is not None
    assert fourth["gen_tokens_per_s"] != 0.0
    assert fourth["gen_tokens_per_s"] == 50.0


def test_litellm_rate_requests_config_clamped(tmp_path):
    """litellm_rate_requests is validated to an int in 1..50 (via the _fail
    path); absent -> the built-in default of 5."""
    from app import load_config, resolve_settings

    for ok in (1, 50):
        p = tmp_path / "ok.yaml"
        p.write_text(f"litellm_rate_requests: {ok}\n")
        cfg = load_config(str(p))
        assert resolve_settings(_ns(), cfg)["litellm_rate_requests"] == ok

    for bad in ("litellm_rate_requests: 0\n",
               "litellm_rate_requests: 51\n",
               'litellm_rate_requests: "5"\n',
               "litellm_rate_requests: 1.5\n"):
        p = tmp_path / "bad.yaml"
        p.write_text(bad)
        with pytest.raises(SystemExit):
            load_config(str(p))

    # absent -> the built-in default of 5
    assert resolve_settings(_ns(), {})["litellm_rate_requests"] == 5


def test_collect_litellm_rate_partial_window_before_x_reached():
    """Fewer than X completions ever: the oldest retained snapshot is the
    base, so a rate appears after the FIRST completion (not the X-th)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # ONE completion (1 < X=5): +250 tokens / +5.0 s of LLM-API time.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_gen_body(12250.0, 55.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # The rate appears after the first completion (oldest retained base), not
    # after the X-th: 250 / 5.0 = 50.0.
    assert second["gen_tokens_per_s"] == 50.0


def _litellm_no_api_body(gen: float, e2e_sum: float, e2e_count: float,
                         m2: float = 345.0) -> str:
    """A LiteLLM body with NO llm_api_latency series (so the denominator
    falls back to the e2e request-total-latency family)."""
    body = "\n".join(
        line for line in LITELLM_METRICS_SAMPLE.splitlines()
        if "llm_api_latency_metric" not in line
    )
    return body.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"}} {gen}',
    ).replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"}} {m2}',
    ).replace(
        'litellm_request_total_latency_metric_sum{requested_model="llama-3.1-8b"} 55.0',
        f'litellm_request_total_latency_metric_sum{{requested_model="llama-3.1-8b"}} {e2e_sum}',
    ).replace(
        'litellm_request_total_latency_metric_count{requested_model="llama-3.1-8b"} 40.0',
        f'litellm_request_total_latency_metric_count{{requested_model="llama-3.1-8b"}} {e2e_count}',
    )


def test_collect_litellm_rate_denominator_falls_back_to_e2e_sum():
    """With no LLM-API latency family, the denominator falls back to the e2e
    request-total-latency sum (still request time)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(
                   _litellm_no_api_body(12000.0, 55.0, 40.0).encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # One completion: +250 tokens / +5.0 s of e2e request time.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_no_api_body(12250.0, 60.0, 41.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # e2e fallback: 250 / 5.0 = 50.0
    assert second["gen_tokens_per_s"] == 50.0


def _litellm_no_latency_body(gen: float, prompt: float,
                             m2: float = 345.0) -> str:
    """A LiteLLM body with NO latency families at all (neither the LLM-API
    nor the e2e request-total-latency), so the rate falls back to the legacy
    pairwise Δtokens/Δelapsed."""
    body = "\n".join(
        line for line in LITELLM_METRICS_SAMPLE.splitlines()
        if "latency_metric" not in line
        and "time_to_first_token" not in line
    )
    return body.replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 12000.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"}} {gen}',
    ).replace(
        'litellm_output_tokens_metric_total{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"} 345.0',
        f'litellm_output_tokens_metric_total{{api_provider="openai",model_id="m2",requested_model="llama-3.1-8b"}} {m2}',
    ).replace(
        'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0',
        f'litellm_input_tokens_metric_total{{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"}} {prompt}',
    )


def test_collect_litellm_rate_falls_back_to_pairwise_without_latency():
    """With no latency families at all, the rate falls back to the legacy
    pairwise Δtokens/Δelapsed over the scrape gap."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(
                   _litellm_no_latency_body(12000.0, 98765.0).encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # +250 gen, +1000 prompt over a 2 s scrape gap.
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(
                       _litellm_no_latency_body(12250.0, 99765.0).encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # Pairwise: gen 250/2 = 125.0, prompt 1000/2 = 500.0
    assert second["gen_tokens_per_s"] == 125.0
    assert second["prompt_tokens_per_s"] == 500.0


def test_collect_litellm_cached_tokens_not_added_to_prompt_rate():
    """litellm_input_cached_tokens is a SUBSET of the prompt tokens: it feeds
    only prefix_cache_hit_pct and never inflates the prompt tokens or the
    prompt rate (the prompt rate uses the prompt counter alone)."""
    from collectors.llm import collect_litellm_metrics

    clock = _FakeClock()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_litellm_server(LITELLM_METRICS_SAMPLE.encode())), \
         patch("app.time.monotonic", clock):
        collect_litellm_metrics("http://127.0.0.1:9997")  # baseline
        clock.advance(2.0)
        # prompt +1000, cached +500 (a different amount, to show the two are
        # tracked separately), gen +250, api_sum +5.0, api_count +1.
        second_body = _litellm_gen_body(12250.0, 55.0, 41.0).replace(
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 98765.0',
            'litellm_input_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 99765.0',
        ).replace(
            'litellm_input_cached_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 9876.5',
            'litellm_input_cached_tokens_metric_total{api_provider="openai",model_id="m1",requested_model="llama-3.1-8b"} 10376.5',
        )
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_litellm_server(second_body.encode())):
            second = collect_litellm_metrics("http://127.0.0.1:9997")

    # prompt rate = Δprompt / Δapi_sum = 1000 / 5.0 = 200.0 — the prompt
    # counter alone (which already includes the cached subset). If the cached
    # tokens were (wrongly) added on top, it would be 300.0.
    assert second["prompt_tokens_per_s"] == 200.0
    assert second["prompt_tokens_per_s"] != 300.0
    # The cached subset feeds only the lifetime cache-hit ratio.
    assert second["prefix_cache_hit_pct"] == round(100.0 * 10376.5 / 99765.0, 1)


def test_collect_llm_auto_vllm_down_litellm_wins():
    """auto mode: vLLM down, LiteLLM up → LiteLLM returned."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.litellm_url = "http://127.0.0.1:9997"
    collector.llama_url = "http://127.0.0.1:9999"

    litellm_body = LITELLM_METRICS_SAMPLE.encode()

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        if url.endswith("/metrics") and "9997" in url:
            return _http_response(litellm_body)
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "litellm"
    assert data["model"] == "llama-3.1-8b"


def test_collect_llm_auto_vllm_beats_litellm():
    """auto mode: both vLLM and LiteLLM up → vLLM wins (direct engine)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.litellm_url = "http://127.0.0.1:9997"
    collector.llama_url = "http://127.0.0.1:9999"

    calls: list = []

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        calls.append(url)
        if url.endswith("/metrics"):
            if "9998" in url:
                return _http_response(VLLM_METRICS_SAMPLE.encode())
            if "9997" in url:
                return _http_response(LITELLM_METRICS_SAMPLE.encode())
        raise ConnectionRefusedError(f"no route for {url}")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "vllm"
    # LiteLLM was NOT scraped (vLLM wins before it)
    assert not any("9997" in c for c in calls)


def test_collect_llm_auto_litellm_down_falls_through_to_llama():
    """auto mode: vLLM + LiteLLM down, llama up → llama returned."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.litellm_url = "http://127.0.0.1:9997"
    collector.llama_url = "http://127.0.0.1:9999"

    llama_body = LLAMA_METRICS_SAMPLE.encode()

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        if "9999" in url:
            if url.endswith("/metrics"):
                return _http_response(llama_body)
            if url.endswith("/props"):
                return _http_response(
                    b'{"model_path": "/models/x.gguf", "total_slots": 1}')
            if url.endswith("/slots"):
                return _http_response(b"[]")
            if url.endswith("/health"):
                return _http_response(b'{"status":"ok"}')
            return _http_response(b"{}")
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "llama"


def test_collect_llm_pinned_litellm_skips_others():
    """--llm-backend litellm: only the proxy is scraped, even if others up."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="litellm")
    collector.vllm_url = "http://127.0.0.1:9998"
    collector.litellm_url = "http://127.0.0.1:9997"
    collector.llama_url = "http://127.0.0.1:9999"

    calls: list = []

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        calls.append(url)
        if url.endswith("/metrics") and "9997" in url:
            return _http_response(LITELLM_METRICS_SAMPLE.encode())
        raise ConnectionRefusedError("down")

    with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen):
        data = collector._collect_llm()

    assert data is not None
    assert data["backend"] == "litellm"
    assert all("9997" in c for c in calls)


def test_defaults_vllm_port_5001():
    """The default vLLM host port is 5001 (operator config)."""
    from collectors.llm import DEFAULT_VLLM_URL

    assert DEFAULT_VLLM_URL == "http://127.0.0.1:5001"


# ---------------------------------------------------------------------------
# AMD GPU collector tests (amd-smi / rocm-smi / sysfs)
# ---------------------------------------------------------------------------

# Fixture reconstructed from the amd-smi CLI source + ROCm 7.14 docs
# (documentation/gpu-detection.md): monitor --json is an array keyed by "gpu",
# numerics wrapped as {"value": N, "unit": ...}, VRAM in MB, "N/A" for
# unavailable sensors (hotspot is N/A on many datacenter cards).
AMD_SMI_MONITOR_JSON = json.dumps([
    {
        "gpu": 0,
        "power_usage": {"value": 49, "unit": "W"},
        "hotspot_temperature": {"value": 27, "unit": "C"},
        "memory_temperature": {"value": 29, "unit": "C"},
        "gfx": {"value": 2, "unit": "%"},
        "gfx_clock": {"value": 43, "unit": "MHz"},
        "vram_used": {"value": 283, "unit": "MB"},
        "vram_total": {"value": 196592, "unit": "MB"},
    },
    {
        "gpu": 1,
        "power_usage": {"value": 42, "unit": "W"},
        "hotspot_temperature": "N/A",
        "memory_temperature": {"value": 30, "unit": "C"},
        "gfx": {"value": 0, "unit": "%"},
        "gfx_clock": {"value": 47, "unit": "MHz"},
        "vram_used": "N/A",
        "vram_total": {"value": 196592, "unit": "MB"},
    },
])

# Real rocm-smi 5.7.0 --csv header/row (llama-swap test fixture shape):
# VRAM columns are BYTES (unlike amd-smi's MB).
ROCM_SMI_CSV_SAMPLE = (
    "device,GPU ID,Temperature (Sensor edge) (C),"
    "Temperature (Sensor junction) (C),Temperature (Sensor memory) (C),"
    "Average Graphics Package Power (W),GPU use (%),GPU memory use (%),"
    "Memory Activity,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
    "card0,0x7551,38.0,38.0,39.0,1068.0,51.0,20.0,10.0,"
    "21458059264,27856896\n"
)

# Real ``amd-smi list --json`` shape: the tool's own ``bus_id`` per gpu.
AMD_SMI_LIST_JSON = json.dumps([
    {"gpu": 0, "bus_id": "0000:2d:00.0"},
    {"gpu": 1, "bus_id": "0000:61:00.0"},
])


def _fake_drm(drm_dir, cards):
    """Build a fake ``/sys/class/drm`` layout: ``{cardN: (vendor_hex, bdf)}``.
    Mirrors sysfs: each ``cardN/device`` is a symlink to a real directory
    named after the BDF, with a ``vendor`` file behind it."""
    for name, (vendor, bdf) in cards.items():
        card = drm_dir / name
        card.mkdir(parents=True)
        (card / bdf).mkdir()
        (card / bdf / "vendor").write_text(vendor + "\n")
        os.symlink(bdf, card / "device")


@pytest.fixture(autouse=True)
def reset_amd_state():
    """Reset AMD BDF/product-name caches around every test."""

    original_absent = gpu_mod._amd_absent_since
    original_bdf_map = gpu_mod._amd_bdf_map
    original_bdf_neg = gpu_mod._amd_bdf_negative
    original_rocm_cards = gpu_mod._rocm_cards_cache
    original_product_names = gpu_mod._amd_product_names
    original_product_ts = gpu_mod._amd_product_names_ts
    gpu_mod._amd_absent_since = None
    gpu_mod._amd_bdf_map = None
    gpu_mod._amd_bdf_negative = {}
    gpu_mod._rocm_cards_cache = None
    gpu_mod._amd_product_names = {}
    gpu_mod._amd_product_names_ts = None
    yield
    gpu_mod._amd_absent_since = original_absent
    gpu_mod._amd_bdf_map = original_bdf_map
    gpu_mod._amd_bdf_negative = original_bdf_neg
    gpu_mod._rocm_cards_cache = original_rocm_cards
    gpu_mod._amd_product_names = original_product_names
    gpu_mod._amd_product_names_ts = original_product_ts


def _amd_smi_mock(stdout: str, returncode: int = 0):
    return MagicMock(returncode=returncode, stdout=stdout)


def test_amd_unwrap():
    from collectors.gpu import _amd_unwrap

    assert _amd_unwrap({"value": 49, "unit": "W"}) == 49.0
    assert _amd_unwrap(7) == 7.0
    assert _amd_unwrap("N/A") is None
    assert _amd_unwrap(None) is None
    assert _amd_unwrap({"value": "N/A"}) is None
    assert _amd_unwrap(True) is None  # bool is not a metric


def test_bdf_sysfs_form_handles_8_digit_domain():
    from collectors.gpu import _bdf_sysfs_form

    # 4-digit domain → unchanged (lowercased).
    assert _bdf_sysfs_form("0000:2d:00.0") == "0000:2d:00.0"
    # 8-digit domain → truncated to 4 digits (the sysfs form).
    assert _bdf_sysfs_form("00000000:2d:00.0") == "0000:2d:00.0"
    # Uppercase → lowercased.
    assert _bdf_sysfs_form("0000:2D:00.0") == "0000:2d:00.0"
    # Malformed / empty / None → None.
    assert _bdf_sysfs_form("not-a-bdf") is None
    assert _bdf_sysfs_form("") is None
    assert _bdf_sysfs_form(None) is None


def test_gpu_amd_smi_happy_path():
    from collectors.gpu import _gpu_amd_smi

    with (
        patch("shutil.which", return_value="/usr/bin/amd-smi"),
        patch("subprocess.run", return_value=_amd_smi_mock(AMD_SMI_MONITOR_JSON)),
        patch("collectors.gpu._sysfs_pci_bus_id", return_value=None),
    ):
        gpus = _gpu_amd_smi()

    assert len(gpus) == 2
    g0, g1 = gpus
    assert g0["index"] == 0
    assert g0["utilization_pct"] == 2.0
    assert g0["memory_used_gb"] == round(283 / 1024, 1)
    assert g0["memory_total_gb"] == round(196592 / 1024, 1)
    assert g0["memory_pct"] == round(283 / 196592 * 100, 1)
    assert g0["temperature_c"] == 27.0  # hotspot preferred
    assert g0["graphics_clock_mhz"] == 43.0
    assert g0["power_w"] == 49.0
    assert g0["name"] == "AMD GPU"
    assert g0["board_vendor"] == "unknown"
    assert g0["throttle"] == {"hw_thermal_slowdown": False,
                              "sw_thermal_slowdown": False}

    # GPU 1: hotspot N/A → memory_temperature fallback; vram_used N/A →
    # memory keys omitted (not 0), row still kept (util present)
    assert g1["temperature_c"] == 30.0
    assert "memory_used_gb" not in g1
    assert "memory_pct" not in g1
    assert g1["utilization_pct"] == 0.0


def test_gpu_amd_smi_binary_missing():
    from collectors.gpu import _gpu_amd_smi

    with (
        patch("shutil.which", return_value=None),
        patch("subprocess.run") as mock_run,
    ):
        gpus = _gpu_amd_smi()

    assert gpus == []
    mock_run.assert_not_called()


def test_gpu_amd_smi_failure_modes():
    from collectors.gpu import _gpu_amd_smi

    with patch("shutil.which", return_value="/usr/bin/amd-smi"):
        # Non-zero exit (no AMD GPUs / driver not loaded)
        with patch("subprocess.run", return_value=_amd_smi_mock("", 1)):
            assert _gpu_amd_smi() == []
        # Unparseable output
        with patch("subprocess.run", return_value=_amd_smi_mock("not json")):
            assert _gpu_amd_smi() == []
        # Empty list
        with patch("subprocess.run", return_value=_amd_smi_mock("[]")):
            assert _gpu_amd_smi() == []
        # All-N/A row is dropped
        with patch("subprocess.run", return_value=_amd_smi_mock(
                json.dumps([{"gpu": 0, "gfx": "N/A",
                             "vram_used": "N/A"}]))):
            assert _gpu_amd_smi() == []


def test_gpu_rocm_smi_parses_csv_by_header_name():
    from collectors.gpu import _gpu_rocm_smi

    with (
        patch("shutil.which", return_value=None),
        patch("os.path.isfile", return_value=True),
        patch("os.access", return_value=True),
        patch("subprocess.run",
              return_value=_amd_smi_mock(ROCM_SMI_CSV_SAMPLE)),
        patch("collectors.gpu._sysfs_pci_bus_id", return_value=None),
    ):
        gpus = _gpu_rocm_smi()

    assert len(gpus) == 1
    g = gpus[0]
    assert g["utilization_pct"] == 51.0
    # BYTES → GiB (unlike amd-smi's MB)
    assert g["memory_used_gb"] == round(27856896 / 1024**3, 1)
    assert g["memory_total_gb"] == round(21458059264 / 1024**3, 1)  # 20.0
    assert g["memory_pct"] == round(27856896 / 21458059264 * 100, 1)
    assert g["temperature_c"] == 38.0  # first "Temperature (Sensor..." col
    assert g["power_w"] == 1068.0


def test_gpu_rocm_smi_binary_missing():
    from collectors.gpu import _gpu_rocm_smi

    with (
        patch("shutil.which", return_value=None),
        patch("os.path.isfile", return_value=False),
        patch("subprocess.run") as mock_run,
    ):
        assert _gpu_rocm_smi() == []
    mock_run.assert_not_called()


def test_gpu_amd_sysfs_last_resort(tmp_path):
    from collectors.gpu import _gpu_amd_sysfs

    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "gpu_busy_percent").write_text("67\n")
    (dev / "mem_info_vram_used").write_text(str(8 * 1024**3) + "\n")
    (dev / "mem_info_vram_total").write_text(str(16 * 1024**3) + "\n")
    (dev / "temperature1").write_text("55250\n")  # milli-°C

    # A non-amdgpu card (no VRAM meminfo) must be excluded.
    other = tmp_path / "card1" / "device"
    other.mkdir(parents=True)
    (other / "gpu_busy_percent").write_text("3\n")

    with patch("collectors.gpu._sysfs_pci_bus_id", return_value=None):
        gpus = _gpu_amd_sysfs(drm_dir=str(tmp_path))

    assert len(gpus) == 1
    g = gpus[0]
    assert g["index"] == 0
    assert g["utilization_pct"] == 67
    assert g["memory_used_gb"] == 8.0
    assert g["memory_total_gb"] == 16.0
    assert g["memory_pct"] == 50.0
    assert g["temperature_c"] == round(55250 / 1000, 1)  # 55.2


def test_gpu_amd_sysfs_missing_dir():
    from collectors.gpu import _gpu_amd_sysfs

    assert _gpu_amd_sysfs(drm_dir="/nonexistent-drm-dir") == []


def test_gpu_amd_chain_falls_through_to_sysfs():
    """amd-smi missing → rocm-smi missing → sysfs result wins."""
    from collectors.gpu import _gpu_amd

    with (
        patch("shutil.which", return_value=None),
        patch("os.path.isfile", return_value=False),
        patch("subprocess.run") as mock_run,
        patch("collectors.gpu._gpu_amd_sysfs") as mock_sysfs,
    ):
        mock_sysfs.return_value = [{"index": 0, "name": "AMD GPU"}]
        gpus = _gpu_amd()

    assert gpus == [{"index": 0, "name": "AMD GPU"}]
    mock_run.assert_not_called()
    mock_sysfs.assert_called_once()


def test_collect_gpu_falls_back_to_amd():
    from collectors.gpu import collect_gpu_metrics

    with (
        patch("collectors.gpu._init_platform", return_value="desktop"),
        patch("collectors.gpu._gpu_pynvml", return_value=[]),
        patch("collectors.gpu._gpu_cli", return_value=[]),
        patch("collectors.gpu._gpu_amd") as mock_amd,
    ):
        mock_amd.return_value = [{"index": 0, "name": "AMD GPU"}]
        result = collect_gpu_metrics()

    assert result == [{"index": 0, "name": "AMD GPU", "vendor": "amd"}]
    mock_amd.assert_called_once()


def test_collect_gpu_mixed_vendors_merges_and_renumbers():
    """NVIDIA + AMD on one box: both are reported, indices 0..n-1."""
    from collectors.gpu import collect_gpu_metrics

    nvidia = [
        {"index": 0, "name": "RTX 4090", "utilization_pct": 10.0},
        {"index": 1, "name": "RTX 4090", "utilization_pct": 20.0},
    ]
    amd = [
        {"index": 0, "name": "RX 7900 XTX"},
        {"index": 1, "name": "RX 7900 XTX"},
    ]
    with (
        patch("collectors.gpu._init_platform", return_value="desktop"),
        patch("collectors.gpu._gpu_pynvml", return_value=nvidia),
        patch("collectors.gpu._gpu_cli") as mock_cli,
        patch("collectors.gpu._gpu_amd", return_value=amd),
    ):
        result = collect_gpu_metrics()

    mock_cli.assert_not_called()
    assert [g["index"] for g in result] == [0, 1, 2, 3]
    assert [g["vendor"] for g in result] == [
        "nvidia", "nvidia", "amd", "amd"]
    assert [g["name"] for g in result] == [
        "RTX 4090", "RTX 4090", "RX 7900 XTX", "RX 7900 XTX"]
    # Merged entries are copies — source dicts untouched
    assert "vendor" not in nvidia[0]
    assert nvidia[0]["index"] == 0
    assert amd[0]["index"] == 0


def test_merge_gpu_lists_offset_uses_max_index():
    """If a pynvml index is skipped the AMD offset is max+1, not count."""
    from collectors.gpu import _merge_gpu_lists

    nvidia = [{"index": 0}, {"index": 2}]  # device 1 failed to init
    amd = [{"index": 0}]
    merged = _merge_gpu_lists(nvidia, amd)
    assert [g["index"] for g in merged] == [0, 1, 2]


def test_merge_gpu_lists_empty_sides():
    from collectors.gpu import _merge_gpu_lists

    assert _merge_gpu_lists([], []) == []
    assert _merge_gpu_lists([{"index": 5}], []) == [
        {"index": 0, "vendor": "nvidia"}]
    assert _merge_gpu_lists([], [{"index": 3}]) == [
        {"index": 0, "vendor": "amd"}]


def test_amd_bdf_resolved_from_amd_smi_bus_id():
    """(a): ``amd-smi list --json`` bus_id is used; the vendor-local gpu
    index is never passed as a global cardN (no sysfs fallback runs)."""
    from collectors.gpu import (_AMD_SMI_BIN_CANDIDATES, _amd_gpu_bus_id)

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(AMD_SMI_LIST_JSON)),
        patch("collectors.gpu._sysfs_pci_bus_id") as mock_sysfs,
    ):
        assert _amd_gpu_bus_id(0) == "0000:2d:00.0"
        assert _amd_gpu_bus_id(1) == "0000:61:00.0"
        # (a) satisfied → no sysfs fallback ran, so the vendor-local
        # index was never passed as a global cardN.
        mock_sysfs.assert_not_called()


def test_amd_bdf_fallback_rocm_cardn():
    """(b): amd-smi unavailable → rocm-smi's own cardN string (a global
    DRM number, e.g. "card2") is used, not a vendor-local index."""
    from collectors.gpu import (_AMD_SMI_BIN_CANDIDATES, _ROCM_SMI_BIN_CANDIDATES,
                     _amd_gpu_bus_id)

    rocm_csv = (
        "device,GPU ID,GPU use (%),VRAM Total Memory (B),"
        "VRAM Total Used Memory (B)\n"
        "card2,0x7551,10.0,21458059264,27856896\n"
        "card3,0x7551,20.0,21458059264,55713792\n"
    )

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return None  # amd-smi unavailable
        if candidates == _ROCM_SMI_BIN_CANDIDATES:
            return "/usr/bin/rocm-smi"
        return None

    def fake_sysfs(card, drm_dir="/sys/class/drm"):
        return {"card2": "0000:2d:00.0",
                "card3": "0000:61:00.0"}.get(card)

    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(rocm_csv)),
        patch("collectors.gpu._sysfs_pci_bus_id", side_effect=fake_sysfs) as mock_sysfs,
        patch("collectors.gpu._sysfs_amd_card_bdfs", return_value=[]),
    ):
        assert _amd_gpu_bus_id(0) == "0000:2d:00.0"  # rocm's "card2"
        assert _amd_gpu_bus_id(1) == "0000:61:00.0"  # rocm's "card3"
    # rocm's own cardN strings — never the vendor-local ints 0/1:
    called_with = [c.args[0] for c in mock_sysfs.call_args_list]
    assert called_with == ["card2", "card3"]


def test_amd_bdf_fallback_sysfs_vendor_filter(tmp_path):
    """(c): both tools unavailable → ``/sys/class/drm/card*`` filtered
    by ``device/vendor == 0x1002``; an NVIDIA card0 is not picked for
    an AMD gpu."""
    from collectors.gpu import _amd_gpu_bus_id

    _fake_drm(tmp_path, {
        "card0": ("0x10de", "0000:44:00.0"),   # NVIDIA — must be skipped
        "card1": ("0x1002", "0000:2d:00.0"),   # AMD gpu 0
        "card2": ("0x1002", "0000:61:00.0"),   # AMD gpu 1
    })

    with (
        patch("collectors.gpu._find_cli_binary", return_value=None),
        patch("subprocess.run") as mock_run,
    ):
        assert _amd_gpu_bus_id(0, drm_dir=str(tmp_path)) == "0000:2d:00.0"
        assert _amd_gpu_bus_id(1, drm_dir=str(tmp_path)) == "0000:61:00.0"
        mock_run.assert_not_called()  # no tool was found → no subprocess


def test_amd_bdf_fake_drm_nvidia_card0(tmp_path):
    """Spec-mandated: fake drm layout where card0 is NVIDIA and AMD gpu
    indices are 0/1 — the AMD cards resolve to their own (AMD) BDFs,
    not card0's. The old bug passed the vendor-local index as a global
    cardN, so AMD gpu 0 resolved to the NVIDIA card."""
    from collectors.gpu import _amd_gpu_bus_id, _sysfs_pci_bus_id

    _fake_drm(tmp_path, {
        "card0": ("0x10de", "0000:44:00.0"),   # NVIDIA
        "card1": ("0x1002", "0000:2d:00.0"),   # AMD gpu 0
        "card2": ("0x1002", "0000:61:00.0"),   # AMD gpu 1
    })

    with patch("collectors.gpu._find_cli_binary", return_value=None):
        # What the old bug resolved: vendor-local index 0 → global card0
        # (the NVIDIA card's BDF).
        assert _sysfs_pci_bus_id(0, str(tmp_path)) == "0000:44:00.0"
        # The fix: AMD gpu 0/1 → their own AMD BDFs.
        assert _amd_gpu_bus_id(0, drm_dir=str(tmp_path)) == "0000:2d:00.0"
        assert _amd_gpu_bus_id(1, drm_dir=str(tmp_path)) == "0000:61:00.0"


def test_colliding_bdf_merge_guard(caplog):
    """Spec-mandated: two cards claiming the same (normalized) BDF —
    the guard flags (logs) and the payload contains no two entries with
    the same normalized BDF. The domain width differs across vendors
    (``00000000:`` vs ``0000:``) — normalization must catch it."""
    from collectors.gpu import _merge_gpu_lists

    nvidia = [{"index": 0, "name": "RTX 3090",
               "pci_bus_id": "00000000:61:00.0"}]
    amd = [{"index": 0, "name": "R9700",
            "pci_bus_id": "0000:61:00.0"}]

    with caplog.at_level(logging.WARNING):
        merged = _merge_gpu_lists(nvidia, amd)

    # Duplicate dropped (the first — NVIDIA — is kept), flagged with
    # both card names.
    assert len(merged) == 1
    assert merged[0]["name"] == "RTX 3090"
    assert merged[0]["vendor"] == "nvidia"
    assert any("BDF collision" in m and "RTX 3090" in m and "R9700" in m
               for m in caplog.messages)

    # Distinct BDFs (even with mixed domain width) are both kept and
    # renumbered dense.
    ok = _merge_gpu_lists(
        [{"index": 0, "name": "RTX 3090",
          "pci_bus_id": "00000000:44:00.0"}],
        [{"index": 0, "name": "R9700", "pci_bus_id": "0000:2d:00.0"}])
    assert [g["index"] for g in ok] == [0, 1]
    assert [g["vendor"] for g in ok] == ["nvidia", "amd"]


def test_sysfs_pci_vendor_id_reads_vendor_file(tmp_path):
    """The raw PCI vendor ID is read from the sysfs ``vendor`` file
    (pci.ids-independent). A fake device layout with a ``vendor`` file
    behind the BDF is resolved to the raw ID string."""
    from collectors.gpu import _sysfs_pci_vendor_id

    # Build a fake /sys/bus/pci/devices layout: {bdf: vendor_hex}.
    pci_dir = tmp_path / "pci"
    (pci_dir / "0000:2d:00.0").mkdir(parents=True)
    (pci_dir / "0000:2d:00.0" / "vendor").write_text("0x1002\n")
    (pci_dir / "0000:44:00.0").mkdir(parents=True)
    (pci_dir / "0000:44:00.0" / "vendor").write_text("0x10de\n")

    # The raw vendor ID is read from the vendor file.
    assert _sysfs_pci_vendor_id("0000:2d:00.0", str(pci_dir)) == "0x1002"
    assert _sysfs_pci_vendor_id("0000:44:00.0", str(pci_dir)) == "0x10de"
    # The 8-digit-domain form is normalized to the sysfs form.
    assert _sysfs_pci_vendor_id("00000000:2d:00.0", str(pci_dir)) == "0x1002"
    # A missing device node → None.
    assert _sysfs_pci_vendor_id("0000:ff:ff.0", str(pci_dir)) is None


def test_sysfs_pci_vendor_name_unknown_id_falls_back(tmp_path):
    """An unknown vendor ID falls back to the raw ID string (deterministic,
    pci.ids-independent). A fake device layout with an unknown vendor ID
    resolves to the raw ID string, not a name."""
    from collectors.gpu import _sysfs_pci_vendor_name

    pci_dir = tmp_path / "pci"
    (pci_dir / "0000:2d:00.0").mkdir(parents=True)
    (pci_dir / "0000:2d:00.0" / "vendor").write_text("0x9999\n")

    # Unknown ID → the raw ID string.
    assert _sysfs_pci_vendor_name("0000:2d:00.0", str(pci_dir)) == "0x9999"


def test_sysfs_pci_vendor_name_known_id_maps(tmp_path):
    """A known vendor ID is mapped to its name via the hardcoded map.
    A fake device layout with a known vendor ID resolves to the name."""
    from collectors.gpu import _sysfs_pci_vendor_name

    pci_dir = tmp_path / "pci"
    (pci_dir / "0000:2d:00.0").mkdir(parents=True)
    (pci_dir / "0000:2d:00.0" / "vendor").write_text("0x1002\n")
    (pci_dir / "0000:44:00.0").mkdir(parents=True)
    (pci_dir / "0000:44:00.0" / "vendor").write_text("0x10de\n")

    # Known IDs → names.
    assert _sysfs_pci_vendor_name("0000:2d:00.0", str(pci_dir)) == "AMD"
    assert _sysfs_pci_vendor_name("0000:44:00.0", str(pci_dir)) == "NVIDIA"


def test_gpu_name_prefers_tool_product_name():
    """The tool's own product/asic name (``amd-smi static --asic``) is
    preferred over lspci for the AMD path, so the label is not hostage
    to pci.ids freshness."""
    from collectors.gpu import _gpu_amd_smi

    monitor = json.dumps([
        {"gpu": 0, "gfx": {"value": 5, "unit": "%"},
         "vram_used": {"value": 100, "unit": "MB"},
         "vram_total": {"value": 32000, "unit": "MB"}},
    ])
    # The tool's own product/asic name (from amd-smi static --asic).
    static_asic = json.dumps([
        {"gpu": 0, "asic": "Radeon AI PRO R9700"},
    ])
    # lspci would return a different (plausible) name.
    lspci_name = (
        "Device:\tNavi 48 [Radeon Something Else]\n"
        "Class:\tVGA compatible controller\n"
        "Vendor:\tAdvanced Micro Devices, Inc. [AMD/ATI]\n"
    )

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "lspci":
            return _amd_smi_mock(lspci_name)
        if "static" in cmd:
            return _amd_smi_mock(static_asic)
        return _amd_smi_mock(monitor)

    with (
        patch("shutil.which", return_value="/usr/bin/amd-smi"),
        patch("subprocess.run", side_effect=fake_run),
        patch("collectors.gpu._amd_gpu_bus_id", return_value="0000:2d:00.0"),
    ):
        gpus = _gpu_amd_smi()

    assert len(gpus) == 1
    # The tool's own product name is preferred over the lspci name.
    assert gpus[0]["name"] == "Radeon AI PRO R9700"


def test_gpu_name_never_matches_bdf_shape():
    """Spec-mandated: run the real ``_gpu_amd_smi`` path on a fake host
    layout where lspci would return a BDF-shaped name (the poisoned
    first-``Device:``-line case) and assert no emitted GPU name matches a
    BDF/slot shape — the fix rejects it and falls back."""
    from collectors.gpu import _gpu_amd_smi, _is_implausible_gpu_name

    # lspci -vm with only a BDF-shaped Device: line (the bug: the
    # only/first Device: line is the slot, not the product name).
    lspci_bdf_only = (
        "Device:\t2d:00.0\n"
        "Class:\tVGA compatible controller\n"
        "Vendor:\tAdvanced Micro Devices, Inc. [AMD/ATI]\n"
    )
    monitor = json.dumps([
        {"gpu": 0, "gfx": {"value": 5, "unit": "%"},
         "vram_used": {"value": 100, "unit": "MB"},
         "vram_total": {"value": 32000, "unit": "MB"}},
    ])

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "lspci":
            return _amd_smi_mock(lspci_bdf_only)
        return _amd_smi_mock(monitor)  # amd-smi monitor/list/static

    with (
        patch("shutil.which", return_value="/usr/bin/amd-smi"),
        patch("subprocess.run", side_effect=fake_run),
        patch("collectors.gpu._amd_gpu_bus_id", return_value="0000:2d:00.0"),
    ):
        gpus = _gpu_amd_smi()

    assert len(gpus) == 1
    name = gpus[0]["name"]
    # The emitted name must never be a BDF/slot shape.
    assert not _is_implausible_gpu_name(name)
    # lspci name rejected and no tool name → the fallback.
    assert name == "AMD GPU"


def test_gpu_amd_negative_cache_skips_reprobe():
    """No AMD GPU → amd-smi is not re-run every poll; re-probe after TTL."""

    calls = {"n": 0}

    def fake_amd_smi():
        calls["n"] += 1
        return []

    with (
        patch.object(gpu_mod, "_gpu_amd_smi", side_effect=fake_amd_smi),
        patch.object(gpu_mod, "_gpu_rocm_smi", return_value=[]) as mock_rocm,
        patch.object(gpu_mod, "_gpu_amd_sysfs", return_value=[]) as mock_sysfs,
    ):
        assert gpu_mod._gpu_amd() == []
        assert calls["n"] == 1
        rocm_calls = mock_rocm.call_count
        sysfs_calls = mock_sysfs.call_count
        # Second poll within the window: negative-cached, nothing runs
        assert gpu_mod._gpu_amd() == []
        assert calls["n"] == 1
        assert mock_rocm.call_count == rocm_calls
        assert mock_sysfs.call_count == sysfs_calls
        # TTL elapses → re-probe (driver may have been loaded)
        gpu_mod._amd_absent_since -= gpu_mod._AMD_NEGATIVE_REPROBE_S + 1
        assert gpu_mod._gpu_amd() == []
        assert calls["n"] == 2


def test_gpu_amd_negative_cache_cleared_on_success():

    results = iter([[], [{"index": 0}], []])
    with (
        patch.object(gpu_mod, "_gpu_amd_smi", side_effect=lambda: next(results)),
        patch.object(gpu_mod, "_gpu_rocm_smi", return_value=[]),
        patch.object(gpu_mod, "_gpu_amd_sysfs", return_value=[]),
    ):
        assert gpu_mod._gpu_amd() == []
        assert gpu_mod._amd_absent_since is not None
        # GPU appears → negative cache cleared…
        gpu_mod._amd_absent_since -= 1000.0  # force re-probe due
        assert gpu_mod._gpu_amd() == [{"index": 0}]
        assert gpu_mod._amd_absent_since is None
        # …so the next poll probes again (no cache on the success path)
        assert gpu_mod._gpu_amd() == []


# ---------------------------------------------------------------------------
# config.yaml + CLI resolution
# ---------------------------------------------------------------------------

def test_load_config_valid(tmp_path):
    from app import load_config

    p = tmp_path / "config.yaml"
    p.write_text(
        "port: 8888\n"
        "poll_interval: 2.5\n"
        "llm_backend: litellm\n"
        "llama_enabled: false\n"
        "litellm_token: sk-test\n"
        "upstreams:\n"
        "  - name: node-a\n"
        "    url: http://node-a:5001\n"
        "unknown_key: 1\n"
    )
    cfg = load_config(str(p))
    assert cfg["port"] == 8888
    assert cfg["poll_interval"] == 2.5
    assert cfg["llm_backend"] == "litellm"
    assert cfg["llama_enabled"] is False
    assert cfg["litellm_token"] == "sk-test"
    assert cfg["upstreams"][0]["name"] == "node-a"


def test_load_config_missing(tmp_path, monkeypatch):
    from app import load_config

    monkeypatch.chdir(tmp_path)  # no config.yaml here
    assert load_config(None) == {}
    # not explicit: a missing path is a silent no-config case
    assert load_config(str(tmp_path / "nope.yaml")) == {}


def test_load_config_malformed_exits(tmp_path):
    from app import load_config

    p = tmp_path / "bad.yaml"
    p.write_text("port: [unclosed\n  bad: : :\n")
    with pytest.raises(SystemExit):
        load_config(str(p))


def test_load_config_not_a_mapping_exits(tmp_path):
    from app import load_config

    p = tmp_path / "list.yaml"
    p.write_text("- a\n- b\n")
    with pytest.raises(SystemExit):
        load_config(str(p))


def test_config_explicit_missing_exits(tmp_path):
    from app import load_config

    with pytest.raises(SystemExit):
        load_config(str(tmp_path / "nope.yaml"), explicit=True)


def test_load_config_invalid_value_exits(tmp_path):
    from app import load_config

    for bad in ("port: notanint\n", "poll_interval: -1\n",
               "llm_backend: quantum\n", "llama_enabled: maybe\n"):
        p = tmp_path / "badval.yaml"
        p.write_text(bad)
        with pytest.raises(SystemExit):
            load_config(str(p))


def _ns(**kw):
    base = dict(host=None, port=None, poll_interval=None, llama_url=None,
                vllm_url=None, litellm_url=None, litellm_token=None,
                strata_url=None, saber_url=None, llm_backend=None,
                default_view=None, no_llama=False, upstream=[])
    base.update(kw)
    return SimpleNamespace(**base)


def test_config_precedence_cli_wins():
    from app import resolve_settings

    # CLI beats config
    assert resolve_settings(_ns(port=9999), {"port": 8888})["port"] == 9999
    # config fills what CLI left unset
    assert resolve_settings(_ns(), {"port": 8888})["port"] == 8888
    # built-in default when neither provides a value
    assert resolve_settings(_ns(), {})["port"] == 5000
    assert resolve_settings(_ns(), {})["poll_interval"] == 1.0


def test_no_llama_flag_overrides_config():
    from app import resolve_settings

    # flag wins when present (even against config true)
    assert resolve_settings(_ns(no_llama=True),
                           {"llama_enabled": True})["llama_enabled"] is False
    # config false sticks when the flag is absent
    assert resolve_settings(_ns(),
                           {"llama_enabled": False})["llama_enabled"] is False
    # config true / default
    assert resolve_settings(_ns(),
                           {"llama_enabled": True})["llama_enabled"] is True
    assert resolve_settings(_ns(), {})["llama_enabled"] is True


def test_litellm_token_env_var_overrides_config(monkeypatch):
    from app import resolve_settings

    monkeypatch.setenv("RD_LITELLM_TOKEN", "env-token")
    # env wins over config
    assert resolve_settings(_ns(),
                           {"litellm_token": "cfg-token"})["litellm_token"] == "env-token"
    # env wins over the CLI flag too
    assert resolve_settings(_ns(litellm_token="cli-token"),
                           {"litellm_token": "cfg-token"})["litellm_token"] == "env-token"
    # and it reaches the legacy single-backend target
    s = resolve_settings(_ns(llm_backend="litellm"), {})
    assert s["llm_targets"][0].token == "env-token"


def test_litellm_token_env_var_unset_falls_back_to_config(monkeypatch):
    from app import resolve_settings

    monkeypatch.delenv("RD_LITELLM_TOKEN", raising=False)
    # config value used when the env var is absent
    assert resolve_settings(_ns(),
                           {"litellm_token": "cfg-token"})["litellm_token"] == "cfg-token"
    # CLI still beats config when the env var is absent
    assert resolve_settings(_ns(litellm_token="cli-token"),
                           {"litellm_token": "cfg-token"})["litellm_token"] == "cli-token"
    # and the legacy single-backend target falls back the same way
    s = resolve_settings(_ns(llm_backend="litellm"),
                        {"litellm_token": "cfg-token"})
    assert s["llm_targets"][0].token == "cfg-token"


def test_litellm_token_env_var_empty_falls_back_to_config(monkeypatch):
    from app import resolve_settings

    monkeypatch.setenv("RD_LITELLM_TOKEN", "")
    # an empty env var is treated as unset
    assert resolve_settings(_ns(),
                           {"litellm_token": "cfg-token"})["litellm_token"] == "cfg-token"
    s = resolve_settings(_ns(llm_backend="litellm"),
                        {"litellm_token": "cfg-token"})
    assert s["llm_targets"][0].token == "cfg-token"


def test_upstream_cli_merge_dedupe_cli_wins():
    from app import merge_upstreams

    merged = merge_upstreams(
        [{"name": "a", "url": "http://cfg-a"},
         {"name": "b", "url": "http://cfg-b"}],
        ["a=http://cli-a", "c=http://cli-c"])
    assert {u["name"]: u["url"] for u in merged} == {
        "a": "http://cli-a", "b": "http://cfg-b", "c": "http://cli-c"}
    # order: config order first, then CLI-only names in CLI order
    assert [u["name"] for u in merged] == ["a", "b", "c"]


def test_upstream_entry_malformed_skipped():
    from app import merge_upstreams

    merged = merge_upstreams(
        [{"name": "good", "url": "http://g"},
         {"name": "", "url": "http://x"},
         {"name": "nourl"},
         "notadict"],
        ["badspec", "=nourl", "ok=http://ok"])
    assert [u["name"] for u in merged] == ["good", "ok"]


# ---------------------------------------------------------------------------
# collect_upstream_metrics
# ---------------------------------------------------------------------------

def test_collect_upstream_happy_path():
    from collectors.llm import collect_upstream_metrics

    llm._upstream_last_good.clear()
    try:
        payload = {
            "timestamp": 1.0, "cpu": 12.5, "cpu_per_core": [1.0],
            "memory": {"percent": 50.0}, "gpus": [], "swap": None,
            "host_health": {}, "llm_enabled": True, "llm": None,
            "systems": [{"name": "nested"}], "app_level_key": "x",
        }
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})):
            # trailing slash on the configured URL is normalized away
            out = collect_upstream_metrics("http://127.0.0.1:9996/", "mock")
        assert out is not None
        assert out["status"] == "up"
        assert out["name"] == "mock"
        m = out["metrics"]
        assert m["cpu"] == 12.5
        assert m["memory"]["percent"] == 50.0
        assert "systems" not in m        # no recursion
        assert "app_level_key" not in m  # strict sanitizer
    finally:
        pass  # state cleared in-place


def test_collect_upstream_unreachable_returns_none():
    from collectors.llm import collect_upstream_metrics

    llm._upstream_last_good.clear()
    try:
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=ConnectionRefusedError("down")):
            assert collect_upstream_metrics(
                "http://127.0.0.1:9996", "mock") is None
    finally:
        pass  # state cleared in-place


def test_collect_upstream_stale_hold_then_expiry():
    from collectors.llm import collect_upstream_metrics

    clock = _FakeClock()
    payload = {"cpu": 5.0, "gpus": []}
    llm._upstream_last_good.clear()
    try:
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})), \
             patch("app.time.monotonic", clock):
            good = collect_upstream_metrics("http://127.0.0.1:9996", "mock")
            assert good is not None and good["status"] == "up"
            clock.advance(1.0)
            with patch("collectors.llm.urllib.request.urlopen",
                       side_effect=ConnectionRefusedError("down")):
                stale = collect_upstream_metrics(
                    "http://127.0.0.1:9996", "mock")
            assert stale is not None and stale["status"] == "stale"
            assert stale["metrics"]["cpu"] == 5.0
            clock.advance(20.0)  # beyond the 15 s hold
            with patch("collectors.llm.urllib.request.urlopen",
                       side_effect=ConnectionRefusedError("down")):
                assert collect_upstream_metrics(
                    "http://127.0.0.1:9996", "mock") is None
    finally:
        pass  # state cleared in-place


# ---------------------------------------------------------------------------
# MetricsCollector: upstream threads + snapshot systems array
# ---------------------------------------------------------------------------

def _wait_for_snapshot_with(collector, pred, timeout=5.0):
    """Poll get_latest until a snapshot satisfies *pred* (or timeout)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = collector.get_latest(timeout=0.5)
        if data is not None:
            m = json.loads(data)
            if pred(m):
                return m
    return None


def test_snapshot_systems_array():
    from app import MetricsCollector

    payload = {"cpu": 42.0, "cpu_per_core": [1.0, 2.0],
              "memory": {"percent": 33.0},
              "gpus": [{"index": 0, "utilization_pct": 7}],
              "swap": None, "host_health": {}, "llm_enabled": True,
              "llm": None, "systems": [{"name": "should-not-nest"}],
              "app_level": 1}
    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start_upstreams(
        [{"name": "mock", "url": "http://127.0.0.1:9996"}])
    collector.start()
    try:
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})):
            metrics = _wait_for_snapshot_with(
                collector,
                lambda m: any(s["name"] == "mock" and s["status"] == "up"
                             for s in m["systems"]))
            assert metrics is not None
            by_name = {s["name"]: s for s in metrics["systems"]}
            # local entry first, status up, metrics match the top-level keys
            assert metrics["systems"][0]["name"] == "local"
            assert by_name["local"]["status"] == "up"
            assert by_name["local"]["metrics"]["cpu"] == metrics["cpu"]
            assert by_name["local"]["metrics"]["memory"] == metrics["memory"]
            # upstream entry sanitized
            assert by_name["mock"]["status"] == "up"
            assert by_name["mock"]["metrics"]["cpu"] == 42.0
            assert by_name["mock"]["metrics"]["gpus"][0]["utilization_pct"] == 7
            assert "systems" not in by_name["mock"]["metrics"]
            assert "app_level" not in by_name["mock"]["metrics"]
            # `systems` never nests
            assert "systems" not in by_name["local"]["metrics"]
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_collector_upstream_thread_populates_latest():
    from app import MetricsCollector

    payload = {"cpu": 7.5, "gpus": []}
    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start_upstreams(
        [{"name": "mock", "url": "http://127.0.0.1:9996"}])
    collector.start()
    try:
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})):
            deadline = time.time() + 5
            while time.time() < deadline and not (
                    collector._upstream_latest.get("mock") or {}).get(
                        "status") == "up":
                time.sleep(0.05)
            latest = collector._upstream_latest.get("mock")
            assert latest is not None
            assert latest["status"] == "up"
            assert latest["metrics"]["cpu"] == 7.5
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_snapshot_upstream_down_after_hold_expiry():
    from app import MetricsCollector

    payload = {"cpu": 7.5, "gpus": []}
    up = {"ok": True}

    def fake_urlopen(req, timeout=None):
        if not up["ok"]:
            raise ConnectionRefusedError("down")
        return _http_response(json.dumps(payload).encode())

    clock = _FakeClock()
    llm._upstream_last_good.clear()
    collector = MetricsCollector(poll_interval=0.05)
    collector.llama_enabled = False
    try:
        with patch("collectors.llm.urllib.request.urlopen", side_effect=fake_urlopen), \
             patch("app.time.monotonic", clock):
            collector.start_upstreams(
                [{"name": "mock", "url": "http://127.0.0.1:9996"}])
            collector.start()
            # first fetch lands (up)
            deadline = time.time() + 5
            while time.time() < deadline and (
                    collector._upstream_latest.get("mock") or {}).get(
                        "status") != "up":
                time.sleep(0.05)
            assert (collector._upstream_latest.get("mock") or {}).get(
                "status") == "up"
            # upstream goes down; within the hold window -> stale
            up["ok"] = False
            clock.advance(1.0)
            deadline = time.time() + 5
            while time.time() < deadline and (
                    collector._upstream_latest.get("mock") or {}).get(
                        "status") != "stale":
                time.sleep(0.05)
            assert (collector._upstream_latest.get("mock") or {}).get(
                "status") == "stale"
            # beyond the 15 s hold -> None -> snapshot entry "down"
            clock.advance(20.0)
            deadline = time.time() + 5
            while time.time() < deadline and (
                    collector._upstream_latest.get("mock") is not None):
                time.sleep(0.05)
            assert collector._upstream_latest["mock"] is None
            metrics = _wait_for_snapshot_with(
                collector,
                lambda m: any(s["name"] == "mock" and s["status"] == "down"
                             and s["metrics"] is None
                             for s in m["systems"]))
            assert metrics is not None
    finally:
        collector.stop()
        collector.join(timeout=2)
        pass  # state cleared in-place


def test_start_upstreams_empty_noop():
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llama_enabled = False
    collector.start_upstreams([])
    assert collector._upstream_names == []
    assert collector._upstream_threads == []
    collector.start()
    try:
        data = collector.get_latest(timeout=3.0)
        assert data is not None
        metrics = json.loads(data)
        # systems is always present: the local entry at minimum
        assert [s["name"] for s in metrics["systems"]] == ["local"]
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_load_config_autodetect_present(tmp_path, monkeypatch):
    from app import load_config

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "port: 5099\npoll_interval: 2.5\n"
    )
    # path is None -> auto-detect ./config.yaml when present
    cfg = load_config(None)
    assert cfg["port"] == 5099
    assert cfg["poll_interval"] == 2.5


def test_snapshot_upstream_initial_down():
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0)
    collector.llama_enabled = False
    # A configured upstream before any fetch has landed (no
    # _upstream_last_good entry, thread not run / not yet fetched):
    # _upstream_latest is empty, so _collect must report "down".
    collector._upstream_names.append("mock")
    metrics = collector._collect()
    by_name = {s["name"]: s for s in metrics["systems"]}
    assert by_name["mock"]["status"] == "down"
    assert by_name["mock"]["metrics"] is None


# ---------------------------------------------------------------------------
# Strata backend (collect_strata_metrics + config plumbing)
# ---------------------------------------------------------------------------

@pytest.fixture()
def reset_strata_state():
    """Reset module-level Strata scrape history around a test."""

    # Clear in-place so the BaseLLMCollector aliases stay valid.
    llm._strata_prev.clear()
    llm._strata_last_good.clear()
    llm._strata_tie_warned = False
    yield
    # No restore needed – state is per-test and cleared in-place.


def _strata_doc(**over):
    """A minimal Strata /metrics document (serve/server.py metrics() shape)."""
    doc = {
        "engine": {"model": "qwen-test", "max_context": 262144,
                   "context": 262144, "kv": "int8", "images": False,
                   "version": "0.1.39"},
        "live": {"state": "idle", "queued": 0, "waiting": 0,
                 "parallel": 4, "running": 0,
                 "slots": [
                     {"slot": 0, "state": "idle", "held_tokens": 3692},
                     {"slot": 1, "state": "decoding", "prompt_tokens": 1000,
                      "generated": 50, "elapsed_s": 2.0, "tok_s": 40.0},
                     {"slot": 2, "state": "idle", "held_tokens": 0},
                     {"slot": 3, "state": "idle", "held_tokens": 0},
                 ]},
        "requests": [],
        "totals": {"since": time.time() - 100.0, "requests": 10,
                   "prompt_tokens": 10000.0, "reused": 5000.0,
                   "output_tokens": 500.0, "prompt_ms": 100.0,
                   "decode_ms": 200.0, "drafts_offered": 100.0,
                   "drafts_accepted": 75.0},
        "time": time.time(),
    }
    doc.update(over)
    return doc


def make_strata_server(body: bytes, calls: list | None = None):
    """Side_effect for llm.urllib.request.urlopen serving Strata /metrics.

    The Strata collector passes a urllib Request object (headers for the
    optional Bearer token), so resolve ``full_url`` like the LiteLLM
    fixture does and capture headers when *calls* is given (token tests).
    """
    import urllib.request as _ur

    def fake_urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        if calls is not None:
            headers = dict(req.header_items()) if isinstance(req, _ur.Request) else {}
            calls.append((url, headers))
        if str(url).endswith("/metrics"):
            return _http_response(body)
        raise ConnectionRefusedError(f"no route for {url}")
    return fake_urlopen


def test_collect_strata_happy_path(reset_strata_state):
    from collectors.llm import collect_strata_metrics

    body = json.dumps(_strata_doc()).encode()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body)):
        result = collect_strata_metrics("http://127.0.0.1:9998")

    assert result is not None
    assert result["status"] == "up"
    assert result["model"] == "qwen-test"
    assert result["state"] == "idle"
    assert result["requests_processing"] == 0.0
    assert result["requests_waiting"] == 0.0
    assert result["free_slots"] == 4
    assert result["total_slots"] == 4
    # Slot normalisation into the llama-shaped UI contract
    slots = result["slots"]
    assert slots[0]["context_used"] == 3692  # idle: held KV
    assert slots[0]["is_processing"] is False
    assert slots[1]["context_used"] == 1050  # active: prompt + generated
    assert slots[1]["is_processing"] is True
    assert slots[1]["decoded"] == 50
    assert slots[1]["context_pct"] == round(100.0 * 1050 / 262144, 1)
    # Cumulative totals
    assert result["gen_tokens_total"] == 500.0
    assert result["prompt_tokens_total"] == 10000.0
    assert result["prompt_tokens_cached_total"] == 5000.0
    assert result["requests_completed_total"] == 10.0
    assert result["prefix_cache_hit_pct"] == 50.0  # reused / prompt
    assert result["spec_accept_pct"] == 75.0       # accepted / offered
    # First scrape: no Δ-window rates, no request-window latencies
    assert "gen_tokens_per_s" not in result
    assert "prompt_tokens_per_s" not in result
    assert "ttft_seconds" not in result
    # Usage: reused is NESTED in prompt (vLLM-style), not added
    usage = result["usage"]
    assert usage["total_tokens"] == 10500
    assert usage["gen_tokens"] == 500
    assert usage["prompt_cached_pct"] == 50.0
    assert usage["uptime_s"] >= 99
    assert result["config"]["version"] == "0.1.39"
    assert result["config"]["context"] == 262144
    assert result["config"]["parallel"] == 4


def test_collect_strata_bearer_token_sent(reset_strata_state):
    """A configured token is sent as an Authorization: Bearer header."""
    from collectors.llm import collect_strata_metrics

    body = json.dumps(_strata_doc()).encode()
    calls: list = []
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body, calls=calls)):
        result = collect_strata_metrics("http://127.0.0.1:9998",
                                       token="sk-123")

    assert result is not None
    url, headers = calls[0]
    assert url == "http://127.0.0.1:9998/metrics"
    # urllib capitalizes header names (e.g. "Authorization")
    auth = [v for k, v in headers.items() if k.lower() == "authorization"]
    assert auth == ["Bearer sk-123"]

    # No token → no Authorization header (backward compatibility: a
    # tokenless strata entry sends no auth header at all)
    calls.clear()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body, calls=calls)):
        collect_strata_metrics("http://127.0.0.1:9998")
    url, headers = calls[0]
    assert all(k.lower() != "authorization" for k in headers)


def test_collect_strata_rates_and_request_windows(reset_strata_state):
    """Second scrape yields Δ-counter rates + means over NEW requests."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    first = json.dumps(_strata_doc()).encode()
    doc2 = _strata_doc()
    doc2["totals"]["output_tokens"] = 700.0   # +200 / 2 s -> Δ would say 100
    doc2["totals"]["prompt_tokens"] = 12000.0  # +2000 / 2 s -> Δ would say 1000
    # `reused` is present on both entries (W29): an entry that omits it
    # appends no sample at all, so leaving it out here would test the
    # missing-operand rule instead of the windowed means.
    doc2["requests"] = [
        {"time": 2600.0, "duration_s": 20.0, "prompt_ms": 4000.0,
         "prompt_tokens": 2000.0, "reused": 0.0, "decode_tok_s": 50.0},
        {"time": 2500.0, "duration_s": 10.0, "prompt_ms": 2000.0,
         "prompt_tokens": 1000.0, "reused": 0.0, "decode_tok_s": 50.0},
    ]
    second = json.dumps(doc2).encode()

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(first)):
        r1 = collect_strata_metrics("http://127.0.0.1:9998")
    assert "gen_tokens_per_s" not in r1
    assert "ttft_seconds" not in r1  # first scrape: no window

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(second)):
        r2 = collect_strata_metrics("http://127.0.0.1:9998")
    # Completion tick (engine idle): the ring's TRUE speeds replace the
    # one-tick counter-burst (mean decode_tok_s; prompt tokens / prompt_ms)
    assert r2["gen_tokens_per_s"] == 50.0
    assert r2["prompt_tokens_per_s"] == 500.0   # 3000 tok / 6 s prefill
    # Means over the two NEW finished requests
    assert r2["ttft_seconds"] == 3.0            # mean(2.0, 4.0)
    assert r2["e2e_latency_seconds"] == 15.0    # mean(10, 20)
    assert r2["itl_ms"] == 20.0                 # mean(1000/50, 1000/50)

    # Third scrape, same ring buffer: watermark excludes old requests
    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(second)):
        r3 = collect_strata_metrics("http://127.0.0.1:9998")
    assert "ttft_seconds" not in r3
    assert "e2e_latency_seconds" not in r3
    assert "itl_ms" not in r3


def test_collect_strata_prompt_rate_fallback_excludes_reused(reset_strata_state):
    """W20b: the strata counter-delta FALLBACK is Δ(prompt_tokens − reused),
    not a raw Δprompt_tokens — `reused` is a SUBSET of prompt_tokens, the
    same nesting the ring aggregate already uses.

    Both branches that could mask the fallback are switched off: the
    `requests` ring is empty (Σ fresh / Σ prompt_ms has nothing to divide)
    and `live.state` stays `idle`, not `reading`, so the live-prefill branch
    cannot fire. What is emitted is the fallback: (2000 − 1990) / 2 s = 5.0.

    Two mutations must fail here, which is why BOTH operands move:
    a raw Δ gives 1000.0 (M3), and subtracting `reused` without storing
    `new_prev["reused"]` leaves `prev.get("reused")` None, so the uncached
    branch never runs and the key comes out absent instead of 5.0 (M4 — the
    stored operand is load-bearing, not decorative)."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    first = json.dumps(_strata_doc()).encode()
    doc2 = _strata_doc()
    doc2["totals"]["prompt_tokens"] = 12000.0  # +2000 / 2 s
    doc2["totals"]["reused"] = 6990.0          # +1990 / 2 s
    second = json.dumps(doc2).encode()

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(first)):
        r1 = collect_strata_metrics("http://127.0.0.1:9998")
    assert "prompt_tokens_per_s" not in r1  # first scrape: no Δ-window

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(second)):
        r2 = collect_strata_metrics("http://127.0.0.1:9998")

    assert r2["prompt_tokens_per_s"] == 5.0


def test_collect_strata_prompt_rate_fallback_omitted_without_reused(
        reset_strata_state):
    """W20b: with no `reused` operand the counter-delta fallback is OMITTED,
    not emitted as a raw Δprompt_tokens.

    Same branch switch-off as the test above (empty `requests` ring, state
    `idle` not `reading`), plus `totals.reused` removed from both scrapes.
    Δprompt_tokens is 2000 over 2 s, so the cached-inclusive number would be
    1000.0; the gauge says nothing instead — `–` means unknown everywhere
    else in this dashboard, and a missing operand across a cross-scrape delta
    is unknown, not zero. The gen rate from the same scrape is still
    reported, so a blanket "no rates when reused is absent" cannot pass.

    Symmetric with the PRIMARY path since W29: the ring appends no sample
    for an entry with no `reused` either, so both strata prompt-rate paths
    omit rather than one omitting and one flattening the unknown to zero.
    The criterion that decides it, and the two recorded exceptions, live in
    `documentation/DECISIONS.md` ("One cached operand, three missing-value
    policies")."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    doc1 = _strata_doc()
    del doc1["totals"]["reused"]
    doc2 = _strata_doc()
    del doc2["totals"]["reused"]
    doc2["totals"]["prompt_tokens"] = 12000.0  # +2000 / 2 s
    doc2["totals"]["output_tokens"] = 700.0    # +200 / 2 s -> gen 100.0

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc1).encode())):
        collect_strata_metrics("http://127.0.0.1:9998")

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc2).encode())):
        r2 = collect_strata_metrics("http://127.0.0.1:9998")

    assert "prompt_tokens_per_s" not in r2
    assert r2["gen_tokens_per_s"] == 100.0


def test_collect_strata_live_rates_preferred_while_busy(reset_strata_state):
    """Strata totals.* only advance at request completion; while the
    engine is busy the live fields must drive the gauges instead."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    first = json.dumps(_strata_doc()).encode()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(first)):
        collect_strata_metrics("http://127.0.0.1:9998")  # baseline

    def scrape(doc):
        clock.advance(2.0)
        body = json.dumps(doc).encode()
        with patch("app.time.monotonic", clock), \
             patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_strata_server(body)):
            return collect_strata_metrics("http://127.0.0.1:9998")

    # Solo decode: counters frozen (rate would be 0.0) -> live.tok_s
    solo = _strata_doc()
    solo["live"] = dict(solo["live"], state="generating", running=1,
                        tok_s=42.5, tok_s_mean=40.0, slots=[])
    r = scrape(solo)
    assert r["gen_tokens_per_s"] == 42.5

    # Batch decode: live.tok_s is the engine's WINDOWED aggregate (sum
    # of every running request's recent rate - what the Monitor tab shows). The
    # per-slot tok_s values are whole-request means (generated /
    # since-first-token) and must NOT be summed: a long-running or
    # slowing request's mean outruns its windowed rate, over-reporting
    # (e.g. 55+55=110 while the windowed aggregate is 75).
    batch = _strata_doc()
    batch["live"] = dict(batch["live"], state="generating", running=2,
                         tok_s=75.0, slots=[
                             {"slot": 0, "state": "decoding",
                              "prompt_tokens": 10, "generated": 5,
                              "elapsed_s": 1.0, "tok_s": 55.0},
                             {"slot": 1, "state": "decoding",
                              "prompt_tokens": 20, "generated": 8,
                              "elapsed_s": 1.0, "tok_s": 55.0},
                             {"slot": 2, "state": "idle",
                              "held_tokens": 0},
                         ])
    r = scrape(batch)
    assert r["gen_tokens_per_s"] == 75.0  # windowed sum, not 55+55

    # No live.tok_s (edge: state flipped to generating without one):
    # fall back to tok_s_mean, still NOT the slot-sum
    fallback = _strata_doc()
    fallback["live"] = dict(fallback["live"], state="generating",
                           running=1, tok_s=None, tok_s_mean=40.0,
                           slots=[
                               {"slot": 0, "state": "decoding",
                                "prompt_tokens": 10, "generated": 5,
                                "elapsed_s": 1.0, "tok_s": 55.0},
                           ])
    r = scrape(fallback)
    assert r["gen_tokens_per_s"] == 40.0

    # Prefill (reading): live.prefill_tok_s_mean drives the prompt gauge
    reading = _strata_doc()
    reading["live"] = dict(reading["live"], state="reading", running=1,
                           prefill_tok_s_mean=1234.5, slots=[])
    r = scrape(reading)
    assert r["prompt_tokens_per_s"] == 1234.5

    # Idle again: no live fields -> back to the (frozen) counter rate
    idle = _strata_doc()
    r = scrape(idle)
    assert r["gen_tokens_per_s"] == 0.0


def test_collect_strata_prompt_prefill_last5(reset_strata_state):
    """prompt_tokens_per_s = the last 5 completed requests' prefill
    speed as a vLLM-style windowed aggregate (Σ fresh tokens / Σ read
    time), staying current on every tick instead of spiking at
    completion and freezing."""
    from collectors.llm import collect_strata_metrics

    # `reused` defaults to 0.0 (a measured zero): since W29 an entry that
    # omits the operand appends no sample, so a fixture built without it
    # would exercise the missing-operand rule, not the aggregate.
    def req(t, tok, ms, reused=0.0):
        return {"time": t, "prompt_tokens": tok, "prompt_ms": ms,
                "reused": reused}

    def scrape(doc):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_strata_server(
                       json.dumps(doc).encode())):
            return collect_strata_metrics("http://127.0.0.1:9998")

    # 6 completions: the 6th (oldest, 10000 tok/s) must NOT enter the
    # mean - only the 5 newest (all 500 tok/s).
    doc = _strata_doc()
    doc["requests"] = [
        req(3000.0, 100.0, 200.0),    # 500 tok/s  (newest)
        req(2900.0, 200.0, 400.0),    # 500
        req(2800.0, 300.0, 600.0),    # 500
        req(2700.0, 400.0, 800.0),    # 500
        req(2600.0, 500.0, 1000.0),   # 500
        req(2500.0, 1000.0, 100.0),   # 10000 - excluded (6th)
    ]
    r = scrape(doc)
    assert r["prompt_tokens_per_s"] == 500.0  # not (5*500+10000)/6

    # vLLM-style AGGREGATE (Σ fresh / Σ read time), not the per-request
    # mean: 1100 tok / 10.1 s = 108.9, whereas mean(1000, 100) = 550
    doc2 = _strata_doc()
    doc2["requests"] = [
        req(3000.0, 100.0, 100.0),    # 1000 tok/s
        req(2900.0, 1000.0, 10000.0), # 100 tok/s
    ]
    r = scrape(doc2)
    assert r["prompt_tokens_per_s"] == 108.9

    # Entries without a usable prompt_ms (older engine) are skipped
    doc3 = _strata_doc()
    doc3["requests"] = [
        req(3000.0, 100.0, 100.0),    # 1000 tok/s
        {"time": 2900.0, "prompt_tokens": 100.0, "reused": 0.0,
         "prompt_ms": None},
    ]
    r = scrape(doc3)
    assert r["prompt_tokens_per_s"] == 1000.0

    # Cached tokens are excluded (the engine's own prompt_per_second
    # definition): 20k tokens in 1 ms is a cache lookup, not a 20M
    # tok/s prefill - the FRESH (prompt_tokens - reused) work counts.
    # Both requests at 1000 tok/s -> aggregate 1100 / 1.1 s = 1000;
    # WITHOUT the subtraction it would be 20100 / 1.1 s = 18272.7.
    doc3b = _strata_doc()
    doc3b["requests"] = [
        req(3000.0, 100.0, 100.0),    # 1000 tok/s (no cache)
        {"time": 2900.0, "prompt_tokens": 20000.0, "reused": 19000.0,
         "prompt_ms": 1000.0},        # 1000 fresh tok / 1 s -> 1000 tok/s
    ]
    r = scrape(doc3b)
    assert r["prompt_tokens_per_s"] == 1000.0  # not 20100/1.1 = 18272.7

    # Fully cached (no fresh work) requests are skipped from the mean
    doc3c = _strata_doc()
    doc3c["requests"] = [
        req(3000.0, 100.0, 100.0),    # 1000 tok/s
        {"time": 2900.0, "prompt_tokens": 1000.0, "reused": 1000.0,
         "prompt_ms": 1.0},           # fully cached: skipped
    ]
    r = scrape(doc3c)
    assert r["prompt_tokens_per_s"] == 1000.0

    # Reading state with an EMPTY ring: the live prefill speed is the
    # fallback (no completed requests yet).
    doc4 = _strata_doc()
    doc4["live"] = dict(doc4["live"], state="reading",
                        prefill_tok_s_mean=999.0)
    r = scrape(doc4)
    assert r["prompt_tokens_per_s"] == 999.0

    # Reading state WITH ring data: the last-5 mean wins over the live
    # prefill (the gauge is a completed-requests window, vLLM-style).
    doc5 = _strata_doc()
    doc5["live"] = dict(doc5["live"], state="reading",
                        prefill_tok_s_mean=999.0)
    doc5["requests"] = [req(3000.0, 100.0, 100.0)]  # 1000 tok/s
    r = scrape(doc5)
    assert r["prompt_tokens_per_s"] == 1000.0


def test_collect_strata_prompt_prefill_needs_the_reused_operand(
        reset_strata_state):
    """W29 item 1: a ring entry with NO per-entry `reused` appends no sample.

    The shipped line read
    `fresh = None if pt is None else pt - (_strata_num(r.get("reused")) or 0.0)`.
    With the operand absent, `or 0.0` made `fresh == prompt_tokens`: a
    CACHED-INCLUSIVE numerator emitted because the cached operand was
    unknown, on a ring that samples anyway — the exact shape
    `documentation/DECISIONS.md` prohibits, whose standing exception is
    recorded for llama's `/metrics` delta and for nothing here. Strata's
    was the worse instance of the shape: llama's survives only because a
    later uncached path usually overwrites it, while this ring IS the
    primary prompt rate, so nothing overwrites it. Same rule W24 applied to
    vLLM's ring: no operand, no sample.

    Latent for the tracked fleet, not a wrong live number: the tracked
    scrape shows every ring entry carrying `reused`.

    Three directions, because the fix has two wrong sides:
      * **M1:** restore `or 0.0` → the operand-less entry samples its whole
        cached-inclusive prompt, the aggregate reads 750.0 where only the
        measured entry should count, and the all-unknown scrape publishes a
        number instead of `–` → FAIL.
      * **M2:** make `reused: 0` skip too (e.g. `if reused:`) → a real
        reading becomes an unknown, the opposite defect: DECISIONS.md's own
        rule is that `0` is a measurement → FAIL.
      * A `null` operand is the same unknown as an absent one → no sample.
    """
    from collectors.llm import collect_strata_metrics

    def scrape(doc):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_strata_server(
                       json.dumps(doc).encode())):
            return collect_strata_metrics("http://127.0.0.1:9998")

    # An entry that reports no `reused` leaves the window entirely; the
    # entry that DOES report it still contributes its 50 fresh / 100 ms.
    # With `or 0.0` restored the first entry adds 100 cached-inclusive
    # tokens over 100 ms and the aggregate becomes 150 / 0.2 s = 750.0.
    doc = _strata_doc()
    doc["requests"] = [
        {"time": 3000.0, "prompt_tokens": 100.0, "prompt_ms": 100.0},
        {"time": 2900.0, "prompt_tokens": 50.0, "reused": 0.0,
         "prompt_ms": 100.0},
    ]
    r = scrape(doc)
    assert r["prompt_tokens_per_s"] == 500.0  # not 750.0 (M1)

    # `reused: 0` is a measurement, not an unknown: a zero-reuse request
    # samples on its own. M2 (skip zeros) leaves the key absent here.
    doc2 = _strata_doc()
    doc2["requests"] = [{"time": 3000.0, "prompt_tokens": 100.0,
                         "reused": 0.0, "prompt_ms": 100.0}]
    r = scrape(doc2)
    assert r["prompt_tokens_per_s"] == 1000.0

    # A build that exports no per-entry `reused` reads `–`: every entry is
    # unknown, so the ring contributes nothing, and on a first scrape (no
    # previous counters) the counter-delta fallback cannot fill the gap
    # either. M1 emits 1000.0 for this document.
    doc3 = _strata_doc()
    doc3["requests"] = [
        {"time": 3000.0, "prompt_tokens": 100.0, "prompt_ms": 100.0},
        {"time": 2900.0, "prompt_tokens": 200.0, "reused": None,
         "prompt_ms": 200.0},
    ]
    r = scrape(doc3)
    assert "prompt_tokens_per_s" not in r


def test_collect_strata_rejects_non_strata_payloads(reset_strata_state):
    """JSON without engine+live shape, or non-JSON text -> None."""
    from collectors.llm import collect_strata_metrics

    for body in (b'{"hello": "world"}', b'not json at all'):
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_strata_server(body)):
            assert collect_strata_metrics("http://127.0.0.1:9998") is None


def test_collect_strata_stale_hold_and_expiry(reset_strata_state):
    """Failed scrape holds the last snapshot as stale for 15 s."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    body = json.dumps(_strata_doc()).encode()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body)):
        assert collect_strata_metrics("http://127.0.0.1:9998")["status"] == "up"

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        held = collect_strata_metrics("http://127.0.0.1:9998")
        assert held["status"] == "stale"
        clock.advance(20.0)
        assert collect_strata_metrics("http://127.0.0.1:9998") is None


def test_collect_llm_auto_prefers_strata_over_llama(reset_strata_state):
    """auto order: vLLM/LiteLLM down -> Strata wins before llama.cpp."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up"}), \
         patch("collectors.llm.collect_llama_metrics") as fake_llama:
        data = collector._collect_llm()
    assert data == {"status": "up", "backend": "strata"}
    fake_llama.assert_not_called()


def test_collect_llm_pinned_strata_skips_others():
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="strata",
                                 strata_url="http://s:8080")
    with patch("collectors.llm.collect_vllm_metrics") as fake_vllm, \
         patch("collectors.llm.collect_litellm_metrics") as fake_litellm, \
         patch("collectors.llm.collect_llama_metrics") as fake_llama, \
         patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up"}) as fake_strata:
        data = collector._collect_llm()
    assert data["backend"] == "strata"
    fake_strata.assert_called_once_with("http://s:8080",
                                        state_key="primary")
    fake_vllm.assert_not_called()
    fake_litellm.assert_not_called()
    fake_llama.assert_not_called()


def test_collect_one_strata_forwards_token_positionally():
    """W7b: the strata token wiring is end-to-end — a pinned strata
    target's token reaches collect_strata_metrics positionally (deleting
    the argument from the call would fail this test)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "strata", "http://s:8080", "sk-123")])
    with patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up"}) as fake_strata:
        data = collector._collect_one(collector.llm_targets[0])
    assert data["backend"] == "strata"
    fake_strata.assert_called_once_with("http://s:8080", "sk-123",
                                        state_key="s")


def test_security_pin_legacy_litellm_token_never_reaches_strata_target():
    """SECURITY PIN (W7b): the legacy ``litellm_token`` is a credential
    named for the litellm backend; a legacy ``llm_backend: strata``
    target must never carry it (pre-W7b it was forwarded to the strata
    scrape across a boundary the operator never configured)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="strata",
                                 strata_url="http://s:8080",
                                 litellm_token="sk-123")
    assert collector._targets_snapshot()[0].token is None


def test_config_strata_and_default_view(tmp_path):
    from app import load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llm_backend: strata\n"
        "strata_url: http://192.0.2.10:8080\n"
        "default_view: fleet\n"
    )
    cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    assert settings["llm_backend"] == "strata"
    assert settings["strata_url"] == "http://192.0.2.10:8080"
    assert settings["default_view"] == "fleet"


def test_default_view_defaults_to_local():
    from app import resolve_settings

    settings = resolve_settings(_ns(), {})
    assert settings["default_view"] == "local"
    assert settings["strata_url"] == "http://127.0.0.1:8080"


def test_default_view_invalid_exits(tmp_path):
    from app import load_config

    p = tmp_path / "bad_view.yaml"
    p.write_text("default_view: sidebar\n")
    with pytest.raises(SystemExit):
        load_config(str(p))


# ---------------------------------------------------------------------------
# Multi-LLM (targets, keyed state, payload shape, fleet, config)
# ---------------------------------------------------------------------------

def _multi_strata_router(bodies: dict):
    """urlopen side_effect routing several Strata servers by host:port."""
    def fake_urlopen(req, timeout=None):
        u = str(getattr(req, "full_url", req))
        if not u.endswith("/metrics"):
            raise ConnectionRefusedError(f"no route for {u}")
        for hostport, body in bodies.items():
            if hostport in u:
                if body is None:
                    raise ConnectionRefusedError(f"{hostport} down")
                return _http_response(body)
        raise ConnectionRefusedError(f"no route for {u}")
    return fake_urlopen


def test_multi_llm_state_keyed_per_target(reset_strata_state):
    """Two same-type targets keep independent rate windows and stale holds."""
    from collectors.llm import collect_strata_metrics

    clock = _FakeClock()
    doc_a, doc_b = _strata_doc(), _strata_doc()
    doc_b["totals"]["output_tokens"] = 900.0
    doc_b["engine"]["model"] = "qwen-b"
    body_a = json.dumps(doc_a).encode()
    body_b = json.dumps(doc_b).encode()
    router = _multi_strata_router({"h1": body_a, "h2": body_b})

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router):
        a1 = collect_strata_metrics("http://h1:8080", state_key="strata-a")
        b1 = collect_strata_metrics("http://h2:8080", state_key="strata-b")
    assert "gen_tokens_per_s" not in a1  # first scrape per key, independent
    assert "gen_tokens_per_s" not in b1

    clock.advance(2.0)
    doc_a["totals"]["output_tokens"] = 700.0   # +200 / 2 s = 100 t/s
    doc_b["totals"]["output_tokens"] = 1300.0  # +400 / 2 s = 200 t/s
    doc_b_body = json.dumps(doc_b).encode()
    router2 = _multi_strata_router({"h1": json.dumps(doc_a).encode(),
                                    "h2": doc_b_body})
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router2):
        a2 = collect_strata_metrics("http://h1:8080", state_key="strata-a")
        b2 = collect_strata_metrics("http://h2:8080", state_key="strata-b")
    assert a2["gen_tokens_per_s"] == 100.0
    assert b2["gen_tokens_per_s"] == 200.0
    assert a2["model"] == "qwen-test"
    assert b2["model"] == "qwen-b"

    # h1 down: stale-hold for strata-a only; strata-b unaffected
    clock.advance(2.0)
    router3 = _multi_strata_router({"h1": None, "h2": doc_b_body})
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen", side_effect=router3):
        a3 = collect_strata_metrics("http://h1:8080", state_key="strata-a")
        b3 = collect_strata_metrics("http://h2:8080", state_key="strata-b")
    assert a3["status"] == "stale"
    assert b3["status"] == "up"
    # W17a: `status` is set by the failure path and says nothing about
    # WHOSE payload is held. With `_prev` keyed per target but
    # `_last_good` read/written under a constant key, a3 holds target b's
    # last good payload (model qwen-b, 200.0 t/s) flagged stale and the
    # status assertions stay green. The held payload must be a's OWN last
    # good value.
    assert a3["model"] == "qwen-test"
    assert a3["gen_tokens_per_s"] == 100.0


def _collector_snapshot(collector):
    """_collect() with host-metric probes stubbed."""
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        return collector._collect()


def test_collector_multi_llm_entries_and_alias(reset_strata_state):
    """Two strata targets -> two ordered entries; `llm` = primary alias."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llm_targets = [
        LLMTarget("strata-a", "strata", "http://h1:8080"),
        LLMTarget("strata-b", "strata", "http://h2:8081"),
    ]
    doc_a, doc_b = _strata_doc(), _strata_doc()
    doc_b["totals"]["output_tokens"] = 900.0
    router = _multi_strata_router(
        {"h1:8080": json.dumps(doc_a).encode(),
         "h2:8081": json.dumps(doc_b).encode()})
    with patch("collectors.llm.urllib.request.urlopen", side_effect=router):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector._targets_snapshot()]
    snapshot = _collector_snapshot(collector)

    names = [e["name"] for e in snapshot["llms"]]
    assert names == ["strata-a", "strata-b"]
    assert all(e["backend"] == "strata" for e in snapshot["llms"])
    assert snapshot["llms"][1]["gen_tokens_total"] == 900.0
    # legacy alias: primary (first) entry, NOT an aggregate
    assert snapshot["llm"]["name"] == "strata-a"
    assert snapshot["llm"]["gen_tokens_total"] == 500.0


def test_collector_multi_llm_down_placeholders(reset_strata_state):
    """A dead target keeps a named down entry; alias None if it is primary."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llm_targets = [
        LLMTarget("strata-a", "strata", "http://h1:8080"),
        LLMTarget("strata-b", "strata", "http://h2:8081"),
    ]
    router = _multi_strata_router(
        {"h1:8080": None,  # down
         "h2:8081": json.dumps(_strata_doc()).encode()})
    with patch("collectors.llm.urllib.request.urlopen", side_effect=router):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector._targets_snapshot()]
    snapshot = _collector_snapshot(collector)

    a, b = snapshot["llms"]
    assert a == {"name": "strata-a", "backend": "strata", "status": "down"}
    assert b["status"] == "up"
    assert snapshot["llm"] is None  # primary down -> legacy contract


def test_collector_disabled_shape():
    """llama_enabled=False -> llm None AND llms [] (pinned contract)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    snapshot = _collector_snapshot(collector)
    assert snapshot["llm"] is None
    assert snapshot["llms"] == []


def test_legacy_config_single_primary_target():
    from app import resolve_settings

    settings = resolve_settings(_ns(llm_backend="vllm"), {})
    targets = settings["llm_targets"]
    assert len(targets) == 1
    assert targets[0].name == "primary"
    assert targets[0].backend == "vllm"
    assert targets[0].url == "http://127.0.0.1:5001"
    # auto keeps url None (probes per-type URLs on the collector)
    settings = resolve_settings(_ns(), {})
    assert settings["llm_targets"][0].backend == "auto"
    assert settings["llm_targets"][0].url is None


def test_llms_config_multi_and_primary_first(tmp_path):
    from app import load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: strata-main\n"
        "    backend: strata\n"
        "    url: http://192.0.2.10:8080\n"
        "  - name: coder\n"
        "    backend: strata\n"
        "    url: http://127.0.0.1:8081\n"
        "  - name: vllm-box\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
        "    primary: true\n"
    )
    settings = resolve_settings(_ns(), load_config(str(p)))
    names = [t.name for t in settings["llm_targets"]]
    assert names == ["vllm-box", "strata-main", "coder"]


def test_llms_config_conflicts_with_legacy(tmp_path):
    from app import resolve_settings

    cfg = {"llms": [{"name": "a", "backend": "strata",
                     "url": "http://x:8080"}],
           "llm_backend": "strata"}
    with pytest.raises(SystemExit):
        resolve_settings(_ns(), cfg)
    # CLI-side legacy flag conflicts too (raw presence)
    with pytest.raises(SystemExit):
        resolve_settings(_ns(llm_backend="llama"), cfg)


def test_llms_config_validation_errors(tmp_path):
    from app import load_config

    cases = [
        "llms: []\n",                                        # empty
        "llms: notalist\n",                                  # not a list
        "llms:\n  - {name: a, backend: auto, url: 'http://x'}\n",
        "llms:\n  - {name: 'bad name!', backend: strata, url: 'http://x'}\n",
        "llms:\n  - {name: a, backend: strata}\n",           # missing url
        ("llms:\n  - {name: a, backend: strata, url: 'http://x'}\n"
         "  - {name: a, backend: strata, url: 'http://y'}\n"),  # dup name
        ("llms:\n  - {name: a, backend: strata, url: 'http://x',"
         " primary: true}\n"
         "  - {name: b, backend: strata, url: 'http://y',"
         " primary: true}\n"),                               # two primaries
    ]
    for i, text in enumerate(cases):
        p = tmp_path / f"bad{i}.yaml"
        p.write_text(text)
        with pytest.raises(SystemExit):
            load_config(str(p))


def test_validate_llms_token_retained_for_backend_without_token_support(caplog):
    """W7 (re-valued by W25 / F7): a `token` on a backend that cannot use
    one (vllm) is warned about — and RETAINED.

    W24 warned and nulled, which made a warn-only feature a data-plane
    change: the nulling is what turned a wrong derivation into dropped
    credentials on the backends that do authenticate. Retention is inert —
    the `vllm` branch of `_collect_one` never passes `target.token`, and
    `collect_vllm_metrics` takes no token parameter and builds no header
    from one. RED when `token = None` comes back (M2)."""
    from app import _validate_llms

    def fail(msg):
        raise SystemExit(msg)

    with caplog.at_level(logging.WARNING, logger="app"):
        clean = _validate_llms(
            [{"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-123"}],
            fail)

    assert clean[0]["token"] == "sk-123", (
        "W25 (F7/M2): a warning must not change what goes on the wire")
    assert any("token ignored" in m for m in caplog.messages)


def test_validate_llms_token_kept_for_strata(caplog):
    """W7: a `token` on a strata entry is kept (sent as a Bearer
    header), not warned about like the backends that ignore the key."""
    from app import _validate_llms

    def fail(msg):
        raise SystemExit(msg)

    with caplog.at_level(logging.WARNING, logger="app"):
        clean = _validate_llms(
            [{"name": "s", "backend": "strata",
              "url": "http://192.0.2.1:8080", "token": "sk-123"}],
            fail)

    assert clean[0]["token"] == "sk-123"
    assert not any("token ignored" in m for m in caplog.messages)


def test_validate_llms_token_on_ignoring_backend_warns_and_names_it(
        monkeypatch, caplog):
    """W24 (item 3, the W5 defect class): `token:` is a valid entry key,
    so validation ACCEPTED it on a backend whose collector takes no token
    parameter at all (vLLM) and the scrape went out unauthenticated with
    nothing said about it — found because a live vLLM `/metrics` answered
    HTTP 401. Now it warns W5 style: non-fatal, logged, and collected
    into `/health`'s `config_warnings` — and it NAMES THE BACKEND, so the
    operator can tell which target is unauthenticated. The token VALUE
    must never reach the warning."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])

    def fail(msg):
        raise AssertionError(f"a warning must not be fatal: {msg}")

    with caplog.at_level(logging.WARNING, logger="app"):
        clean = _validate_llms(
            [{"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-secret"}],
            fail)

    # Retained, and still never forwarded: the dispatch, not validation,
    # is what keeps it off the wire (W25 / F7).
    assert clean[0]["token"] == "sk-secret", (
        "W25 (F7/M2): the warning must not drop the credential")
    warns = [w for w in app_mod._LLM_CONFIG_WARNINGS if "token ignored" in w]
    assert len(warns) == 1, warns
    assert "vllm" in warns[0], (
        "W24: the warning must name the backend that ignores the key")
    assert "sk-secret" not in warns[0], (
        "W5: a warning never echoes a token value")
    assert any("token ignored" in m for m in caplog.messages)


def test_validate_llms_token_on_token_backend_never_warns(monkeypatch):
    """W24: the warning is scoped to the backends that IGNORE the key.
    litellm and strata receive `target.token`, so an authenticated entry
    for either must stay clean — a warning that fires on every working
    target is a warning the operator stops reading."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])

    def fail(msg):
        raise AssertionError(f"a valid token must not be fatal: {msg}")

    for backend in ("litellm", "strata"):
        clean = _validate_llms(
            [{"name": backend, "backend": backend,
              "url": "http://192.0.2.1:8000", "token": "sk-1"}],
            fail)
        assert clean[0]["token"] == "sk-1", backend

    assert app_mod._LLM_CONFIG_WARNINGS == [], (
        "W24: no config warning for a backend that uses the token")


def test_validate_llms_token_warning_is_deduped(monkeypatch):
    """W24: the warning is deduped — `/health` shows the operator a LIST,
    so the same line twice buries the other warnings. Two validation
    passes over the same entry (the list is only cleared by
    `load_config`) must produce one entry, not two."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])

    def fail(msg):
        raise AssertionError(msg)

    entry = [{"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-1"}]
    _validate_llms(entry, fail)
    _validate_llms(entry, fail)

    warns = [w for w in app_mod._LLM_CONFIG_WARNINGS if "token ignored" in w]
    assert len(warns) == 1, warns


def test_validate_llms_token_warning_suppressed_when_derivation_broke(
        monkeypatch, caplog):
    """W25 (F7): an EMPTY derived set means the AST derivation broke, and
    the correct response is silence — not a warning that names the two
    backends which DO authenticate.

    With an empty set the message used to render as `… takes no Bearer
    token (only ), so this target is scraped without credentials`, and the
    `token = None` beside it dropped a working credential from litellm and
    strata. RED when the suppression is removed so the empty set fires the
    warning (M3)."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    monkeypatch.setattr(app_mod, "_token_backends", lambda: frozenset())

    def fail(msg):
        raise AssertionError(f"a warning must not be fatal: {msg}")

    with caplog.at_level(logging.WARNING, logger="app"):
        clean = _validate_llms(
            [{"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-1"},
             {"name": "l", "backend": "litellm",
              "url": "http://192.0.2.1:4000", "token": "sk-2"},
             {"name": "s", "backend": "strata",
              "url": "http://192.0.2.1:8080", "token": "sk-3"}],
            fail)

    assert app_mod._LLM_CONFIG_WARNINGS == [], (
        "W25 (F7/M3): a broken derivation must suppress the warning, not "
        "emit one that names the backends that use the token")
    assert not any("token ignored" in m for m in caplog.messages)
    # And nothing is dropped on the way: the failure mode this guards is
    # two healthy targets turning into 401s.
    assert [e["token"] for e in clean] == ["sk-1", "sk-2", "sk-3"]


@pytest.mark.parametrize("derived", [frozenset({"litellm"}),
                                     frozenset({"strata"})])
def test_validate_llms_token_warning_suppressed_when_derivation_lost_one(
        monkeypatch, caplog, derived):
    """W26: the sanity gate is a SUPERSET test, so losing EITHER backend
    means the derivation broke.

    `derivation_ok = "litellm" in token_backends` only noticed a set that
    had lost litellm. A derived set of `{"litellm"}` — strata's
    `_collect_one` branch losing its `target.token` mention in a refactor —
    passed it, and the operator then read, at `error` level and in
    `/health`'s `config_warnings`:

        llms[0].token ignored: backend 'strata' takes no Bearer token (only
        litellm), so this target is scraped without credentials — remove the
        key, or expect a 401 from an engine that requires one

    …beside a strata card reading `up`. Nothing breaks in the code (the
    token is retained); the harm arrives when a human obeys it and deletes a
    working credential — F7 re-entering through the operator instead of the
    code. **M2:** derive `{"litellm"}` → no warning may be emitted."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    monkeypatch.setattr(app_mod, "_token_backends", lambda: derived)

    def fail(msg):
        raise AssertionError(f"a warning must not be fatal: {msg}")

    with caplog.at_level(logging.WARNING, logger="app"):
        clean = _validate_llms(
            [{"name": "s", "backend": "strata",
              "url": "http://192.0.2.1:8080", "token": "sk-3"},
             {"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-1"}],
            fail)

    assert app_mod._LLM_CONFIG_WARNINGS == [], (
        f"W26 (M2): a derived set of {sorted(derived)} must not warn about "
        "an entry whose token works — the message tells the operator to "
        "remove it")
    assert not any("token ignored" in m for m in caplog.messages)
    assert [e["token"] for e in clean] == ["sk-3", "sk-1"]


def test_validate_llms_token_warning_fires_for_a_set_above_the_floor(
        monkeypatch):
    """W26: the gate is `floor ⊆ derived`, not equality. A backend that
    gains a token must not silence the warning for the backends that still
    ignore the key — otherwise the superset test would trade one blind spot
    for another."""
    import app as app_mod
    from app import _validate_llms

    monkeypatch.setattr(
        app_mod, "_token_backends",
        lambda: frozenset({"litellm", "strata", "vllm"}))
    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])

    def fail(msg):
        raise AssertionError(msg)

    _validate_llms(
        [{"name": "v", "backend": "vllm",
          "url": "http://192.0.2.1:8000", "token": "sk-1"},
         {"name": "l", "backend": "llama",
          "url": "http://192.0.2.1:8081", "token": "sk-2"}], fail)

    warns = [w for w in app_mod._LLM_CONFIG_WARNINGS if "token ignored" in w]
    assert len(warns) == 1, (
        f"W26: only the backend outside the derived set warns; {warns}")
    assert warns[0].startswith("llms[1].token ignored: backend 'llama'"), (
        "W26: the warning is about the entry whose backend is outside the "
        "derived set (the parenthesised list IS that set, so vllm belongs "
        f"there); {warns[0]!r}")


def test_token_backends_sourceless_deployment_degrades_to_no_warning(
        monkeypatch):
    """W25 (F7): a source-less deployment must not refuse to boot over a
    config warning. `load_config` calls `_validate_llms` with no `try`, so
    the `inspect.getsource` / `ast.parse` pair is wrapped and the answer
    degrades to an empty set — which `_validate_llms` reads as "say
    nothing`."""
    import inspect as inspect_mod

    import app as app_mod
    from app import _validate_llms

    def _raise(_obj):
        raise OSError("source not available")

    monkeypatch.setattr(inspect_mod, "getsource", _raise)
    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    app_mod._token_backends.cache_clear()
    try:
        assert app_mod._token_backends() == frozenset(), (
            "W25: an unreadable dispatch must degrade to an empty set, "
            "not raise")

        def fail(msg):
            raise AssertionError(f"must not raise at boot: {msg}")

        clean = _validate_llms(
            [{"name": "v", "backend": "vllm",
              "url": "http://192.0.2.1:8000", "token": "sk-1"}], fail)
    finally:
        app_mod._token_backends.cache_clear()

    assert clean[0]["token"] == "sk-1"
    assert app_mod._LLM_CONFIG_WARNINGS == []


def test_retained_token_on_an_ignoring_backend_never_reaches_the_wire(
        tmp_path):
    """W25 (F7): the claim that makes retention safe, verified end to end
    instead of asserted in a comment — a `token:` on a vllm entry now
    survives validation, so the DISPATCH must be what keeps it off the
    wire. `collect_vllm_metrics` / `collect_llama_metrics` /
    `collect_saber_metrics` take no token parameter and build no header
    from one; only the litellm and strata collectors do."""
    import urllib.request as _ur

    from app import MetricsCollector, load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: v\n    backend: vllm\n    url: http://v:8080\n"
        "    token: sk-MUST-NOT-LEAVE\n    primary: true\n"
        "  - name: l\n    backend: llama\n    url: http://l:8081\n"
        "    token: sk-LLAMA-NOPE\n"
        "  - name: b\n    backend: saber\n    url: http://b:8082\n"
        "    token: sk-SABER-NOPE\n"
    )
    settings = resolve_settings(_ns(), load_config(str(p)))
    collector = MetricsCollector(poll_interval=0.1,
                                llm_targets=settings["llm_targets"])

    calls: list[tuple[str, dict]] = []

    def fake_urlopen(req, timeout=None):
        url = str(getattr(req, "full_url", req))
        headers = dict(req.header_items()) \
            if isinstance(req, _ur.Request) else {}
        calls.append((url, headers))
        return _http_response(b"{}")

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=fake_urlopen):
        for target in collector.llm_targets:
            collector._collect_one(target)

    # Every target was actually scraped (llama also probes /health).
    assert {u.split("://", 1)[1].split("/")[0] for u, _ in calls} \
        == {"v:8080", "l:8081", "b:8082"}, calls
    for url, headers in calls:
        for key, value in headers.items():
            assert key.lower() != "authorization", (
                f"W25 (F7): {url} sent an Authorization header")
            assert "sk-" not in str(value)


def test_configured_token_never_reaches_payload_health_or_log(tmp_path,
                                                              caplog):
    """W26 (invariant): a sentinel token on EVERY backend must appear in
    neither the served payload, nor `/health`, nor the log.

    W25 stopped erasing `token`, so the field is now populated even for the
    backends whose collectors ignore it, and the blast radius of an
    accidental leak changed category: the same stray debug line that used to
    print `None` for a vllm target now prints a credential. `LLMTarget` is a
    `NamedTuple`, so `repr()` prints every field and `json.dumps()` of one is
    a plain list — no `TypeError`, no signal. No route from config to an HTTP
    response or a log line exists today (traced clean); this is the guard
    that keeps it that way, and until now the only end-to-end check was on
    outgoing `Authorization` headers.

    **M3:** remove the `LLMTarget.__repr__` mask → FAIL (the repr
    assertions). **M4:** put the token in the snapshot → FAIL (the payload
    assertion)."""
    import app as app_mod
    from app import MetricsCollector, load_config, resolve_settings

    sentinel = "sk-SENTINEL-4f9c1a7e"
    lines = ["llms:"]
    for i, backend in enumerate(app_mod._CONFIG_TARGET_BACKENDS):
        lines += [f"  - name: {backend}",
                  f"    backend: {backend}",
                  f"    url: http://{backend}:8080",
                  f"    token: {sentinel}"]
        if i == 0:
            lines.append("    primary: true")
    p = tmp_path / "config.yaml"
    p.write_text("\n".join(lines) + "\n")

    with caplog.at_level(logging.DEBUG):
        settings = resolve_settings(_ns(), load_config(str(p)))
        collector = MetricsCollector(poll_interval=0.1,
                                    llm_targets=settings["llm_targets"])
        assert {t.token for t in collector.llm_targets} == {sentinel}, (
            "W26: vacuous fixture — every backend must carry the sentinel")
        # The mask is what makes an accidental `log.debug("%r", target)`
        # inert; the field stays visible, the value does not.
        for target in collector.llm_targets:
            assert sentinel not in repr(target), (
                f"W26 (M3): repr() of the {target.name} target prints the "
                "token")
            # W27: `"token=" in repr(...)` was satisfied by an unconditional
            # `token=None`, so a mask that hides the field's PRESENCE — the
            # diagnostic value the docstring claims — passed. Assert the
            # mask's ANSWER, not just that the key is there.
            assert "token=<set>" in repr(target), (
                "W26/W27: a configured token must render as <set> — the "
                f"shape is diagnostic, found {repr(target)!r}")
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=lambda url, timeout=None: _http_response(b"{}")):
            collector._llm_latest = [
                collector._collect_one(t)
                for t in collector._targets_snapshot()]
        served = json.dumps(_collector_snapshot(collector))
        health = json.dumps(collector.health())
        logged = "\n".join(caplog.messages)

    for where, blob in (("payload", served), ("/health", health),
                        ("log", logged)):
        assert sentinel not in blob, (
            f"W26 (M4): the configured token reached the {where}")


def test_repr_distinguishes_an_empty_token_from_a_set_one(reset_strata_state):
    """W27 item 4 (M5): ``token: ""`` must not render as ``<set>``.

    ``__repr__`` masked on ``value is not None``, but every collector gates
    on TRUTHINESS (``collectors/llm.py:1976``: ``Authorization`` sent only
    ``if token else {}``) and ``_validate_llms``
    accepts an empty string (it only rejects a non-string). So an operator
    debugging a 401 read ``token=<set>`` in a debug line, concluded the
    credential was configured, and the wire was sending no ``Authorization``
    header at all. The mask now says what the collector will do: ``<set>``
    means a header goes out, ``<empty>`` means it does not, ``None`` means
    the key was absent.

    **M5:** restore ``value is not None`` → FAIL (the ``<empty>``
    assertion). A mask that drops the field entirely also fails, here and
    in test_configured_token_never_reaches_payload_health_or_log.
    """
    from app import LLMTarget
    from collectors.llm import collect_strata_metrics

    empty = LLMTarget(name="t", backend="strata", url="http://x:8081",
                      token="")
    assert "token=<empty>" in repr(empty), (
        f"W27 (M5): an empty token renders as {repr(empty)!r}; the "
        "collector sends no Authorization header for it, so <set> is a lie")
    assert "token=<set>" not in repr(empty), (
        f"W27 (M5): {repr(empty)!r} claims a credential is configured")
    unset = LLMTarget(name="t", backend="strata", url="http://x:8081")
    assert "token=None" in repr(unset), repr(unset)
    set_one = LLMTarget(name="t", backend="strata", url="http://x:8081",
                        token="sk-abc")
    assert "token=<set>" in repr(set_one), repr(set_one)
    assert "sk-abc" not in repr(set_one), "the mask stopped masking"

    # The mask matches the wire, which is the whole point of the change.
    body = json.dumps(_strata_doc()).encode()
    calls: list = []
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body, calls=calls)):
        collect_strata_metrics("http://127.0.0.1:9998", token="")
    _, headers = calls[0]
    assert all(k.lower() != "authorization" for k in headers), (
        "W27: the collector now DOES send a header for an empty token — "
        "then <empty> is the wrong mask; change both together")


def test_llms_block_per_entry_token_reaches_wire_end_to_end(tmp_path):
    """W8 (pins W7b): multi-``llms:`` config -> ``load_config`` ->
    ``resolve_settings`` -> ``_collect_one`` -> outgoing HTTP headers.
    Each entry's ``token:`` must reach only its own wire request, and a
    tokenless entry must send no Authorization header at all. A shared
    or cross-assigned credential (the W7b leak) is the failure this
    test prevents."""
    import urllib.request as _ur
    from app import MetricsCollector, load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: s\n"
        "    backend: strata\n"
        "    url: http://s:8081\n"
        "    token: sk-AAA\n"
        "    primary: true\n"
        "  - name: v\n"
        "    backend: vllm\n"
        "    url: http://v:8080\n"
        "  - name: p\n"
        "    backend: litellm\n"
        "    url: http://p:4000\n"
        "    token: sk-PROXY\n"
        "    count_in_fleet_total: false\n"
    )
    settings = resolve_settings(_ns(), load_config(str(p)))
    collector = MetricsCollector(poll_interval=0.1,
                                llm_targets=settings["llm_targets"])

    calls: list[tuple[str, dict]] = []

    def fake_urlopen(req, timeout=None):
        url = str(getattr(req, "full_url", req))
        headers = dict(req.header_items()) \
            if isinstance(req, _ur.Request) else {}
        calls.append((url, headers))
        return _http_response(b"{}")

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=fake_urlopen):
        for target in collector.llm_targets:
            collector._collect_one(target)

    assert len(calls) == 3
    by_url = dict(calls)
    assert set(by_url) == {"http://s:8081/metrics",
                          "http://v:8080/metrics",
                          "http://p:4000/metrics"}

    def auth(headers: dict) -> str | None:
        for k, v in headers.items():
            if k.lower() == "authorization":
                return v
        return None

    # strata entry: its own key on its own URL
    assert auth(by_url["http://s:8081/metrics"]) == "Bearer sk-AAA"
    # tokenless vllm entry: no Authorization header at all (a
    # "Bearer None" or an empty value both count as failures)
    assert auth(by_url["http://v:8080/metrics"]) is None
    # litellm entry: its own key — no cross-assignment between entries
    assert auth(by_url["http://p:4000/metrics"]) == "Bearer sk-PROXY"


def test_llms_config_count_in_fleet_total_defaults_true(tmp_path):
    """W2: absent `count_in_fleet_total` resolves to True (absent ==
    counted; positive polarity is the version-skew-safe default)."""
    from app import load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: a\n"
        "    backend: strata\n"
        "    url: http://127.0.2.10:8080\n"
    )
    settings = resolve_settings(_ns(), load_config(str(p)))
    assert settings["llm_targets"][0].count_in_fleet_total is True


def test_llms_config_count_in_fleet_total_invalid_type_exits(tmp_path):
    """W2: a non-boolean `count_in_fleet_total` exits (mirrors the
    `primary` boolean validation)."""
    from app import load_config

    p = tmp_path / "bad.yaml"
    p.write_text(
        "llms:\n"
        "  - name: a\n"
        "    backend: strata\n"
        "    url: http://127.0.2.10:8080\n"
        "    count_in_fleet_total: excluded\n"  # a string, not a bool
    )
    with pytest.raises(SystemExit):
        load_config(str(p))


def test_llms_config_count_in_fleet_total_roundtrip(tmp_path):
    """W2: `count_in_fleet_total: false` round-trips config -> settings
    -> LLMTarget; other entries keep the default True."""
    from app import load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: proxy\n"
        "    backend: litellm\n"
        "    url: http://127.0.2.10:4000\n"
        "    count_in_fleet_total: false\n"
        "  - name: engine-a\n"
        "    backend: strata\n"
        "    url: http://127.0.2.10:8080\n"
    )
    settings = resolve_settings(_ns(), load_config(str(p)))
    by_name = {t.name: t for t in settings["llm_targets"]}
    assert by_name["proxy"].count_in_fleet_total is False
    assert by_name["engine-a"].count_in_fleet_total is True


def test_llm_target_count_in_fleet_total_default_preserves_legacy_positions():
    """W2: the 5th LLMTarget field is defaulted, so the positional
    3-arg and 4-arg constructions (used by existing tests and the
    legacy single-target path) still compile and default to True."""
    from app import LLMTarget

    t3 = LLMTarget("a", "strata", "http://127.0.2.10:8080")
    assert t3.count_in_fleet_total is True
    t4 = LLMTarget("a", "strata", "http://127.0.2.10:8080", None)
    assert t4.count_in_fleet_total is True
    t5 = LLMTarget("a", "strata", "http://127.0.2.10:8080", None, False)
    assert t5.count_in_fleet_total is False


def test_upstream_sanitizer_forwards_llms():
    from collectors.llm import collect_upstream_metrics

    llm._upstream_last_good.clear()
    try:
        payload = {
            "timestamp": 1.0, "cpu": 5.0, "memory": {}, "gpus": [],
            "llm_enabled": True,
            "llm": {"name": "primary", "backend": "strata", "status": "up"},
            "llms": [
                {"name": "primary", "backend": "strata", "status": "up"},
                {"name": "second", "backend": "vllm", "status": "down"},
            ],
            "systems": [{"name": "nested"}],
        }
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})):
            out = collect_upstream_metrics("http://127.0.0.1:9996", "mock")
        m = out["metrics"]
        assert len(m["llms"]) == 2
        assert m["llms"][1]["name"] == "second"
        assert "systems" not in m
    finally:
        pass  # state cleared in-place


def test_fleet_projection_peer_preserves_count_flag():
    """W2: a peer's `count_in_fleet_total: false` survives the upstream
    sanitizer (llms[] passes through wholesale; `_PEER_PROJECTION_KEYS`
    filters top-level keys only), so the fleet strip/chart on the
    aggregating dashboard see the flag."""
    from collectors.llm import collect_upstream_metrics

    llm._upstream_last_good.clear()
    try:
        payload = {
            "timestamp": 1.0, "cpu": 5.0, "memory": {}, "gpus": [],
            "llm_enabled": True,
            "llms": [
                {"name": "primary", "backend": "strata", "status": "up",
                 "gen_tokens_per_s": 100.0},
                {"name": "excluded", "backend": "litellm", "status": "up",
                 "gen_tokens_per_s": 50.0,
                 "count_in_fleet_total": False},
            ],
            "systems": [{"name": "nested"}],
        }
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=make_llama_server(
                       {"/api/metrics": json.dumps(payload).encode()})):
            out = collect_upstream_metrics("http://127.0.0.1:9996", "mock")
        m = out["metrics"]
        by_name = {e["name"]: e for e in m["llms"]}
        assert by_name["excluded"]["count_in_fleet_total"] is False
        assert "count_in_fleet_total" not in by_name["primary"]
    finally:
        pass  # state cleared in-place


def test_llama_usage_state_path_per_target(tmp_path, monkeypatch):
    from collectors.llm import _llama_usage_state_path

    monkeypatch.setenv("RD_LLAMA_USAGE_STATE",
                       str(tmp_path / "llama_usage_state.json"))
    assert _llama_usage_state_path() == str(
        tmp_path / "llama_usage_state.json")
    assert _llama_usage_state_path("coder") == str(
        tmp_path / ".llama_usage_state.coder.json")


def test_llama_process_dropped_for_multi_llama_targets():
    """The local process can only be attributed to the sole llama target."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llm_targets = [
        LLMTarget("llama-a", "llama", "http://127.0.0.1:8080"),
        LLMTarget("llama-b", "llama", "http://127.0.0.1:8081"),
    ]
    with patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up", "process": {"rss_gb": 3.0}}):
        entry = collector._collect_one(collector.llm_targets[0])
    assert "process" not in entry


def test_llama_process_kept_for_sole_local_target():
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llm_targets = [LLMTarget("primary", "llama",
                                       "http://127.0.0.1:8080")]
    with patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up", "process": {"rss_gb": 3.0}}):
        entry = collector._collect_one(collector.llm_targets[0])
    assert entry["process"] == {"rss_gb": 3.0}


def test_llama_process_dropped_for_remote_url():
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    collector.llm_targets = [LLMTarget("primary", "llama",
                                       "http://192.0.2.20:5001")]
    with patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up", "process": {"rss_gb": 3.0}}):
        entry = collector._collect_one(collector.llm_targets[0])
    assert "process" not in entry


def test_collector_entry_omits_count_key_when_counted():
    """W2: a counted target (default True) emits NO
    `count_in_fleet_total` key on the success path (absent == counted;
    default payloads stay byte-identical)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    target = LLMTarget("counted", "strata", "http://127.0.2.10:8080")
    with patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up",
                            "gen_tokens_per_s": 10.0}):
        entry = collector._collect_one(target)
    assert entry["name"] == "counted"
    assert entry["status"] == "up"
    assert "count_in_fleet_total" not in entry


def test_collector_entry_marks_excluded_engine():
    """W2: an excluded target (count_in_fleet_total=False) carries
    `count_in_fleet_total: false` on the success path, beside
    `name` — the fleet strip/chart omit it; its own card stays."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    target = LLMTarget("excluded", "litellm", "http://127.0.2.10:4000",
                       None, False)
    with patch("collectors.llm.collect_litellm_metrics",
               return_value={"status": "up",
                            "gen_tokens_per_s": 10.0}):
        entry = collector._collect_one(target)
    assert entry["name"] == "excluded"
    assert entry["status"] == "up"
    assert entry["count_in_fleet_total"] is False


def test_collector_down_placeholder_carries_count_flag():
    """W2: the down placeholder carries the flag too, so names/flags
    stay stable in the UI while a target is down (excluded: key
    present and false; counted: key absent)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1)
    excluded = LLMTarget("excluded", "strata", "http://127.0.2.10:8080",
                        None, False)
    counted = LLMTarget("counted", "strata", "http://127.0.2.10:8081")
    with patch("collectors.llm.collect_strata_metrics", return_value=None):
        down_excluded = collector._collect_one(excluded)
        down_counted = collector._collect_one(counted)
    assert down_excluded["status"] == "down"
    assert down_excluded["count_in_fleet_total"] is False
    assert down_counted["status"] == "down"
    assert "count_in_fleet_total" not in down_counted


# ---------------------------------------------------------------------------
# T2 — fixed-rate cadence + subprocess negative caching off the snapshot path
# ---------------------------------------------------------------------------

def test_fixed_rate_schedule_holds_period_under_collect_cost():
    """Fixed-rate scheduling (next += interval): with a 0.5 s _collect()
    and a 1.0 s poll_interval the inter-snapshot period stays ≈1.0 s
    (the old sleep-after-collect produced ≈1.5 s)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    stamps: list[float] = []

    def fake_collect() -> dict:
        stamps.append(time.time())  # cycle start ≈ slot start
        time.sleep(0.5)
        return {"timestamp": time.time()}

    collector._collect = fake_collect
    collector.start()
    try:
        time.sleep(4.5)
    finally:
        collector.stop()
        collector.join(timeout=3)
    assert len(stamps) >= 3
    periods = [b - a for a, b in zip(stamps, stamps[1:])]
    for p in periods:
        assert 0.6 <= p <= 1.4, \
            f"period {p:.3f}s — expected ≈1.0s, not ≈1.5s"


def test_cycle_duration_and_drift_logged(caplog):
    """Each cycle logs its _collect() duration and drift vs the fixed
    schedule (one DEBUG line per cycle; no INFO flood at the default
    level)."""
    import re

    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.2, llama_enabled=False)
    collector._collect = lambda: {"timestamp": time.time()}
    with caplog.at_level(logging.DEBUG, logger="app"):
        collector.start()
        try:
            time.sleep(0.7)
        finally:
            collector.stop()
            collector.join(timeout=2)
    cycle_logs = [r for r in caplog.records
                 if "cycle:" in r.getMessage()
                 and "drift=" in r.getMessage()]
    assert len(cycle_logs) >= 2
    pattern = re.compile(r"collect=\d+\.\d\d+s drift=[+-]\d+\.\d\d+s")
    assert any(pattern.search(r.getMessage()) for r in cycle_logs)


def test_sysfs_pci_vendor_name_never_raises(tmp_path):
    """The sysfs vendor-name resolution never raises — a missing device
    node, a malformed BDF, or an absent vendor file all resolve to a
    fallback (``unknown`` or the raw ID string) without stalling the
    snapshot path."""
    from collectors.gpu import _sysfs_pci_vendor_name

    # A BDF with no device node → "unknown" (no raise).
    assert _sysfs_pci_vendor_name("0000:ff:ff.0", str(tmp_path)) == "unknown"
    # A malformed BDF → "unknown" (no raise).
    assert _sysfs_pci_vendor_name("garbage", str(tmp_path)) == "unknown"
    # A device node with no vendor file → "unknown" (the open fails
    # cleanly, no raise).
    (tmp_path / "0000:2d:00.0").mkdir(parents=True)
    assert _sysfs_pci_vendor_name("0000:2d:00.0", str(tmp_path)) == "unknown"


def test_poll_interval_semantics_unchanged():
    """poll_interval still means the target period between snapshots:
    config plumbing (CLI > config > default) is intact and the run
    loop schedules at that rate."""
    from app import MetricsCollector, resolve_settings

    assert resolve_settings(_ns(), {})["poll_interval"] == 1.0
    assert resolve_settings(_ns(), {"poll_interval": 2.5})["poll_interval"] == 2.5
    assert resolve_settings(_ns(poll_interval=3.5),
                           {"poll_interval": 2.5})["poll_interval"] == 3.5

    collector = MetricsCollector(poll_interval=0.3, llama_enabled=False)
    assert collector.poll_interval == 0.3
    stamps: list[float] = []

    def fake_collect() -> dict:
        stamps.append(time.time())
        return {"timestamp": time.time()}

    collector._collect = fake_collect
    collector.start()
    try:
        time.sleep(1.2)
    finally:
        collector.stop()
        collector.join(timeout=2)
    assert len(stamps) >= 3
    for a, b in zip(stamps, stamps[1:]):
        assert 0.15 <= b - a <= 0.45, f"period {b - a:.3f}s != target 0.3s"


# ---------------------------------------------------------------------------
# T6 — LLM publish path busy-latch + Strata slot diagnosability
# ---------------------------------------------------------------------------

def test_llm_busy_latch_publishes_latest():
    """A busy tick the slow main loop missed (current sample is idle but a
    newer busy sample was latched) is still published — the busy state is
    not discarded."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0)
    collector.llama_enabled = True
    # The current sample (what the main loop reads) is idle.
    collector._llm_latest = [
        {"name": "primary", "backend": "strata", "status": "up",
         "state": "idle", "requests_processing": 0.0}]
    # A busy sample was latched by the LLM thread (a busy tick the main
    # loop missed); it has not yet been published.
    collector._llm_busy_latch = [
        {"name": "primary", "backend": "strata", "status": "up",
         "state": "generating", "requests_processing": 1.0}]
    collector._llm_busy_latch_id = 1
    collector._llm_busy_latch_published_id = 0

    metrics = collector._collect()
    # The latched busy sample is published (not the idle current).
    assert metrics["llms"] == collector._llm_busy_latch
    assert metrics["llms"][0]["state"] == "generating"
    # The legacy `llm` key is the primary entry (busy, not down).
    assert metrics["llm"]["state"] == "generating"
    # The watermark advanced, so the latch is not re-published next cycle.
    assert collector._llm_busy_latch_published_id == 1

    # Next cycle: current is still idle, no new latch -> the idle current
    # is published (the latch is not re-published).
    metrics2 = collector._collect()
    assert metrics2["llms"] == collector._llm_latest
    assert metrics2["llms"][0]["state"] == "idle"


def test_strata_slot_diagnosability_fields(reset_strata_state):
    """The Strata LLM entry carries state_seen, slots_busy, last_busy_ts,
    slots_state_mismatch with correct types/values for a busy payload."""
    from collectors.llm import collect_strata_metrics

    doc = _strata_doc()
    doc["live"]["state"] = "generating"
    doc["live"]["running"] = 1
    body = json.dumps(doc).encode()
    with patch("app.time.time", return_value=12345.0), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body)):
        result = collect_strata_metrics("http://127.0.0.1:9998")

    assert result is not None
    # slots_busy: one busy slot (slot 1 is decoding).
    assert result["slots_busy"] == 1
    # slots_state_mismatch: slot activity (1 busy) agrees with running (1)
    # -> no mismatch.
    assert result["slots_state_mismatch"] is False
    # state_seen: the raw state string (generating).
    assert result["state_seen"] == "generating"
    # last_busy_ts: a float epoch ts (a slot is busy).
    assert isinstance(result["last_busy_ts"], float)
    assert result["last_busy_ts"] == 12345.0


def test_strata_is_processing_cheap_guard(reset_strata_state):
    """A slot whose state string is idle but has generated tokens (or
    elapsed time) is marked is_processing (the cheap guard catches short
    requests whose state lags the activity)."""
    from collectors.llm import collect_strata_metrics

    # Positive: a slot with state "idle" but generated > 0 (a short
    # request whose state string lags the actual activity).
    doc = _strata_doc()
    doc["live"]["slots"] = [
        {"slot": 0, "state": "idle", "held_tokens": 0,
         "generated": 10, "elapsed_s": 0.5},
    ]
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc).encode())):
        result = collect_strata_metrics("http://127.0.0.1:9998",
                                       state_key="pos")
    assert result is not None
    # The cheap guard: state is idle, but generated > 0 -> processing.
    assert result["slots"][0]["is_processing"] is True
    assert result["slots_busy"] == 1

    # Negative: a truly idle slot (no generated, no elapsed) is not
    # processing.
    doc2 = _strata_doc()
    doc2["live"]["slots"] = [
        {"slot": 0, "state": "idle", "held_tokens": 5},
    ]
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc2).encode())):
        result2 = collect_strata_metrics("http://127.0.0.1:9998",
                                        state_key="neg")
    assert result2["slots"][0]["is_processing"] is False
    assert result2["slots_busy"] == 0


def test_strata_slots_state_mismatch(reset_strata_state):
    """slots_state_mismatch = any(active) != (running > 0): True when
    slot-level activity disagrees with the engine-level running count,
    False when they agree."""
    from collectors.llm import collect_strata_metrics

    # Case 1 (mismatch): a busy slot but running = 0.
    doc1 = _strata_doc()
    doc1["live"]["running"] = 0
    doc1["live"]["slots"] = [
        {"slot": 0, "state": "decoding", "prompt_tokens": 100,
         "generated": 10, "elapsed_s": 1.0},
    ]
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc1).encode())):
        r1 = collect_strata_metrics("http://127.0.0.1:9998", state_key="m1")
    assert r1["slots_state_mismatch"] is True

    # Case 2 (agree, both active): a busy slot and running > 0.
    doc2 = _strata_doc()
    doc2["live"]["running"] = 1
    doc2["live"]["slots"] = [
        {"slot": 0, "state": "decoding", "prompt_tokens": 100,
         "generated": 10, "elapsed_s": 1.0},
    ]
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc2).encode())):
        r2 = collect_strata_metrics("http://127.0.0.1:9998", state_key="a1")
    assert r2["slots_state_mismatch"] is False

    # Case 3 (agree, both idle): no busy slot and running = 0.
    doc3 = _strata_doc()
    doc3["live"]["running"] = 0
    doc3["live"]["slots"] = [
        {"slot": 0, "state": "idle", "held_tokens": 5},
    ]
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(json.dumps(doc3).encode())):
        r3 = collect_strata_metrics("http://127.0.0.1:9998", state_key="i1")
    assert r3["slots_state_mismatch"] is False


def test_strata_empty_slot_list_not_silently_dropped(reset_strata_state):
    """An empty slot list is not silently discarded: out["slots"] is
    present (as []) so the empty case is explicit / diagnosable."""
    from collectors.llm import collect_strata_metrics

    doc = _strata_doc()
    doc["live"]["slots"] = []
    body = json.dumps(doc).encode()
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_strata_server(body)):
        result = collect_strata_metrics("http://127.0.0.1:9998")

    assert result is not None
    # The empty slot list is present (not silently dropped).
    assert "slots" in result
    assert result["slots"] == []
    # slots_busy is 0 (no busy slots).
    assert result["slots_busy"] == 0


# ---------------------------------------------------------------------------
# Saber — inference-engine Prometheus collector (S1)
# ---------------------------------------------------------------------------

# A verbatim-value slice of a live saber `/metrics` probe: every family
# the collector reads, plus the # TYPE-less sched_prefill_alone_us_total
# pair (probe lines 457-458) and the underscore-named
# saber_fn126_downscaled_total (probe line 64). Values are copied from
# the probe, not recomputed. The probe file itself sits in the gitignored
# scratch directory and is NOT in the repository — these line numbers are
# the reader's only handle on it.
SABER_METRICS_SAMPLE = (
    '# HELP saber:num_requests_running Number of requests in model execution batches.\n'
    '# TYPE saber:num_requests_running gauge\n'
    'saber:num_requests_running{engine="0",model_name="Qwen3.8"} 2.0\n'
    '# HELP saber:num_requests_waiting Number of requests waiting to be processed.\n'
    '# TYPE saber:num_requests_waiting gauge\n'
    'saber:num_requests_waiting{engine="0",model_name="Qwen3.8"} 0.0\n'
    '# HELP saber:prompt_tokens_total Number of prefill tokens processed.\n'
    '# TYPE saber:prompt_tokens_total counter\n'
    'saber:prompt_tokens_total{engine="0",model_name="Qwen3.8"} 442550.0\n'
    '# HELP saber:generation_tokens_total Number of generation tokens processed.\n'
    '# TYPE saber:generation_tokens_total counter\n'
    'saber:generation_tokens_total{engine="0",model_name="Qwen3.8"} 1511.0\n'
    '# HELP saber:spec_decode_num_drafts_total Number of spec decoding drafts.\n'
    '# TYPE saber:spec_decode_num_drafts_total counter\n'
    'saber:spec_decode_num_drafts_total{engine="0",model_name="Qwen3.8"} 604.0\n'
    '# HELP saber:spec_decode_num_draft_tokens_total Number of draft tokens.\n'
    '# TYPE saber:spec_decode_num_draft_tokens_total counter\n'
    'saber:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen3.8"} 4228.0\n'
    '# HELP saber:spec_decode_num_accepted_tokens_total Number of accepted tokens.\n'
    '# TYPE saber:spec_decode_num_accepted_tokens_total counter\n'
    'saber:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen3.8"} 1388.0\n'
    '# HELP saber:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position.\n'
    '# TYPE saber:spec_decode_num_accepted_tokens_per_pos_total counter\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="0"} 481.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="1"} 347.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="2"} 218.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="3"} 153.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="4"} 90.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="5"} 62.0\n'
    'saber:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="Qwen3.8",position="6"} 37.0\n'
    '# HELP saber:engine_clean Latched health flag (1 clean since boot, 0 after any fault).\n'
    '# TYPE saber:engine_clean gauge\n'
    'saber:engine_clean{engine="0",model_name="Qwen3.8"} 1.0\n'
    '# HELP saber:sched_aborts_running_total Requests aborted while running.\n'
    '# TYPE saber:sched_aborts_running_total counter\n'
    'saber:sched_aborts_running_total{engine="0",model_name="Qwen3.8"} 1.0\n'
    'saber:sched_aborts_waiting_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:sched_aborts_parked_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:admission_refused_kv_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:admission_refused_gdn_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:admission_refused_batch_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:kv_lazy_preemptions_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:kv_lazy_recompute_tokens_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    '# HELP saber:engine_decode_steps_total Decode steps executed.\n'
    '# TYPE saber:engine_decode_steps_total counter\n'
    'saber:engine_decode_steps_total{engine="0",model_name="Qwen3.8"} 605.0\n'
    '# HELP saber:sched_decode_step_us_total Cumulative decode step time, microseconds.\n'
    '# TYPE saber:sched_decode_step_us_total counter\n'
    'saber:sched_decode_step_us_total{engine="0",model_name="Qwen3.8"} 21229624.0\n'
    '# HELP saber:engine_committed_tokens_total Tokens committed to output.\n'
    '# TYPE saber:engine_committed_tokens_total counter\n'
    'saber:engine_committed_tokens_total{engine="0",model_name="Qwen3.8"} 1993.0\n'
    '# HELP saber:engine_prefill_live_rows_total Prompt rows the prefill chunks carried.\n'
    '# TYPE saber:engine_prefill_live_rows_total counter\n'
    'saber:engine_prefill_live_rows_total{engine="0",model_name="Qwen3.8"} 223418.0\n'
    '# HELP saber:engine_prefill_plan_rows_total Rows the prefill chunks planned, padding included.\n'
    '# TYPE saber:engine_prefill_plan_rows_total counter\n'
    'saber:engine_prefill_plan_rows_total{engine="0",model_name="Qwen3.8"} 227328.0\n'
    '# HELP saber:engine_prefill_steps_total Prefill chunks run.\n'
    '# TYPE saber:engine_prefill_steps_total counter\n'
    'saber:engine_prefill_steps_total{engine="0",model_name="Qwen3.8"} 100.0\n'
    '# HELP saber:sched_prefill_alone_steps_total Prefill-only steps.\n'
    '# TYPE saber:sched_prefill_alone_steps_total counter\n'
    'saber:sched_prefill_alone_steps_total{engine="0",model_name="Qwen3.8"} 93.0\n'
    # The # TYPE line is deliberately ABSENT above this counter (probe
    # lines 457-458): the parser is type-agnostic, so it still parses.
    'saber:sched_prefill_alone_us_total{engine="0",model_name="Qwen3.8"} 38674874.0\n'
    'saber:sched_mixed_steps_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    'saber:sched_mixed_step_us_total{engine="0",model_name="Qwen3.8"} 0.0\n'
    '# HELP saber:kv_blocks_total Total KV blocks.\n'
    '# TYPE saber:kv_blocks_total gauge\n'
    'saber:kv_blocks_total{engine="0",model_name="Qwen3.8"} 55081.0\n'
    '# HELP saber:kv_blocks_free Free KV blocks.\n'
    '# TYPE saber:kv_blocks_free gauge\n'
    'saber:kv_blocks_free{engine="0",model_name="Qwen3.8"} 16776.0\n'
    'saber:kv_reserved_tokens{engine="0",model_name="Qwen3.8"} 524288.0\n'
    'saber:kv_length_tokens{engine="0",model_name="Qwen3.8"} 177539.0\n'
    # Underscore (not colon) name: silently dropped by the prefix filter
    # (probe line 64; P3 — left dropped by design).
    'saber_fn126_downscaled_total{engine="0",model_name="Qwen3.8"} 0.0\n'
)


def make_saber_server(body: bytes, calls: list | None = None):
    """Side_effect for llm.urllib.request.urlopen serving a Saber
    /metrics endpoint (Prometheus text, prefix `saber:`)."""
    def fake_urlopen(url, timeout=None):
        if calls is not None:
            calls.append(url)
        if str(url).endswith("/metrics"):
            return _http_response(body)
        raise ConnectionRefusedError(f"no route for {url}")
    return fake_urlopen


@pytest.fixture()
def reset_saber_state():
    """Reset module-level Saber scrape history around a test."""
    # Clear in-place so the BaseLLMCollector aliases stay valid.
    llm._saber_prev.clear()
    llm._saber_last_good.clear()
    llm._saber_tie_warned = False
    yield


def _saber_rate_body(gen, prompt, dsteps, dus, psteps, pus, committed,
                     erows=None, eplan=None, esteps=None, eacc=None):
    """A minimal single-engine body for the rate/step-ratio tests.
    W13: the engine prefill census lines (erows/eplan/esteps) are
    omitted unless passed, so pre-W13 bodies stay byte-identical.
    W14: eacc (engine_accepted_tokens_total) is omitted unless
    passed — the accepted counter appears in no fixture, so the
    committed-vs-accepted rate-source decision is pinned by value
    only where it is passed."""
    body = (
        f'saber:generation_tokens_total{{engine="0",model_name="M"}} {gen}\n'
        f'saber:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
        f'saber:engine_decode_steps_total{{engine="0",model_name="M"}} {dsteps}\n'
        f'saber:sched_decode_step_us_total{{engine="0",model_name="M"}} {dus}\n'
        f'saber:sched_prefill_alone_steps_total{{engine="0",model_name="M"}} {psteps}\n'
        f'saber:sched_prefill_alone_us_total{{engine="0",model_name="M"}} {pus}\n'
        f'saber:sched_mixed_steps_total{{engine="0",model_name="M"}} 0.0\n'
        f'saber:sched_mixed_step_us_total{{engine="0",model_name="M"}} 0.0\n'
        f'saber:engine_committed_tokens_total{{engine="0",model_name="M"}} {committed}\n'
    )
    if erows is not None:
        body += (f'saber:engine_prefill_live_rows_total'
                 f'{{engine="0",model_name="M"}} {erows}\n')
    if eplan is not None:
        body += (f'saber:engine_prefill_plan_rows_total'
                 f'{{engine="0",model_name="M"}} {eplan}\n')
    if esteps is not None:
        body += (f'saber:engine_prefill_steps_total'
                 f'{{engine="0",model_name="M"}} {esteps}\n')
    if eacc is not None:
        body += (f'saber:engine_accepted_tokens_total'
                 f'{{engine="0",model_name="M"}} {eacc}\n')
    return body


def _saber_prefill_body(prompt, erows, eplan, esteps, ssteps, sus):
    """A single-engine body for the W13 prefill-rate tests: the
    completion-accounted prompt counter (the rate's pre-W13 source)
    plus the engine prefill census (live rows, plan rows, engine
    steps) and the scheduler prefill pair (alone steps/µs; mixed 0).
    gen/committed and the decode family stay absent — these tests pin
    the prompt side only."""
    return (
        f'saber:prompt_tokens_total{{engine="0",model_name="M"}} {prompt}\n'
        f'saber:engine_prefill_live_rows_total{{engine="0",model_name="M"}} {erows}\n'
        f'saber:engine_prefill_plan_rows_total{{engine="0",model_name="M"}} {eplan}\n'
        f'saber:engine_prefill_steps_total{{engine="0",model_name="M"}} {esteps}\n'
        f'saber:sched_prefill_alone_steps_total{{engine="0",model_name="M"}} {ssteps}\n'
        f'saber:sched_prefill_alone_us_total{{engine="0",model_name="M"}} {sus}\n'
        f'saber:sched_mixed_steps_total{{engine="0",model_name="M"}} 0.0\n'
        f'saber:sched_mixed_step_us_total{{engine="0",model_name="M"}} 0.0\n'
    )


def _saber_tp2_body(gen, prompt, dsteps, dus, committed, psteps, pus):
    """A synthetic TP=2 body (engine 0/1). Gauge families are the
    values below (max rule; `kv_length_tokens` is distinct per engine,
    1000/1200, so a `min` implementation cannot pass the max
    assertions); work counters and windowed counters are the (engine0,
    engine1) tuples (sum rule); the arena gauges are rank0 (total 100,
    free 90 -> 10%) and rank1 (total 200, free 20 -> 90%) so the
    hot-rank-wins rule is observable."""
    g0, g1 = gen
    p0, p1 = prompt
    ds0, ds1 = dsteps
    us0, us1 = dus
    c0, c1 = committed
    ps0, ps1 = psteps
    pu0, pu1 = pus
    return (
        f'saber:num_requests_running{{engine="0",model_name="M"}} 3.0\n'
        f'saber:num_requests_running{{engine="1",model_name="M"}} 3.0\n'
        f'saber:num_requests_waiting{{engine="0",model_name="M"}} 1.0\n'
        f'saber:num_requests_waiting{{engine="1",model_name="M"}} 1.0\n'
        f'saber:kv_length_tokens{{engine="0",model_name="M"}} 1000.0\n'
        f'saber:kv_length_tokens{{engine="1",model_name="M"}} 1200.0\n'
        f'saber:kv_reserved_tokens{{engine="0",model_name="M"}} 2000.0\n'
        f'saber:kv_reserved_tokens{{engine="1",model_name="M"}} 2000.0\n'
        f'saber:generation_tokens_total{{engine="0",model_name="M"}} {g0}\n'
        f'saber:generation_tokens_total{{engine="1",model_name="M"}} {g1}\n'
        f'saber:prompt_tokens_total{{engine="0",model_name="M"}} {p0}\n'
        f'saber:prompt_tokens_total{{engine="1",model_name="M"}} {p1}\n'
        f'saber:request_success_total{{engine="0",finished_reason="stop",model_name="M"}} 2.0\n'
        f'saber:request_success_total{{engine="1",finished_reason="stop",model_name="M"}} 1.0\n'
        f'saber:request_success_total{{engine="0",finished_reason="abort",model_name="M"}} 1.0\n'
        f'saber:request_success_total{{engine="1",finished_reason="abort",model_name="M"}} 0.0\n'
        f'saber:engine_clean{{engine="0",model_name="M"}} 1.0\n'
        f'saber:engine_clean{{engine="1",model_name="M"}} 0.0\n'
        f'saber:kv_blocks_total{{engine="0",model_name="M"}} 100.0\n'
        f'saber:kv_blocks_free{{engine="0",model_name="M"}} 90.0\n'
        f'saber:kv_blocks_total{{engine="1",model_name="M"}} 200.0\n'
        f'saber:kv_blocks_free{{engine="1",model_name="M"}} 20.0\n'
        f'saber:engine_decode_steps_total{{engine="0",model_name="M"}} {ds0}\n'
        f'saber:engine_decode_steps_total{{engine="1",model_name="M"}} {ds1}\n'
        f'saber:sched_decode_step_us_total{{engine="0",model_name="M"}} {us0}\n'
        f'saber:sched_decode_step_us_total{{engine="1",model_name="M"}} {us1}\n'
        f'saber:engine_committed_tokens_total{{engine="0",model_name="M"}} {c0}\n'
        f'saber:engine_committed_tokens_total{{engine="1",model_name="M"}} {c1}\n'
        f'saber:sched_prefill_alone_steps_total{{engine="0",model_name="M"}} {ps0}\n'
        f'saber:sched_prefill_alone_steps_total{{engine="1",model_name="M"}} {ps1}\n'
        f'saber:sched_prefill_alone_us_total{{engine="0",model_name="M"}} {pu0}\n'
        f'saber:sched_prefill_alone_us_total{{engine="1",model_name="M"}} {pu1}\n'
        f'saber:sched_mixed_steps_total{{engine="0",model_name="M"}} 0.0\n'
        f'saber:sched_mixed_steps_total{{engine="1",model_name="M"}} 0.0\n'
        f'saber:sched_mixed_step_us_total{{engine="0",model_name="M"}} 0.0\n'
        f'saber:sched_mixed_step_us_total{{engine="1",model_name="M"}} 0.0\n'
        f'saber:stream_abort_total{{engine="0",model_name="M",path="disconnect"}} 1.0\n'
        f'saber:stream_abort_total{{engine="1",model_name="M",path="disconnect"}} 2.0\n'
        f'saber:stream_abort_total{{engine="0",model_name="M",path="write_failure"}} 0.0\n'
        f'saber:stream_abort_total{{engine="1",model_name="M",path="write_failure"}} 0.0\n'
        f'saber:request_refused_total{{engine="0",model_name="M",family="shape"}} 1.0\n'
        f'saber:request_refused_total{{engine="1",model_name="M",family="shape"}} 2.0\n'
        f'saber:request_refused_total{{engine="0",model_name="M",family="handler"}} 0.0\n'
        f'saber:request_refused_total{{engine="1",model_name="M",family="handler"}} 0.0\n'
        f'saber:image_refused_total{{engine="0",model_name="M",reason="url"}} 1.0\n'
        f'saber:image_refused_total{{engine="1",model_name="M",reason="url"}} 3.0\n'
        f'saber:image_refused_total{{engine="0",model_name="M",reason="arena"}} 0.0\n'
        f'saber:image_refused_total{{engine="1",model_name="M",reason="arena"}} 0.0\n'
    )


def test_parse_prometheus_labeled_saber_keeps_missing_type_line():
    """The # TYPE-less sched_prefill_alone_us_total pair (probe lines
    457-458) still parses: the shared parser is type-agnostic."""
    body = (
        'saber:sched_prefill_alone_steps_total{engine="0",model_name="M"} 93.0\n'
        'saber:sched_prefill_alone_us_total{engine="0",model_name="M"} 38674874.0\n'
    )
    metrics = llm._parse_prometheus_labeled(body, "saber:")
    assert "saber:sched_prefill_alone_us_total" in metrics
    entry = metrics["saber:sched_prefill_alone_us_total"]
    assert llm._vllm_sum(entry) == 38674874.0


def test_parse_prometheus_labeled_saber_drops_underscore_metric():
    """saber_fn126_downscaled_total (underscore, not colon) is silently
    dropped by the prefix filter (P3: left dropped by design)."""
    body = (
        'saber:num_requests_running{engine="0",model_name="M"} 2.0\n'
        'saber_fn126_downscaled_total{engine="0",model_name="M"} 0.0\n'
    )
    metrics = llm._parse_prometheus_labeled(body, "saber:")
    assert "saber_fn126_downscaled_total" not in metrics
    assert "saber:num_requests_running" in metrics


def test_collect_saber_happy_path_golden_probe(reset_saber_state):
    """Identification (D2) + the pinned golden-probe values."""
    from collectors.llm import collect_saber_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    assert result["status"] == "up"
    assert result["model"] == "Qwen3.8"
    # Gauges (single engine: max/min reduce to the value).
    assert result["requests_processing"] == 2.0
    assert result["requests_waiting"] == 0.0
    assert result["context_tokens_held"] == 177539
    assert result["kv_reserved_tokens"] == 524288
    assert result["engine_clean"] == 1
    # kv_cache_usage_pct: (55081 - 16776) / 55081 * 100 = 69.543... -> 69.5
    assert result["kv_cache_usage_pct"] == 69.5
    # Counters (engine-summed; exact-name lookup).
    assert result["gen_tokens_total"] == 1511.0
    assert result["prompt_tokens_total"] == 442550.0
    # Spec-decode lifetime authority (C4/O7).
    assert result["spec_decode_draft_tokens_total"] == 4228.0
    assert result["spec_decode_accepted_tokens_total"] == 1388.0
    assert result["spec_accept_pct"] == 32.8  # 1388 / 4228 * 100
    # Per-position acceptance: per-position accepted / 604 drafts.
    assert result["spec_accept_by_pos_pct"] == [
        79.6, 57.5, 36.1, 25.3, 14.9, 10.3, 6.1]
    # Diagnostics: aborts_total = 1 + 0 + 0; the zero-valued
    # admission_refused_*/kv_lazy_* families are omitted (C9).
    assert result["aborts_total"] == 1.0
    assert "admission_refused_kv_total" not in result
    assert "admission_refused_gdn_total" not in result
    assert "admission_refused_batch_total" not in result
    assert "kv_lazy_preemptions_total" not in result
    assert "kv_lazy_recompute_tokens_total" not in result
    # Usage: int(round(442550)) + int(round(1511)) = 444061.
    assert result["usage"] == {"total_tokens": 444061, "gen_tokens": 1511}
    # First scrape: no windowed keys (see the dedicated test).
    assert "gen_tokens_per_s" not in result


def test_collect_saber_golden_probe_key_set(reset_saber_state):
    """P1: the first-scrape payload key set is pinned against the
    golden probe body (missing metrics omitted, never null)."""
    from collectors.llm import collect_saber_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert set(result.keys()) == {
        "status", "model", "requests_processing", "requests_waiting",
        "context_tokens_held", "kv_reserved_tokens",
        "engine_clean", "kv_cache_usage_pct",
        "gen_tokens_total", "prompt_tokens_total",
        "spec_decode_draft_tokens_total",
        "spec_decode_accepted_tokens_total",
        "spec_accept_pct", "spec_accept_by_pos_pct",
        "aborts_total", "usage",
    }
    assert set(result["usage"].keys()) == {"total_tokens", "gen_tokens"}


@pytest.mark.parametrize("body", [
    "strata-json",
    "vllm-body",
    "llama-body",
    "empty",
    "binary",
    "html",
])
def test_collect_saber_rejects_non_saber_payloads(reset_saber_state, body):
    """D2: a non-Saber body at the Saber URL is rejected (never a
    partial payload) — including the vLLM body, which parses
    non-empty (process_start_time_seconds) so the sentinel must be
    any(startswith), not truthiness."""
    from collectors.llm import collect_saber_metrics

    bodies = {
        "strata-json": json.dumps(_strata_doc()).encode(),
        "vllm-body": VLLM_METRICS_SAMPLE.encode(),
        "llama-body": LLAMA_METRICS_SAMPLE.encode(),
        "empty": b"",
        "binary": b"\x00\x01\xff\xfebinary",
        "html": b"<html><body>not a metrics endpoint</body></html>",
    }
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(bodies[body])):
        assert collect_saber_metrics("http://127.0.0.1:8080") is None


def test_collect_saber_nan_sample_finite_and_json(reset_saber_state):
    """C5/P2: a NaN/Inf series never reaches a sum — the finite
    sibling still reports, and the payload stays JSON-serializable
    (no bare NaN/Infinity tokens)."""
    from collectors.llm import collect_saber_metrics

    body = (
        'saber:generation_tokens_total{engine="0",model_name="M"} NaN\n'
        'saber:generation_tokens_total{engine="1",model_name="M"} 100.0\n'
        'saber:prompt_tokens_total{engine="0",model_name="M"} +Inf\n'
        'saber:prompt_tokens_total{engine="1",model_name="M"} 50.0\n'
        'saber:num_requests_running{engine="0",model_name="M"} 2.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    assert result["gen_tokens_total"] == 100.0
    assert result["prompt_tokens_total"] == 50.0
    assert result["requests_processing"] == 2.0
    dumped = json.dumps(result)
    assert "NaN" not in dumped
    assert "Infinity" not in dumped


def test_collect_saber_exact_name_lookup_excludes_position_fanout(
        reset_saber_state):
    """Exact-name metric lookups: the position= fan-out never bleeds
    into the accepted-token total (a prefix/substring walk would sum
    1388 + 481 + 347 + ... into one key)."""
    from collectors.llm import collect_saber_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["spec_decode_accepted_tokens_total"] == 1388.0
    assert result["spec_decode_draft_tokens_total"] == 4228.0


def test_collect_saber_first_scrape_omits_rates(reset_saber_state):
    """First scrape (no prev): all rate and windowed keys are omitted."""
    from collectors.llm import collect_saber_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    for key in ("gen_tokens_per_s", "prompt_tokens_per_s", "decode_step_ms",
               "prefill_step_ms", "committed_tokens_per_step",
               "prefill_tokens_per_step", "prefill_padding_ratio"):
        assert key not in result


def test_collect_saber_rates_and_step_ratios_second_scrape(
        reset_saber_state):
    """Δ/elapsed token rates + the windowed step ratios on the
    second scrape (divide first, round once at the end). W12: the gen
    rate is the Δ of the LIVE committed counter — deliberately a
    different amount than the completion-accounted gen counter's Δ
    (300 vs 100), so this test fails if the rate source regresses to
    generation_tokens_total. W13: the prompt rate is the Δ of the
    LIVE engine prefill rows — deliberately a different amount than
    the completion-accounted prompt counter's Δ (1500 vs 1000), so
    this test fails if the rate source regresses to prompt_tokens_total."""
    from collectors.llm import collect_saber_metrics

    second = SABER_METRICS_SAMPLE.replace(
        'saber:generation_tokens_total{engine="0",model_name="Qwen3.8"} 1511.0',
        'saber:generation_tokens_total{engine="0",model_name="Qwen3.8"} 1611.0'
    ).replace(
        'saber:prompt_tokens_total{engine="0",model_name="Qwen3.8"} 442550.0',
        'saber:prompt_tokens_total{engine="0",model_name="Qwen3.8"} 443550.0'
    ).replace(
        'saber:engine_decode_steps_total{engine="0",model_name="Qwen3.8"} 605.0',
        'saber:engine_decode_steps_total{engine="0",model_name="Qwen3.8"} 620.0'
    ).replace(
        'saber:sched_decode_step_us_total{engine="0",model_name="Qwen3.8"} 21229624.0',
        'saber:sched_decode_step_us_total{engine="0",model_name="Qwen3.8"} 21754624.0'
    ).replace(
        'saber:sched_prefill_alone_steps_total{engine="0",model_name="Qwen3.8"} 93.0',
        'saber:sched_prefill_alone_steps_total{engine="0",model_name="Qwen3.8"} 94.0'
    ).replace(
        'saber:sched_prefill_alone_us_total{engine="0",model_name="Qwen3.8"} 38674874.0',
        'saber:sched_prefill_alone_us_total{engine="0",model_name="Qwen3.8"} 39090774.0'
    ).replace(
        'saber:engine_committed_tokens_total{engine="0",model_name="Qwen3.8"} 1993.0',
        'saber:engine_committed_tokens_total{engine="0",model_name="Qwen3.8"} 2293.0'
    ).replace(
        'saber:engine_prefill_live_rows_total{engine="0",model_name="Qwen3.8"} 223418.0',
        'saber:engine_prefill_live_rows_total{engine="0",model_name="Qwen3.8"} 224918.0'
    ).replace(
        'saber:engine_prefill_plan_rows_total{engine="0",model_name="Qwen3.8"} 227328.0',
        'saber:engine_prefill_plan_rows_total{engine="0",model_name="Qwen3.8"} 228978.0'
    ).replace(
        'saber:engine_prefill_steps_total{engine="0",model_name="Qwen3.8"} 100.0',
        'saber:engine_prefill_steps_total{engine="0",model_name="Qwen3.8"} 109.0'
    )
    # W14/R9: the plane-separation guarantee (prefill_tokens_per_step
    # divides by the ENGINE step count, not the sched pair) is pinned
    # load-bearing by
    # test_collect_saber_prefill_tokens_per_step_uses_engine_plane;
    # this fixture pins it only incidentally — the engine Δ (9) and
    # the sched-pair Δ (1) are deliberately unequal, and equalising
    # them would silently collapse the guarantee to one test.

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        first = collect_saber_metrics("http://127.0.0.1:8080")
    assert first is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(second.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    # (2293 - 1993) / 1.0 — the committed Δ (300), NOT the gen Δ (100);
    # (224918 - 223418) / 1.0 — the live prefill-rows Δ (1500), NOT the
    # completion-accounted prompt Δ (1000).
    assert result["gen_tokens_per_s"] == 300.0
    assert result["prompt_tokens_per_s"] == 1500.0
    # (21754624 - 21229624) / (620 - 605) / 1000 = 525000 / 15 / 1000
    assert result["decode_step_ms"] == 35.0
    # (39090774 - 38674874) / (94 - 93) / 1000 = 415900 / 1 / 1000
    assert result["prefill_step_ms"] == 415.9
    # (2293 - 1993) / (620 - 605) = 300 / 15
    assert result["committed_tokens_per_step"] == 20.0
    # (224918 - 223418) / (109 - 100) = 1500 / 9 — ENGINE plane (the
    # sched pair's Δ is 1; the planes are deliberately not unified).
    assert result["prefill_tokens_per_step"] == 166.7
    # (228978 - 227328) / (224918 - 223418) = 1650 / 1500
    assert result["prefill_padding_ratio"] == 1.1


def test_collect_saber_counter_reset_clamps_token_rate(reset_saber_state):
    """A counter reset (decrease vs prev) reports 0.0 once — not
    omitted, not negative — and the step ratios with a reset operand
    are omitted. W13: the prompt rate is the live prefill-rows Δ —
    rows ADVANCE (1500/s) while the completion-accounted prompt
    counter resets in the same window, so the rate reads the live
    value, not 0.0 (a regression to prompt_tokens_total would read
    0.0 here)."""
    from collectors.llm import collect_saber_metrics

    llm._saber_prev["primary"] = {
        "ts": 1000.0, "gen": 10000.0, "prompt": 10000.0,
        "decode_steps": 100, "decode_us": 1000000,
        "prefill_steps": 10, "prefill_us": 1000000,
        "committed": 100,
        "prefill_live_rows": 100000.0,
    }
    body = _saber_rate_body(100.0, 200.0, 50.0, 500000.0, 5.0, 500000.0,
                           50.0, erows=101500.0)
    clock = _FakeClock(1001.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    assert result["gen_tokens_per_s"] == 0.0
    # Live rows advanced 100000 -> 101500 while prompt reset 10000 -> 200.
    assert result["prompt_tokens_per_s"] == 1500.0
    assert "decode_step_ms" not in result
    assert "prefill_step_ms" not in result
    assert "committed_tokens_per_step" not in result


def test_collect_saber_long_gap_holds_token_rates_omits_step_ratios(
        reset_saber_state):
    """C3/P2: a gap > 15 s HOLDS the last good token rate but the
    windowed step ratios are omitted (a held step ratio is fabricated
    data). W12: the held rate is the committed-based one — committed
    advances 400/2 s = 200.0 while gen advances 200/2 s = 100.0, so a
    regression to the completion counter would read 100.0. W13: the
    held prompt rate is the live prefill-rows one — rows advance
    3000/2 s = 1500.0 while the completion prompt counter advances
    2000/2 s = 1000.0, so a regression to prompt_tokens_total would
    read 1000.0."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0, erows=100000.0, esteps=10.0)
    body_b = _saber_rate_body(300.0, 3000.0, 20.0, 200000.0, 8.0, 800000.0,
                             500.0, erows=103000.0, esteps=14.0)
    body_c = _saber_rate_body(500.0, 5000.0, 30.0, 300000.0, 12.0, 1200000.0,
                             900.0, erows=106000.0, esteps=20.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        second = collect_saber_metrics("http://127.0.0.1:8080")
    assert second["gen_tokens_per_s"] == 200.0   # (500-100)/2 committed
    assert second["prompt_tokens_per_s"] == 1500.0  # (103000-100000)/2 rows
    assert second["prefill_tokens_per_step"] == 750.0  # 3000 / (14-10)
    assert "decode_step_ms" in second  # the hold source

    clock.advance(20.0)  # 22 s gap > _RATE_MAX_GAP_S
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_c.encode())):
        third = collect_saber_metrics("http://127.0.0.1:8080")
    assert third is not None
    # Token rates held at the last good value.
    assert third["gen_tokens_per_s"] == 200.0
    assert third["prompt_tokens_per_s"] == 1500.0  # held live-rows rate
    # Windowed step ratios omitted.
    assert "decode_step_ms" not in third
    assert "prefill_step_ms" not in third
    assert "committed_tokens_per_step" not in third
    assert "prefill_tokens_per_step" not in third  # W13: held like the rest
    assert "prefill_padding_ratio" not in third


def test_collect_saber_step_ratio_omitted_when_no_step_progress(
        reset_saber_state):
    """Δden == 0 (no step progress, µs still advancing) omits the step
    ratio — it is not divided by zero nor clamped. W12: the rate is
    committed-based — committed advances 300/1 s = 300.0 while gen
    advances 100/1 s = 100.0, so a regression to the completion
    counter would read 100.0."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0)
    body_b = _saber_rate_body(200.0, 2000.0, 10.0, 200000.0, 4.0, 500000.0,
                             400.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["gen_tokens_per_s"] == 300.0  # (400-100)/1 committed; the window is fine
    assert "decode_step_ms" not in result
    assert "committed_tokens_per_step" not in result


def test_collect_saber_rate_window_too_short(reset_saber_state):
    """elapsed < 0.5 s (a same-tick double scrape) omits the rate; the
    hold carries over."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             30.0)
    body_b = _saber_rate_body(200.0, 2000.0, 20.0, 200000.0, 8.0, 800000.0,
                             60.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(0.2)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    assert "gen_tokens_per_s" not in result
    assert "prompt_tokens_per_s" not in result


def test_collect_saber_rate_from_live_committed_counter(reset_saber_state):
    """W12 regression pin: `generation_tokens_total` is FLAT (a
    completion-accounted counter, still mid-generation) while
    `engine_committed_tokens_total` ADVANCES (the live engine counter).
    `gen_tokens_per_s` must be the live rate (> 0), not 0.0.

    On the pre-W12 code this fails: the rate was the Δ of the flat
    completion counter, so it read 0.0 while the engine generated.
    """
    from collectors.llm import collect_saber_metrics

    # gen stays flat at 100; committed advances 500 -> 800 (Δ 300).
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             500.0)
    body_b = _saber_rate_body(100.0, 1000.0, 20.0, 200000.0, 4.0, 500000.0,
                             800.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    # (800 - 500) / 1.0 = 300.0 — the live committed rate, not 0.0.
    assert result["gen_tokens_per_s"] > 0


def test_collect_saber_rate_reconciles_with_tokens_per_step(
        reset_saber_state):
    """W12 reconciliation: gen_tokens_per_s ÷ decode steps/s ≈
    committed_tokens_per_step — the two displayed numbers cannot
    silently diverge (tok/s ÷ steps/s = tok/step by construction)."""
    from collectors.llm import collect_saber_metrics

    # committed 500 -> 800 (Δ300); decode steps 10 -> 20 (Δ10); 1 s.
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             500.0)
    body_b = _saber_rate_body(100.0, 1000.0, 20.0, 200000.0, 4.0, 500000.0,
                             800.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["gen_tokens_per_s"] == 300.0      # Δcommitted / 1 s
    assert result["committed_tokens_per_step"] == 30.0  # Δcommitted / Δsteps
    steps_per_s = (20.0 - 10.0) / 1.0
    assert abs(result["gen_tokens_per_s"] / steps_per_s
               - result["committed_tokens_per_step"]) <= 0.05


def test_collect_saber_gen_rate_source_is_committed_not_accepted(
        reset_saber_state):
    """W14/R6: the gen rate is pinned BY VALUE to
    engine_committed_tokens_total. The accepted counter appears in no
    other fixture, so before this test a mutation of the rate source
    to engine_accepted_tokens_total failed only as KeyError — metric
    missing — not as a wrong value: the W12 decision made on the
    measured 386/s-vs-285/s argument was untested by value. Here the
    accepted counter carries a third, different delta (Δ205 vs
    committed Δ400 over 2 s; the completion-accounted gen counter
    carries a fourth, Δ110), and the emitted rate must equal the
    committed-derived 200.0.

    W17a: the three counters are seeded at three DIFFERENT values at
    scrape A (gen 90, accepted 95, committed 100 — the same gen ≤
    accepted ≤ committed ordering scrape B carries). Seeding them all at
    100.0 left the PREVIOUS-side operand indistinguishable: a
    half-revert to the pre-W12 key, `committed - prev["gen"]`, computed
    the same 200.0 and this test stayed green. The dead
    `!= 100.0` line (subsumed by the `== 200.0` above it) is gone."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    # scrape A: gen 90, accepted 95, committed 100 — three distinct seeds.
    body_a = _saber_rate_body(90.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0, eacc=95.0)
    body_b = _saber_rate_body(200.0, 2000.0, 20.0, 200000.0, 8.0, 800000.0,
                             500.0, eacc=300.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    # (500 - 100) / 2 s = 200.0 — the committed-derived rate, by value.
    # The accepted-derived rate would be (300 - 95) / 2 = 102.5 and a
    # prev-side half-revert (committed - prev["gen"]) would be
    # (500 - 90) / 2 = 205.0, so this one line discriminates both
    # operands; the accepted counter and the completion-accounted gen
    # counter each carry their own distinct seed and delta.
    assert result["gen_tokens_per_s"] == 200.0


def test_collect_saber_committed_reset_clamps_rate(reset_saber_state):
    """W12 reset: the committed counter decreases (process restart) →
    gen_tokens_per_s is 0.0 — not negative, not omitted — even while
    the completion-accounted gen counter still advances."""
    from collectors.llm import collect_saber_metrics

    # committed 100 -> 50 (reset); gen 100 -> 200 (still advancing).
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0)
    body_b = _saber_rate_body(200.0, 1000.0, 20.0, 200000.0, 4.0, 500000.0,
                             50.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert "gen_tokens_per_s" in result
    assert result["gen_tokens_per_s"] == 0.0


def test_collect_saber_first_scrape_and_long_gap_hold_committed(
        reset_saber_state):
    """W12: first scrape omits the rate; a gap > _RATE_MAX_GAP_S HOLDS
    the last good committed-based rate (C3/D9 preserved)."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0)
    body_b = _saber_rate_body(300.0, 3000.0, 20.0, 200000.0, 8.0, 800000.0,
                             300.0)
    body_c = _saber_rate_body(500.0, 5000.0, 30.0, 300000.0, 12.0, 1200000.0,
                             500.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        first = collect_saber_metrics("http://127.0.0.1:8080")
    assert "gen_tokens_per_s" not in first  # first scrape: no prev

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        second = collect_saber_metrics("http://127.0.0.1:8080")
    assert second["gen_tokens_per_s"] == 100.0  # (300-100)/2 committed

    clock.advance(20.0)  # 22 s gap > _RATE_MAX_GAP_S
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_c.encode())):
        third = collect_saber_metrics("http://127.0.0.1:8080")
    # Held at the last good committed-based rate; step ratios omitted.
    assert third["gen_tokens_per_s"] == 100.0
    assert "decode_step_ms" not in third
    assert "committed_tokens_per_step" not in third


def test_collect_saber_hold_loses_gen_rate_when_committed_missing(
        reset_saber_state):
    """W14/R4: pin the hold's behaviour when the committed counter is
    missing. Both operands of the gen rate are
    engine_committed_tokens_total, so a scrape whose body lacks the
    family sets last_rate["gen"] to None (the rate is omitted, not
    0.0); a subsequent long-gap hold then has no gen rate to carry —
    it stays absent until a scrape carrying the counter returns.
    Losing the held rate is CORRECT, not a gap: holding a value
    derived from a counter that has gone missing (an engine swapped
    for a pre-W12 build) would present invented data as live. The
    prompt axis (the census is still present) is unaffected: its rate
    is still computed and still held."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0, erows=100000.0, esteps=10.0)
    body_b = _saber_rate_body(200.0, 2000.0, 20.0, 200000.0, 8.0, 800000.0,
                             500.0, erows=104000.0, esteps=14.0)
    # The committed line is GONE (a pre-W12 build); the census still
    # advances.
    body_c = _saber_rate_body(300.0, 3000.0, 30.0, 300000.0, 12.0, 1200000.0,
                             500.0, erows=108000.0, esteps=20.0).replace(
        'saber:engine_committed_tokens_total'
        '{engine="0",model_name="M"} 500.0\n', '')
    body_d = _saber_rate_body(400.0, 4000.0, 40.0, 400000.0, 16.0, 1600000.0,
                             500.0, erows=112000.0, esteps=26.0).replace(
        'saber:engine_committed_tokens_total'
        '{engine="0",model_name="M"} 500.0\n', '')

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        second = collect_saber_metrics("http://127.0.0.1:8080")
    assert second["gen_tokens_per_s"] == 200.0    # (500-100)/2 committed
    assert second["prompt_tokens_per_s"] == 2000.0  # (104000-100000)/2 rows

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_c.encode())):
        third = collect_saber_metrics("http://127.0.0.1:8080")
    # Committed missing: the gen rate is omitted (not 0.0, not held)
    # and last_rate["gen"] becomes None.
    assert "gen_tokens_per_s" not in third
    # The prompt axis is unaffected and still computed.
    assert third["prompt_tokens_per_s"] == 2000.0  # (108000-104000)/2

    clock.advance(20.0)  # 22 s gap > _RATE_MAX_GAP_S: the hold branch
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_d.encode())):
        fourth = collect_saber_metrics("http://127.0.0.1:8080")
    # The hold has no gen rate to carry (last_rate["gen"] is None):
    # it stays absent — losing the held rate is correct (docstring).
    assert "gen_tokens_per_s" not in fourth
    # The prompt rate is still held at its last good value.
    assert fourth["prompt_tokens_per_s"] == 2000.0


def test_collect_saber_prompt_rate_source_is_live_rows(
        reset_saber_state):
    """W13: prompt_tokens_per_s is the Δ of the LIVE engine prefill
    rows — deliberately a different amount than the
    completion-accounted prompt counter's Δ (1500 vs 1000), so this
    test fails if the rate source regresses to prompt_tokens_total.
    (W12's predecessor pinned the opposite — the rate as the Δ of
    prompt_tokens_total — which pinned the completion-accounted
    artifact W13 removes.)"""
    from collectors.llm import collect_saber_metrics

    # prompt 1000 -> 2000 (Δ1000, completion); live rows 500 -> 2000
    # (Δ1500, live); committed 500 -> 800; gen flat.
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             500.0, erows=500.0)
    body_b = _saber_rate_body(100.0, 2000.0, 20.0, 200000.0, 4.0, 500000.0,
                             800.0, erows=2000.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    # Δlive rows / 1 s — NOT Δprompt (1000) and NOT Δcommitted.
    assert result["prompt_tokens_per_s"] == 1500.0
    assert result["gen_tokens_per_s"] == 300.0      # Δcommitted, not prompt


def test_collect_saber_lifetime_totals_pinned_to_completion_counters(
        reset_saber_state):
    """W12: gen_tokens_total / prompt_tokens_total are the lifetime
    accounting numbers — exact values from the completion-accounted
    counters, untouched by the rate-source change (and distinct from
    the committed counter)."""
    from collectors.llm import collect_saber_metrics

    body = _saber_rate_body(1234.0, 5678.0, 10.0, 100000.0, 4.0, 400000.0,
                           9012.0)
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["gen_tokens_total"] == 1234.0
    assert result["prompt_tokens_total"] == 5678.0
    assert result["usage"] == {"total_tokens": 6912, "gen_tokens": 1234}


def test_collect_saber_prompt_rate_from_live_prefill_rows(reset_saber_state):
    """W13 regression pin: `prompt_tokens_total` is FLAT (a
    completion-accounted counter — it is recorded at request
    completion, so it reads 0/s throughout a prefill) while the engine
    prefill census ADVANCES. `prompt_tokens_per_s` must be the live
    prefill rate, not 0.0.

    On the pre-W13 code this fails: the rate was the Δ of the flat
    completion counter, so it read 0.0 while the engine prefillled.

    Fixture: the spec's captured 30 s window (Δlive_rows 18,931,
    Δplan_rows 20,544, Δengine_steps 18, prompt flat at 540,138)
    rescaled to the 14 s rate window — the capture's 30 s exceeds
    _RATE_MAX_GAP_S (15 s), where the rate is held, not computed.
    The wall-clock rate is preserved: 8,834 rows / 14 s = 631.0 (the
    spec's 631.1 is 18,931/30 = 631.033 rounded up). W14/R5: the
    advance is 14 s, deliberately off the inclusive 15 s boundary."""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(540138.0, 213953.0, 217056.0, 9.0,
                                 9.0, 2311641.0)
    body_b = _saber_prefill_body(540138.0, 222787.0, 227328.0, 18.0,
                                 18.0, 4623282.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(14.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    # (222787 - 213953) / 14.0 = 8834 / 14 = 631.0 — the live prefill
    # rate, not 0.0 (the completion counter is flat in this window).
    assert result["prompt_tokens_per_s"] == 631.0


def test_collect_saber_prompt_rate_omitted_when_census_absent(
        reset_saber_state):
    """W14/R1: a saber build predating the engine prefill census
    family (engine_prefill_live_rows_total absent from BOTH scrapes)
    emits no prompt_tokens_per_s and no prefill_tokens_per_step —
    there is deliberately NO fallback to prompt_tokens_total: that
    counter is completion-accounted, and a fallback would
    reintroduce the 14,097.2 completion-spike artifact W13 removed.
    The degradation is confined to the prompt axis: the gen rate
    (committed counter) stays present and correct."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    # No erows/eplan/esteps: the census family is absent from both
    # scrapes (a pre-W13 build).
    body_a = _saber_rate_body(100.0, 1000.0, 10.0, 100000.0, 4.0, 400000.0,
                             100.0)
    body_b = _saber_rate_body(300.0, 3000.0, 20.0, 200000.0, 8.0, 800000.0,
                             500.0)

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    # Census absent from both scrapes: the prompt axis is omitted,
    # never null, never fallen back onto the completion counter (a
    # fallback would read (3000 - 1000) / 2 = 1000.0 here).
    assert "prompt_tokens_per_s" not in result
    assert "prefill_tokens_per_step" not in result
    # The gen axis is unaffected: (500 - 100) / 2 = 200.0 committed.
    assert result["gen_tokens_per_s"] == 200.0


def test_collect_saber_prefill_rate_reconciles_with_tokens_per_step(
        reset_saber_state):
    """W13 reconciliation: the exact identity — prompt_tokens_per_s ==
    prefill_tokens_per_step × (Δengine_steps / Δt). Both sides divide
    the same live-rows Δ, so they cannot silently diverge. (The
    cross-plane 1000/prefill_step_ms × prefill_tokens_per_step is only
    approximate — the step counters span two planes.)"""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(540138.0, 213953.0, 217056.0, 9.0,
                                 9.0, 2311641.0)
    body_b = _saber_prefill_body(540138.0, 223418.0, 227328.0, 18.0,
                                 18.0, 4623282.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(14.0)  # W14/R5: off the inclusive 15 s boundary
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["prefill_tokens_per_step"] == 1051.7  # 9465 / 9
    steps_per_s = (18.0 - 9.0) / 14.0
    assert abs(result["prefill_tokens_per_step"] * steps_per_s
               - result["prompt_tokens_per_s"]) <= 0.05


def test_collect_saber_prefill_tokens_per_step_uses_engine_plane(
        reset_saber_state):
    """W13/D2 plane separation: the engine prefill step count and the
    scheduler step pair DELIBERATELY differ (Δ5 vs Δ8).
    prefill_tokens_per_step must divide by the ENGINE counter (200.0)
    while prefill_step_ms keeps dividing by the scheduler pair
    (500.0). This pins D2: a future edit that "unifies" the
    denominators would read 1000/8 = 125.0 and fail here."""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(1000.0, 1000.0, 1200.0, 10.0, 0.0, 0.0)
    body_b = _saber_prefill_body(1000.0, 2000.0, 1200.0, 15.0, 8.0,
                                 4000000.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["prefill_tokens_per_step"] == 200.0  # 1000 / Δ5 engine steps
    assert result["prefill_step_ms"] == 500.0  # 4000000 / Δ8 sched steps / 1000


def test_collect_saber_prefill_rows_reset_clamps_rate(reset_saber_state):
    """W13 reset: the live rows counter decreases (process restart) →
    prompt_tokens_per_s is 0.0 — not negative, not omitted — even
    while the completion-accounted prompt counter still advances
    (a regression to prompt_tokens_total would read 10000.0)."""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(50000.0, 100000.0, 108000.0, 100.0,
                                 100.0, 25000000.0)
    body_b = _saber_prefill_body(60000.0, 50000.0, 60000.0, 100.0,
                                 100.0, 25000000.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert "prompt_tokens_per_s" in result
    assert result["prompt_tokens_per_s"] == 0.0


def test_collect_saber_prefill_tokens_per_step_omitted_on_no_engine_steps(
        reset_saber_state):
    """W13: Δengine_steps == 0 with rows moving →
    prefill_tokens_per_step is omitted (no ZeroDivisionError); the
    rate itself is unaffected."""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(1000.0, 1000.0, 1200.0, 10.0, 10.0,
                                 2500000.0)
    body_b = _saber_prefill_body(1000.0, 2000.0, 1300.0, 10.0, 10.0,
                                 5000000.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["prompt_tokens_per_s"] == 1000.0  # the window is fine
    assert "prefill_tokens_per_step" not in result  # Δengine_steps 0: omit


def test_collect_saber_prefill_padding_ratio(reset_saber_state):
    """W13/D3: prefill_padding_ratio = Δplan_rows / Δlive_rows, 3
    decimals — 1.085 on the captured fixture (half-scale, like the
    regression pin); absent when Δlive_rows == 0."""
    from collectors.llm import collect_saber_metrics

    body_a = _saber_prefill_body(540138.0, 213953.0, 217056.0, 9.0,
                                 9.0, 2311641.0)
    body_b = _saber_prefill_body(540138.0, 223418.0, 227328.0, 18.0,
                                 18.0, 4623282.0)
    body_c = _saber_prefill_body(540138.0, 223418.0, 227428.0, 18.0,
                                 18.0, 4623282.0)

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_a.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is not None

    clock.advance(14.0)  # W14/R5: off the inclusive 15 s boundary
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_b.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result["prefill_padding_ratio"] == 1.085  # 10272 / 9465

    # Δlive_rows == 0 (plan still moves) -> omitted, not 0.0/div-by-zero.
    clock.advance(1.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body_c.encode())):
        third = collect_saber_metrics("http://127.0.0.1:8080")
    assert "prefill_padding_ratio" not in third


def test_collect_saber_multi_engine(reset_saber_state):
    """TP=2 aggregation (O1, frozen): work counters SUM, request-count
    and sequence/KV-length gauges MAX, engine_clean MIN."""
    from collectors.llm import collect_saber_metrics

    body = _saber_tp2_body(
        gen=(100.0, 50.0), prompt=(1000.0, 500.0),
        dsteps=(10.0, 5.0), dus=(100000.0, 50000.0),
        committed=(30.0, 15.0), psteps=(4.0, 2.0),
        pus=(400000.0, 200000.0))
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    # Replicated gauges: max, not sum (3, not 6).
    assert result["requests_processing"] == 3.0
    assert result["requests_waiting"] == 1.0
    # kv_length_tokens is distinct per engine (1000/1200): max is
    # 1200 — a min implementation would return 1000, a sum 2200.
    assert result["context_tokens_held"] == 1200
    # Replicated gauges: max, not sum (2000, not 4000).
    assert result["kv_reserved_tokens"] == 2000
    # Work counters: sum (150, not 100 or 50).
    assert result["gen_tokens_total"] == 150.0
    assert result["prompt_tokens_total"] == 1500.0
    # engine_clean: min (one rank unclean -> 0).
    assert result["engine_clean"] == 0
    # usage: 1500 + 150 = 1650.
    assert result["usage"] == {"total_tokens": 1650, "gen_tokens": 150}


def test_collect_saber_multi_engine_kv_hot_rank_wins(reset_saber_state):
    """TP=2 kv_cache_usage_pct: per-engine (total-free)/total, then
    MAX — the hot rank (90%) wins, and ranks are paired so engine
    "1"'s free is never divided by engine "0"'s total (a cross-rank
    pairing would yield 80.0)."""
    from collectors.llm import collect_saber_metrics

    body = _saber_tp2_body(
        gen=(100.0, 50.0), prompt=(1000.0, 500.0),
        dsteps=(10.0, 5.0), dus=(100000.0, 50000.0),
        committed=(30.0, 15.0), psteps=(4.0, 2.0),
        pus=(400000.0, 200000.0))
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    # rank0: (100-90)/100 = 10%; rank1: (200-20)/200 = 90% -> max 90.
    assert result["kv_cache_usage_pct"] == 90.0


def test_collect_saber_label_totals_no_double_count(reset_saber_state):
    """_saber_label_totals sums over engines within each label value
    exactly once — no double-counting across finished_reason/path/
    family/reason, no cross-label bleed."""
    body = _saber_tp2_body(
        gen=(100.0, 50.0), prompt=(1000.0, 500.0),
        dsteps=(10.0, 5.0), dus=(100000.0, 50000.0),
        committed=(30.0, 15.0), psteps=(4.0, 2.0),
        pus=(400000.0, 200000.0))
    metrics = llm._parse_prometheus_labeled(body, "saber:")

    assert llm._saber_label_totals(
        metrics, "saber:request_success_total", "finished_reason") == {
        "stop": 3.0, "abort": 1.0}
    assert llm._saber_label_totals(
        metrics, "saber:stream_abort_total", "path") == {
        "disconnect": 3.0, "write_failure": 0.0}
    assert llm._saber_label_totals(
        metrics, "saber:request_refused_total", "family") == {
        "shape": 3.0, "handler": 0.0}
    assert llm._saber_label_totals(
        metrics, "saber:image_refused_total", "reason") == {
        "url": 4.0, "arena": 0.0}
    # Absent metric -> None (not an empty dict, not a crash).
    assert llm._saber_label_totals(
        metrics, "saber:does_not_exist_total", "path") is None


def test_collect_saber_never_raises(reset_saber_state):
    """Timeout, HTTP 500, empty body, garbage body -> None (never a
    raised exception, never a partial payload)."""
    from collectors.llm import collect_saber_metrics

    cases = [
        TimeoutError("read timed out"),
        urllib.error.HTTPError(
            "http://127.0.0.1:8080/metrics", 500, "Internal Server Error",
            {}, io.BytesIO(b"boom")),
        b"",
        b"\x00\x01\xff\xfe",
    ]
    for case in cases:
        if isinstance(case, bytes):
            fake = make_saber_server(case)
        else:
            def fake(url, timeout=None, _exc=case):
                raise _exc
        with patch("collectors.llm.urllib.request.urlopen",
                   side_effect=fake):
            assert collect_saber_metrics("http://127.0.0.1:8080") is None


def test_collect_saber_unclosed_brace_body_returns_none(reset_saber_state):
    """A half-written scrape line (a `{` with no closing `}`) makes the
    parser's line.index('}') raise ValueError; the collector must
    swallow it and return None (never-raise, constraint 2)."""
    from collectors.llm import collect_saber_metrics

    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(
                   b'saber:num_requests_running{engine="0",model_name="Q\n')):
        assert collect_saber_metrics("http://127.0.0.1:8080") is None


def test_collect_saber_truncated_line_after_valid_returns_none(
        reset_saber_state):
    """A valid saber line followed by a truncated line: the parse
    failure is caught (no partial payload, no raised exception)."""
    from collectors.llm import collect_saber_metrics

    body = (
        'saber:num_requests_running{engine="0",model_name="M"} 2.0\n'
        'saber:kv_length_tokens{engine="0",model_name="Q\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080") is None


def test_collect_saber_malformed_body_holds_stale(reset_saber_state):
    """The same malformed body while a good snapshot is held returns
    the stale-held snapshot (status "stale"), proving the parse
    failure routes through the stale hold rather than a bare None."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080")["status"] == "up"

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(
                   b'saber:num_requests_running{engine="0",model_name="Q\n')):
        held = collect_saber_metrics("http://127.0.0.1:8080")
    assert held is not None
    assert held["status"] == "stale"
    # The held golden snapshot, not a partial or bare None.
    assert held["model"] == "Qwen3.8"
    assert held["requests_processing"] == 2.0


def test_collect_saber_stale_hold_and_expiry(reset_saber_state):
    """A failed scrape holds the last snapshot as stale for 15 s, then
    drops to None."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080")["status"] == "up"

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        held = collect_saber_metrics("http://127.0.0.1:8080")
    assert held is not None
    assert held["status"] == "stale"

    clock.advance(20.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=ConnectionRefusedError("down")):
        assert collect_saber_metrics("http://127.0.0.1:8080") is None


def test_collect_saber_stale_body_without_saber_series_holds(
        reset_saber_state):
    """A non-Saber body at the Saber URL within the stale window holds
    the last good payload (the endpoint is up, just not Saber)."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        assert collect_saber_metrics("http://127.0.0.1:8080")["status"] == "up"

    clock.advance(2.0)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(VLLM_METRICS_SAMPLE.encode())):
        held = collect_saber_metrics("http://127.0.0.1:8080")
    assert held is not None
    assert held["status"] == "stale"


def test_collect_saber_frozen_latency_keys_absent(reset_saber_state):
    """Frozen-payload contract: the vLLM/llama latency and slot keys
    are ABSENT for Saber on both a first and a second (rate-bearing)
    scrape."""
    from collectors.llm import collect_saber_metrics

    with patch("app.time.monotonic", _FakeClock()), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        first = collect_saber_metrics("http://127.0.0.1:8080")
    with patch("app.time.monotonic", _FakeClock(1001.0)), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        second = collect_saber_metrics("http://127.0.0.1:8080")

    frozen = ("itl_ms", "ttft_seconds", "e2e_latency_seconds", "slots",
             "free_slots", "total_slots", "prefix_cache_hit_pct",
             "build_info", "model_path", "process", "stalled", "sleeping",
             "prompt_last")
    for payload in (first, second):
        assert payload is not None
        for key in frozen:
            assert key not in payload
        assert "uptime_s" not in payload.get("usage", {})


def test_collect_saber_payload_json_serializable(reset_saber_state):
    """The payload (first and second scrape) is JSON-serializable —
    no bare NaN/Infinity, no non-serializable types."""
    from collectors.llm import collect_saber_metrics

    with patch("app.time.monotonic", _FakeClock()), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        first = collect_saber_metrics("http://127.0.0.1:8080")
    with patch("app.time.monotonic", _FakeClock(1001.0)), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(SABER_METRICS_SAMPLE.encode())):
        second = collect_saber_metrics("http://127.0.0.1:8080")

    json.dumps(first)
    json.dumps(second)


def test_collect_saber_absent_metrics_omitted_not_null(reset_saber_state):
    """A lean body: absent metrics are omitted (never null), and no
    value in the payload is None."""
    from collectors.llm import collect_saber_metrics

    body = (
        'saber:num_requests_running{engine="0",model_name="M"} 2.0\n'
        'saber:engine_clean{engine="0",model_name="M"} 1.0\n'
    )
    with patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_saber_server(body.encode())):
        result = collect_saber_metrics("http://127.0.0.1:8080")

    assert result is not None
    assert result["requests_processing"] == 2.0
    assert result["engine_clean"] == 1
    assert "kv_cache_usage_pct" not in result
    assert "gen_tokens_total" not in result
    assert "usage" not in result

    def no_nulls(obj):
        if isinstance(obj, dict):
            for value in obj.values():
                no_nulls(value)
        elif isinstance(obj, list):
            for value in obj:
                no_nulls(value)
        else:
            assert obj is not None

    no_nulls(result)


# ---------------------------------------------------------------------------
# S2 — app.py wiring: CLI, config, auto-detect chain, multi-target state
# ---------------------------------------------------------------------------

def test_collect_llm_pinned_saber_skips_others():
    """--llm-backend saber: only the Saber engine is scraped, even if
    the others are reachable."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="saber",
                                 saber_url="http://s:8080")
    with patch("collectors.llm.collect_vllm_metrics") as fake_vllm, \
         patch("collectors.llm.collect_litellm_metrics") as fake_litellm, \
         patch("collectors.llm.collect_strata_metrics") as fake_strata, \
         patch("collectors.llm.collect_llama_metrics") as fake_llama, \
         patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up"}) as fake_saber:
        data = collector._collect_llm()
    assert data["backend"] == "saber"
    fake_saber.assert_called_once_with("http://s:8080",
                                      state_key="primary")
    fake_vllm.assert_not_called()
    fake_litellm.assert_not_called()
    fake_strata.assert_not_called()
    fake_llama.assert_not_called()


def test_collect_llm_auto_prefers_strata_over_saber(reset_saber_state):
    """auto order (C1): Strata is probed before Saber, so when both
    answer Strata wins and Saber is never scraped."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up"}), \
         patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up"}) as fake_saber, \
         patch("collectors.llm.collect_llama_metrics") as fake_llama:
        data = collector._collect_llm()
    assert data == {"status": "up", "backend": "strata"}
    fake_saber.assert_not_called()
    fake_llama.assert_not_called()


def test_collect_llm_auto_saber_when_only_saber_up(reset_saber_state):
    """auto order: vLLM/LiteLLM/Strata down, only Saber up -> Saber
    (llama also down)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics", return_value=None), \
         patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up"}), \
         patch("collectors.llm.collect_llama_metrics",
               return_value=None):
        data = collector._collect_llm()
    assert data == {"status": "up", "backend": "saber"}


def test_collect_llm_auto_saber_beats_llama(reset_saber_state):
    """auto order (C1): Saber is probed before llama.cpp, so when both
    are up (and the higher backends are down) Saber wins."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics", return_value=None), \
         patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up"}), \
         patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up"}) as fake_llama:
        data = collector._collect_llm()
    assert data == {"status": "up", "backend": "saber"}
    fake_llama.assert_not_called()


def test_collect_saber_url_serving_vllm_body_falls_through(reset_saber_state):
    """Identification is by body, not port: a Saber URL that serves a
    vLLM body yields no Saber match, so the auto chain falls through
    to llama.cpp."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    collector.saber_url = "http://127.0.0.1:8080"

    calls: list = []

    def fake_urlopen(url, timeout=None):
        calls.append(str(url))
        # The "Saber" endpoint actually serves a vLLM body.
        if str(url).endswith("/metrics"):
            return _http_response(VLLM_METRICS_SAMPLE.encode())
        raise ConnectionRefusedError(f"no route for {url}")

    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics", return_value=None), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=fake_urlopen), \
         patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up"}):
        data = collector._collect_llm()

    # The Saber branch was reached (its /metrics was scraped)...
    assert any("8080" in c and c.endswith("/metrics") for c in calls)
    # ...but the vLLM body did not match Saber, so the chain fell
    # through to llama.cpp (not "saber").
    assert data == {"status": "up", "backend": "llama"}


def test_collect_llm_auto_saber_tie_warning_logged_once(
        reset_saber_state, caplog):
    """auto mode: the Saber tie warning is logged exactly once and
    names the llama fallback (C2: 'pin --llm-backend llama')."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics", return_value=None), \
         patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up"}):
        with caplog.at_level(logging.WARNING, logger="app"):
            first = collector._collect_llm()
            second = collector._collect_llm()

    assert first["backend"] == "saber"
    assert second["backend"] == "saber"
    warn_msgs = [r.getMessage() for r in caplog.records
                 if r.levelno == logging.WARNING
                 and "using Saber" in r.getMessage()]
    assert len(warn_msgs) == 1
    assert "--llm-backend llama" in warn_msgs[0]
    assert "pin --llm-backend strata" not in warn_msgs[0]


def test_config_saber_url_roundtrip_and_precedence(tmp_path):
    """llm_backend: saber + saber_url round-trip; CLI beats config;
    built-in default when neither provides a value."""
    from app import load_config, resolve_settings

    p = tmp_path / "config.yaml"
    p.write_text(
        "llm_backend: saber\n"
        "saber_url: http://192.0.2.10:8080\n"
    )
    cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    assert settings["llm_backend"] == "saber"
    assert settings["saber_url"] == "http://192.0.2.10:8080"

    # CLI beats config
    settings_cli = resolve_settings(
        _ns(saber_url="http://127.0.0.1:9999"), cfg)
    assert settings_cli["saber_url"] == "http://127.0.0.1:9999"

    # built-in default when neither provides a value
    assert resolve_settings(_ns(), {})["saber_url"] == "http://127.0.0.1:8080"


def test_multi_saber_state_keyed_per_target(reset_saber_state):
    """Two same-type (saber) targets keep independent rate windows and
    stale holds, keyed by target name. W12: the rates are committed-
    based, and each target's committed Δ differs from its gen Δ
    (a: 400 vs 200, b: 800 vs 400 over 2 s), so a regression to the
    completion counter would read 100.0/200.0 instead of 200.0/400.0."""
    from collectors.llm import collect_saber_metrics

    clock = _FakeClock()
    body_a = _saber_rate_body(gen=1000, prompt=10000, dsteps=100,
                              dus=2000, psteps=10, pus=500, committed=100)
    body_b = _saber_rate_body(gen=2000, prompt=20000, dsteps=200,
                              dus=4000, psteps=20, pus=1000,
                              committed=200)

    def router(body_map: dict):
        def fake_urlopen(url, timeout=None):
            u = str(url)
            if not u.endswith("/metrics"):
                raise ConnectionRefusedError(f"no route for {u}")
            for hostport, body in body_map.items():
                if hostport in u:
                    return _http_response(body.encode())
            raise ConnectionRefusedError(f"no route for {u}")
        return fake_urlopen

    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=router({"h1": body_a, "h2": body_b})):
        a1 = collect_saber_metrics("http://h1:8080", state_key="saber-a")
        b1 = collect_saber_metrics("http://h2:8080", state_key="saber-b")
    assert "gen_tokens_per_s" not in a1  # first scrape per key
    assert "gen_tokens_per_s" not in b1

    clock.advance(2.0)
    body_a2 = _saber_rate_body(gen=1200, prompt=10000, dsteps=100,
                               dus=2000, psteps=10, pus=500, committed=500)
    body_b2 = _saber_rate_body(gen=2400, prompt=20000, dsteps=200,
                               dus=4000, psteps=20, pus=1000,
                               committed=1000)
    with patch("app.time.monotonic", clock), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=router({"h1": body_a2, "h2": body_b2})):
        a2 = collect_saber_metrics("http://h1:8080", state_key="saber-a")
        b2 = collect_saber_metrics("http://h2:8080", state_key="saber-b")
    # a: (500 - 100) / 2 s = 200 t/s (committed) ; b: (1000 - 200) / 2 s = 400 t/s
    assert a2["gen_tokens_per_s"] == 200.0
    assert b2["gen_tokens_per_s"] == 400.0


def test_config_llm_backend_saber_accepted_and_invalid_lists_saber(
        tmp_path, caplog):
    """llm_backend: saber is a valid config value; an invalid value
    still fails, and the error message now lists saber."""
    from app import load_config

    p = tmp_path / "ok.yaml"
    p.write_text("llm_backend: saber\n")
    assert load_config(str(p))["llm_backend"] == "saber"

    bad = tmp_path / "bad.yaml"
    bad.write_text("llm_backend: quantum\n")
    with caplog.at_level(logging.ERROR, logger="app"), \
         pytest.raises(SystemExit):
        load_config(str(bad))
    err_msgs = [r.getMessage() for r in caplog.records
               if r.levelno == logging.ERROR]
    assert any("must be one of" in m and "saber" in m for m in err_msgs)


# ---------------------------------------------------------------------------
# S3 — saber UI structural tests (templates/index.html)
#
# This repo has no JS test harness and CI is Python-only (zero tests
# reference index.html). C6 (unknown-backend badge fallback) and C7
# (explicit saber ctx-gauge branch) are therefore verified with
# STRUCTURAL tests over the raw template text: we read
# templates/index.html, slice out the relevant regions, and assert the
# required shapes. These are STRUCTURAL, not behavioral — they check
# that the code is shaped so the bug cannot occur, not that it runs
# correctly in a browser. (A throwaway local node check — kept in the
# gitignored scratch directory, not in the repository — additionally
# evaluates the badge fallback and gauge branch selection behaviorally; it
# is not part of CI.)
# ---------------------------------------------------------------------------

def _read_index_html() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent
            / "templates" / "index.html").read_text()


def test_saber_ctx_gauge_branch_precedes_litellm_default():
    """C7 (structural): the ctx-gauge chain has an explicit
    `backend === 'saber'` branch that precedes the terminal `else`
    (LiteLLM's `Prompt cache % (provider)`), so a saber card never
    reaches the default path and never renders `–` under the
    prompt-cache label. The saber branch sets the `KV cache %` label."""
    html = _read_index_html()
    # W16: anchor the chain start on CODE, not on the prose comment
    # inside the llama branch — that comment is documentation and gets
    # reworded (W16 corrected the prompt-rate description).
    label_at = html.index(
        "this.q('.llm-prompt-label').textContent = m.prompt_last")
    start = html.rindex("if (backend === 'llama') {", 0, label_at)
    litellm_label = "ctxLabelEl.textContent = 'Prompt cache % (provider)';"
    end = html.index(litellm_label) + len(litellm_label)
    chain = html[start:end]
    # W18b: the left edge is the BRANCH HEAD, not the bare expression.
    # `chain.index("backend === 'saber'")` was a substring search that
    # also matches comment prose: plant a comment upstream of the vLLM
    # branch containing that text and the slice starts there instead,
    # swallowing vLLM's byte-identical ctx gauge block — deleting saber's
    # block entirely then kept the test green. Every real branch head in
    # this chain is `} else if (`.
    saber_idx = chain.index("} else if (backend === 'saber'")
    litellm_idx = chain.index("Prompt cache % (provider)")
    assert saber_idx < litellm_idx, (
        "C7: the explicit saber branch must precede the LiteLLM default")
    saber_branch = chain[saber_idx:litellm_idx]
    # W17a: the label belongs to the TIGHT slice, not to saber_branch.
    # `litellm_idx` is the index of the default branch's own label text,
    # which sits after `} else {`, so saber_branch is "saber branch + the
    # head of the terminal default branch". Asserting the label there
    # stayed green with `ctxLabelEl.textContent = 'KV cache %'` deleted
    # from the saber branch and re-inserted in the default branch right
    # before the LiteLLM label — saber would render the wrong ctx label
    # forever. W15a computed this tight slice but used it only for the
    # value assertions.
    saber_only = saber_branch[:saber_branch.index("} else {")]
    # W18b: a tight slice is only tight if it STARTS at the branch head.
    # The literal is written out again instead of reusing the search
    # string, so loosening the anchor back to `backend === 'saber'` (which
    # lands 10 characters later, mid-head, or earlier on a comment) turns
    # this red loudly rather than widening the slice in silence.
    assert saber_only.startswith("} else if (backend === 'saber'"), (
        "W18b: the tight saber slice must start at its `} else if (` "
        "branch head — a slice starting inside a comment or mid-expression "
        "is wider than the saber branch and can be satisfied by another "
        f"backend's identical ctx gauge code; found {saber_only[:48]!r}")
    # A slice that silently shrinks past one pinned string would quietly
    # drop coverage; a non-empty slice plus the three pinned strings
    # asserted in it (label, kv_bind, kv_use) is what makes it meaningful.
    assert saber_only.strip(), (
        "W17a: the tight saber slice is empty — every `in` assertion "
        "below would be vacuous")
    assert "ctxLabelEl.textContent = 'KV cache %'" in saber_only, (
        "C7: the saber branch must set the 'KV cache %' label")
    # W15a: the label alone pins nothing. `ctxLabelEl.textContent =
    # 'KV cache %'` appears twice (vLLM and saber) with identical text,
    # and the vLLM branch uses the same `kvPct != null ? ...` expression,
    # so a string count proves nothing. Pin the VALUE inside the saber
    # branch proper: the const binding must read m.kv_cache_usage_pct and
    # the ctxEl assignment must consume that same binding, in that order.
    kv_bind = "const kvPct = m.kv_cache_usage_pct;"
    kv_use = "ctxEl.textContent = kvPct != null ? `${kvPct}%` : '–';"
    assert kv_bind in saber_only, (
        "W15a: the saber ctx gauge must source its value from "
        "m.kv_cache_usage_pct (the KV arena usage %)")
    assert kv_use in saber_only, (
        "W15a: the saber ctx gauge must render the kvPct percentage")
    assert saber_only.index(kv_bind) < saber_only.index(kv_use), (
        "W15a: the saber ctx gauge must consume its own kvPct binding — "
        "the label and the value have to come from the same sub-slice")


def test_saber_prefill_label_set_in_saber_branch():
    """W14/R3 (structural): 'Prefill tokens/s' is set INSIDE the
    explicit `backend === 'saber'` branch of the prompt-label chain,
    not in the terminal default — so reverting the label, or
    re-sourcing it into the shared default, fails this test with the
    rest of the suite green. It asserts the label↔branch pairing by
    slicing between the chain start and the terminal default label
    (same shape as
    test_saber_ctx_gauge_branch_precedes_litellm_default), not a
    string count: a bare `in html` assertion would pass with the
    label moved to the default and pin nothing."""
    html = _read_index_html()
    # W16: anchor the chain start on CODE, not on the prose comment
    # inside the llama branch — that comment is documentation and gets
    # reworded (W16 corrected the prompt-rate description).
    label_at = html.index(
        "this.q('.llm-prompt-label').textContent = m.prompt_last")
    start = html.rindex("if (backend === 'llama') {", 0, label_at)
    default_label = ("this.q('.llm-prompt-label').textContent = "
                     "'Prompt tokens/s';")
    end = html.index(default_label) + len(default_label)
    chain = html[start:end]
    # W18b: same branch-head anchor as
    # test_saber_ctx_gauge_branch_precedes_litellm_default — a bare
    # `backend === 'saber'` search can be satisfied by comment prose and
    # then silently widens the slice to the neighbouring branches.
    saber_idx = chain.index("} else if (backend === 'saber'")
    default_idx = chain.index(default_label)
    assert saber_idx < default_idx, (
        "W14/R3: the saber branch must precede the terminal default")
    saber_branch = chain[saber_idx:default_idx]
    assert ("this.q('.llm-prompt-label').textContent = "
            "'Prefill tokens/s';") in saber_branch, (
        "W14/R3: 'Prefill tokens/s' must be set in the saber branch, "
        "not the shared default")


def _prompt_label_chain(html: str) -> str:
    """The backend if/else chain that assigns `.llm-prompt-label`, from
    the llama branch head to the terminal default assignment — the same
    slice `test_saber_prefill_label_set_in_saber_branch` uses, and the
    same reason: the chain start is anchored on CODE (the llama
    assignment), never on the prose comment inside the branch."""
    label_at = html.index(
        "this.q('.llm-prompt-label').textContent = m.prompt_last")
    start = html.rindex("if (backend === 'llama') {", 0, label_at)
    default_label = ("this.q('.llm-prompt-label').textContent = "
                     "'Prompt tokens/s';")
    end = html.index(default_label) + len(default_label)
    return html[start:end]


def _prompt_label_statement(chain: str, backend: str) -> str:
    """One branch's `.llm-prompt-label` assignment, through its
    terminating `;`.

    Two narrowing steps, both learned as failures in this file:

    - the branch slice starts at its `} else if (` BRANCH HEAD (W18b), so
      comment prose upstream cannot widen it into a neighbouring branch
      whose label text is byte-identical;
    - the assertion target is the STATEMENT, not the branch body (the
      W16 lesson, inverted): these branches carry explanatory comments
      that describe the rate in prose, and a comment must not be able to
      satisfy a pin on the shipped label — nor lose one when reworded.
    """
    head = ("if (backend === 'llama') {" if backend == "llama"
            else "} else if (backend === '" + backend + "'")
    start = chain.index(head)
    branch = chain[start:chain.index("} else", start + len(head))]
    assert branch.startswith(head), (
        f"W20a: the {backend} slice must start at its branch head")
    at = branch.index("this.q('.llm-prompt-label').textContent")
    stmt = branch[at:branch.index(";", at) + 1]
    assert "Prompt tokens/s" in stmt, (
        f"W20a: the {backend} slice does not contain a prompt-label "
        f"assignment — every assertion below would be vacuous")
    return stmt


def test_llm_prompt_label_sampling_unit_is_per_backend():
    """W20a (structural): the `.llm-prompt-label` sampling unit is pinned
    per BRANCH, and the three engine branches deliberately do NOT say the
    same thing.

    vLLM's window is 5 SCRAPE WINDOWS — one sample per scrape in which at
    least one request completed (collectors/llm.py:1171-1191,
    `deque(maxlen=5)`) — so on a busy engine its "last 5" spans ~5
    seconds and many completions, not 5 requests. llama.cpp samples per
    completed request (`:758-761`) and one strata ring entry IS one
    request (`:2044-2055`), so those two keep `reqs` and are correct.

    All three assignments were byte-identical, and that is the trap: a
    whole-file assertion cannot distinguish "all three say reqs" from
    "the one that is wrong says reqs", and making the wording consistent
    would recreate the merged-claim defect W19a removed from the tooltip
    and the docs. Hence per-branch slices, and a negative pin per branch
    — the banned word is the OTHER branch's unit, so swapping two labels
    fails on both of them."""
    chain = _prompt_label_chain(_read_index_html())
    # backend -> (unit that branch must state, unit it must NOT state)
    expected = {
        "llama": ("last 5 reqs", "windows"),
        "vllm": ("last 5 windows", "reqs"),
        "strata": ("last 5 reqs", "windows"),
    }
    for backend, (want, banned) in expected.items():
        stmt = _prompt_label_statement(chain, backend)
        assert want in stmt, (
            f"W20a: the {backend} branch must label its prompt gauge "
            f"'{want}'. The three branches are byte-identical by "
            "accident, so this assertion only means anything because it "
            f"runs inside the {backend} slice; found {stmt!r}")
        assert banned not in stmt, (
            f"W20a: the {backend} branch must not say '{banned}' — that "
            "is another backend's sampling unit, and unifying the wording "
            "is the merged-claim defect W19a deleted (vLLM samples per "
            "scrape window, collectors/llm.py:1171-1191; llama and strata "
            f"sample per completed request); found {stmt!r}")


def test_w9_prompt_tile_carries_mixed_definition_tooltip():
    """W14/R2 (structural): the W9 fleet prompt tile carries a title
    tooltip disclosing that the total mixes per-backend definitions —
    the same remedy the neighbouring tiles use. The label text stays
    'Prompt tokens/s' (relabeling is a deliberate deferral, not a
    fix). Pins the attribute to the prompt tile's own gauge div, so
    a title added to the wrong tile (or deleted) fails.

    W16 adds the llama descriptor: the shipped value is the UNCACHED
    last-5-request mean (collectors/llm.py:781-785 samples
    prompt_processed only, and runs after the cached+uncached live rate
    at :680), so the clause must say `uncached` and must not claim the
    cached+uncached live rate.

    W17b binds every definition to its own backend. The tooltip already
    named all five backends and said "differ" and "disclosure", so it
    stayed green while the mapping itself was unpinned: swapping
    `strata: computed` with `saber: fresh` misinformed the operator
    about which engine does what and changed nothing the test could see.
    Each clause is now asserted inside the clause it belongs to, and all
    four clauses are required (the old `>= 3` permitted dropping saber).

    W18a closes the two holes W17b left, and corrects the claim it was
    pinning. vLLM's rate is NOT received tokens: it is the mean over the
    last 5 completed-request windows of Δuncached / ΣTTFT
    (collectors/llm.py:1176-1190, documentation/llm-backends.md:35-36),
    while LiteLLM's is received input tokens with no cached subtraction
    (collectors/llm.py:1458-1462). Merging them into one clause hid it —
    `received` is true for LiteLLM, so the shared word passed a
    per-backend check while vLLM was mislabelled, and W17b pinned the
    false string. Two evasions made that possible:

    - one assertion key for two backends (`own = ("vllm", "litellm")`),
      and the clause split took the text after the FIRST colon, so the
      second backend's definition was never read;
    - clause stops came from GLOBAL `text.index(name)`, so a name whose
      first occurrence sat before the clause being sliced was dropped
      from `stops` and the clause ran past it into prose that could
      satisfy the keyword.

    So: five keys, the search is restricted to the parenthetical, stops
    are searched from the clause start, and every clause must carry its
    own `:`-delimited descriptor.

    W18b changes two things here. The mapping's closing paren is now
    MATCHED by depth, so a clause that qualifies itself in parentheses no
    longer truncates the region and drops the other four backends; and the
    W16 ban on `cached` in the llama clause is narrowed to permit it
    inside an explicit fallback qualifier, because the fallback is a real
    property of the shipped value.

    W19a changes the SHAPE of the guarantee and corrects what it pins.

    - The vLLM clause was byte-identical to llama's, which asserted a
      similarity that does not hold. vLLM contributes ONE sample per scrape
      in which requests completed — Δuncached / ΣTTFT aggregated over every
      completion in that gap (collectors/llm.py:1164-1191; the comment says
      "one window sample" verbatim) — while llama samples per completed
      request. Same numerator family, different SAMPLING UNIT, so every
      clause now names numerator + unit.
    - The five clauses were not on one axis: two named a unit, three named
      the numerator only, which let a reader infer the silent three were not
      windowed (all three are: LiteLLM uses the last `rate_requests`=5
      completions, strata `ring[:5]`, saber a 0.5-15 s Δ/Δ).
    - The per-backend check is no longer `definition in descriptor`. That
      substring test passed `vLLM: received tokens, not uncached` — the
      exact claim W18a deleted, with the keyword present in the WRONG
      polarity. Each descriptor must now OPEN with its numerator word
      (the predicate) and name its sampling unit.
    """
    html = _read_index_html()
    idx = html.index('id="llm-summary-prompt"')
    start = html.rindex('<div class="gauge"', 0, idx)
    tag_end = html.index('>', start)
    gauge_tag = html[start:tag_end + 1]
    match = re.search(r'title="([^"]*)"', gauge_tag)
    assert match, (
        "W14/R2: the W9 prompt tile must carry a title tooltip "
        "disclosing the mixed per-backend definitions")
    # W15a: assert the DISCLOSURE, not the attribute. `'title="' in
    # gauge_tag` was satisfied by any tooltip at all (the neighbouring
    # Active tile carries one), so it pinned the attribute and proved
    # nothing about its content. Substance is case-folded keywords: the
    # text must say the definitions differ, name everything it mixes,
    # and call itself a disclosure. Punctuation, the em-dash and the
    # parenthetical order are deliberately unpinned — rewording must not
    # break this, gutting the meaning must. (W18a does require the
    # mapping to sit INSIDE a parenthetical; see below.)
    text = match.group(1).lower()
    assert "differ" in text, (
        "W15a: the tooltip must disclose that the per-backend prompt "
        "definitions differ")
    assert "disclosure" in text, (
        "W15a: the tooltip must state that the fleet total is a "
        "disclosure, not one quantity")
    # W17b: the disclosure IS the per-backend mapping, so each definition
    # is asserted inside its own backend's clause. W18a: one backend per
    # key — vLLM and LiteLLM share a Prometheus-style collector family
    # but not a definition, and the merged key read only the text after
    # the first colon, leaving LiteLLM's descriptor unpinned.
    # W19a: (numerator word, sampling unit). A clause that names only the
    # numerator invites the reader to infer there is no window — false for
    # all five.
    clauses = {
        "llama": ("uncached", "request"),
        "vllm": ("uncached", "window"),
        "litellm": ("received", "request"),
        "strata": ("fresh", "prefill"),
        "saber": ("computed", "second"),
    }
    names = list(clauses)
    # W18a: the mapping lives in the parenthetical, so that region is
    # sliced out FIRST. Asserting over the whole sentence let lead-in
    # prose carry a keyword: with `vLLM mixes rates that differ (…,
    # vLLM: computed, …)` the false descriptor passed because the lead-in
    # named vLLM and the sentence said `received`.
    assert "(" in text and ")" in text, (
        "W18a: the per-backend mapping must sit in a parenthetical — the "
        "clause slicer binds each definition inside it, so prose outside "
        "cannot be allowed to carry it")
    lparen = text.index("(")
    # W18b: the closing paren is MATCHED, not merely the next one. A
    # clause may qualify itself inside parentheses — `llama: uncached,
    # last-5-request mean (cached+uncached before the first request)` is
    # the strictly more accurate text W18b permits — and
    # `text.index(")", lparen)` ended the region at that nested paren,
    # dropping the other four backends and failing a tooltip that is more
    # correct than the shipped one. Depth matching keeps W18a's rule
    # intact: the mapping still has to live inside the parenthetical, so
    # lead-in prose outside it still cannot carry a keyword.
    depth, rparen = 0, None
    for i in range(lparen, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                rparen = i
                break
    assert rparen is not None, (
        "W18a: the per-backend mapping must sit in a CLOSED parenthetical")
    region = text[lparen + 1:rparen]
    missing = [name for name in names if name not in region]
    assert not missing, (
        "W17b: the tooltip must name every backend it mixes inside the "
        "parenthetical — the old `>= 3` permitted dropping saber, the "
        "backend whose computed definition motivated the disclosure; "
        f"missing {missing}")

    def _descriptor(name):
        """One backend's descriptor: the text after its `:`, up to the
        NEXT BACKEND NAME. The descriptor itself contains commas, so a
        comma cannot delimit it — which keeps clause order and
        punctuation unpinned. Two rules W17b got wrong:

        - stops are searched with `region.index(other, start)`, not
          globally. A name whose first occurrence fell before this clause
          was dropped from `stops`, so the clause ran past that backend
          and read its words instead.
        - the `:` is REQUIRED. Without it a bare mention of a backend
          name satisfies any keyword, and the last clause (which runs to
          the closing paren) reads trailing prose."""
        start = region.index(name)
        stops = [region.index(other, start) for other in names
                 if other != name and other in region[start:]]
        clause = region[start:min(stops)] if stops else region[start:]
        assert ":" in clause, (
            f"W18a: the {name} clause must state its definition after a "
            f"`:` inside the parenthetical; found {clause!r}")
        return clause.split(":", 1)[1]

    found = {}
    for backend, (word, unit) in clauses.items():
        descriptor = _descriptor(backend)
        found[backend] = descriptor
        head = descriptor.lstrip()
        # W19a: the PREDICATE, not a substring. The descriptor must OPEN
        # with the numerator word, so a negated or trailing mention —
        # `received tokens, not uncached` — states the opposite and fails.
        assert re.match(rf"^{re.escape(word)}\b", head), (
            f"W19a: the {backend} clause must DEFINE its numerator, which "
            f"means the descriptor opens with {word!r} right after the "
            f"colon. Containing the word is not the guarantee: "
            f"`received tokens, not {word}` carries it in the wrong "
            f"polarity and passed the substring test W18a shipped; found "
            f"{descriptor!r}")
        assert unit in head, (
            f"W19a: the {backend} clause must name its sampling unit "
            f"({unit!r}) as well as its numerator. vLLM in particular "
            "samples per SCRAPE WINDOW in which requests completed, not per "
            "completed request (collectors/llm.py:1164-1191), so a clause "
            "copying llama's 'last-5-request mean' misinforms the operator "
            f"about the one thing the disclosure exists to say; found "
            f"{descriptor!r}")
    # W16: the cache may be mentioned in the llama clause only as
    # *un*cached — once every `uncached` is removed, a cached-inclusive
    # claim (`cached+uncached`, `cached + uncached`, …) still leaves a
    # bare `cached` behind. `cached` also appears legitimately elsewhere
    # in the sentence, so the check runs on the llama descriptor alone.
    #
    # W18b narrows it. The bare ban forbade a TRUE fact: the fallback is
    # real, and before the first completed request the shipped value IS
    # the cached+uncached live rate (collectors/llm.py:680 vs :781, and
    # the llama.cpp bullet of documentation/llm-backends.md), so the
    # strictly more accurate
    # tooltip `uncached last-5 mean (cached+uncached before the first
    # request)` failed it — the assertion could not tell "the definition
    # is X" from "the fallback is X", and it blocked the same class of
    # accuracy fix W16 shipped. RULE: the llama clause may mention cached
    # only inside an explicit fallback qualifier (`before the first …` or
    # `fallback`); naming cached+uncached as the definition stays banned.
    # W20b re-values this pair, and says so plainly: W20a required each
    # clause to disclose a cached-INCLUSIVE fallback, and the owner decision
    # behind W20b removed the cached term from both of them — llama's per-slot
    # live numerator drops Δcached (collectors/llm.py:679-688) and vLLM's raw
    # delta subtracts Δcached (:1120-1136), OMITTING the rate on a build with
    # no `prompt_tokens_cached_total` because `–` means unknown here and the
    # cached-inclusive alternative overstates prefill throughput in the
    # flattering direction. The assertion is therefore inverted, not weakened:
    # the same two clauses must now disclose a fallback that is UNCACHED.
    #
    # Pinned by value, not by the absence of a word:
    # 1. the clause still carries a fallback qualifier (the W18b rule — an
    #    unqualified mention reads as THE definition, and the primary value is
    #    the windowed mean, not the fallback);
    # 2. the clause names `uncached`, so the fallback's numerator is stated
    #    rather than implied;
    # 3. no cached-INCLUSIVE claim survives. Stripping `uncached` and the one
    #    remaining legitimate bare mention — the metric name
    #    `prompt_tokens_cached_total`, which W20b makes the omission trigger —
    #    must leave nothing, so `cached+uncached` or `cached-inclusive` fails.
    for backend in ("llama", "vllm"):
        clause = found[backend]
        assert ("before the first" in clause or "fallback" in clause), (
            f"W16/W18b/W20b: the {backend} clause must mark its fallback as "
            "a fallback — the words 'before the first' or 'fallback' must be "
            "present. Unqualified it reads as THE definition, and the shipped "
            f"steady-state value is the windowed mean; found {clause!r}")
        assert "uncached" in clause, (
            f"W20b: the {backend} clause must state that its fallback counts "
            "UNCACHED prompt tokens. W20b removed the cached term from "
            "llama's live rate (collectors/llm.py:679-688) and from vLLM's "
            "raw delta (:1120-1136), so a clause that discloses a fallback "
            "without naming its numerator leaves the reader unable to tell "
            f"which shipped value the gauge holds; found {clause!r}")
        residue = clause.replace("uncached", "").replace(
            "prompt_tokens_cached_total", "")
        assert "cached" not in residue, (
            f"W20b: the {backend} clause must not describe the shipped value "
            "as cached-INCLUSIVE — that was W20a's disclosure and W20b "
            "retired it. After every dashboard start, counter reset, "
            "all-cache-hit workload and sub-threshold prefill the gauge holds "
            "an uncached rate (or `–` on a vLLM build with no "
            "prompt_tokens_cached_total). Strip `uncached` and that metric "
            f"name and no `cached` may remain; found {clause!r}")


# ---------------------------------------------------------------------------
# W19a: the tracked docs must keep the per-backend prompt definitions apart.
# The false vLLM claim survived W18a inside `vLLM/LiteLLM count received
# tokens` — one phrase covering two backends whose sampling units differ,
# which is exactly the merge that hid the error (`received` is true of
# LiteLLM, so the shared word passed a per-backend check while vLLM was
# mislabelled). These are invariants about a CLASS of sentence, not pins on
# today's wording: they read the docs clause by clause and reject a merged
# subject or a misattributed numerator however the surrounding prose reads.
# ---------------------------------------------------------------------------

_TRACKED_DOCS = ("api.md", "DECISIONS.md", "llm-backends.md")

# A merged subject: the two backends named as one group, either order.
# `vLLM → LiteLLM` (auto-detect probe order) and `(vLLM, LiteLLM, Strata)`
# (a list) are NOT matches — neither claims one definition for both.
_DOC_GROUP_RE = re.compile(
    r"\bvllm\s*(?:/|&|\+|\band\b|\bplus\b)\s*litellm"
    r"|\blitellm\s*(?:/|&|\+|\band\b|\bplus\b)\s*vllm", re.I)

# Vocabulary that makes a clause a PROMPT-RATE claim rather than a bare
# co-mention. "vLLM and LiteLLM differ in sampling unit" stays legal; a
# clause that states what the pair counts does not.
_DOC_PROMPT_CLAIM_WORDS = ("prompt token", "prompt rate", "tokens/s",
                           "tok/s", "received", "uncached", "fresh",
                           "computed", "prefill")

# Clause boundaries: sentence and clause punctuation, table cells,
# parentheses, and paragraph breaks (soft wraps are joined first, see
# _doc_prose). Two absences are load-bearing: `/` is the separator INSIDE
# the merged subject, so splitting on it dissolves the pattern; and `:`
# separates a backend name from its definition, so splitting on it would
# cut `vLLM/LiteLLM: received tokens` (the shipped DECISIONS.md form) down
# to a bare subject with no predicate to be false about.
_DOC_CLAUSE_SPLIT_RE = re.compile(r"[.;,!|()]+")


def _read_doc(name: str) -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent
            / "documentation" / name).read_text()


def _read_code(relpath: str) -> str:
    """A source file, read from the repo root. A doc invariant whose claims
    also live in code comments and docstrings needs this: `documentation/`
    is not where they are (see
    test_strata_collector_claims_cite_their_own_object_numbers)."""
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent / relpath).read_text()


def _doc_prose(text: str) -> str:
    """Length-preserving paragraph join: every line break and its
    indentation becomes the SAME number of spaces, so a claim soft-wrapped
    across source lines is still one clause (markdown wraps bullets mid
    sentence — splitting on `\n` would let `vLLM/LiteLLM\ncount received
    tokens` hide its predicate in the next clause). Offsets are unchanged,
    so the caller still reports the original line number."""
    return re.sub(r"[ \t]*\n[ \t]*",
                  lambda m: " " * len(m.group(0)), text)


def _doc_clause(text: str, start: int, end: int) -> str:
    """The clause holding [start, end): the run of text between the nearest
    delimiters on either side. Scoping to the clause is what keeps the rule
    about one sentence rather than about the file — `(llama: uncached;
    vLLM: uncached; LiteLLM: received)` is three separate claims and must
    stay legal, while `vLLM/LiteLLM: received` is one merged claim."""
    begin = 0
    for m in _DOC_CLAUSE_SPLIT_RE.finditer(text):
        if m.start() >= start:
            break
        begin = m.end()
    stop = len(text)
    nxt = _DOC_CLAUSE_SPLIT_RE.search(text, end)
    if nxt:
        stop = nxt.start()
    return text[begin:stop]


def test_tracked_docs_never_group_vllm_and_litellm_for_prompt_semantics():
    """W19a (docs invariant): no clause of the tracked docs may describe
    vLLM and LiteLLM as ONE group for prompt-token semantics.

    Why an invariant and not a wording pin: the hiding was structural, not
    lexical. `vLLM/LiteLLM count received tokens` (api.md) and
    `vLLM/LiteLLM: received tokens` (DECISIONS.md) shipped the false vLLM
    claim through W18a because one phrase covered two backends with
    different sampling units — vLLM samples uncached tokens per scrape
    window (collectors/llm.py:1164-1190), LiteLLM counts received input
    tokens over the last `rate_requests`=5 completions
    (collectors/llm.py:1560-1640). Any test that only checked the shared
    word per backend passed, because the word was true of one of them.

    So the rule is about the sentence: a merged subject (either order,
    `/`, `&`, `+`, `and`, `plus`) plus prompt-rate vocabulary in the same
    clause. Probe order (`vLLM → LiteLLM → …`) and plain lists (`vLLM,
    LiteLLM, Strata`) are not merged subjects, and a clause that says the
    two DIFFER stays legal as long as it does not state what the pair
    counts — the ban must not forbid the accurate sentence."""
    offenders = []
    for name in _TRACKED_DOCS:
        doc = _read_doc(name)
        assert doc.strip(), (
            f"W19a: documentation/{name} is empty — every scan below would "
            "be vacuous")
        prose = _doc_prose(doc)
        for match in _DOC_GROUP_RE.finditer(prose):
            clause = _doc_clause(prose, match.start(), match.end())
            low = clause.lower()
            hit = [w for w in _DOC_PROMPT_CLAIM_WORDS if w in low]
            if hit:
                line = doc[:match.start()].count("\n") + 1
                offenders.append(
                    f"documentation/{name}:{line} {clause.strip()!r} "
                    f"(prompt-rate words {hit})")
    assert not offenders, (
        "W19a: one clause covering vLLM AND LiteLLM for prompt-token "
        "semantics is banned in the tracked docs. The merged clause is what "
        "hid the error: `received` is true of LiteLLM, so the shared word "
        "satisfied a per-backend check while vLLM — uncached tokens per "
        "scrape window (collectors/llm.py:1164-1190) — was mislabelled. "
        "Write one clause per backend, as the tooltip does; found "
        f"{offenders}")


def test_tracked_docs_do_not_attribute_received_tokens_to_vllm():
    """W19a (docs invariant): the claim deleted from the tooltip in W18a
    must not keep shipping in the docs. `documentation/api.md` and
    `documentation/DECISIONS.md` both still said vLLM counts RECEIVED
    tokens at HEAD — and an ungrouped rewrite (`vLLM counts received
    tokens`) would restore the false claim without tripping the merged-
    subject ban above, so the numerator is pinned on its own.

    Rule, not string: a clause that names vLLM and calls its prompt tokens
    received fails. A clause that says vLLM does NOT count received tokens
    stays legal — the saber key descriptions in both files already write
    exactly that (`prompt tokens *computed*, not *received*`), and a bare
    word ban would forbid the true sentence (the W18b lesson: an
    unqualified rule cannot tell 'the definition is X' from 'the
    definition is not X')."""
    offenders = []
    for name in _TRACKED_DOCS:
        doc = _read_doc(name)
        prose = _doc_prose(doc)
        for m in re.finditer(r"\bvllm\b", prose, re.I):
            clause = _doc_clause(prose, m.start(), m.end())
            low = clause.lower()
            if "received" not in low:
                continue
            if not any(w in low for w in ("prompt", "token")):
                continue
            if re.search(r"\b(?:not|never|rather than|instead of)\b", low):
                continue
            line = doc[:m.start()].count("\n") + 1
            offenders.append(f"documentation/{name}:{line} "
                             f"{clause.strip()!r}")
    assert not offenders, (
        "W19a: vLLM's prompt rate is uncached tokens per scrape window "
        "(Δuncached / ΣTTFT, collectors/llm.py:1164-1190), not received "
        "tokens — that is the claim W18a deleted from the tooltip and W19a "
        "corrected in these docs. Say what it IS, or negate it explicitly "
        f"('not received'); found {offenders}")


# A universal quantifier over the backend set, in either word order:
# "every backend", "all backends", "each of the backends", "the backends
# all". `[^.;]` keeps the span inside one sentence; the two word orders are
# separate alternatives because the quantifier can trail its noun.
_DOC_UNIVERSAL_BACKEND_RE = re.compile(
    r"\b(?:every|all|each|any|both)\b[^.;]{0,40}?\bbackends?\b"
    r"|\bbackends?\b[^.;]{0,24}?\b(?:every|all|each)\b", re.I)

# Vocabulary that makes such a sentence a RATE-BASIS claim. Scope matters
# more than the word list: a universal about something genuinely shared
# ("every backend card shows a status dot") is not this defect and must
# stay legal, so the check runs on the clause holding the quantifier, never
# on the file.
_DOC_RATE_BASIS_WORDS = ("window", "counter delta", "delta", "rate",
                         "tokens/s", "tok/s", "per second")

# A fallback disclosure needs both halves in ONE clause: the marker that
# says "this is not the definition" and the word that says what it
# actually counts. Split across clauses is the evasion — "Falls back to the
# per-scrape live rate until the first request completes" (the text W20a
# replaced) is a true sentence that hides the numerator. W20b changed which
# numerator is the truth: both fallbacks are UNCACHED now, so the word the
# clause must carry is `uncached`.
_DOC_FALLBACK_MARKERS = ("fallback", "falls back", "before the first",
                         "until the first")

# W20b: the second half of the disclosure — the fallback is not a startup
# curiosity. A section may say it in either direction ("persists
# indefinitely", "not startup-only"); what it may not do is stop at "before
# the first completion".
_DOC_PERSISTENCE_MARKERS = ("indefinitely", "not startup-only",
                            "not a startup-only")


def _doc_section(doc: str, heading: str) -> str:
    """One `## ` section of a doc, paragraph-joined. Boundaries are taken
    from the RAW text (`_doc_prose` turns every newline into spaces, so
    `\\n## ` no longer exists there)."""
    start = doc.index(heading)
    nxt = doc.find("\n## ", start + len(heading))
    return _doc_prose(doc[start:nxt if nxt > 0 else len(doc)])


# W25b: a nesting claim is only worth its evidence, and the two backends
# that make one are NOT in the same evidentiary state. vLLM's
# `cached ⊂ prompt_tokens_total` is a PREMISE — its `/metrics` answers
# 401 here, so nothing in this repo has ever read one — while strata's
# nesting is OBSERVED. Borrowing vLLM's phrasing for strata imported
# vLLM's uncertainty into the better-evidenced claim, and a doc reader
# cannot tell the two apart without a marker. Two markers, because they
# mean two different things: a rule we rely on unobserved, vs a
# measurement one build made on one date.
#
# W26: the operand class also takes `[]`, because strata's claim exists on
# TWO objects — `totals.reused` ⊆ `totals.prompt_tokens` (the counters
# behind `prefix_cache_hit_pct`, `usage.prompt_cached_pct` and the
# counter-delta fallback) and `requests[].reused` ⊆
# `requests[].prompt_tokens` (the ring behind the primary prompt rate) —
# and the object is the whole point of the citation.
_DOC_NESTING_SYMBOL_RE = re.compile(
    r"([A-Za-z0-9_.\[\]`$]+)\s*[\u2282\u2286]")
# The same claim in prose, for a doc that drops the symbol. Only read in a
# paragraph that also names one of the two operands, so `an upstream's own
# systems array is never nested` (api.md) stays out of scope.
_DOC_NESTING_WORDING_RE = re.compile(r"\bsubset\b|\bnest(?:ed|ing)\b", re.I)
_DOC_PREMISE_MARKER = "premise"
_DOC_EVIDENCE_MARKER = "observed"
# A strata nesting claim justified by vLLM rather than by its own scrape.
_DOC_VLLM_ANALOGY_RE = re.compile(
    r"(?:like|as in|same as|mirrors|inherited from)\s+`?vllm|vllm[- ]style",
    re.I)
# W26: the object a symbol claim nests ON — the qualifier left of the
# operand (`totals.reused`, `requests[].reused`). An evidence marker is
# only evidence for the object the scrape read, so a qualified strata claim
# must carry its marker in a sentence naming that object: the word
# `observed` somewhere in the bullet proves nothing about WHICH pair was
# observed, and the 12/12 ring count never read the `totals` pair.
_DOC_NESTING_OBJECT_RE = re.compile(r"^\$?\.?([a-z][a-z0-9_]*)(?:\[\])?\.")
# W26b pinned the measurement each strata object's scrape reported as two
# literals in this file. W27 moved the evidence into the repository and
# reads it from there, because both halves of that pin were wrong:
#
#   * The provenance was not in the repository. The cited artifact lived
#     under `docs/`, which `.gitignore` excludes, so a fresh clone got the
#     numbers in six places and zero machine-readable source.
#   * The pair is not unique. The same artifact reports
#     `$.conversation_cache.prompt_tokens` 53,794,067 and
#     `$.conversation_cache.reused_tokens` 49,101,324 — the identical
#     pair — so "carry that object's measurement" cannot tell the
#     `totals` pair from the `conversation_cache` pair. The citation is
#     therefore keyed on the JSON PATH (`$.totals.prompt_tokens`,
#     `$.requests[].reused`): a path token is unambiguous, a bare number
#     is not.
#
# W27 also drops the vocabulary ban (the other object's WORDS). It reddened
# the comparative sentence the rule most needs — "observed on the `totals`
# object, a different object from the ring pair" — and `ring` is a bare
# substring, so `during`, `preferring`, `clustering` and `buffering` tripped
# it as well. The other object's PATH TOKEN carries the same discriminating
# power with no prose collateral. W28 corrects the example: W27 shipped it
# as "unlike the ring pair", which is false — the ring pair was observed too
# — and a rule whose protected sentence misdescribes the evidence protects
# the wrong thing.
_EVIDENCE_RELPATH = "documentation/evidence/strata_totals_20261129.json"
# Provenance, not measurement: the artifact's filename, the scrape date and
# the scraped host. Excluded from the numeric check because they say WHERE
# the numbers came from, not what the counters said.
_EVIDENCE_PROVENANCE_RE = re.compile(
    r"strata_totals_\d+\.json|\b\d{4}-\d{2}-\d{2}\b"
    r"|\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?|:\d{4,5}")
# A sentence NAMES the scrape by pointing at the artifact, the date it was
# read, or the host it was read from. Item 1 of W27 is exactly this rule:
# a citation must name the scrape it read.
_EVIDENCE_CITE_RE = re.compile(
    r"strata_totals_\d+\.json|\b\d{4}-\d{2}-\d{2}\b|192\.168\.5\.220")
# A sentence that claims a `reused` measurement was verified/observed
# without naming its scrape is an unverifiable citation.
_DOC_VERIFICATION_WORD_RE = re.compile(r"verified|observed", re.I)
# A number written in prose. The lookbehind keeps `W20b`, `:2179` and the
# digits inside identifiers out of the check — those are references, not
# measurements.
_EVIDENCE_NUMBER_RE = re.compile(r"(?<![\w.:])\d[\d,]*(?:\.\d+)?")
# A sentence ends at a period followed by whitespace, so the dots INSIDE
# `$.totals.prompt_tokens`, inside an engine URL and inside `91.3%` do not
# cut an identifier in half.
_DOC_SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")


def _paths_named(node, key: str, path: str = "$"):
    """Every JSON path in the artifact whose last segment is *key* — the
    count behind "`reused` appears 14 times"."""
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                yield f"{path}.{name}"
            yield from _paths_named(value, key, f"{path}.{name}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _paths_named(value, key, f"{path}[{i}]")


def _read_evidence() -> dict:
    """The tracked strata scrape. A missing file FAILS: every measurement
    the doc rule asserts is read from here, so falling back to literals
    would leave the citations unverifiable (M2)."""
    path = Path(__file__).resolve().parent.parent / _EVIDENCE_RELPATH
    assert path.is_file(), (
        f"W27: {_EVIDENCE_RELPATH} is missing. Every strata measurement is "
        "read from it; a scan that silently kept hardcoded numbers would "
        "pass with no evidence in the repository at all")
    return json.loads(path.read_text())


def _evidence_at(artifact: dict, path: str):
    """The value at a JSON path (`$.totals.prompt_tokens`); `$.requests`
    returns the ring list."""
    cur = artifact
    for part in path.removeprefix("$.").split("."):
        assert isinstance(cur, dict), f"W27: {path} walks through a non-object"
        assert part in cur, f"W27: {path} — no key {part!r} in the artifact"
        cur = cur[part]
    return cur


def _strata_measurements() -> dict:
    """object -> the citation its own scrape supports, READ from the artifact.

    `path` is the token the evidence sentence must carry, `other` the token
    it must NOT carry (the other object's path), `values` the strings it
    must carry, `numbers` every number the artifact supports in a sentence
    that cites it.
    """
    artifact = _read_evidence()
    prompt = _evidence_at(artifact, "$.totals.prompt_tokens")
    reused = _evidence_at(artifact, "$.totals.reused")
    ring = _evidence_at(artifact, "$.requests")
    # The claims the prose makes, checked against the artifact rather than
    # restated: every entry carries `reused`, the subset holds for all of
    # them, and none of them is zero.
    missing = [i for i, r in enumerate(ring) if r.get("reused") is None]
    assert not missing, (
        f"W27: $.requests[{missing[0]}] has no `reused`, so the prose claim "
        "that every ring entry carries one is false — fix the prose, not "
        "this assertion")
    held = [r for r in ring if r["reused"] <= r["prompt_tokens"]]
    assert len(held) == len(ring), (
        f"W27: the subset holds in {len(held)} of {len(ring)} ring entries, "
        "not the 12 of 12 the prose cites")
    smallest = min(r["reused"] for r in ring)
    assert smallest > 0, (
        f"W27: a ring entry reports reused={smallest}; the prose says none "
        "is zero")
    # `reused` appears 14 times in the document (live, totals, 12 entries)
    # and `cache_n` never — the field-name claim the prefill comment cites.
    key_count = sum(1 for _ in _paths_named(artifact, "reused"))
    assert "cache_n" not in json.dumps(artifact), (
        "W27: the artifact carries `cache_n` after all; the prose that says "
        "it is absent is wrong")
    # Why the rule is keyed on paths: this artifact reports the SAME pair
    # twice. If a future scrape stops duplicating it, say so here rather
    # than leave the path keying unmotivated.
    assert _evidence_at(artifact, "$.conversation_cache.prompt_tokens") == prompt, (
        "W27: the duplicate-pair premise is gone — `$.conversation_cache` "
        "no longer reports `$.totals.prompt_tokens`, so re-check whether "
        "bare numbers can identify the object after all")
    assert _evidence_at(artifact, "$.conversation_cache.reused_tokens") == reused, (
        "W27: the duplicate-pair premise is gone — see the assertion above")
    numbers = {str(prompt), str(reused), str(len(ring)), str(len(held)),
               str(smallest), str(max(r["reused"] for r in ring)),
               str(round(reused / prompt * 100, 1)), str(key_count)}
    return {
        "totals": {"path": "$.totals.", "other": "$.requests[].",
                   "values": (f"{prompt:,}", f"{reused:,}"),
                   "numbers": numbers},
        "requests": {"path": "$.requests[].", "other": "$.totals.",
                     "values": (f"{len(held)} of {len(ring)}",
                                f"{smallest:,}"),
                     "numbers": numbers},
    }


def _code_prose(text: str) -> str:
    """A length-preserving view of a Python file that keeps ONLY its comments
    and string literals (every other character becomes a space, so line
    numbers still map). The numeric scan needs it: Python has no `. `
    sentence terminator, so a citation in a comment would otherwise inherit
    the numbers of every statement above it — `if v is not None and v > 0`
    reading as an unsupported measurement of `reused`.
    """
    import io
    import tokenize
    view = [" "] * len(text)
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            continue
        begin = line_starts[tok.start[0] - 1] + tok.start[1]
        stop = line_starts[tok.end[0] - 1] + tok.end[1]
        view[begin:stop] = list(text[begin:stop])
    return "".join(view)


def _scrape_claim_offenders(text: str, where: str, numbers: set) -> list:
    """W27 item 1: a sentence about `reused` either names the scrape it read
    or states only numbers that scrape supports.

    Two directions, one defect each. An UNNAMED verification ("verified
    against the live scrape") cannot be checked by anyone, which is how a
    parenthetical that never happened survived as the justification for a
    shipped policy. A NAMED scrape carrying an unsupported number is the
    same claim wearing a citation — `(one of them reused: 0)` against an
    artifact whose minimum is 67,025.
    """
    prose = _doc_prose(text)
    offenders = []
    for s_begin, s_end in _doc_sentence_spans(prose):
        sentence = prose[s_begin:s_end]
        if "reused" not in sentence.lower():
            continue
        line = text[:s_begin].count("\n") + 1
        cited = _EVIDENCE_CITE_RE.search(sentence)
        claimed = _DOC_VERIFICATION_WORD_RE.search(sentence)
        if claimed and not cited:
            offenders.append(
                f"{where}:{line} says the `reused` measurement is "
                f"{claimed.group(0)!r} without naming the scrape it read "
                f"({_EVIDENCE_RELPATH}, a date, or the host): "
                f"{sentence.strip()!r}")
            continue
        if not cited:
            continue
        bare = [m.group(0) for m in
                _EVIDENCE_NUMBER_RE.finditer(
                    _EVIDENCE_PROVENANCE_RE.sub(" ", sentence))
                if m.group(0).replace(",", "") not in numbers]
        if bare:
            offenders.append(
                f"{where}:{line} cites the scrape and states {bare}, which "
                f"the tracked artifact does not support: "
                f"{sentence.strip()!r}")
    return offenders


# Where a claim's own statement ends: a blank line, or the next
# top-level bullet. A blank-line block is too wide here — these docs are
# long bullet lists with no blank lines between items, so the whole list
# would read as one claim and every bullet would inherit its neighbours'
# markers (and its operands, which is how `systems array is never nested`
# in api.md got classified as a strata claim).
_DOC_BLOCK_BREAK_RE = re.compile(r"\n[ \t]*\n|(?<=\n)- ")

# The whole nested pair (both operands and the symbol). Used to read an
# evidence sentence WITHOUT the claim in it: both operands name the object,
# so a claim that cites itself would always pass an object check.
_DOC_NESTED_PAIR_RE = re.compile(
    r"[A-Za-z0-9_.\[\]`$]*\s*[\u2282\u2286]\s*[A-Za-z0-9_.\[\]`$]+")


def _doc_paragraph_span(doc: str, start: int, end: int) -> tuple[int, int]:
    """(begin, stop) of the paragraph holding [start, end) — the span
    `_doc_paragraph` returns, for callers that need to locate the claim
    INSIDE that paragraph."""
    begin = 0
    for m in _DOC_BLOCK_BREAK_RE.finditer(doc):
        if m.start() >= start:
            break
        begin = m.end()
    stop = len(doc)
    nxt = _DOC_BLOCK_BREAK_RE.search(doc, end)
    if nxt:
        stop = nxt.start()
    return begin, stop


def _doc_sentence_spans(text: str) -> list[tuple[int, int]]:
    """(begin, end) of each sentence of *text* (see
    `_DOC_SENTENCE_SPLIT_RE`)."""
    spans: list[tuple[int, int]] = []
    prev = 0
    for m in _DOC_SENTENCE_SPLIT_RE.finditer(text):
        spans.append((prev, m.start()))
        prev = m.end()
    spans.append((prev, len(text)))
    return spans


def _strata_evidence_offender(doc: str, operand: str, start: int, end: int,
                             measurements: dict | None = None) -> str | None:
    """W26: why a strata symbol claim's evidence is not evidence for IT, or
    None when it is.

    The evidence is the first sentence at or after the claim that carries
    the marker. W28: that sentence alone is the unit under test. When the
    claim sits inside it, the nested pair itself is excluded — both
    operands name the object, so a claim that cites itself would always
    pass; when the marker sentence is a LATER one, it is checked whole.

    W26b pinned the object's measured values. W27 keys the whole check on
    JSON PATHS read from the tracked artifact, for two reasons:

      * the pinned pair is NOT unique — `$.conversation_cache` reports the
        identical 53,794,067 / 49,101,324 — so "carry that object's
        measurement" cannot tell `totals` from `conversation_cache`; and
      * the vocabulary ban reddened the sentence the rule most needs. Any
        comparative explanation went red, and `ring` is a bare substring, so
        `during`, `preferring`, `clustering` and `buffering` went red with
        it. The other object's PATH TOKEN discriminates exactly as well and
        forbids nothing else:

            `$.totals.reused` ⊆ `$.totals.prompt_tokens` is **observed** on
            the `totals` object, a different object from the ring pair — …

    So the sentence must carry this object's path token and its measured
    values, must not carry the other object's path token, and may state no
    number the artifact does not support.

    WHAT THIS RULE CANNOT DO, stated plainly: a regex cannot see polarity.
    "`$.totals.reused` ⊆ `$.totals.prompt_tokens` is **observed** NOT to
    hold — the scrape reports `$.totals.prompt_tokens` 53,794,067 against
    `$.totals.reused` 49,101,324" carries the right path, the right values
    and the wrong claim. It passes, and it reads as BETTER evidenced than
    the truth. Only a reader catches that; it is recorded as a limit of the
    rule, not solved by it.

    One constraint to keep in mind when writing prose: the evidence is the
    FIRST marker-bearing sentence at or after the claim, so an earlier
    sentence in the same bullet that happens to use the word `observed` is
    the sentence that gets checked — and, since W28, ONLY that sentence, so
    what an earlier sentence in the bullet cites neither rescues it nor
    condemns it (see
    test_doc_object_rule_checks_the_marker_sentence_not_the_span).
    """
    match = _DOC_NESTING_OBJECT_RE.match(operand)
    if match is None:
        return (f"{operand!r} names no object — the strata nesting exists on "
                "`$.totals.*` AND on `$.requests[]`, different paths read "
                "them, so a claim must say which pair it is about")
    obj = match.group(1)
    begin, stop = _doc_paragraph_span(doc, start, end)
    para = doc[begin:stop].lower()
    claim_start = start - begin
    pair = _DOC_NESTED_PAIR_RE.search(doc, start, stop)
    claim_stop = (pair.end() if pair else end) - begin
    pin = (measurements or _strata_measurements()).get(obj)
    if pin is None:
        return (f"{operand!r} names {obj!r}, an object with no entry read "
                "from the tracked artifact — cite the path its own scrape "
                "reported instead of letting the claim pass unpinned")
    for s_begin, s_end in _doc_sentence_spans(para):
        if s_end <= claim_start:
            continue
        # W28: check the marker SENTENCE. The old expression spliced
        # `claim_stop:s_end` for later sentences as well, which made the
        # checked unit "claim → first marker-bearing sentence". A `totals`
        # claim then passed on `$.totals.` and the totals values supplied by
        # an EARLIER sentence while the marker sentence cited the ring (the
        # under-blocking half), and a correct comparative sentence reddened
        # on the other object's path token wherever it fell between claim
        # and marker (the over-blocking half). Both operands live inside the
        # pair, so excision is only needed when the claim is IN the sentence.
        sentence = (para[s_begin:claim_start] + para[claim_stop:s_end]
                    if s_begin < claim_stop else para[s_begin:s_end])
        if _DOC_EVIDENCE_MARKER not in sentence:
            continue
        if pin["path"] not in sentence:
            return (f"the {operand!r} claim's evidence "
                    f"({sentence.strip()!r}) does not carry the object path "
                    f"token {pin['path']!r} — a bare number identifies "
                    "nothing here, `$.conversation_cache` reports the same "
                    "pair")
        if pin["other"] in sentence:
            return (f"the {operand!r} claim's evidence "
                    f"({sentence.strip()!r}) carries the OTHER object's path "
                    f"token {pin['other']!r} — it is evidence for a "
                    "different object")
        missing = [v for v in pin["values"] if v not in sentence]
        if missing:
            return (f"the {operand!r} claim's evidence "
                    f"({sentence.strip()!r}) is not that object's "
                    f"measurement: it must carry {list(pin['values'])}; "
                    f"missing {missing}")
        bare = [m.group(0) for m in _EVIDENCE_NUMBER_RE.finditer(
            _EVIDENCE_PROVENANCE_RE.sub(" ", sentence))
            if m.group(0).replace(",", "") not in pin["numbers"]]
        if bare:
            return (f"the {operand!r} claim's evidence "
                    f"({sentence.strip()!r}) states {bare}, which the "
                    "tracked artifact does not support")
        return None
    return (f"no sentence at or after the {operand!r} claim carries the "
            f"{_DOC_EVIDENCE_MARKER!r} marker")


def _doc_paragraph(doc: str, start: int, end: int) -> str:
    """The bullet or paragraph that holds [start, end) — one claim, one
    scope. Offsets come from `_doc_prose(doc)`, which is length-preserving,
    so they index the raw text as well.

    Wider than `_doc_clause` on purpose: the marker sits in the
    neighbouring sentence (`on the premise that cached ⊂ …`, then
    `**That premise is unverified**`), so a clause scope would demand a
    marker per sentence instead of one per claim."""
    begin, stop = _doc_paragraph_span(doc, start, end)
    return doc[begin:stop]


def test_tracked_docs_mark_each_nesting_claim_premise_or_evidence():
    """W25b (docs invariant): every subset/nesting claim in the tracked
    docs must carry the marker that matches ITS OWN backend's evidence.

    The defect was not a wrong number, it was a borrowed hedge: strata's
    bullet read `totals.reused ⊂ totals.prompt_tokens, nested like vLLM's
    cached accounting`, which is the better-evidenced claim citing the
    worse-evidenced one as its authority. vLLM has never been scraped
    successfully here (`401 missing or wrong API key`), so its nesting is
    a premise with a falsification condition (collectors/llm.py,
    `collect_vllm_metrics` docstring — kept in that ONE place). Strata's
    nesting was observed in a live scrape: the subset held in 12 of 12
    ring entries. Neither is an invariant, but they are not equally
    uncertain, and a reader who cannot tell them apart will either trust a
    guess or distrust a measurement.

    So: classify each claim by the operand on the left of the subset
    symbol (`reused` → strata, `cached` → vLLM), then require the strata
    claim to carry the evidence marker and the vLLM claim to carry the
    premise marker, in the same paragraph. Deleting either marker fails.

    W26 adds the OBJECT. Strata's nesting was stated as one claim about
    `totals.*` and cited to "12 of 12 ring entries" — but ring entries are
    `requests[].reused ⊆ requests[].prompt_tokens`, a different pair, read
    by a different path (the ring is the primary prompt rate; `totals.*`
    drives `prefix_cache_hit_pct`, `usage.prompt_cached_pct` and the
    counter-delta fallback) and, at the time, never read at all. The
    `totals` pair has been scraped since (2026-11-29:
    `totals.prompt_tokens` 53,794,067 against `totals.reused` 49,101,324),
    so each claim now cites its own object's numbers. A symbol claim whose
    operand names an object must therefore carry its marker in a sentence
    that names that object, with the nested pair itself excluded — the word
    `observed` alone is not evidence.

    W26b: naming the object was still only a check on the CITATION'S SHAPE.
    Replacing the totals numbers with the ring count — `… is **observed**
    on the `totals` object — a read-only scrape … reports **12 of 12 ring
    entries**, i.e. 91.3% reuse` — left the suite GREEN at 451, because
    "on the `totals` object" names the object no matter what the sentence
    then cites. W26b pinned the measured values and banned the other
    object's vocabulary from the sentence.

    W27 re-keys that pin. The values are READ from the tracked artifact
    (`_strata_measurements`) and paired with the JSON PATH they were read
    at, because the pinned pair is not unique: `$.conversation_cache`
    reports the identical 53,794,067 / 49,101,324, so "carry that object's
    measurement" could not tell the `totals` pair from the
    `conversation_cache` pair. And the vocabulary ban is GONE — it reddened
    the comparative sentence the rule most needs ("observed on the `totals`
    object, a different object from the ring pair") and, being a bare
    substring, `during`, `preferring`, `clustering` and `buffering` with it.
    The other object's PATH TOKEN replaces it. W28 fixed the wording of that
    sentence: "unlike the ring pair" denied an observation the very next
    sentence reports, and both objects are observed.

    **M1:** restore the `(one of them reused: 0)` parenthetical → FAIL
    (test_strata_scrape_claims_name_their_scrape_and_state_supported_numbers).
    **M2:** delete the tracked artifact → FAIL (`_read_evidence`). **M3:**
    cite the ring measurement for the `totals` claim → FAIL (no
    `$.totals.` path token, no `$.totals.` values, and the ring's path token
    is present). **M4:** write the comparative sentence — "… on the
    `totals` object, a different object from the ring pair …" → PASS, in the
    docs and in
    test_doc_object_rule_allows_the_comparative_sentence.

    The limit that no amount of regex fixes: polarity. "is **observed** not
    to hold", carrying the right path and both pinned numbers, passes and
    reads as better evidenced than the truth. See
    `_strata_evidence_offender`.

    Scope: this scan reads `documentation/*.md` only — the premise-marker
    and analogy rules of W25b read every paragraph that says `nested`, and
    pointed at a collector they would indict prose unrelated to strata's
    nesting. The object rule alone is applied to the two code sites in
    collectors/llm.py by
    test_strata_collector_claims_cite_their_own_object_numbers."""
    measurements = _strata_measurements()
    offenders = []
    seen = []
    for name in _TRACKED_DOCS:
        doc = _read_doc(name)
        assert doc.strip(), f"W25b: documentation/{name} is empty"
        prose = _doc_prose(doc)
        claims = [(m.group(1).strip("`").lower(), m.start(), m.end(), True)
                  for m in _DOC_NESTING_SYMBOL_RE.finditer(prose)]
        # Prose-form claims, classified by whichever operand the paragraph
        # names (no symbol to read the left operand off — so no object
        # either, which is why the W26 object rule below is symbol-only).
        for m in _DOC_NESTING_WORDING_RE.finditer(prose):
            para = _doc_paragraph(doc, m.start(), m.end()).lower()
            operand = ("reused" if "reused" in para
                       else "cached" if "cached" in para else "")
            if operand:
                claims.append((operand, m.start(), m.end(), False))
        for operand, start, end, is_symbol in claims:
            if "reused" in operand:
                backend, marker = "strata", _DOC_EVIDENCE_MARKER
            elif "cached" in operand:
                backend, marker = "vLLM", _DOC_PREMISE_MARKER
            else:
                continue
            para = _doc_paragraph(doc, start, end).lower()
            line = doc[:start].count("\n") + 1
            where = f"documentation/{name}:{line}"
            seen.append(f"{where} {backend}")
            if marker not in para:
                offenders.append(
                    f"{where} states a {backend} nesting claim without the "
                    f"{marker!r} marker")
            if backend == "strata":
                analogy = _DOC_VLLM_ANALOGY_RE.search(para)
                if analogy:
                    offenders.append(
                        f"{where} justifies the strata nesting by analogy "
                        f"to vLLM ({analogy.group(0)!r}) instead of by the "
                        "scrape that observed it")
                if is_symbol:
                    bad = _strata_evidence_offender(doc, operand, start, end,
                                                    measurements)
                    if bad:
                        offenders.append(f"{where} {bad}")
    assert len({s.split()[-1] for s in seen}) == 2, (
        "W25b: this scan is vacuous unless the tracked docs carry BOTH a "
        f"vLLM and a strata nesting claim; found {seen}")
    assert not offenders, (
        "W25b/W26/W27: a nesting claim must say what its evidence is, and "
        "the evidence must belong to the object it is cited for. vLLM's "
        "cached ⊂ prompt_tokens_total is an unverified PREMISE (never "
        "scraped; 401). Strata's nesting is OBSERVED, on two objects read "
        "by two paths of the tracked scrape "
        f"{_EVIDENCE_RELPATH}: `$.totals.reused ⊆ $.totals.prompt_tokens` "
        "and `$.requests[].reused ⊆ $.requests[].prompt_tokens` — mark "
        "each claim with the matching word, carry that object's path token "
        "and its own measured values next to that evidence, and "
        f"do not justify strata by vLLM; found "
        f"{list(dict.fromkeys(offenders))}")


def test_strata_collector_claims_cite_their_own_object_numbers():
    """W26b (code-site invariant): the strata evidence sites in
    collectors/llm.py — the `collect_strata_metrics` docstring and the
    usage comment — must satisfy the SAME object-evidence rule the docs
    scan enforces, pinned values included.

    Why a second test instead of adding collectors/llm.py to
    `_TRACKED_DOCS`: that scan is three rules, and two of them (premise
    marker per claim, vLLM-analogy ban) fire on every paragraph that says
    `nested`/`subset`. Pointed at a 2.9k-line collector they indict prose
    that has nothing to do with strata's nesting — the LiteLLM note in
    `collect_litellm_metrics` legitimately reads `unlike vLLM's nested
    cached ⊂ prompt accounting`, and the W20b rate-window comment inside
    `collect_strata_metrics` mentions `reused` without being a nesting
    claim. Rewriting that is a different week's change, so only the object
    rule transfers here, and it
    is applied to `reused` symbol claims (strata's operand) only.

    It has to transfer, because W26 got the code site wrong in exactly the
    way M1 mutates the doc: the docstring's ring claim read `OBSERVED
    separately in 12/12 ring entries of that scrape` and never named the
    `requests` object at all — invisible purely because no test read the
    file (fixed here: it names the `requests` ring and carries 12 of 12).
    A rule that only guards `documentation/` is a rule about where the
    sentence lives, not about the claim.

    W27: the values and the path tokens come from the tracked artifact, and
    the other object's banned vocabulary is gone (see
    `_strata_evidence_offender` for what the rule still cannot do —
    polarity).
    """
    measurements = _strata_measurements()
    doc = _read_code("collectors/llm.py")
    prose = _doc_prose(doc)
    offenders = []
    checked = []
    for m in _DOC_NESTING_SYMBOL_RE.finditer(prose):
        operand = m.group(1).strip("`").lower()
        if "reused" not in operand:
            continue
        line = doc[:m.start()].count("\n") + 1
        checked.append(f"collectors/llm.py:{line} {operand}")
        bad = _strata_evidence_offender(doc, operand, m.start(), m.end(),
                                        measurements)
        if bad:
            offenders.append(f"collectors/llm.py:{line} {bad}")
    assert len(checked) >= 2, (
        "W26b: this scan is vacuous unless collectors/llm.py carries both "
        f"strata object claims (`$.totals.reused`, `$.requests[].reused`); "
        f"found {checked}")
    assert not offenders, (
        "W26b/W27: the strata nesting claims in collectors/llm.py must cite "
        "their own object's measurement, as documentation/llm-backends.md "
        f"does — the `$.totals.` pair with "
        f"{measurements['totals']['values']} and no `$.requests[].` path, "
        f"the `$.requests[].` ring with "
        f"{measurements['requests']['values']} and no `$.totals.` path; "
        f"found {offenders}")


def test_strata_scrape_claims_name_their_scrape_and_state_supported_numbers():
    """W27 item 1 (docs + code invariant): a sentence that measures `reused`
    must name the scrape it read, and every number in a sentence that names
    the scrape must be one that scrape reported.

    Why this exists: DECISIONS.md and the collector comment both justified
    strata's missing-operand policy with `every ring entry carries `reused``
    plus the parenthetical `(one of them reused: 0)`. The artifact has no
    zero entry — 12 entries, minimum 67,025 — so the verification never
    happened, and it was the load-bearing half of the argument. The policy
    itself is fine and stays: it is about `reused` being ABSENT, which has
    nothing to do with an entry being zero. What had to go was the claim.

    The rule is two-directional because the defect was:
      * `reused` + `verified`/`observed` with NO scrape named → nothing for
        a reader to check (the shipped form);
      * a named scrape carrying a number it does not report → the same
        claim wearing a citation. **M1:** restore `(one of them reused: 0)`
        to the DECISIONS.md bullet or the collector comment → FAIL.

    Provenance (the artifact's filename, the date, the host:port) is
    stripped before the number scan: those say where the figures came from,
    not what the counters said. `W20b` and `:2179` are excluded by the
    number pattern — references, not measurements.

    What it cannot do: it cannot tell a supported number from a supported
    number said in the wrong direction, and it cannot see polarity. "the
    scrape is **observed** not to nest, `$.totals.prompt_tokens`
    53,794,067 against `$.totals.reused` 49,101,324" passes. A limit, not a
    solved problem.
    """
    measurements = _strata_measurements()
    numbers = (measurements["totals"]["numbers"]
               | measurements["requests"]["numbers"])
    offenders = []
    for name in _TRACKED_DOCS:
        offenders += _scrape_claim_offenders(
            _read_doc(name), f"documentation/{name}", numbers)
    offenders += _scrape_claim_offenders(_code_prose(_read_code(
        "collectors/llm.py")), "collectors/llm.py", numbers)
    assert not offenders, (
        "W27: a strata `reused` claim either names the scrape it read "
        f"({_EVIDENCE_RELPATH}, a date, or the host) or states numbers the "
        "tracked artifact does not report; found "
        f"{list(dict.fromkeys(offenders))}")


def test_doc_object_rule_allows_the_comparative_sentence():
    """W27 (rule self-check), reworded by W28: the object rule must accept
    the comparative sentence W26b's vocabulary ban reddened, and still
    reject the citation for the wrong object.

    The docs scan proves the shipped prose passes; it cannot prove the RULE
    is capable of allowing a comparative sentence, which is what M4 is
    about. So the rule is exercised directly here on sentences built from
    the artifact's own values:

      * **M4 (PASS):** every phrasing below. The word `ring` is not evidence
        of anything, and a rule that reddens it reddens `during` and
        `buffering` with it. Several phrasings — including one with no
        comparative clause at all — because a fixture that passes on exactly
        one sentence is a wording pin (W20a), and the single sentence this
        test used to pin was FALSE: "unlike the ring pair" denied an
        observation the very next sentence makes. What the rule permits is a
        CLASS — a claim naming its object, citing that object's path token
        and values, keeping the other object's path token out — not a
        sentence.
      * **M3 (FAIL):** the same claim citing the ring measurement —
        `$.requests[].` path token present, `$.totals.` values missing.
      * **M1 (FAIL):** the same claim carrying `(one of them reused: 0)`.
    """
    measurements = _strata_measurements()
    pin = measurements["totals"]
    prompt, reused = pin["values"]
    citation = (f"the tracked scrape {_EVIDENCE_RELPATH} (2026-11-29) "
                f"reports `$.totals.prompt_tokens` {prompt} against "
                f"`$.totals.reused` {reused}")
    head = "`$.totals.reused` ⊆ `$.totals.prompt_tokens` is **observed** "
    # Each of these is TRUE, and that is the point W28 missed the first
    # time: BOTH objects were observed in the same scrape. The distinction
    # a comparative sentence may draw is which object and which path reads
    # it, never which was observed.
    phrasings = [
        head + f"on the `totals` object — {citation}.",
        head + "on the `totals` object, a different object read by a "
               f"different path from the ring pair below — and {citation}.",
        head + "on the `totals` object, which the counter-delta and "
               "percentage paths read; the ring pair is the same shape on "
               f"the other object, and {citation}.",
        head + "on the `totals` object — the pair the percentage tiles are "
               "computed from during any scrape, not the per-request ring "
               f"buffer — and {citation}.",
    ]

    def offender(text: str) -> str | None:
        m = _DOC_NESTING_SYMBOL_RE.search(text)
        assert m, "the fixture lost its subset symbol"
        return _strata_evidence_offender(text,
                                        m.group(1).strip("`").lower(),
                                        m.start(), m.end(), measurements)

    for text in phrasings:
        assert offender(text) is None, (
            f"W27/W28 (M4): the rule reddens a sentence that names its "
            f"object and cites that object's own values — {offender(text)}")
    plain = phrasings[0]
    ring_cited = plain.replace(
        f"`$.totals.prompt_tokens` {prompt} against "
        f"`$.totals.reused` {reused}",
        "12 of 12 `$.requests[].` entries")
    assert offender(ring_cited), (
        "W27 (M3): citing the ring measurement for the `totals` claim "
        "passes — the rule cannot tell the objects apart")
    zero = plain[:-1] + " (one of them reused: 0)."
    assert _scrape_claim_offenders(zero, "fixture", pin["numbers"]), (
        "W27 (M1): a `reused: 0` claim the artifact does not support passes "
        "a sentence that cites the scrape")


def test_doc_object_rule_checks_the_marker_sentence_not_the_span():
    """W28 item 3 (rule self-check): the unit the object rule checks is the
    marker SENTENCE, not the run of text from the claim to that sentence.

    W26/W27 built the checked string as
    `para[s_begin:claim_start] + para[claim_stop:s_end]`. For the claim's
    own sentence that excises the nested pair, which is right — both operands
    name the object. For a LATER sentence `s_begin > claim_stop`, so the
    first slice is empty and the second runs from just after the pair IN THE
    CLAIM'S OWN SENTENCE to the end of sentence k: the checked unit was
    "claim → first marker-bearing sentence". Two consequences, and a
    single-sentence fixture cannot see either one:

      * under-blocking — a `totals` claim passed when an earlier sentence in
        the bullet supplied `$.totals.` and the totals values while the
        marker sentence cited the ring. That is the W26b defect
        (a citation whose shape is right and whose content belongs to the
        other object) re-expressed at sentence scope;
      * over-blocking — the other-object ban fired across that whole span,
        so a correct comparative sentence reddened wherever the other
        object's path token fell between claim and marker: the prose
        collateral W27 removed the vocabulary ban to escape, relocated.

    **W28 M4 (must FAIL):** the bullet whose marker sentence cites the ring
    while `$.totals.` and both totals values sit in an earlier sentence.
    The mirror case (must PASS): a claim that names `$.requests[].` in a
    comparative clause and whose marker sentence is correct for `totals`.
    Both are red on the span version and green on the sentence version, so
    the pair pins the behaviour instead of assuming it.
    """
    measurements = _strata_measurements()
    prompt, reused = measurements["totals"]["values"]

    def offender(bullet: str) -> str | None:
        m = _DOC_NESTING_SYMBOL_RE.search(bullet)
        assert m, "the fixture lost its subset symbol"
        return _strata_evidence_offender(bullet,
                                        m.group(1).strip("`").lower(),
                                        m.start(), m.end(), measurements)

    # Sentence 1 states the claim and carries no marker, sentence 2 is
    # padding that happens to hold the `totals` path and values, sentence 3
    # is the marker sentence — and it cites the RING, by its values.
    ring_in_the_marker_sentence = (
        "`$.totals.reused` ⊆ `$.totals.prompt_tokens` drives the hit-rate "
        "tile. "
        "The `totals` object is the one the scrape reads: "
        f"`$.totals.prompt_tokens` {prompt} against "
        f"`$.totals.reused` {reused}. "
        "It was **observed** there, in the 12 of 12 ring entries whose "
        "smallest is 67,025.")
    assert offender(ring_in_the_marker_sentence), (
        "W28 (M4): a `totals` claim passed on `$.totals.` and the totals "
        "values supplied by an EARLIER sentence while its marker sentence "
        "cited the ring — the rule is still checking the span from claim to "
        "marker, not the marker sentence")

    # The mirror: the other object's path token between the claim and the
    # marker must not condemn a marker sentence that is correct on its own.
    other_path_between_claim_and_marker = (
        "`$.totals.reused` ⊆ `$.totals.prompt_tokens` is the pair the "
        "counter paths read, not the `$.requests[].` ring. "
        "It is **observed** on the `totals` object: the tracked scrape "
        f"reports `$.totals.prompt_tokens` {prompt} against "
        f"`$.totals.reused` {reused}.")
    assert offender(other_path_between_claim_and_marker) is None, (
        "W28: a correct `totals` marker sentence reddened on the other "
        f"object's path token in an earlier sentence — "
        f"{offender(other_path_between_claim_and_marker)}")


# A citation to a path INSIDE a gitignored directory. `docs/` is agent/dev
# scratch (see .gitignore); `documentation/` is the tracked home. A tracked
# file that points into the scratch directory hands the reader a trail that
# ends somewhere a fresh clone does not have — and W27 shipped exactly that:
# it deleted a false claim from the tracked copy, then added a comment
# sending the reader to the surviving one, which made the deletion cosmetic.
# Two shapes are NOT citations and must stay legal:
#   * a bare `docs/` naming the directory in order to say it is ignored
#     (.gitignore itself, the README's ignored-paths list, the W27 note in
#     this file);
#   * a URL path segment (`docs.litellm.ai/docs/proxy/prometheus`).
_GITIGNORED_CITE_RE = re.compile(r"(?<![\w./-])docs/[A-Za-z0-9_.-]")


def _git_tracked_files() -> tuple[Path, list[str]]:
    """The repository root and the files `git` tracks in it.

    Shared by the repository invariants (a gitignored citation, a drifting
    line number): the rule is about the repository, so the scan runs over
    `git ls-files`, not a hand-kept list — a new tracked file carrying the
    same defect is the same defect, wherever it lands.
    """
    import subprocess

    root = Path(__file__).resolve().parent.parent
    try:
        # `Popen`, not `subprocess.run`: the autouse `no_real_nvidia` fixture
        # replaces `run` with a mock for every test in this file, and that
        # patch is about GPU CLIs, not about git.
        with subprocess.Popen(["git", "-C", str(root), "ls-files", "-z"],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as proc:
            out, err = proc.communicate()
            code = proc.returncode
    except OSError as exc:  # no git binary on PATH
        raise AssertionError(
            f"cannot enumerate the tracked files ({exc}); these are "
            "repository invariants, so they cannot be checked without git"
        ) from exc
    assert code == 0, f"git ls-files failed: {err}"
    return root, [name for name in out.split("\0") if name]


def test_tracked_files_never_cite_a_gitignored_path():
    """W28 item 1 (repository invariant): no tracked file may cite a path
    under a gitignored directory.

    Provenance that lives outside the repository is not provenance. The
    pointer W27 added — "Logged in " + a working-notes path, in the strata
    rate comment — named the file that still carried the claim the same
    commit deleted elsewhere, so anyone following the trail landed on the
    lie the suite reddens. The pointer is gone; the scratch file's own copy
    of the claim was corrected too, so it cannot be re-imported.

    The scan is over `git ls-files`, not a hand-kept list, because the rule
    is about the repository: a new tracked file citing the scratch directory
    is the same defect, wherever it lands.

    W29 adds the two halves this rule was missing:
      * **item 3, the inverse** — the path the suite DOES cite as provenance,
        `_EVIDENCE_RELPATH`, was only checked by `_read_evidence`'s
        `path.is_file()`, which is a WORKTREE check. `git rm --cached`
        that artifact, leave it on disk, and `git ls-files` stops listing
        it while both tests stay green and "provenance must be in the
        repository" is void at a full pass. **M3:** do that → FAIL.
      * **item 4, anti-vacuity** — `assert files` is satisfied by ONE
        element, so a wrong repo root passed. The three files named below
        are what the scan exists to police.

    **W28 M1:** restore that pointer to the collector comment → FAIL.
    """
    root, files = _git_tracked_files()
    # W29 item 4: one element satisfies `assert files`, and a wrong repo
    # root would supply plenty. Name the files the scan exists to police.
    assert {"collectors/llm.py", "app.py",
            "tests/test_metrics.py"} <= set(files), (
        f"W29: git ls-files listed {len(files)} entries and not the files "
        "this scan exists to check; the gitignored-citation rule is "
        "vacuous here")
    # W29 item 3: the inverse of the rule, and the half that voids W27.
    # This suite cites `_EVIDENCE_RELPATH` as the strata provenance, and
    # until now the only check on it was `_read_evidence`'s `is_file()` —
    # true in a worktree, false in a fresh clone. The listing is already in
    # hand, so check the claim that is actually being made.
    assert _EVIDENCE_RELPATH in files, (
        f"W29: {_EVIDENCE_RELPATH} is cited as provenance but is not "
        "tracked. `git rm --cached` leaves it on disk, keeps "
        "`_read_evidence`'s is_file() check green, and hands a fresh clone "
        "nothing — provenance that is not in the repository is not "
        "provenance")
    offenders = []
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue  # a binary asset cannot carry a prose citation
        for number, line in enumerate(text.splitlines(), 1):
            hit = _GITIGNORED_CITE_RE.search(line)
            if hit:
                offenders.append(f"{rel}:{number} {hit.group(0)!r}")
    assert not offenders, (
        "W28: a tracked file cites a path under `docs/`, which .gitignore "
        "excludes. A reader on a fresh clone cannot open it, so the "
        "provenance is not in the repository — move what matters into "
        f"`documentation/`, or say the source is untracked without naming "
        f"a path; found {offenders}")


# A citation of the form `path/to/file.ext:NNNN`, optionally a range
# `:NNNN-NNNN`. Three shapes are deliberately NOT matched and are logged as
# blind spots rather than fixed: a bare `:NNNN` continuation (no file to
# resolve it against), an absolute path, and a reference by heading.
_LINE_CITE_RE = re.compile(
    r"(?<![\w./-])([A-Za-z0-9_./-]+\.(?:py|md|html|js|json|css|sh))"
    r":(\d{1,6})(?:\s*-\s*(\d{1,6}))?")

# A backticked NAME: `some_name`. Deliberately strict — a code span holding
# punctuation (`if rates:`, `class="x"`) names nothing the guard could
# search for, so it stays unguarded rather than inventing a false positive.
_CITED_NAME_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{3,})`")

# How far a cited line may sit from the name the citing line pairs with it.
# Six lines is what one inserted comment block looks like, and that is
# exactly the drift this session kept re-fixing.
_CITE_PROXIMITY_S = 5


def _line_citation_audit(root: Path,
                         files: list[str]) -> tuple[list[str], int, set[str]]:
    """Check every `path.ext:NNNN` citation in `files`.

    Returns (offenders, citations, citing files). Each offender names the
    CITATION (`citing_file:citing_line -> what is wrong`), never a count:
    "3 offenders" tells a reader nothing they can act on.
    """
    offenders: list[str] = []
    citations = 0
    citing: set[str] = set()
    target_lines: dict[str, list[str] | None] = {}
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue  # a binary asset cannot carry a prose citation
        for number, line in enumerate(text.splitlines(), 1):
            for cite in _LINE_CITE_RE.finditer(line):
                citations += 1
                citing.add(rel)
                target = cite.group(1)
                start = int(cite.group(2))
                end = int(cite.group(3) or cite.group(2))
                where = f"{rel}:{number} {cite.group(0)}"
                if target not in target_lines:
                    try:
                        target_lines[target] = (root / target).read_text(
                        ).splitlines()
                    except (OSError, UnicodeDecodeError):
                        target_lines[target] = None
                lines = target_lines[target]
                if lines is None:
                    offenders.append(
                        f"{where} -> {target} is not a readable tracked "
                        "file, so the citation cannot be followed")
                    continue
                dead = sorted({n for n in (start, end)
                               if n < 1 or n > len(lines)
                               or not lines[n - 1].strip()})
                if dead:
                    offenders.append(
                        f"{where} -> {target} has {len(lines)} lines and "
                        f"line(s) {dead} are past the end or blank")
                    continue
                names = _CITED_NAME_RE.findall(line)
                if names:
                    window = "\n".join(
                        lines[max(0, start - 1 - _CITE_PROXIMITY_S):
                              end + _CITE_PROXIMITY_S])
                    offenders += [
                        f"{where} -> `{name}` does not appear within "
                        f"±{_CITE_PROXIMITY_S} lines of "
                        f"{target}:{start}-{end}"
                        for name in names if name not in window]
    return offenders, citations, citing


def test_line_number_citations_land_where_they_claim():
    """W29b item 3 (repository invariant): a `path.ext:NNNN` citation must
    still point at a real, non-blank line — and, when the citing line names
    a backticked identifier, at that identifier's neighbourhood.

    Line numbers here have been re-fixed three times this session and each
    fix drifted again within one commit: `_PEER_PROJECTION_KEYS` was cited
    at collectors/llm.py line 2848 when the tuple starts at 2847, and the
    strata rate-window comment at lines 2096-2116 when it runs to 2121.
    That is not carelessness, it is arithmetic against a moving target, so
    the rule the scan enforces is the rule the docs now follow: **cite the
    symbol when the target has a name** — grep finds it and it cannot
    drift — and keep a line number only for an inline statement that has
    no name, paired with a backticked token from that line.

    Per citation, in every tracked file:
      * `NNNN` is within the cited file's line count — **M3:** cite a line
        past end-of-file → FAIL;
      * that line is not blank (a blank line is what a one-line drift
        lands on, and it is what collectors/llm.py line 1209 was);
      * where the citing line also carries a backticked identifier of 4+
        characters, that identifier appears within ±5 lines of the cited
        range — **M2:** move a cited definition six lines without updating
        its citation → FAIL.

    Both halves ship. The proximity half is narrow by construction: it
    fires only where a citation and a backticked name share a line, which
    is the pairing the rule asks for, and widening it to every backticked
    token on a citing line indicts prose that never claimed proximity.

    Anti-vacuity is the sibling's standard and for the same reason: a scan
    over the wrong root finds nothing and passes. Counting citations would
    not catch it — this suite alone carries enough to satisfy any floor —
    so the test names the files whose citations it must have read.

    What it cannot do (logged, not fixed): a citation to a line that
    exists, is non-blank, and says something else entirely still passes —
    this is a drift guard, not a semantics check. The W18b comment that
    points at a `gauge-label llm-summary-label` class in the HTML is that
    case: the line exists and is non-blank, and no such class ships. Only
    a reader caught it.
    """
    root, files = _git_tracked_files()
    offenders, citations, citing = _line_citation_audit(root, files)
    # Anti-vacuity, the sibling standard: a wrong root enumerates nothing
    # useful, and an empty scan passes. Counting citations is not enough —
    # this suite alone carries enough of them to satisfy any floor — so name
    # the files the rule exists to police.
    assert {"app.py", "tests/test_metrics.py",
            "documentation/DECISIONS.md"} <= citing, (
        f"W29b: the citation scan ran over {len(files)} tracked files and "
        f"found citations in {sorted(citing)}; a scan that reads none of "
        "the files that carry them is not a passing rule")
    assert citations >= 10, (
        f"W29b: the citation scan checked {citations} citations out of "
        f"{len(files)} tracked files; a scan that finds nothing is not a "
        "passing rule")
    assert not offenders, (
        "W29b: a `path.ext:NNNN` citation no longer lands where it claims. "
        "If the target has a name, cite the name — `symbol_name` "
        "(optionally with the file) is findable by grep and cannot drift. "
        "If it has no name, fix the number and pair it with a backticked "
        f"token from that line; found {offenders}")


def test_llm_backends_doc_makes_no_universal_rate_basis_claim():
    """W20a (docs invariant): no clause of `llm-backends.md` may attach a
    universal quantifier over the backend set to rate-basis vocabulary.

    The deleted sentence — "Every backend exposes generation and prompt
    tokens/s from counter deltas over a 0.5–15 s rate window" — was true
    of saber alone. llama samples per completed request with no age
    expiry, vLLM divides by ΣTTFT, LiteLLM holds 120 s and its own bullet
    calls 0.5–15 s "only the continuity gate", strata divides by
    `prompt_ms`. The shipped paragraph then had to be re-read against
    five bullets to find out which part applied.

    Same sentence-class rule as W19a item 4: ban a CLASS of sentence, not
    today's wording. The rewrite states the shared part (continuity) and
    sends the reader to the per-backend bullets for the basis, and this
    test cannot tell which words it uses to do that — it only rejects a
    quantifier over the backends inside a clause that talks about windows,
    deltas and rates."""
    doc = _read_doc("llm-backends.md")
    assert doc.strip(), "W20a: documentation/llm-backends.md is empty"
    prose = _doc_prose(doc)
    offenders = []
    for match in _DOC_UNIVERSAL_BACKEND_RE.finditer(prose):
        clause = _doc_clause(prose, match.start(), match.end())
        low = clause.lower()
        hit = [w for w in _DOC_RATE_BASIS_WORDS if w in low]
        if hit:
            line = doc[:match.start()].count("\n") + 1
            offenders.append(f"documentation/llm-backends.md:{line} "
                             f"{clause.strip()!r} (rate-basis words {hit})")
    assert not offenders, (
        "W20a: a universal quantifier over the backends attached to "
        "rate-basis vocabulary is banned in llm-backends.md. There is no "
        "shared rate basis to be universal about — per completed request "
        "(llama.cpp, LiteLLM), per scrape window (vLLM), per prefill "
        "(strata), per Δt over a counter delta (saber). Write the shared "
        "rule as a continuity rule and give the basis per backend; found "
        f"{offenders}")


def test_llm_backends_doc_discloses_the_prompt_rate_fallbacks():
    """W20a (docs invariant), re-valued by W20b because the behaviour changed
    by owner decision — say so plainly rather than routing around it.

    W20a required the llama.cpp and vLLM sections to disclose, inside ONE
    CLAUSE, that their pre-completion value is cached-INCLUSIVE. W20b removed
    the cached term from both fallbacks: llama's per-slot live rate drops
    Δcached (collectors/llm.py:679-688) and vLLM's raw delta subtracts
    Δcached and omits the rate outright on a build with no
    `prompt_tokens_cached_total` (:1120-1136). The old assertion would now
    pass only on a doc that lies, so it is re-valued to the two facts that
    remain true:

    1. one clause carrying BOTH a fallback marker and the word `uncached` —
       the section must name the fallback's numerator, not just say it "falls
       back" (the W18b/W20a one-clause rule, unchanged);
    2. a persistence marker. W20a made this argument for llama.cpp only; the
       vLLM raw delta persists just as long — whenever no window sample can
       be produced (every completion fully cached so Δuncached = 0, ΔTTFT not
       advancing, or `request_success_total` / the TTFT histogram missing) —
       and a bullet that stops at "before the first completion" hides that
       the operator can sit on the fallback indefinitely.

    A mostly-cached engine therefore reads a near-zero prompt rate on both
    backends. That is honest, and the doc has to carry it."""
    doc = _read_doc("llm-backends.md")
    for heading in ("## llama.cpp", "## vLLM"):
        section = _doc_section(doc, heading)
        hits = [c.strip() for c in _DOC_CLAUSE_SPLIT_RE.split(section)
                if any(w in c.lower() for w in _DOC_FALLBACK_MARKERS)
                and "uncached" in c.lower()]
        assert hits, (
            f"W20a/W20b: {heading} must disclose, in one clause, that its "
            "prompt-rate fallback counts UNCACHED tokens — a fallback marker "
            f"from {_DOC_FALLBACK_MARKERS} and the word `uncached` together. "
            "W20b removed the cached term from both fallbacks, so naming a "
            "fallback without naming its numerator leaves the reader unable "
            "to tell which shipped value the gauge holds")
        low = section.lower()
        assert any(w in low for w in _DOC_PERSISTENCE_MARKERS), (
            f"W20b: {heading} must also say the fallback is NOT startup-only "
            f"— one of {_DOC_PERSISTENCE_MARKERS} has to appear. It is the "
            "shipped value after every counter reset, and indefinitely "
            "whenever no window sample can be produced (all completions "
            "fully cached, ΔTTFT not advancing, or the success/TTFT series "
            "missing); a bullet that stops at 'before the first completion' "
            "misrepresents how long the operator reads it")


def test_w9_prompt_tile_label_is_paired_with_the_prompt_value():
    """W17b (structural): the W9 fleet prompt tile's LABEL is pinned to
    its own value element. DECISIONS.md records the prompt aggregate as a
    disclosure, not a fix — relabelling it needs an owner decision, and
    nothing enforced that: the tile's label could be rewritten (to
    'Prefill tokens/s', which is the per-engine saber label) with the
    whole suite green.

    Same label<->element shape as
    test_w9_queued_deferred_label_value_pairing: the label is located by
    the .gauge block that contains #llm-summary-prompt, never by counting
    identical strings (that pattern pinned the W6 llama mislabel). Scoped
    to the FLEET tile deliberately — the per-engine `.llm-prompt-label`
    is backend-dependent and pinned by
    test_saber_prefill_label_set_in_saber_branch.

    W18b splits the two failure modes. The old single regex
    (`<div class="gauge-label">([^<]*)</div>`) missed a second class —
    `class="gauge-label llm-summary-label"`, a pattern already used by the
    per-engine `llm-prompt-label` — and missed a nested `<span>`, exactly like
    the neighbouring Queued/Deferred labels, and in both cases reported
    "must sit in a .gauge with a .gauge-label div", which is FALSE. A
    wrong message on a correct failure invites "this test is broken, weaken
    it". Now: the label ELEMENT is matched by class prefix and reported on
    its own; the label TEXT is read out of that element (nested markup
    stripped) and reported separately."""
    html = _read_index_html()
    s_open = html.index('<div class="card" id="llm-summary"')
    s_block = html[s_open:_div_close_after(html, s_open)]
    gauge = _gauge_block_containing(s_block, 'id="llm-summary-prompt"')
    # W18b: class PREFIX, so an added class is still the label element.
    label_open = re.search(r'<div class="gauge-label\b[^"]*"', gauge)
    assert label_open, (
        "W18b: no .gauge-label element in the #llm-summary-prompt gauge — "
        "the label belongs to that value element")
    inner_start = gauge.index(">", label_open.start()) + 1
    label_close = _div_close_after(gauge, label_open.start())
    label_text = re.sub(
        r"<[^>]*>", "", gauge[inner_start:label_close]).strip()
    assert label_text == "Prompt tokens/s", (
        "W17b: the W9 fleet prompt tile reads 'Prompt tokens/s'. The "
        "mixed-definition total is a disclosure, not a fix, so relabelling "
        f"it is an owner decision (DECISIONS.md); found {label_text!r}")


def test_saturation_tooltip_guard_is_backend_agnostic():
    """W15a (structural): the W11 "N of M slots busy" tooltip is
    backend-agnostic — it fires for ANY target that carries
    `total_slots`, which is the only reason saber gets a denominator
    explanation at all. Pins the shipped block three ways: the
    assignment reads `m.total_slots`, the enclosing `if` guard mentions
    no backend (a llama/strata allow-list would silently strip saber's
    tooltip and every other non-listed target's), and the `else` branch
    removes the attribute so a target that loses its ceiling keeps no
    stale tooltip. Slice, not count: the block is located by walking
    back from the assignment, so relocating it does not evade the test.

    W17b closes the two evasions that shape left open. W17a's exact-string
    assertion already kills a backend condition INSIDE the assignment, but
    an outer `if (backend !== 'saber') { … }` wrapper and a `m.free_slots
    != null` gate both keep the innermost guard and the assignment
    byte-identical — so the window before the guard is scanned for backend
    conditions, and the guard's null-checks and payload keys are pinned
    exactly.

    W18b removes that exact-string assertion, for a reason mutation
    testing cannot show: it SUBSUMED the four assertions above it, so the
    block read as five guarantees and was one string. It pinned the local
    variable name `busyEl`, the template-literal spelling and the absence
    of any other content — appending `(${m.free_slots} free)`, which is
    strictly more information, broke it. The decay path is someone adding
    that operand and deleting the equality as the obstructing line, leaving
    the weak membership set this file's own W17a docstring calls
    insufficient. So the tooltip is now located through the BUSY GAUGE
    ELEMENT (the handle bound from `.llm-busy`) rather than through its
    name, and the surviving pins are the literal's own content: both
    payload keys, numerator-before-denominator, and the words `slots busy`."""
    html = _read_index_html()
    # W18b: the element, not the name. Renaming the handle, or extracting
    # the string into `const tip = …; busyEl.title = tip`, changes nothing
    # the operator reads; a pin that breaks on those edits gets deleted
    # rather than fixed, and the guarantee goes with it.
    busy_decl = re.search(r"const (\w+) = this\.q\('\.llm-busy'\)", html)
    assert busy_decl, (
        "W18b: the busy gauge must be bound from the .llm-busy selector — "
        "the saturation tooltip is pinned to that element, not to a "
        "variable name")
    busy_var = busy_decl.group(1)
    assign_match = re.search(
        rf"\b{busy_var}\.title\s*=\s*(`[^`]*`|[A-Za-z_$][\w$]*)\s*;", html)
    assert assign_match, (
        "W15a: the saturation tooltip must be assigned to "
        f"{busy_var}.title — the busy gauge's own title attribute")
    assign = assign_match.start()
    rhs = assign_match.group(1)
    if rhs.startswith("`"):
        literal = rhs
    else:
        # The literal moved into a variable one line above the assignment;
        # resolve it so the content pins below still bind to what ships.
        decl = re.search(
            rf"(?:const|let|var)\s+{re.escape(rhs)}\s*=\s*(`[^`]*`)",
            html[:assign])
        assert decl, (
            f"W18b: {busy_var}.title is assigned {rhs!r}, which is not "
            f"bound to a template literal above it")
        literal = decl.group(1)
    assert "m.total_slots" in literal, (
        "W15a: the saturation tooltip must read m.total_slots — it is the "
        "target's only denominator explanation")
    assert "m.requests_processing" in literal, (
        "W15a: the saturation tooltip must read m.requests_processing")
    # W17a: both operands present is not the claim — their ORDER is. The
    # swapped form `${m.total_slots} of ${m.requests_processing} slots
    # busy` renders "8 of 2 slots busy" (inverted, and it reads as a
    # ceiling violation) while satisfying both membership assertions
    # above. With the whole-string equality gone this pin is load-bearing:
    # it is the only thing that distinguishes N of M from M of N.
    assert (literal.index("m.requests_processing")
            < literal.index("m.total_slots")), (
        "W17a: the saturation tooltip must read `N of M` — "
        "m.requests_processing (busy) before m.total_slots (ceiling); "
        "swapped, it renders '8 of 2 slots busy'")
    # W18b: the words that make the two numbers readable, asserted on the
    # literal rather than the statement. This is what the equality was
    # actually for; unlike it, extra content and a renamed handle pass.
    assert "slots busy" in literal, (
        "W18b: the tooltip must say what the two numbers are — the shipped "
        f"wording reads 'N of M slots busy'; found {literal!r}")
    guard_start = html.rindex("if (", 0, assign)
    guard = html[guard_start:html.index(") {", guard_start)]
    assert "m.total_slots != null" in guard, (
        "W15a: the tooltip must be guarded on the ceiling being present")
    assert "m.requests_processing != null" in guard, (
        "W15a: the tooltip must be guarded on the numerator being present")
    assert "backend" not in guard, (
        "W15a: the saturation tooltip guard must not be restricted to a "
        "backend list — saber has no branch here and would lose its only "
        "denominator explanation")
    # W17b: the innermost `if` is not the whole condition. An outer
    # wrapper — `if (backend !== 'saber') { if (m.total_slots != null &&
    # …) { busyEl.title = … } }` — leaves every assertion above untouched
    # and still strips saber's tooltip, so the code BEFORE the guard is
    # scanned too. 400 characters reaches past the shipped comment and
    # the tail of the backend if/else chain above it; the nearest backend
    # comparison in the shipped file is outside that window.
    before = html[max(0, guard_start - 400):guard_start]
    for token in ("backend ===", "backend !==", "backend ==",
                  "backend !=", "includes(backend)"):
        assert token not in before, (
            "W17b: no backend condition may gate the saturation tooltip — "
            "not in the guard and not in a wrapper around it (a wrapper "
            f"keeps the inner guard clean); found {token!r} before it")
    # W17b: nor may a payload key only some backends emit. `free_slots`
    # ships for llama/strata only, and the very next block gates on
    # `(backend === 'llama' || backend === 'strata') && m.free_slots !=
    # null` — copying that into this guard is one edit away and would
    # silently remove saber's denominator explanation.
    assert guard.count("!= null") == 2, (
        "W17b: exactly two null-checks may gate the saturation tooltip "
        f"(m.total_slots, m.requests_processing); found {guard!r}")
    keys = set(re.findall(r"\bm\.([A-Za-z_]\w*)", guard))
    assert keys == {"total_slots", "requests_processing"}, (
        "W17b: the saturation tooltip guard may read no other payload key "
        f"— a key some backends omit (e.g. free_slots) gates the tooltip "
        f"out for the rest; found {sorted(keys)}")
    else_idx = html.index("} else {", assign)
    else_branch = html[else_idx:html.index(";", else_idx)]
    assert f"{busy_var}.removeAttribute('title')" in else_branch, (
        "W15a: a target without a ceiling must keep no stale tooltip")


def test_saber_badge_unknown_backend_not_llama_cpp():
    """C6 (structural): the backend badge's terminal fallback is derived
    from the backend string (`` `· ${backend}` ``) and `'· llama.cpp'`
    is reserved for the actual `'llama'` backend — so an unrecognized
    backend (e.g. an older aggregator reading a newer saber peer) no
    longer renders as `· llama.cpp`. A `'· Saber'` branch exists."""
    html = _read_index_html()
    start = html.index(
        "this.q('.llm-backend').textContent = backend === 'vllm'")
    end = html.index(";", start)
    badge = html[start:end]
    assert badge.rstrip().endswith("`· ${backend}`"), (
        "C6: the badge's terminal fallback must be `· ${backend}`, "
        "not a hard-coded '· llama.cpp'")
    assert "backend === 'llama' ? '· llama.cpp'" in badge, (
        "C6: '· llama.cpp' must be reserved for the actual 'llama' backend")
    assert "backend === 'saber' ? '· Saber'" in badge, (
        "C6: a '· Saber' branch must exist")


def test_saber_block_has_no_ttft_itl_e2e():
    """The `.llm-saber-details` block is a NEW block (sibling to, not a
    reuse of, `.llm-vllm-details`/`.llm-strata-details`) and contains
    no TTFT/ITL/E2E element — those keys are absent by design for saber
    (no histograms) and a `d-ttft`/`d-itl`/`d-e2e` element would invite
    a maintainer to populate them."""
    html = _read_index_html()
    start = html.index('<div class="llm-saber-details"')
    # The block has no nested <div> (its two sub-lines are block-level
    # spans), so it ends at the first </div> after the start.
    end = html.index("</div>", start)
    block = html[start:end]
    for token in ("d-ttft", "d-itl", "d-e2e", "TTFT", "ITL", "E2E"):
        assert token not in block, (
            f"saber block must not contain {token!r} (absent by design)")
    assert 'class="llm-vllm-details"' not in block
    assert 'class="llm-strata-details"' not in block


# ---------------------------------------------------------------------------
# W2 — count_in_fleet_total structural guards (templates/index.html)
# ---------------------------------------------------------------------------
# STRUCTURAL, not behavioural: this repo has no JS test harness and CI
# is Python-only, so these textually assert the exclusion filter is in
# the right places (both sum sites) and NOT in the card buffer path
# (filtering the buffer would blank the excluded engine's own card and
# trend chart). They catch a regression that removes/misplaces the
# filter; they do not execute the JS.

def test_w2_fleet_strip_filters_excluded_engines_structural():
    """W2 (STRUCTURAL): `updateFleetStrip` must filter out
    `count_in_fleet_total === false` entries BEFORE summing
    `gen_tokens_per_s` — the strip's per-system Gen tok/s column.
    An all-excluded system then falls through to the existing
    `gens.length ? … : null` branch (renders –, not a false zero)."""
    html = _read_index_html()
    start = html.index("function updateFleetStrip(")
    end = html.index("let fleetChart", start)
    body = html[start:end]
    filter_idx = body.index(
        ".filter(e => e.count_in_fleet_total !== false)")
    map_idx = body.index(".map(e => e.gen_tokens_per_s)")
    assert filter_idx < map_idx, (
        "W2: the exclusion filter must precede the gen sum in the "
        "fleet strip")


def test_w2_fleet_chart_filters_excluded_engines_structural():
    """W2 (STRUCTURAL): `systemSumSeries` must filter out targets with
    `counted === false` BEFORE mapping to the per-target series — the
    Fleet tokens/s chart line + Total. An all-excluded system yields an
    empty series (a null gap in the chart, not a false zero)."""
    html = _read_index_html()
    start = html.index("function systemSumSeries(")
    end = html.index("function systemLabels(", start)
    body = html[start:end]
    filter_idx = body.index(".filter(t => t.counted !== false)")
    map_idx = body.index(".map(t => t.hist[key])")
    assert filter_idx < map_idx, (
        "W2: the exclusion filter must precede the series map in "
        "systemSumSeries")


def test_w2_card_buffer_path_not_filtered_structural():
    """W2 (STRUCTURAL): `updateSystemEntry` (the per-target history
    buffer path shared by the card and its trend chart) must READ the
    flag (t.counted = …) but must NOT filter the buffer on it —
    exclusion happens at sum time only; filtering the buffer would
    blank the excluded engine's own chart."""
    html = _read_index_html()
    start = html.index("function updateSystemEntry(")
    end = html.index("function gapTick(", start)
    body = html[start:end]
    assert "t.counted = entry.count_in_fleet_total !== false;" in body, (
        "W2: updateSystemEntry must record t.counted per scrape")
    for line in body.splitlines():
        if ".filter(" in line:
            assert "count_in_fleet_total" not in line \
                    and "counted" not in line, (
                f"W2: the card buffer path must not filter on the "
                f"exclusion flag: {line.strip()!r}")


# ---------------------------------------------------------------------------
# T8 — lifecycle + state-keying fixes
# ---------------------------------------------------------------------------

def test_stop_joins_upstream_threads():
    """stop() sets _upstream_stop and joins the upstream fetch threads
    (they are woken and joined on shutdown, not left running)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    with patch("collectors.llm.collect_upstream_metrics", return_value=None):
        collector.start_upstreams(
            [{"name": "peer-a", "url": "http://127.0.0.1:9997"}])
        assert len(collector._upstream_threads) == 1
        t = collector._upstream_threads[0]
        # Wait for the daemon thread to actually start.
        for _ in range(200):
            if t.is_alive():
                break
            time.sleep(0.01)
        assert t.is_alive()
        collector.stop(timeout=2.0)
    # The upstream thread is woken (_upstream_stop set) and joined.
    assert collector._upstream_stop.is_set()
    assert not t.is_alive()


def test_upstream_backoff_on_failure():
    """A failing upstream backs off (retry interval increases on failure,
    resets on success; does not hammer a dead upstream every cycle)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    wait_durations: list[float] = []
    call_count = 0

    def fake_collect(url, name):
        nonlocal call_count
        call_count += 1
        # Fail on calls 1,2; succeed on call 3 (reset); fail on 4,5,6.
        if call_count == 3:
            return {"name": "peer-a", "status": "up", "metrics": {}}
        return None

    def fake_wait(timeout):
        wait_durations.append(timeout)
        if len(wait_durations) >= 6:
            collector.running = False  # exit after 6 iterations
        return True

    orig_wait = collector._upstream_stop.wait
    collector._upstream_stop.wait = fake_wait
    with patch("collectors.llm.collect_upstream_metrics", side_effect=fake_collect):
        try:
            collector._upstream_loop("peer-a", "http://127.0.0.1:9997")
        finally:
            collector._upstream_stop.wait = orig_wait
    # Consecutive failures back off (the retry interval increases).
    assert wait_durations[1] > wait_durations[0]
    # A success resets the backoff to the poll cadence.
    assert wait_durations[2] == collector.poll_interval
    # A subsequent failure backs off again from the reset value.
    assert wait_durations[3] > wait_durations[2]
    # The backoff is capped (never exceeds _UPSTREAM_BACKOFF_CAP_S).
    assert max(wait_durations) <= llm._UPSTREAM_BACKOFF_CAP_S


def test_upstream_removal_after_n_failures():
    """After N consecutive failures the upstream is removed: marked in
    _upstream_removed and demoted from the backoff ladder to the slow
    dormant probe (the loop keeps running, it stops hammering)."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    collect_count = 0

    def fake_collect(url, name):
        nonlocal collect_count
        collect_count += 1
        if collect_count >= llm._UPSTREAM_REMOVAL_AFTER_FAILURES:
            collector.running = False  # end the loop after the Nth fetch
        return None  # always fail

    def fake_wait(timeout):
        return True  # return immediately (no real sleep)

    orig_wait = collector._upstream_stop.wait
    collector._upstream_stop.wait = fake_wait
    with patch("collectors.llm.collect_upstream_metrics", side_effect=fake_collect):
        try:
            collector._upstream_loop("peer-a", "http://127.0.0.1:9997")
        finally:
            collector._upstream_stop.wait = orig_wait
    # The upstream is removed after N consecutive failures.
    assert "peer-a" in collector._upstream_removed
    # The loop fetched exactly N times (the Nth failure transitions to
    # dormant mode; it does not keep hammering at the capped backoff).
    assert collect_count == llm._UPSTREAM_REMOVAL_AFTER_FAILURES


def test_upstream_recovers_after_removal():
    """A removed (dormant) upstream is re-added when a probe succeeds:
    recovery after a long outage needs no process restart."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    n = llm._UPSTREAM_REMOVAL_AFTER_FAILURES
    calls = 0
    entry = {"name": "peer-a", "status": "up", "metrics": {}}

    def fake_collect(url, name):
        nonlocal calls
        calls += 1
        if calls > n:  # the first dormant probe succeeds
            collector.running = False
            return entry
        return None  # always fail until removed

    def fake_wait(timeout):
        return True

    orig_wait = collector._upstream_stop.wait
    collector._upstream_stop.wait = fake_wait
    with patch("collectors.llm.collect_upstream_metrics", side_effect=fake_collect):
        try:
            collector._upstream_loop("peer-a", "http://127.0.0.1:9997")
        finally:
            collector._upstream_stop.wait = orig_wait
    # The successful dormant probe re-added the upstream and stored its
    # entry (no restart required).
    assert "peer-a" not in collector._upstream_removed
    assert collector._upstream_latest["peer-a"] == entry


def test_llama_proc_keyed_per_target():
    """_llama_proc is keyed per target (two different llama targets
    retain different process handles; no cross-target clobbering)."""
    from collectors.llm import collect_llama_metrics

    proc_a = _fake_llama_proc(rss_gb=10.0)
    proc_b = _fake_llama_proc(rss_gb=20.0)
    routes = {"/metrics": LLAMA_METRICS_SAMPLE.encode(),
             "/props": b"{}", "/slots": b"[]"}
    # Target A: process_iter yields only proc_a.
    with patch("collectors.llm.psutil.process_iter", return_value=[proc_a]), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(routes)):
        result_a = collect_llama_metrics("http://127.0.0.1:8080",
                                        state_key="target-a")
    assert result_a["process"]["rss_gb"] == 10.0
    assert llm._llama_proc["target-a"] is proc_a
    # Target B: process_iter yields only proc_b (a different handle).
    with patch("collectors.llm.psutil.process_iter", return_value=[proc_b]), \
         patch("collectors.llm.urllib.request.urlopen",
               side_effect=make_llama_server(routes)):
        result_b = collect_llama_metrics("http://127.0.0.1:8081",
                                        state_key="target-b")
    assert result_b["process"]["rss_gb"] == 20.0
    assert llm._llama_proc["target-b"] is proc_b
    # No cross-target clobbering: target-a's handle is still proc_a.
    assert llm._llama_proc["target-a"] is proc_a
    assert llm._llama_proc["target-a"] is not llm._llama_proc["target-b"]


# ---------------------------------------------------------------------------
# T7 — self-observability (/health) + log rate limiting
# ---------------------------------------------------------------------------

def test_health_endpoint_reports_last_cycle_and_errors(monkeypatch):
    """GET /health returns JSON with last_cycle_duration_s (a number) and
    last_errors (a dict reflecting a seeded per-target error)."""
    import app as app_mod
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    collector.start()
    try:
        # Wait for a cycle to complete (so _last_cycle_duration is set).
        for _ in range(200):
            if collector._last_cycle_duration is not None:
                break
            time.sleep(0.05)
        assert collector._last_cycle_duration is not None, \
            "a cycle did not complete in time"
        # Seed a per-target error (an upstream that is down).
        collector._record_error("up1", "down (fetch returned None)")
        # GET /health via the Flask test client.
        monkeypatch.setattr(app_mod, "collector", collector)
        resp = app_mod.app.test_client().get("/health")
        assert resp.status_code == 200
        body = resp.get_json()
        # last_cycle_duration_s is a number (>= 0).
        assert isinstance(body["last_cycle_duration_s"], (int, float))
        assert body["last_cycle_duration_s"] >= 0
        # last_errors is a dict reflecting the seeded per-target error.
        assert isinstance(body["last_errors"], dict)
        assert body["last_errors"]["up1"] == "down (fetch returned None)"
        # status is "degraded" (a target has a recent error).
        assert body["status"] == "degraded"
    finally:
        collector.stop()
        collector.join(timeout=2)


def test_log_rate_limiting_suppresses_repeat_failures(caplog):
    """A persistently-failing target logs the exception the first time,
    then suppresses it within the cooldown (no every-cycle flood); a
    recovery logs once."""
    import logging

    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    # Do not start the collector (we test _record_error/_clear_error directly).
    with caplog.at_level(logging.DEBUG, logger="app"):
        # First failure: log the exception (with traceback).
        collector._record_error("up1", "boom", exc=Exception("boom"),
                               log_msg="Error collecting upstream up1")
        # Subsequent failures (within the cooldown): suppressed (no flood).
        collector._record_error("up1", "boom", exc=Exception("boom"),
                               log_msg="Error collecting upstream up1")
        collector._record_error("up1", "boom", exc=Exception("boom"),
                               log_msg="Error collecting upstream up1")
        # Simulate a cooldown expiry (the last log was > 60 s ago).
        collector._last_error_log_ts["up1"] = time.monotonic() - 61.0
        # After the cooldown: a single "still failing" warning is logged.
        collector._record_error("up1", "boom", exc=Exception("boom"),
                               log_msg="Error collecting upstream up1")
        # Recovery: log once.
        collector._clear_error("up1", log_msg="Upstream up1")
    # First failure: the exception is logged (with traceback / exc_info).
    first_failure = [r for r in caplog.records
                    if "Error collecting upstream up1" in r.getMessage()
                    and r.exc_info is not None]
    assert len(first_failure) == 1, \
        f"expected 1 logged exception, got {len(first_failure)}"
    # Only 2 "Error collecting upstream up1" logs total: the first
    # (exception) and the post-cooldown "still failing" (a warning, no exc).
    all_failure_logs = [r for r in caplog.records
                       if "Error collecting upstream up1" in r.getMessage()]
    assert len(all_failure_logs) == 2, \
        f"expected 2 failure logs (first + post-cooldown), " \
        f"got {len(all_failure_logs)}"
    # The post-cooldown log is a "still failing" warning (no exc_info).
    still_failing = [r for r in caplog.records
                    if "still failing" in r.getMessage()]
    assert len(still_failing) == 1, \
        f"expected 1 'still failing' log, got {len(still_failing)}"
    assert still_failing[0].exc_info is None, \
        "the 'still failing' log should not carry an exception"
    # The recovery is logged once.
    recovered = [r for r in caplog.records if "recovered" in r.getMessage()]
    assert len(recovered) == 1, f"expected 1 recovery log, got {len(recovered)}"


# ---------------------------------------------------------------------------
# T9: app factory + explicit bootstrap
# ---------------------------------------------------------------------------

def _t9_settings(**overrides):
    """A minimal settings dict (the shape resolve_settings returns) for the
    T9 bootstrap tests. LLM is disabled by default so the test collector
    does not probe any LLM server."""
    s = {
        "host": "127.0.0.1",
        "port": 5000,
        "poll_interval": 0.5,
        "llama_url": "http://127.0.0.1:5001",
        "vllm_url": "http://127.0.0.1:8000",
        "litellm_url": "http://127.0.0.1:4000",
        "litellm_token": None,
        "strata_url": "http://127.0.0.1:8080",
        "saber_url": "http://127.0.0.1:8080",
        "llm_backend": "auto",
        "default_view": "local",
        "llama_enabled": False,
        "llm_targets": [],
        "upstreams": [],
    }
    s.update(overrides)
    return s


def test_apply_settings_starts_collector(monkeypatch):
    """apply_settings applies every resolved setting to the module-level
    collector and starts it, so the collector runs on the resolved settings
    (not the built-in defaults it was created with)."""
    import time
    import app as app_mod
    from app import MetricsCollector

    fresh = MetricsCollector(poll_interval=99.0)  # built-in default (to detect override)
    monkeypatch.setattr(app_mod, "collector", fresh)
    try:
        s = _t9_settings(poll_interval=0.5,
                        llama_url="http://127.0.0.1:5001")
        app_mod.apply_settings(s)
        time.sleep(0.3)  # give the thread a moment to start
        assert fresh.is_alive(), "apply_settings should start the collector"
        assert fresh.poll_interval == 0.5, "poll_interval should be the resolved setting"
        assert fresh.llama_url == "http://127.0.0.1:5001", "llama_url should be the resolved setting"
        assert fresh.saber_url == s["saber_url"], "saber_url should be the resolved setting"
    finally:
        fresh.stop()
        fresh.join(timeout=2)


def test_wsgi_entry_applies_config(monkeypatch):
    """The lazy before_request hook resolves the settings from the config
    (no CLI) and applies them on the FIRST request, so a WSGI/import-based
    serve runs on the config's settings, not built-in defaults. The
    collector is NOT started at import time (only on the first request)."""
    import app as app_mod
    from app import MetricsCollector

    # Simulate a config with a non-default poll_interval + llama disabled.
    fake_config = {"poll_interval": 3.3, "llama_enabled": False}
    monkeypatch.setattr(app_mod, "load_config",
                        lambda path=None, explicit=False: fake_config)
    monkeypatch.setattr(app_mod, "_settings_applied", False)

    fresh = MetricsCollector(poll_interval=99.0)  # built-in default (to detect override)
    monkeypatch.setattr(app_mod, "collector", fresh)
    try:
        # Import time does NOT start the collector; trigger the lazy bootstrap
        # via a request (before_request -> _ensure_bootstrap -> apply_settings).
        app_mod.app.test_client().get("/api/metrics")
        assert fresh.poll_interval == 3.3, "poll_interval should be the config's setting (not the 99.0 built-in default)"
        assert fresh.llama_enabled is False, "llama_enabled should be the config's setting"
    finally:
        fresh.stop()
        fresh.join(timeout=2)


def test_main_bootstrap_idempotent(monkeypatch):
    """Calling apply_settings twice does not double-start the collector: the
    second start() is a no-op via the RuntimeError guard (no crash, the
    collector keeps running, no second thread is spawned)."""
    import time
    import app as app_mod
    from app import MetricsCollector

    fresh = MetricsCollector(poll_interval=0.5)
    monkeypatch.setattr(app_mod, "collector", fresh)
    s = _t9_settings()
    try:
        app_mod.apply_settings(s)  # first call: starts the collector
        time.sleep(0.3)
        assert fresh.is_alive(), "first apply_settings should start the collector"
        app_mod.apply_settings(s)  # second call: no-op (no double-start, no crash)
        assert fresh.is_alive(), "collector should still be running after the second apply_settings"
    finally:
        fresh.stop()
        fresh.join(timeout=2)


# ---------------------------------------------------------------------------
# T13 — fold the board/package vendor (lspci ``SVendor:``) into the GPU name
# ---------------------------------------------------------------------------

def test_parse_lspci_subsystem_svendor():
    """_parse_lspci_subsystem extracts the first token after the SVendor: line."""
    from collectors.gpu import _parse_lspci_subsystem
    output = (
        "Slot:\t01:00.0\n"
        "Class:\tVGA compatible controller\n"
        "Vendor:\tNVIDIA Corporation\n"
        "Device:\tGA102 [GeForce RTX 3080]\n"
        "SVendor:\tGigabyte Technology Co., Ltd\n"
        "SDevice:\tDevice 1234\n"
    )
    assert _parse_lspci_subsystem(output) == "Gigabyte"


def test_parse_lspci_subsystem_subsystem_fallback():
    """_parse_lspci_subsystem falls back to the Subsystem: line when there is
    no SVendor: line."""
    from collectors.gpu import _parse_lspci_subsystem
    output = (
        "01:00.0 VGA compatible controller: NVIDIA Corporation GA102\n"
        "\t\tSubsystem: Dell Device 5678\n"
    )
    assert _parse_lspci_subsystem(output) == "Dell"


def test_parse_lspci_subsystem_empty():
    """_parse_lspci_subsystem returns an empty string when neither line is
    present."""
    from collectors.gpu import _parse_lspci_subsystem
    assert _parse_lspci_subsystem("\n\n") == ""
    assert _parse_lspci_subsystem("") == ""


def test_fold_board_vendor_into_name_known():
    """_fold_board_vendor_into_name appends the board/package vendor in
    parentheses when it is known."""
    from collectors.gpu import _fold_board_vendor_into_name
    with patch.object(gpu_mod, "_lspci_vendor_map",
                     return_value={"0000:01:00.0": "Gigabyte"}):
        assert _fold_board_vendor_into_name(
            "NVIDIA A100-SXM4-80GB", "0000:01:00.0") \
            == "NVIDIA A100-SXM4-80GB (Gigabyte)"


def test_fold_board_vendor_into_name_unknown():
    """_fold_board_vendor_into_name returns the name unchanged when the
    board/package vendor is unknown (empty)."""
    from collectors.gpu import _fold_board_vendor_into_name
    with patch.object(gpu_mod, "_lspci_vendor_map",
                     return_value={"0000:01:00.0": ""}):
        assert _fold_board_vendor_into_name(
            "NVIDIA A100-SXM4-80GB", "0000:01:00.0") \
            == "NVIDIA A100-SXM4-80GB"


def test_fold_board_vendor_into_name_no_bus_id():
    """_fold_board_vendor_into_name returns the name unchanged when there is
    no bus_id (or it is 'unknown')."""
    from collectors.gpu import _fold_board_vendor_into_name
    assert _fold_board_vendor_into_name(
        "NVIDIA A100-SXM4-80GB", "") == "NVIDIA A100-SXM4-80GB"
    assert _fold_board_vendor_into_name(
        "NVIDIA A100-SXM4-80GB", "unknown") == "NVIDIA A100-SXM4-80GB"


def test_fold_board_vendor_into_name_already_in_name():
    """_fold_board_vendor_into_name does not append a redundant vendor when
    the name already contains it (case-insensitive)."""
    from collectors.gpu import _fold_board_vendor_into_name
    with patch.object(gpu_mod, "_lspci_vendor_map",
                     return_value={"0000:01:00.0": "Gigabyte"}):
        assert _fold_board_vendor_into_name(
            "Gigabyte GeForce RTX 3090", "0000:01:00.0") \
            == "Gigabyte GeForce RTX 3090"


def test_gpu_pynvml_name_folded_board_vendor():
    """_gpu_pynvml folds the board/package vendor into the name (e.g.
    'NVIDIA A100-SXM4-80GB (Gigabyte)') when the lspci SVendor read is
    mocked to return a known vendor. board_vendor stays the chip vendor."""
    mock_nvml = MagicMock()
    mock_nvml.nvmlInit.return_value = 0
    mock_nvml.nvmlDeviceGetCount.return_value = 1
    mock_nvml.nvmlDeviceGetUtilizationRates.return_value = MagicMock(gpu=73)
    mock_nvml.nvmlDeviceGetMemoryInfo.return_value = MagicMock(used=4_000_000_000, total=8_000_000_000)
    mock_nvml.nvmlDeviceGetTemperature.return_value = 67
    mock_nvml.nvmlDeviceGetClockInfo.return_value = 1500
    mock_nvml.nvmlDeviceGetCurrentClocksThrottleReasons.return_value = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_HW_THERMAL_SLOWDOWN = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_SW_THERMAL_SLOWDOWN = 0x80
    mock_nvml.nvmlDeviceGetPciInfo.return_value = MagicMock(
        busId=b"0000:01:00.0\x00", pciDeviceId=0x1EB810DE,
        pciSubSystemId=0x12A210DE)
    mock_nvml.nvmlDeviceGetName.return_value = b"NVIDIA A100-SXM4-80GB"
    with patch.dict("sys.modules", {"pynvml": mock_nvml}):
        if "collectors.gpu" in sys.modules:
            del sys.modules["collectors.gpu"]
        import collectors.gpu as gpu_mod2
        with patch.object(gpu_mod2, "_sysfs_pci_vendor_id",
                         return_value="0x10de"), \
             patch.object(gpu_mod2, "_lspci_vendor_map",
                         return_value={"0000:01:00.0": "Gigabyte"}):
            result = gpu_mod2._gpu_pynvml()
    assert len(result) == 1
    gpu = result[0]
    assert gpu["name"] == "NVIDIA A100-SXM4-80GB (Gigabyte)"
    assert gpu["board_vendor"] == "NVIDIA"  # chip vendor, unchanged
    assert gpu["pci_bus_id"] == "0000:01:00.0"


def test_gpu_pynvml_name_not_folded_when_vendor_unknown():
    """_gpu_pynvml does not fold the board/package vendor into the name when
    the lspci SVendor read returns empty (the name stays as-is)."""
    mock_nvml = MagicMock()
    mock_nvml.nvmlInit.return_value = 0
    mock_nvml.nvmlDeviceGetCount.return_value = 1
    mock_nvml.nvmlDeviceGetUtilizationRates.return_value = MagicMock(gpu=73)
    mock_nvml.nvmlDeviceGetMemoryInfo.return_value = MagicMock(used=4_000_000_000, total=8_000_000_000)
    mock_nvml.nvmlDeviceGetTemperature.return_value = 67
    mock_nvml.nvmlDeviceGetClockInfo.return_value = 1500
    mock_nvml.nvmlDeviceGetCurrentClocksThrottleReasons.return_value = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_HW_THERMAL_SLOWDOWN = 0x40
    mock_nvml.NVML_CLOCKS_THROTTLE_REASON_SW_THERMAL_SLOWDOWN = 0x80
    mock_nvml.nvmlDeviceGetPciInfo.return_value = MagicMock(
        busId=b"0000:01:00.0\x00", pciDeviceId=0x1EB810DE,
        pciSubSystemId=0x12A210DE)
    mock_nvml.nvmlDeviceGetName.return_value = b"NVIDIA A100-SXM4-80GB"
    with patch.dict("sys.modules", {"pynvml": mock_nvml}):
        if "collectors.gpu" in sys.modules:
            del sys.modules["collectors.gpu"]
        import collectors.gpu as gpu_mod2
        with patch.object(gpu_mod2, "_sysfs_pci_vendor_id",
                         return_value="0x10de"), \
             patch.object(gpu_mod2, "_lspci_vendor_map",
                         return_value={"0000:01:00.0": ""}):
            result = gpu_mod2._gpu_pynvml()
    assert len(result) == 1
    gpu = result[0]
    assert gpu["name"] == "NVIDIA A100-SXM4-80GB"  # not folded
    assert gpu["board_vendor"] == "NVIDIA"  # chip vendor, unchanged


# ---------------------------------------------------------------------------
# T14: amd-smi field-mismatch fixes (live owner bug report)
# ---------------------------------------------------------------------------

def test_t14_amd_smi_list_bus_ids_reads_bdf():
    """T14: ``amd-smi list --json`` returns ``bdf`` (not ``bus_id``) —
    the tool's own BDF data is read, so two cards resolve to distinct
    BDFs (the pre-fix bug read ``bus_id`` → empty mapping → sysfs →
    collision → one card dropped)."""
    from collectors.gpu import _AMD_SMI_BIN_CANDIDATES, _amd_smi_list_bus_ids

    payload = json.dumps([
        {"gpu": 0, "bdf": "0000:2d:00.0"},
        {"gpu": 1, "bdf": "0000:43:00.0"},
    ])

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(payload)),
    ):
        mapping = _amd_smi_list_bus_ids()
    assert mapping == {0: "0000:2d:00.0", 1: "0000:43:00.0"}


def test_t14_amd_smi_list_bus_ids_bus_id_fallback():
    """T14: when ``bdf`` is absent (older amd-smi), ``bus_id`` is the
    fallback — the fix must not break the legacy field."""
    from collectors.gpu import _AMD_SMI_BIN_CANDIDATES, _amd_smi_list_bus_ids

    payload = json.dumps([
        {"gpu": 0, "bus_id": "0000:2d:00.0"},
        {"gpu": 1, "bus_id": "0000:43:00.0"},
    ])

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(payload)),
    ):
        mapping = _amd_smi_list_bus_ids()
    assert mapping == {0: "0000:2d:00.0", 1: "0000:43:00.0"}


def test_t14_amd_smi_product_names_gpu_data_wrapper():
    """T14: ``amd-smi static --asic --json`` wraps the list in
    ``gpu_data`` and nests the name under ``asic.market_name`` — both
    are unwrapped, so the real market name is read (the pre-fix bug
    required a bare list + a top-level field → fell back to "AMD
    GPU")."""
    from collectors.gpu import _amd_smi_product_names

    payload = json.dumps({"gpu_data": [
        {"gpu": 0, "asic": {"market_name": "AMD Radeon AI PRO R9700",
                            "vendor_id": "0x1002"}},
        {"gpu": 1, "asic": {"market_name": "AMD Radeon AI PRO R9700"}},
    ]})
    with patch("subprocess.run", return_value=_amd_smi_mock(payload)):
        names = _amd_smi_product_names("/usr/bin/amd-smi")
    assert names == {0: "AMD Radeon AI PRO R9700",
                    1: "AMD Radeon AI PRO R9700"}


def test_t14_amd_smi_product_names_bare_list_fallback():
    """T14: a bare list with top-level name fields (older amd-smi)
    still works — the wrapper is not required, and a string ``asic``
    field is still honoured."""
    from collectors.gpu import _amd_smi_product_names

    payload = json.dumps([
        {"gpu": 0, "market_name": "AMD Instinct MI300X"},
        {"gpu": 1, "asic": "gfx926"},
    ])
    with patch("subprocess.run", return_value=_amd_smi_mock(payload)):
        names = _amd_smi_product_names("/usr/bin/amd-smi")
    assert names == {0: "AMD Instinct MI300X", 1: "gfx926"}


def test_t14_amd_vram_gb_unit_aware():
    """T14: ``_amd_vram_gb`` respects the unit — GB as-is (already
    GiB), MB /1024, bare/absent/unknown unit /1024 (legacy, preserves
    older MB-reporting builds)."""
    from collectors.gpu import _amd_vram_gb

    # GB → as-is (already GiB).
    assert _amd_vram_gb({"value": 30.9, "unit": "GB"}) == 30.9
    # Case-insensitive GB.
    assert _amd_vram_gb({"value": 30.9, "unit": "gb"}) == 30.9
    # MB → /1024.
    assert _amd_vram_gb({"value": 283, "unit": "MB"}) == 283 / 1024
    # Bare scalar → /1024 (legacy, assume MB).
    assert _amd_vram_gb(283) == 283 / 1024
    # Absent unit → /1024 (legacy).
    assert _amd_vram_gb({"value": 283}) == 283 / 1024
    # Unknown unit → /1024 (legacy).
    assert _amd_vram_gb({"value": 283, "unit": "??"}) == 283 / 1024
    # "N/A" / None / malformed / bool → None.
    assert _amd_vram_gb({"value": "N/A", "unit": "GB"}) is None
    assert _amd_vram_gb(None) is None
    assert _amd_vram_gb({"value": None}) is None
    assert _amd_vram_gb(True) is None


def test_t14_amd_smi_entry_to_gpu_gfx_clk_and_unit_vram():
    """T14: the live ``amd-smi monitor --json`` shape — clock from
    ``gfx_clk`` (not ``gfx_clock``), vram in GB (not MB)."""
    from collectors.gpu import (_AMD_SMI_BIN_CANDIDATES,
                               _amd_smi_entry_to_gpu)

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    entry = {
        "gpu": 0,
        "gfx": {"value": 3, "unit": "%"},
        "gfx_clk": {"value": 51, "unit": "MHz"},
        "vram_used": {"value": 30.9, "unit": "GB"},
        "vram_total": {"value": 31.9, "unit": "GB"},
        "hotspot_temperature": {"value": 42, "unit": "C"},
        "power_usage": {"value": 22, "unit": "W"},
    }
    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(
            json.dumps([{"gpu": 0, "bdf": "0000:2d:00.0"}]))) ,
        patch("collectors.gpu._sysfs_pci_vendor_name", return_value="AMD"),
        patch("collectors.gpu._lspci_vendor_map", return_value={}),
    ):
        gpu = _amd_smi_entry_to_gpu(entry, 0)
    # Clock from gfx_clk.
    assert gpu["graphics_clock_mhz"] == 51.0
    # VRAM in GB → as-is (not /1024).
    assert gpu["memory_used_gb"] == 30.9
    assert gpu["memory_total_gb"] == 31.9
    # memory_pct from the two GB values.
    assert gpu["memory_pct"] == round(30.9 / 31.9 * 100, 1)
    # BDF from bdf.
    assert gpu["pci_bus_id"] == "0000:2d:00.0"


def test_t14_amd_smi_entry_to_gpu_gfx_clock_fallback():
    """T14: when ``gfx_clk`` is absent (older amd-smi), ``gfx_clock``
    is the fallback; MB vram is still /1024."""
    from collectors.gpu import (_AMD_SMI_BIN_CANDIDATES,
                               _amd_smi_entry_to_gpu)

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    entry = {
        "gpu": 0,
        "gfx": {"value": 3, "unit": "%"},
        "gfx_clock": {"value": 43, "unit": "MHz"},
        "vram_used": {"value": 283, "unit": "MB"},
        "vram_total": {"value": 196592, "unit": "MB"},
        "hotspot_temperature": {"value": 44, "unit": "C"},
        "power_usage": {"value": 17, "unit": "W"},
    }
    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", return_value=_amd_smi_mock(
            json.dumps([{"gpu": 0, "bdf": "0000:2d:00.0"}]))) ,
        patch("collectors.gpu._sysfs_pci_vendor_name", return_value="AMD"),
        patch("collectors.gpu._lspci_vendor_map", return_value={}),
    ):
        gpu = _amd_smi_entry_to_gpu(entry, 0)
    assert gpu["graphics_clock_mhz"] == 43.0
    # MB → /1024.
    assert gpu["memory_used_gb"] == round(283 / 1024, 1)
    assert gpu["memory_total_gb"] == round(196592 / 1024, 1)


def test_t14_two_amd_cards_distinct_bdf_survive_merge():
    """T14 end-to-end: two AMD cards whose BDFs come from ``bdf``
    (distinct) both survive the colliding-BDF guard and are renumbered
    dense; the name comes from ``asic.market_name`` and the clock from
    ``gfx_clk`` — the pre-fix bugs (missing 2nd card, "AMD GPU" name,
    "–" clock) are all gone."""
    from collectors.gpu import (_AMD_SMI_BIN_CANDIDATES, _gpu_amd_smi,
                               _merge_gpu_lists)

    list_payload = json.dumps([
        {"gpu": 0, "bdf": "0000:2d:00.0"},
        {"gpu": 1, "bdf": "0000:43:00.0"},
    ])
    static_payload = json.dumps({"gpu_data": [
        {"gpu": 0, "asic": {"market_name": "AMD Radeon AI PRO R9700"}},
        {"gpu": 1, "asic": {"market_name": "AMD Radeon AI PRO R9700"}},
    ]})
    monitor_payload = json.dumps([
        {"gpu": 0, "gfx": {"value": 3, "unit": "%"},
         "gfx_clk": {"value": 51, "unit": "MHz"},
         "vram_used": {"value": 30.9, "unit": "GB"},
         "vram_total": {"value": 31.9, "unit": "GB"},
         "hotspot_temperature": {"value": 42, "unit": "C"},
         "power_usage": {"value": 22, "unit": "W"}},
        {"gpu": 1, "gfx": {"value": 5, "unit": "%"},
         "gfx_clk": {"value": 49, "unit": "MHz"},
         "vram_used": {"value": 30.5, "unit": "GB"},
         "vram_total": {"value": 31.9, "unit": "GB"},
         "hotspot_temperature": {"value": 43, "unit": "C"},
         "power_usage": {"value": 21, "unit": "W"}},
    ])

    def fake_find_cli(candidates):
        if candidates == _AMD_SMI_BIN_CANDIDATES:
            return "/usr/bin/amd-smi"
        return None

    def fake_run(cmd, **kwargs):
        if "list" in cmd:
            return _amd_smi_mock(list_payload)
        if "static" in cmd:
            return _amd_smi_mock(static_payload)
        return _amd_smi_mock(monitor_payload)

    with (
        patch("collectors.gpu._find_cli_binary", side_effect=fake_find_cli),
        patch("subprocess.run", side_effect=fake_run),
        patch("collectors.gpu._sysfs_pci_vendor_name", return_value="AMD"),
        patch("collectors.gpu._lspci_vendor_map", return_value={}),
    ):
        amd = _gpu_amd_smi()

    # Both cards present (the pre-fix bug dropped the 2nd R9700).
    assert len(amd) == 2
    # Distinct BDFs from ``bdf`` (not the sysfs-collision fallback).
    bdfs = sorted(g.get("pci_bus_id") for g in amd)
    assert bdfs == ["0000:2d:00.0", "0000:43:00.0"]
    # Name from ``asic.market_name`` (not "AMD GPU").
    assert all(g["name"] == "AMD Radeon AI PRO R9700" for g in amd)
    # Clock from ``gfx_clk`` (not "–").
    assert sorted(g["graphics_clock_mhz"] for g in amd) == [49.0, 51.0]
    # VRAM in GB → as-is (not /1024).
    assert sorted(g["memory_used_gb"] for g in amd) == [30.5, 30.9]
    # Both survive the merge (no false collision), renumbered dense.
    merged = _merge_gpu_lists([], amd)
    assert [g["index"] for g in merged] == [0, 1]
    assert [g["vendor"] for g in merged] == ["amd", "amd"]


# ---------------------------------------------------------------------------
# W6 — active_requests: fleet concurrency gauge
# ---------------------------------------------------------------------------
# Behavioural tests exercise the real _collect_one / _fleet_llm_entry /
# _collect paths (collectors patched at the collectors.llm boundary).

def test_active_requests_emitted_per_backend():
    """W6: the four engine backends each produce active_requests (an
    int — requests_processing is round(x, 1), a concurrency count must
    be an int), gated on the concrete data["backend"]."""
    from app import LLMTarget, MetricsCollector

    for backend, fn in (("llama", "collect_llama_metrics"),
                       ("vllm", "collect_vllm_metrics"),
                       ("strata", "collect_strata_metrics"),
                       ("saber", "collect_saber_metrics")):
        collector = MetricsCollector(poll_interval=0.1, llm_targets=[
            LLMTarget("t", backend, "http://h:8080")])
        with patch(f"collectors.llm.{fn}",
                   return_value={"status": "up", "requests_processing": 2.0}):
            data = collector._collect_one(collector.llm_targets[0])
        assert data["backend"] == backend
        assert data["active_requests"] == 2
        assert isinstance(data["active_requests"], int)


def test_active_requests_vllm_and_strata_emit_zero_when_idle():
    """W6: vllm and strata emit 0 (the key IS PRESENT), not absent,
    when idle — absent means unknown, never "zero" (deliberately the
    inverse of W2's emit-only-when-false rule, which is right for a
    policy flag and wrong for a measurement)."""
    from app import LLMTarget, MetricsCollector

    for backend, fn in (("vllm", "collect_vllm_metrics"),
                       ("strata", "collect_strata_metrics")):
        collector = MetricsCollector(poll_interval=0.1, llm_targets=[
            LLMTarget("t", backend, "http://h:8080")])
        with patch(f"collectors.llm.{fn}",
                   return_value={"status": "up", "requests_processing": 0.0}):
            data = collector._collect_one(collector.llm_targets[0])
        assert "active_requests" in data
        assert data["active_requests"] == 0


def test_active_requests_litellm_never_carries():
    """W6 (load-bearing): the litellm proxy NEVER carries
    active_requests — its requests_processing is
    litellm_in_flight_requests, which counts ALL HTTP (health checks,
    model listing, the UI, this dashboard's own 1 Hz /metrics scrape)
    and must not feed a concurrency total. The existing
    requests_processing field is untouched."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("p", "litellm", "http://p:4000")])
    with patch("collectors.llm.collect_litellm_metrics",
               return_value={"status": "up", "requests_processing": 7.0}):
        data = collector._collect_one(collector.llm_targets[0])
    assert "active_requests" not in data
    assert data["requests_processing"] == 7.0


def test_active_requests_auto_path_reads_concrete_backend():
    """W6: on the auto path target.backend is the literal "auto"; the
    gate must read the CONCRETE data["backend"] — an auto-resolved
    strata engine carries active_requests (gating on target.backend
    would silently drop every auto-resolved engine from the total)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto",
                                 llm_targets=[LLMTarget("primary", "auto",
                                                       None)])
    with patch("collectors.llm.collect_vllm_metrics", return_value=None), \
         patch("collectors.llm.collect_litellm_metrics", return_value=None), \
         patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up", "requests_processing": 4.0}):
        data = collector._collect_one(collector.llm_targets[0])
    assert data["backend"] == "strata"
    assert data["active_requests"] == 4


def test_active_requests_unknown_backend_omitted():
    """W6: a backend not in _ACTIVE_GAUGE_BACKENDS (a future 6th
    backend) must not contribute an unverified meaning — the entry is
    a down placeholder without active_requests."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("x", "quantum", "http://x:8080")])
    data = collector._collect_one(collector.llm_targets[0])
    assert data["status"] == "down"
    assert "active_requests" not in data


def test_active_requests_down_placeholder_omitted():
    """W6: a down placeholder never carries active_requests (absent =
    unknown, never a false zero)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "strata", "http://s:8080")])
    with patch("collectors.llm.collect_strata_metrics", return_value=None):
        data = collector._collect_one(collector.llm_targets[0])
    assert data["status"] == "down"
    assert "active_requests" not in data


def test_fleet_llm_entry_carries_active_and_waiting():
    """W6: _fleet_llm_entry carries both new keys; 0 is carried as 0
    (a true zero, not unknown) and an absent source value comes out
    as a PRESENT key with None (never a fabricated 0)."""
    from app import _fleet_llm_entry

    e = _fleet_llm_entry({"name": "s", "status": "up", "backend": "strata",
                         "active_requests": 0, "requests_waiting": 2})
    assert e["active_requests"] == 0
    assert e["requests_waiting"] == 2
    e = _fleet_llm_entry({"name": "p", "status": "up", "backend": "litellm"})
    assert e["active_requests"] is None
    assert e["requests_waiting"] is None


def test_active_requests_cross_tier_consistency():
    """W6: systems[].metrics.llms[] values equal the top-level llms[]
    values for the same entry name — 0 carried as 0, absent carried as
    None (the projection's e.get() semantics)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "strata", "http://s:8080"),
        LLMTarget("p", "litellm", "http://p:4000")])
    with patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up", "requests_processing": 0.0}), \
         patch("collectors.llm.collect_litellm_metrics",
               return_value={"status": "up", "requests_processing": 7.0}):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector.llm_targets]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    top = {e["name"]: e for e in snapshot["llms"]}
    proj = {e["name"]: e
            for e in snapshot["systems"][0]["metrics"]["llms"]}
    # strata idle: 0 is carried as 0 in BOTH tiers.
    assert top["s"]["active_requests"] == 0
    assert proj["s"]["active_requests"] == 0
    # litellm: absent at top level, None in the projection.
    assert "active_requests" not in top["p"]
    assert proj["p"]["active_requests"] is None
    # Cross-tier consistency (absent == None via .get()).
    for name in ("s", "p"):
        assert top[name].get("active_requests") == proj[name]["active_requests"]
        assert (top[name].get("requests_waiting")
                == proj[name]["requests_waiting"])


def test_unknown_value_encoding_asymmetry_top_vs_projection():
    """W6b: the two payload surfaces encode unknown differently — the
    test that makes the api.md sentence true. For a single unknown
    entry, the keys the projection carries (active_requests,
    requests_waiting, and the projected rate key gen_tokens_per_s)
    are ABSENT from the top-level llms[] entry's key set but PRESENT
    with null in systems[].metrics.llms[] (the projection's e.get()
    always inserts the key); a true 0 is preserved as 0 on BOTH
    surfaces (never encoded as unknown)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("u", "strata", "http://u:8080"),
        LLMTarget("z", "strata", "http://z:8080")])
    with patch("collectors.llm.collect_strata_metrics",
               side_effect=[
                   {"status": "up"},  # unknown: no measurement keys
                   {"status": "up", "requests_processing": 0.0,
                    "requests_waiting": 0.0,
                    "gen_tokens_per_s": 0.0},  # a true zero
               ]):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector.llm_targets]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    top = {e["name"]: e for e in snapshot["llms"]}
    proj = {e["name"]: e
            for e in snapshot["systems"][0]["metrics"]["llms"]}
    keys = ("active_requests", "requests_waiting", "gen_tokens_per_s")
    # Unknown entry: absent at top level, present with null in the
    # projection.
    for k in keys:
        assert k not in top["u"], (
            f"W6b: unknown {k} must be ABSENT from the top-level "
            "entry (never a false zero)")
        assert k in proj["u"] and proj["u"][k] is None, (
            f"W6b: unknown {k} must be PRESENT with null in the "
            "projection (e.get() always inserts the key)")
    # Zero entry: 0 preserved as 0 on BOTH surfaces.
    for k in keys:
        assert top["z"][k] == 0, (
            f"W6b: a true 0 for {k} must be 0 at top level")
        assert proj["z"][k] == 0, (
            f"W6b: a true 0 for {k} must be 0 in the projection")


# ---------------------------------------------------------------------------
# W11 — max_sessions: a config-supplied concurrency ceiling
# ---------------------------------------------------------------------------

def test_max_sessions_saber_entry_sets_total_slots():
    """W11: `max_sessions: 8` on a saber entry -> the entry's
    total_slots == 8, riding the existing key (no new payload key).
    The tooltip data is present: both total_slots and
    requests_processing are set, so the template's
    `busyEl.title = `${m.requests_processing} of ${m.total_slots}
    slots busy`` fires for saber with no template change."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "saber", "http://s:8080", None, True, 8)])
    with patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up", "requests_processing": 3.0}):
        data = collector._collect_one(collector.llm_targets[0])
    assert data["backend"] == "saber"
    assert data["total_slots"] == 8
    # Tooltip data present: both halves of the tooltip are set.
    assert data["requests_processing"] == 3.0


def test_max_sessions_overrides_engine_reported_ceiling():
    """W11 (OVERRIDE DIRECTION): an engine that reports its own ceiling
    (strata's live.parallel -> total_slots: 4) PLUS max_sessions: 5 ->
    total_slots == 5. The config value is an override, not a fallback:
    the operator wrote a number deliberately."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "strata", "http://s:8080", "sk-123", True, 5)])
    with patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up", "total_slots": 4,
                            "requests_processing": 2.0}):
        data = collector._collect_one(collector.llm_targets[0])
    assert data["total_slots"] == 5, (
        "W11: max_sessions must OVERRIDE the engine-reported ceiling, "
        "not be a fallback behind it")


def test_max_sessions_absent_when_down_or_neither_source():
    """W11: never emitted on a `down` placeholder (a ceiling for a dead
    engine would be a lie), and absent when neither the engine nor the
    config supplies one — absent means unknown, per the standing rule."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "saber", "http://s:8080", None, True, 8)])
    with patch("collectors.llm.collect_saber_metrics", return_value=None):
        data = collector._collect_one(collector.llm_targets[0])
    assert data["status"] == "down"
    assert "total_slots" not in data

    collector2 = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "saber", "http://s:8080")])
    with patch("collectors.llm.collect_saber_metrics",
               return_value={"status": "up", "requests_processing": 1.0}):
        data2 = collector2._collect_one(collector2.llm_targets[0])
    assert data2["status"] == "up"
    assert "total_slots" not in data2


def test_max_sessions_validation(tmp_path):
    """W11: 0, -1, "8", 8.5 and True each fail(...) (hard error at
    startup); 8 is accepted; absent is accepted (None)."""
    from app import load_config, resolve_settings

    for bad in ("max_sessions: 0\n",
                "max_sessions: -1\n",
                'max_sessions: "8"\n',
                "max_sessions: 8.5\n",
                "max_sessions: true\n"):
        p = tmp_path / "bad.yaml"
        p.write_text("llms:\n"
                     "  - name: s\n"
                     "    backend: saber\n"
                     "    url: http://192.0.2.1:8080\n"
                     f"    {bad}")
        with pytest.raises(SystemExit):
            load_config(str(p))

    # 8 accepted -> rides the target
    p = tmp_path / "ok.yaml"
    p.write_text("llms:\n"
                 "  - name: s\n"
                 "    backend: saber\n"
                 "    url: http://192.0.2.1:8080\n"
                 "    max_sessions: 8\n")
    cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    assert settings["llm_targets"][0].max_sessions == 8

    # absent accepted -> None (no configured ceiling)
    p = tmp_path / "absent.yaml"
    p.write_text("llms:\n"
                 "  - name: s\n"
                 "    backend: saber\n"
                 "    url: http://192.0.2.1:8080\n")
    cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    assert settings["llm_targets"][0].max_sessions is None


def test_fleet_llm_entry_carries_total_slots():
    """W11: _fleet_llm_entry carries total_slots (the third measurement
    key in the slim projection), so a PEER system's saber card gets the
    max_sessions ceiling too. 8 is carried as 8; an absent source value
    comes out as a PRESENT key with None (never a fabricated 0)."""
    from app import _fleet_llm_entry

    e = _fleet_llm_entry({"name": "s", "status": "up", "backend": "saber",
                         "total_slots": 8, "requests_processing": 3.0})
    assert e["total_slots"] == 8
    e = _fleet_llm_entry({"name": "p", "status": "up", "backend": "litellm"})
    assert "total_slots" in e and e["total_slots"] is None


def test_total_slots_cross_tier_consistency():
    """W11: systems[].metrics.llms[] total_slots equals the top-level
    llms[] value for the same entry name — 8 carried as 8, absent
    carried as None (the projection's e.get() semantics)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "saber", "http://s:8080", None, True, 8),
        LLMTarget("u", "saber", "http://u:8080")])
    with patch("collectors.llm.collect_saber_metrics",
               side_effect=[
                   {"status": "up", "requests_processing": 3.0},
                   {"status": "up", "requests_processing": 1.0},
               ]):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector.llm_targets]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    top = {e["name"]: e for e in snapshot["llms"]}
    proj = {e["name"]: e
            for e in snapshot["systems"][0]["metrics"]["llms"]}
    # Configured ceiling: 8 in BOTH tiers.
    assert top["s"]["total_slots"] == 8
    assert proj["s"]["total_slots"] == 8
    # No ceiling from either source: absent at top level, None in the
    # projection.
    assert "total_slots" not in top["u"]
    assert proj["u"]["total_slots"] is None
    # Cross-tier consistency (absent == None via .get()).
    for name in ("s", "u"):
        assert top[name].get("total_slots") == proj[name]["total_slots"]


def test_health_config_warnings_absent_with_max_sessions(monkeypatch,
                                                          tmp_path):
    """W11: a clean config that sets a valid max_sessions ->
    config_warnings ABSENT from /health (the key is a known per-entry
    key, not an unknown-key warning)."""
    import app as app_mod
    from app import MetricsCollector

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    monkeypatch.setattr(app_mod, "collector", collector)

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: saber-1\n"
        "    backend: saber\n"
        "    url: http://192.0.2.1:8080\n"
        "    max_sessions: 8\n"
    )
    app_mod.load_config(str(p))

    resp = app_mod.app.test_client().get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "config_warnings" not in body


# ---------------------------------------------------------------------------
# W6 — STRUCTURAL guards (templates/index.html)
# ---------------------------------------------------------------------------
# STRUCTURAL, not behavioural: this repo has no JS test harness and CI
# is Python-only, so these textually assert the W6 shapes (gap-fill,
# column alignment, the mislabel fix). They catch a regression that
# removes/misplaces the shape; they do not execute the JS.

def test_structural_gaptick_fills_active_and_waiting():
    """W6 (STRUCTURAL): gapTick must push null into BOTH new history
    arrays (a buffer created by freshHist() but not gap-filled would
    permanently drift out of tail alignment and draw a
    plausible-but-wrong series — invisible to CI), and freshHist must
    define both."""
    html = _read_index_html()
    m = re.search(r"function gapTick\(h\) \{(.*?)\n\}", html, re.S)
    assert m, "gapTick not found"
    assert "h.active.push(null)" in m.group(1), (
        "W6: gapTick must gap-fill h.active")
    assert "h.waiting.push(null)" in m.group(1), (
        "W6: gapTick must gap-fill h.waiting")
    m = re.search(r"function freshHist\(\) \{(.*?)\n\}", html, re.S)
    assert m, "freshHist not found"
    assert "active: []" in m.group(1), "W6: freshHist must define active"
    assert "waiting: []" in m.group(1), "W6: freshHist must define waiting"


def test_structural_fleet_strip_column_counts_match():
    """W6 (STRUCTURAL): the strip header cell count, the row cell
    count and the .fleet-row grid track count must all agree (catches
    a column off-by-one). The 6th cell (Active) is
    DOM-constructed and appended, so it is counted from its
    construction (exactly one cell, no nested span)."""
    html = _read_index_html()
    m = re.search(r"\.fleet-row \{[^}]*?grid-template-columns:\s*([^;]+);",
                 html)
    assert m, ".fleet-row grid-template-columns not found"
    tracks = len(m.group(1).split())
    m = re.search(r"head\.innerHTML = (.*?)strip\.appendChild\(head\);",
                 html, re.S)
    assert m, "head.innerHTML not found"
    head = m.group(1)
    head_cells = (head.count('class="fleet-val"')
                  + head.count("<span>System</span>"))
    m = re.search(r"row\.innerHTML =\n(.*?)\n\s*row\.appendChild\(activeCell\);",
                 html, re.S)
    assert m, "row.innerHTML not found"
    row = m.group(1)
    row_cells = (row.count('class="fleet-name"')
                 + row.count('class="fleet-val"'))
    assert "row.appendChild(activeCell)" in html, (
        "W6: the Active cell must be appended to the row")
    m = re.search(
        r"const activeCell = document\.createElement\('span'\);(.*?)"
        r"\n\s*row\.innerHTML =", html, re.S)
    assert m, "activeCell construction not found"
    active = m.group(1)
    assert "activeCell.className = 'fleet-val'" in active
    assert "createElement('span')" not in active, (
        "W6: the Active cell must be a single cell (no nested span)")
    assert "<span" not in active
    row_cells += 1  # the activeCell
    assert tracks == head_cells == row_cells, (
        f"W6 column off-by-one: {tracks} tracks, {head_cells} header "
        f"cells, {row_cells} row cells")


def test_structural_litellm_busy_label_dynamic():
    """W6b (STRUCTURAL): the busy-gauge label must name the value it
    sits on — per-branch label↔value pairing. The llama branch pairs
    'Requests (active / deferred)' with requests_deferred (its second
    number is deferred — slots refused for insufficient context, not
    queued); the vllm/strata/saber branches pair 'Requests (active /
    waiting)' with requests_waiting; the fallback (litellm) branch
    sets 'HTTP requests in flight'. W6b: this replaces the W6 count
    assertion (a count of identical strings pinned the llama
    mislabel); per-branch pairing cannot re-pin a mislabel. CI cannot
    execute the template, so this greps the branch bodies."""
    html = _read_index_html()
    assert "requests_processing ?? 0} in flight" not in html, (
        "W6: no 'in flight' may remain attached to requests_processing")
    assert 'class="gauge-label llm-busy-label"' in html, (
        "W6: the busy-gauge label must have its own class")
    # The per-backend busy-gauge branch chain (scoped: the file has
    # other `if (backend === 'llama')` blocks, e.g. peak ctx).
    m = re.search(
        r"(if \(backend === 'llama'\) \{.*?\n    \}\n\n"
        r"    // W6: saturation tooltip)", html, re.S)
    assert m, "W6b: the per-backend busy-gauge branch chain not found"
    chain = m.group(1)
    branches = {}
    for bm in re.finditer(
            r"backend === '(\w+)'\) \{(.*?)(?=\} else if \(backend === "
            r"|\} else \{)", chain, re.S):
        branches[bm.group(1)] = bm.group(2)
    assert set(branches) == {"llama", "vllm", "strata", "saber"}, (
        "W6b: the four named busy-gauge branches must be present")
    # llama: the label names the value — deferred, not waiting.
    assert "requests_deferred" in branches["llama"], (
        "W6b: the llama busy value must be requests_processing/"
        "requests_deferred")
    assert ("textContent = 'Requests (active / deferred)'"
            in branches["llama"]), (
        "W6b: the llama branch label must be 'Requests (active / "
        "deferred)' (its second number is deferred, not queued)")
    # vllm / strata / saber: the label names the value — waiting.
    for name in ("vllm", "strata", "saber"):
        assert "requests_waiting" in branches[name], (
            f"W6b: the {name} busy value must be "
            "requests_processing/requests_waiting")
        assert ("textContent = 'Requests (active / waiting)'"
                in branches[name]), (
            f"W6b: the {name} branch label must be 'Requests (active / "
            "waiting')")
    # litellm (the fallback branch): its own label, set dynamically.
    m2 = re.search(r"\} else \{(.*)$", chain, re.S)
    assert m2, "W6b: the fallback (litellm) busy branch not found"
    assert ("textContent = 'HTTP requests in flight'" in m2.group(1)), (
        "W6: the litellm label must be set dynamically")
    for name, body in branches.items():
        assert "textContent = 'HTTP requests in flight'" not in body, (
            f"W6b: 'HTTP requests in flight' belongs to the fallback "
            f"(litellm) branch, not {name}")


# ---------------------------------------------------------------------------
# W5: unknown llms: per-entry keys are loud (log.error + /health
# config_warnings) but not fatal
# ---------------------------------------------------------------------------

def test_unknown_llm_key_not_fatal_warns_and_loads(tmp_path, caplog):
    """W5: an unknown per-entry key is ignored (the entry still loads
    with defaults — not fatal) but is logged at error and collected.
    """
    import logging

    import app as app_mod
    from app import load_config, resolve_settings

    app_mod._LLM_CONFIG_WARNINGS.clear()
    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: proxy\n"
        "    backend: litellm\n"
        "    url: http://127.0.0.1:4000\n"
        "    bogus_key: true\n"
    )
    with caplog.at_level(logging.ERROR, logger="app"):
        cfg = load_config(str(p))  # not fatal
    settings = resolve_settings(_ns(), cfg)
    target = settings["llm_targets"][0]
    assert target.name == "proxy"
    # the entry loaded with defaults (the unknown key was ignored)
    assert target.count_in_fleet_total is True
    # the warning was collected ... (key name only, never a token value)
    warnings = [w for w in app_mod._LLM_CONFIG_WARNINGS
               if "bogus_key" in w]
    assert len(warnings) == 1
    assert "valid keys:" in warnings[0]
    # ... and logged at error (not warning)
    errors = [r for r in caplog.records
             if r.levelno == logging.ERROR
             and "bogus_key" in r.getMessage()]
    assert len(errors) == 1


def test_count_in_fleet_typo_double_count_pinned(tmp_path, caplog):
    """W5: the hazard, pinned — a typo'd `count_in_fleet: false` is
    ignored, so the target keeps the default and IS counted in the fleet
    total (the ~2x double-count), and the warning names the bad key and
    suggests the real one."""
    import logging

    import app as app_mod
    from app import load_config, resolve_settings

    app_mod._LLM_CONFIG_WARNINGS.clear()
    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: proxy\n"
        "    backend: litellm\n"
        "    url: http://127.0.0.1:4000\n"
        "    count_in_fleet: false\n"
    )
    with caplog.at_level(logging.ERROR, logger="app"):
        cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    target = settings["llm_targets"][0]
    # the double-counting outcome, pinned: the typo is ignored, so the
    # target keeps its default and is counted in the fleet total.
    assert target.count_in_fleet_total is True
    warnings = [w for w in app_mod._LLM_CONFIG_WARNINGS
               if "count_in_fleet" in w]
    assert len(warnings) == 1
    w = warnings[0]
    assert "'count_in_fleet'" in w  # names the bad key
    assert "did you mean 'count_in_fleet_total'?" in w  # suggests the real key
    errors = [r for r in caplog.records
             if r.levelno == logging.ERROR
             and "'count_in_fleet'" in r.getMessage()]
    assert len(errors) == 1


def test_annotation_keys_no_warning(tmp_path, caplog):
    """W5: the annotation allowlist (comment, _comment, note, _note,
    owner — case-sensitive) produces no warning and no log.error."""
    import logging

    import app as app_mod
    from app import load_config, resolve_settings

    app_mod._LLM_CONFIG_WARNINGS.clear()
    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: proxy\n"
        "    backend: litellm\n"
        "    url: http://127.0.0.1:4000\n"
        "    comment: mine\n"
        "    _comment: also mine\n"
        "    note: see docs\n"
        "    _note: also see docs\n"
        "    owner: joshua\n"
    )
    with caplog.at_level(logging.ERROR, logger="app"):
        cfg = load_config(str(p))
    settings = resolve_settings(_ns(), cfg)
    assert settings["llm_targets"][0].name == "proxy"
    assert app_mod._LLM_CONFIG_WARNINGS == []
    errors = [r for r in caplog.records
             if r.levelno == logging.ERROR
             and "unknown key" in r.getMessage()]
    assert errors == []


def test_health_config_warnings_absent_when_clean(monkeypatch):
    """W5: a clean config -> config_warnings ABSENT from /health (not an
    always-present empty list — the absence is the contract, so an
    accidental always-present empty list is caught as a contract
    change)."""
    import app as app_mod
    from app import MetricsCollector

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    monkeypatch.setattr(app_mod, "collector", collector)

    resp = app_mod.app.test_client().get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "config_warnings" not in body


def test_health_config_warnings_present_status_still_ok(monkeypatch,
                                                      tmp_path):
    """W5: a typo'd config -> config_warnings present in /health, but
    status stays "ok" when scrapes are healthy (a typo is not a scrape
    failure — it must not flip status to "degraded")."""
    import app as app_mod
    from app import MetricsCollector

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    monkeypatch.setattr(app_mod, "collector", collector)

    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: proxy\n"
        "    backend: litellm\n"
        "    url: http://127.0.0.1:4000\n"
        "    count_in_fleet: false\n"
    )
    app_mod.load_config(str(p))

    resp = app_mod.app.test_client().get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert any("count_in_fleet" in w for w in body["config_warnings"])
    assert body["status"] == "ok"


def test_suggestion_helper_close_and_unrelated():
    """W5: the 'did you mean' helper suggests count_in_fleet_total for a
    1-edit typo and nothing for an unrelated key."""
    from app import _llm_key_suggestion

    assert _llm_key_suggestion("count_in_fleet_totalt") == \
        "count_in_fleet_total"
    assert _llm_key_suggestion("zzz") is None


def test_llm_entry_keys_drift_guard():
    """W5 (DRIFT GUARD): _LLM_ENTRY_KEYS must equal the set of keys
    _validate_llms actually reads via entry.get("..."). Fails if someone
    adds entry.get("xyz") without extending the constant (or vice
    versa)."""
    import ast
    import inspect

    import app as app_mod

    tree = ast.parse(inspect.getsource(app_mod._validate_llms))
    read_keys = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "entry"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            read_keys.add(node.args[0].value)
    assert read_keys == app_mod._LLM_ENTRY_KEYS, (
        f"W5 drift: _validate_llms reads {sorted(read_keys)} but "
        f"_LLM_ENTRY_KEYS is {sorted(app_mod._LLM_ENTRY_KEYS)}")


def test_token_backends_drift_guard():
    """W24 (DRIFT GUARD): the `token:` warning must stay derived from the
    `_collect_one` dispatch, and this pin is what notices when that
    dispatch moves. If a token is ever wired through another collector
    (vLLM bearer support is an OPEN owner decision, deliberately not
    implemented in W24), that backend joins this set on its own.

    When it fires: update this pin, `documentation/configuration.md` and
    the warning's wording. Do NOT edit `_token_backends` to make the test
    green — a hardcoded pair there is exactly the drift that let `token:`
    be accepted, ignored and unmentioned on a vLLM entry."""
    import inspect

    import app as app_mod

    assert app_mod._token_backends() == frozenset({"litellm", "strata"}), (
        "W24 drift: _collect_one hands target.token to "
        f"{sorted(app_mod._token_backends())}")
    # The set is DERIVED, not restated: the warning reads the dispatch, so
    # a hardcoded list cannot quietly replace the enumeration. (Pinned on
    # the qualified reference, which appears only in the parse call.)
    assert ("MetricsCollector._collect_one"
            in inspect.getsource(app_mod._token_backends)), (
        "W24: _token_backends must read the _collect_one dispatch")
    assert "_token_backends()" in inspect.getsource(app_mod._validate_llms), (
        "W24: _validate_llms must consult the derived set, not a "
        "hardcoded backend pair")


# ---------------------------------------------------------------------------
# W9 — engine-total summary tile (templates/index.html)
# ---------------------------------------------------------------------------
# STRUCTURAL, not behavioural: this repo has no JS test harness and CI
# is Python-only, so these textually assert the W9 shapes (the summary
# tile's placement, the Queued/Deferred label<->value pairing, the
# engineTotals filters and null-gap path, the Deferred hidden-by-
# default). They catch a regression that removes/misplaces the shape;
# they do not execute the JS. (A throwaway local node check extracts
# engineTotals and runs the 7 spec cases behaviourally; it is not part
# of CI.)

def _div_close_after(text: str, open_tag_idx: int) -> int:
    """Index of the ``</div>`` that closes the ``<div>`` whose opening
    tag starts at ``open_tag_idx`` (relative to *text*), counting nested
    ``<div>``/``</div>`` depth. Only a real div tag (``<div`` followed
    by whitespace or ``>``) counts, so ``<divider`` never does."""
    i = text.index('>', open_tag_idx) + 1
    depth = 1
    for m in re.finditer(r'<div[\s>]|</div>', text[i:]):
        if m.group(0).startswith('</div'):
            depth -= 1
            if depth == 0:
                return i + m.start()
        else:
            depth += 1
    raise AssertionError("no matching </div>")


def _gauge_block_containing(block: str, label: str) -> str:
    """The ``.gauge`` block (opening tag through its matching ``</div>``)
    that contains *label*, within *block*."""
    idx = block.index(label)
    open_idx = block.rindex('<div class="gauge"', 0, idx)
    close_idx = _div_close_after(block, open_idx)
    return block[open_idx:close_idx + len('</div>')]


def test_w9_summary_is_sibling_before_cards_container():
    """W9 (STRUCTURAL): #llm-summary is a sibling IMMEDIATELY BEFORE
    #llm-cards-container, not a descendant (inside the grid it would
    render as one more equal-size tile among the engines). Asserted via
    div nesting: the summary's closing </div> precedes the container's
    opening tag, and the summary opens before the container."""
    html = _read_index_html()
    s_open = html.index('<div class="card" id="llm-summary"')
    c_open = html.index(
        '<div class="gpu-section" id="llm-cards-container"')
    assert s_open < c_open, (
        "W9: the summary must open before the cards container")
    s_close = _div_close_after(html, s_open)
    assert s_close < c_open, (
        "W9: the summary's closing </div> must precede the container's "
        "opening tag (a sibling before, not a descendant)")


def test_w9_queued_deferred_label_value_pairing():
    """W9 (STRUCTURAL): label<->value pairing, per element — NEVER a
    count of identical strings (that pattern pinned the W6 llama
    mislabel). The 'Queued' label sits in the same .gauge as
    #llm-summary-queued, which renderLlmSummary sets from totals.queued,
    which engineTotals derives from requests_waiting. The 'Deferred'
    label sits in the same .gauge as #llm-summary-deferred, set from
    totals.deferred, derived from requests_deferred. Two tiles, two
    keys, two labels — never summed into one number."""
    html = _read_index_html()
    pairs = [
        ("Queued", "llm-summary-queued", "queued", "requests_waiting"),
        ("Deferred", "llm-summary-deferred", "deferred",
         "requests_deferred"),
    ]
    s_open = html.index('<div class="card" id="llm-summary"')
    s_block = html[s_open:_div_close_after(html, s_open)]
    et = re.search(r"function engineTotals\(entries\) \{(.*?)\n\}",
                  html, re.S)
    assert et, "engineTotals not found"
    rs = re.search(r"function renderLlmSummary\(sys, entries\) \{(.*?)\n\}",
                  html, re.S)
    assert rs, "renderLlmSummary not found"
    for label, value_id, field, key in pairs:
        # (a) markup: the label and the value id are co-located in one
        # .gauge (the label sits with its value element).
        gauge = _gauge_block_containing(s_block, label)
        assert f'id="{value_id}"' in gauge, (
            f"W9: the {label!r} label must sit in the same .gauge as "
            f"#{value_id}")
        # (b) engineTotals: the field is derived from the source key.
        assert f"{field}: sum('{key}')" in et.group(1), (
            f"W9: engineTotals {field!r} must be derived from {key!r}")
        # (c) renderLlmSummary: the value element is set from
        # totals.<field> (the label<->value pairing, end to end).
        assert (f"getElementById('{value_id}').textContent =\n"
                f"    totals.{field} != null ? totals.{field}"
                in rs.group(1)), (
            f"W9: #{value_id} must be set from totals.{field}")


def test_w9_engine_totals_filters_and_null_gap():
    """W9 (STRUCTURAL): engineTotals must filter on
    count_in_fleet_total !== false AND on up/stale status, and its
    no-contributors path must return null (a null gap, never a false
    zero — a genuine all-zero set is 0). Grep the body (CI cannot
    execute the template)."""
    html = _read_index_html()
    m = re.search(r"function engineTotals\(entries\) \{(.*?)\n\}",
                 html, re.S)
    assert m, "engineTotals not found"
    body = m.group(1)
    assert "e.count_in_fleet_total !== false" in body, (
        "W9: engineTotals must filter on count_in_fleet_total "
        "!== false")
    assert "e.status === 'up' || e.status === 'stale'" in body, (
        "W9: engineTotals must filter on up/stale status")
    assert "entries.length - counted.length" in body, (
        "W9: excludedCount must be the entries the flag filter "
        "excludes")
    assert ("vals.length ? vals.reduce((a, b) => a + b, 0) : null"
            in body), (
        "W9: an all-null key must yield null (never a false zero)")


def test_w9_deferred_tile_starts_hidden():
    """W9 (STRUCTURAL): the Deferred tile starts display:none
    (hidden-unless-applicable, mirror .llm-spec-gauge) — revealed only
    when an engine reports requests_deferred."""
    html = _read_index_html()
    assert ('id="llm-summary-deferred-gauge" style="display:none;"'
            in html), (
        "W9: the Deferred tile must start display:none")
    m = re.search(r"function renderLlmSummary\(sys, entries\) \{(.*?)\n\}",
                 html, re.S)
    assert m, "renderLlmSummary not found"
    assert ("llm-summary-deferred-gauge').style.display =\n"
            "    totals.deferred != null ? '' : 'none'" in m.group(1)), (
        "W9: the Deferred tile must be revealed only when "
        "totals.deferred != null")


def test_w9_payload_carries_all_summary_tile_keys_mixed_engines():
    """W9 (behavioural): the snapshot payload already carries everything
    the engine-total summary tile needs for a mixed engine set — no
    hidden Python dependency. A strata + vllm + llama + litellm
    ``llms[]`` fixture: the engine entries carry ``active_requests``
    (strata/vllm also ``requests_waiting``; all three also the rate
    keys), the llama entry carries ``requests_deferred`` (and NOT
    ``requests_waiting``), and the litellm proxy carries NEITHER
    ``active_requests`` NOR ``requests_waiting`` NOR
    ``requests_deferred`` (its ``requests_processing`` is
    ``litellm_in_flight_requests`` — all HTTP, not running
    generations)."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("s", "strata", "http://s:8080"),
        LLMTarget("v", "vllm", "http://v:8080"),
        LLMTarget("l", "llama", "http://l:8080"),
        LLMTarget("p", "litellm", "http://p:4000")])
    with patch("collectors.llm.collect_strata_metrics",
               return_value={"status": "up",
                            "requests_processing": 2.0,
                            "requests_waiting": 3.0,
                            "gen_tokens_per_s": 10.0,
                            "prompt_tokens_per_s": 20.0}), \
         patch("collectors.llm.collect_vllm_metrics",
               return_value={"status": "up",
                            "requests_processing": 4.0,
                            "requests_waiting": 5.0,
                            "gen_tokens_per_s": 30.0,
                            "prompt_tokens_per_s": 40.0}), \
         patch("collectors.llm.collect_llama_metrics",
               return_value={"status": "up",
                            "requests_processing": 6.0,
                            "requests_deferred": 7.0,
                            "gen_tokens_per_s": 50.0,
                            "prompt_tokens_per_s": 60.0}), \
         patch("collectors.llm.collect_litellm_metrics",
               return_value={"status": "up",
                            "requests_processing": 8.0}):
        collector._llm_latest = [
            collector._collect_one(t) for t in collector.llm_targets]
    with patch("collectors.gpu.collect_gpu_metrics", return_value=[]), \
         patch("app.collect_swap_metrics", return_value=None), \
         patch("app.collect_host_health_metrics",
               return_value={"psi_mem_avg10": None, "d_state_procs": 0}):
        snapshot = collector._collect()
    top = {e["name"]: e for e in snapshot["llms"]}
    # strata: active_requests + requests_waiting + the rate keys.
    assert top["s"]["active_requests"] == 2
    assert top["s"]["requests_waiting"] == 3
    assert top["s"]["gen_tokens_per_s"] == 10.0
    assert top["s"]["prompt_tokens_per_s"] == 20.0
    # vllm: active_requests + requests_waiting + the rate keys.
    assert top["v"]["active_requests"] == 4
    assert top["v"]["requests_waiting"] == 5
    assert top["v"]["gen_tokens_per_s"] == 30.0
    assert top["v"]["prompt_tokens_per_s"] == 40.0
    # llama: active_requests + requests_deferred + the rate keys, and
    # NOT requests_waiting (llama defers, it does not queue).
    assert top["l"]["active_requests"] == 6
    assert top["l"]["requests_deferred"] == 7
    assert top["l"]["gen_tokens_per_s"] == 50.0
    assert top["l"]["prompt_tokens_per_s"] == 60.0
    assert "requests_waiting" not in top["l"]
    # litellm: NEITHER active_requests NOR requests_waiting NOR
    # requests_deferred (its requests_processing is in-flight HTTP, not
    # running generations — it must never feed a concurrency total).
    assert "active_requests" not in top["p"]
    assert "requests_waiting" not in top["p"]
    assert "requests_deferred" not in top["p"]


# ---------------------------------------------------------------------------
# W10 — partial-total structural guards (templates/index.html)
# ---------------------------------------------------------------------------
# STRUCTURAL, not behavioural: this repo has no JS test harness and CI
# is Python-only, so these textually assert the W10 shapes (the
# reportingStatus filter order, the summary suffix pairing, the strip
# cell tooltips). They catch a regression that removes/misplaces the
# shape; they do not execute the JS. (A throwaway local node check
# extracts reportingStatus and runs the spec cases behaviourally; it
# is not part of CI.)

def test_w10_reporting_status_flag_filter_precedes_missing():
    """W10 (STRUCTURAL): reportingStatus must filter on
    count_in_fleet_total !== false BEFORE computing missing, and
    missing must be derived from the flag-filtered set (counted),
    not the raw entries — a flagged target is intentionally
    excluded, so it must appear in neither the denominator
    (shouldCount) nor missing. reportingStatus, engineTotals and
    fleetSum share one filter semantics and must stay in
    agreement."""
    html = _read_index_html()
    m = re.search(r"function reportingStatus\(entries\) \{(.*?)\n\}",
                 html, re.S)
    assert m, "reportingStatus not found"
    body = m.group(1)
    flag_idx = body.index("e.count_in_fleet_total !== false")
    miss_lines = [ln for ln in body.splitlines()
                 if ln.strip().startswith("missing:")]
    assert len(miss_lines) == 1, "W10: exactly one missing derivation"
    miss_line = miss_lines[0]
    assert "counted" in miss_line, (
        "W10: missing must be derived from the flag-filtered set "
        "(counted), not the raw entries")
    assert flag_idx < body.index(miss_line), (
        "W10: the flag filter must precede the missing computation")
    # denominator and contributing pairings.
    assert "shouldCount: counted.length" in body, (
        "W10: shouldCount must be the flag-filtered count")
    assert "contributing: live.length" in body, (
        "W10: contributing must be the live count")
    live_lines = [ln for ln in body.splitlines() if "const live" in ln]
    assert live_lines, "W10: the live filter must exist"
    assert "counted" in live_lines[0] and \
        "e.status === 'up' || e.status === 'stale'" in live_lines[0], (
        "W10: live must be the up/stale filter over counted")


def test_w10_summary_reporting_suffix_pairing():
    """W10 (STRUCTURAL): the summary header's reporting suffix —
    label<->derivation pairing, per element (NEVER a count of
    identical strings). The #llm-summary-reporting span is a
    sibling in the h2 (after the exclusion badge), starts hidden,
    and renderLlmSummary sets its text from a contributing count
    over shouldCount and its tooltip from the silent engines —
    shown only when that list is non-empty.

    W24 UPDATED the three body assertions below DELIBERATELY (not as
    collateral): the suffix is now written from ONE condition over the
    merged status + per-key name list, so the literal
    `${rep.contributing} of ${rep.shouldCount}` and the inline
    `not reporting: ${rep.missing…}` tooltip are gone. The numerator is
    the per-key contributor count when an up engine carries no prompt
    rate, and the tooltip is the shared partialTotalTitle the fleet strip
    already uses (one disclosure shape, not two). The W10 pairing itself
    is unchanged — a contributing count over shouldCount, a tooltip that
    names the silent engines, hidden when everything reports.

    W25 UPDATED two of them DELIBERATELY, again not as collateral: item 4
    moved the per-key half OFF the header and onto each summed tile, so
    the suffix is once again purely the STATUS disclosure —
    `partialTotalTitle(rep.missing)` over `if (rep.missing.length > 0)`.
    The W24 shape made a prompt-specific claim read as a statement about
    all five totals (3 live engines, 3 reporting `gen`, 2 reporting
    `prompt` → the header said `· 2 of 3 reporting` beside a COMPLETE Gen
    sum). The per-key half is now pinned by
    test_w25_per_key_disclosure_covers_every_summed_key."""
    html = _read_index_html()
    s_open = html.index('<div class="card" id="llm-summary"')
    s_block = html[s_open:_div_close_after(html, s_open)]
    h2 = re.search(r"<h2>All engines — .*?</h2>", s_block, re.S).group(0)
    ex_idx = h2.index('id="llm-summary-excluded"')
    rp_idx = h2.index('id="llm-summary-reporting"')
    assert rp_idx > ex_idx, (
        "W10: the reporting suffix must be a sibling after the "
        "exclusion badge in the h2")
    assert 'id="llm-summary-reporting" style="display:none' in h2, (
        "W10: the reporting suffix must start hidden")
    m = re.search(r"function renderLlmSummary\(sys, entries\) \{(.*?)\n\}",
                 html, re.S)
    assert m, "renderLlmSummary not found"
    body = m.group(1)
    assert "reportingStatus(entries)" in body, (
        "W10: the suffix must be derived from reportingStatus")
    assert "getElementById('llm-summary-reporting')" in body, (
        "W10: the suffix element must be looked up by id")
    # W24: the 'N of M reporting' text is set from a contributing count
    # over shouldCount — the denominator is still the counted-engine
    # total, the numerator may now be the per-key contributor count.
    assert "` of ${rep.shouldCount} reporting`" in body, (
        "W10: the 'N of M reporting' text must be set over shouldCount")
    assert "rep.contributing" in body, (
        "W10: the live-engine count must still drive the suffix")
    # W25 (item 4): the header answers ONE question — which counted
    # engines are silent by STATUS. The per-key gaps live on the tiles.
    assert "suffix.title = partialTotalTitle(rep.missing);" in body, (
        "W10: the suffix tooltip must name the status-silent engines")
    # shown only when the silent list is non-empty.
    assert "if (rep.missing.length > 0)" in body, (
        "W10: the suffix must be hidden when everything reports")


def test_w24_engine_totals_counts_contributors_per_summed_key():
    """W24 (F2, STRUCTURAL): engineTotals must count the contributors of
    EACH summed key, not only the number of live engines — `contributing`
    counts engines, and an engine that is up/stale can carry nothing for
    a key (an idle vLLM, or one whose build lacks
    prompt_tokens_cached_total, has no prompt_tokens_per_s). RED when the
    per-key count is removed (M3)."""
    html = _read_index_html()
    m = re.search(r"function engineTotals\(entries\) \{(.*?)\n\}",
                 html, re.S)
    assert m, "engineTotals not found"
    body = m.group(1)
    assert "contributors: {" in body, (
        "W24: engineTotals must report a per-key contributor count")
    for field, key in (("gen", "gen_tokens_per_s"),
                       ("prompt", "prompt_tokens_per_s"),
                       ("active", "active_requests"),
                       ("queued", "requests_waiting"),
                       ("deferred", "requests_deferred")):
        assert f"{field}: contributors('{key}')" in body, (
            f"W24: contributors.{field} must be counted over {key!r}")
    # Counted over the SAME filtered set as the totals (counted +
    # up/stale), so an excluded or down engine is neither a contributor
    # nor a gap.
    assert "live.filter(e => e[key] != null).length" in body, (
        "W24: the per-key count must use the same live filter as sum()")


def test_w25_per_key_disclosure_covers_every_summed_key():
    """W25 (F3, STRUCTURAL; replaces
    test_w24_summary_suffix_reached_from_per_key_comparison): the
    disclosure W24 wired for `prompt` must be wired for EVERY summed key,
    and scoped per tile. RED when only `prompt` is wired again (M5) — four
    of the five table rows disappear.

    Why the other four mattered: `active_requests` is omitted for litellm
    by design, `requests_waiting` for llama and `requests_deferred` for
    everything but llama, so a litellm + vLLM fleet's **Active** total was
    a one-engine sum with no badge and no suffix. And the W24 header
    suffix made a prompt-specific numerator read as a claim about all five
    totals: 3 live engines, 3 reporting `gen`, 2 reporting `prompt` ->
    `· 2 of 3 reporting` beside a COMPLETE Gen sum.

    The W24 docstring's case "(f)" claimed a PEER system "always" looked
    zero-contributor because "the fleet projection carries no prompt rate".
    FALSE, and retired with the rest of the merged-suffix shape:
    `_PEER_PROJECTION_KEYS` (`collectors/llm.py`) includes `llms` and
    `collect_upstream_metrics` forwards it whole, so a peer's entries DO
    carry `prompt_tokens_per_s`. The projection that lacks it is the
    LOCAL system's `systems[].metrics.llms[]`, built by
    `_fleet_llm_entry` (app.py), which renderLlmSummary never sees — it
    reads the top-level payload through detailMetrics().

    Executed locally in node (not part of CI, same harness shape as the
    W9/W10 throwaway checks): strata-up + vllm-up-without-a-prompt-rate
    puts `partial Prompt tokens/s total — 1 of 2 reporting engines
    contribute; 1 does not: vllm` on the Prompt tile and nothing on Gen;
    a litellm + vLLM fleet says the same on the Active tile; one DOWN
    engine still renders the W10 ` · 1 of 2 reporting` header; a key with
    zero contributors keeps `–` and no tooltip."""
    html = _read_index_html()
    et = re.search(r"function engineTotals\(entries\) \{(.*?)\n\}",
                   html, re.S)
    assert et, "engineTotals not found"
    totals_body = et.group(1)
    m = re.search(r"function renderLlmSummary\(sys, entries\) \{(.*?)\n\}",
                  html, re.S)
    assert m, "renderLlmSummary not found"
    body = _js_code(m.group(1))

    # (a) engineTotals names the engines silent for EVERY summed key, from
    #     the same `live` array the counts use (F5: one filter, one place —
    #     the renderer must not re-derive it inline).
    assert "silent: {" in totals_body, (
        "W25: engineTotals must expose the silent names per summed key")
    for field, key in (("gen", "gen_tokens_per_s"),
                       ("prompt", "prompt_tokens_per_s"),
                       ("active", "active_requests"),
                       ("queued", "requests_waiting"),
                       ("deferred", "requests_deferred")):
        assert f"{field}: silentFor('{key}')" in totals_body, (
            f"W25 (M5): silent.{field} must name the engines that carry no "
            f"{key!r}")
    assert "live.filter(e => e[key] == null)" in totals_body, (
        "W25 (F5): the names must come from the shared `live` filter")
    # ...and NOT from a second inline copy of that filter in the renderer
    # (F5: one count from one place, names from the same place).
    assert "e.count_in_fleet_total !== false" not in body, (
        "W25 (F5): renderLlmSummary must consume engineTotals' names, not "
        "re-derive the counted + up/stale filter")
    assert "e.status === 'up' || e.status === 'stale'" not in body, (
        "W25 (F5): same — the status filter belongs to engineTotals")

    # (b) the renderer walks ONE table covering all five tiles.
    for field, label in (("gen", "Gen tokens/s"),
                         ("prompt", "Prompt tokens/s"),
                         ("active", "Active"),
                         ("queued", "Queued"),
                         ("deferred", "Deferred")):
        assert f"['{field}', '{label}']" in body, (
            f"W25 (M5): the {field} tile must carry a per-key disclosure")
    assert "for (const [key, label] of summaryTiles)" in body, (
        "W25: the disclosure must be one loop over the tile table")
    assert "totals.contributors[key] > 0" in body, (
        "W25: a key nobody contributes must read `–`, not '0 of N'")
    assert "totals.silent[key]" in body, (
        "W25: the tooltip must name the engines silent for THAT key")
    assert "partialKeyTitle(label, totals.contributors[key]" in body, (
        "W25: the per-key tooltip is its own wording, per tile")

    # (c) the two disclosures stay two sentences: status-silent on the
    #     header, key-silent on the tile. An engine whose status is `up`
    #     must never be described as "not reporting".
    assert "partialTotalTitle(rep.missing)" in body, (
        "W25: the header suffix keeps the status-only wording")
    km = re.search(r"function partialKeyTitle\(.*?\) \{(.*?)\n\}", html, re.S)
    assert km, "partialKeyTitle not found"
    assert "not reporting" not in km.group(1), (
        "W25 (F3): the key-missing wording must not reuse the status "
        "wording — the engine IS reporting")


def test_w26_value_title_composes_the_mandated_disclosure():
    """W26 (STRUCTURAL): the per-key note must be APPENDED to the
    DECISIONS-mandated container disclosure, as ONE title on the value
    element — not set beside it.

    Native `title` resolution shows the INNERMOST titled ancestor and never
    merges. So from W25 until here, once `contributors.prompt > 0 &&
    silent.prompt.length > 0`, hovering the **number** — the element an
    operator actually looks at — showed only `partial Prompt tokens/s
    total — …`, and the mandated mixed-definition sentence (and Active's
    "a point-in-time count, not a rate", which fires permanently on any
    litellm fleet) was reachable only by aiming at the label text or the
    padding.

    `templates/index.html` is never executed by CI, so a grep proving *a*
    title is set proves nothing. The pins are: ONE assignment to the value
    element's title, and it composes both halves; the disclosure half is
    READ off the `.gauge` container rather than restated (a second copy is a
    second source of truth, and the one in the JS would be the one that
    drifts); the disclosure leads. **M5:** set the value title independently
    of the container string → FAIL."""
    html = _read_index_html()
    m = re.search(r"function renderLlmSummary\(sys, entries\) \{(.*?)\n\}",
                  html, re.S)
    assert m, "renderLlmSummary not found"
    body = _js_code(m.group(1))
    loop = _js_block(body, "for (const [key, label] of summaryTiles)")

    # (a) exactly one assignment to the value element's title.
    assigns = re.findall(r"tile\.title\s*=\s*([^;]+);", loop)
    assert len(assigns) == 1, (
        f"W26: the two disclosures must be ONE composed title, found "
        f"{len(assigns)} assignment(s) to the value element's title")
    rhs = assigns[0]
    assert "tile.removeAttribute('title')" in loop, (
        "W26: a tile with no per-key gap must keep no stale title")

    # (b) data flow, not spelling: where each half of the composed title
    #     comes from.
    consts = dict(re.findall(r"const (\w+) = ([^;]*);", loop, re.S))

    def _reads_gauge_title(value: str) -> bool:
        """A const value that reads the title attribute off the `.gauge`,
        directly or through one intermediate const."""
        if "getAttribute('title')" not in value:
            return False
        return ("closest('.gauge')" in value
                or any("closest('.gauge')" in consts.get(ref, "")
                       for ref in re.findall(r"\b\w+\b", value)))

    disclosure = [n for n, v in consts.items() if _reads_gauge_title(v)]
    assert disclosure, (
        "W26 (M5): the value title must be built from the string the "
        "container already carries — read it off the .gauge element instead "
        "of restating the mandated disclosure here")
    assert disclosure[0] in rhs, (
        f"W26 (M5): the title assignment {rhs.strip()!r} drops the container "
        f"disclosure ({disclosure[0]}) — the note must be APPENDED to it, "
        "not replace it")
    # The per-key note, as a named const or inlined into the assignment.
    named = [n for n, v in consts.items()
             if "partialKeyTitle(" in v and n in rhs]
    note_ref = named[0] if named else "partialKeyTitle("
    assert note_ref in rhs, (
        "W26: the per-key note must still be part of the value title")
    # Mandated disclosure FIRST, note appended: the disclosure is the half
    # DECISIONS requires, and a truncated tooltip must lose the note.
    assert rhs.index(disclosure[0]) < rhs.index(note_ref), (
        "W26: the mandated disclosure must lead the composed title")

    # (c) the JS does not carry its own copy of the disclosure.
    s_open = html.index('<div class="card" id="llm-summary"')
    s_block = html[s_open:_div_close_after(html, s_open)]
    for value_id, phrase in (("llm-summary-prompt", "differ"),
                             ("llm-summary-active", "not a rate")):
        gauge = _gauge_block_containing(s_block, f'id="{value_id}"')
        title = re.search(r'title="([^"]*)"', gauge[:gauge.index(">") + 1])
        assert title and phrase in title.group(1).lower(), (
            f"W26: the {value_id} container must still carry the mandated "
            f"disclosure ({phrase!r}) that the value title composes")
        head = " ".join(title.group(1).split()[:6])
        assert head not in body, (
            f"W26: {value_id}'s disclosure is restated in "
            "renderLlmSummary — two copies of a mandated sentence drift; "
            "read the container's")

def test_w10_strip_cells_partial_tooltip():
    """W10 (STRUCTURAL): both the Active and the Gen tok/s strip
    cells must have a code path that sets the partial-total
    tooltip (naming the silent engines) when
    reportingStatus.missing is non-empty — per-cell pairing, not a
    count of identical strings. Active: the partial title sits in
    BOTH branches — between the W6b unreachable and no-gauge
    titles in the null branch, and after the value assignment in
    the value branch. Gen tok/s: the title attribute is
    interpolated from genTitle, whose branches run unreachable ->
    partial -> unknown (so an all-down system keeps the
    unreachability wording, not the no-gauge misattribution)."""
    html = _read_index_html()
    start = html.index("function updateFleetStrip(")
    end = html.index("let fleetChart", start)
    body = html[start:end]
    assert "reportingStatus(" in body, (
        "W10: the strip must consult reportingStatus")
    # Active cell block.
    m = re.search(
        r"const activeCell = document\.createElement\('span'\);(.*?)"
        r"\n\s*row\.innerHTML =", html, re.S)
    assert m, "activeCell construction not found"
    active = m.group(1)
    # null branch: the partial title sits between the W6b
    # unreachable and no-gauge titles.
    down_idx = active.index("'System unreachable (no metrics reported)'")
    unk_idx = active.index(
        "No locally-scraped engine on this system exposes")
    assert down_idx < unk_idx
    part_idx = active.index("partialTotalTitle(rep.missing)", down_idx)
    assert part_idx < unk_idx, (
        "W10: the Active null branch must offer the partial "
        "tooltip between the unreachable and no-gauge titles")
    # value branch: the partial title is set after the value
    # assignment.
    val_idx = active.index("activeCell.textContent = String(activeVal)")
    assert val_idx > part_idx
    part_val_idx = active.index("partialTotalTitle(rep.missing)",
                               val_idx)
    assert part_val_idx > val_idx, (
        "W10: the Active value branch must set the partial "
        "tooltip")
    # Gen tok/s cell: the title attribute is interpolated from
    # genTitle, whose branches run unreachable -> partial ->
    # unknown.
    gdown = body.index(
        "genTitle = 'System unreachable (no metrics reported)'")
    gpart = body.index("genTitle = partialTotalTitle(rep.missing)")
    gunk = body.index(
        "genTitle = 'No engine on this system reports a "
        "generation rate'")
    assert gdown < gpart < gunk, (
        "W10: the Gen tok/s cell must keep the down-vs-partial-"
        "vs-unknown distinction")
    assert 'title="${genTitle}"' in body, (
        "W10: the Gen tok/s cell must carry the title attribute")


# ---------------------------------------------------------------------------
# W21 — /health containment: one bad engine must not blank the tier or
# latch the health endpoint.
# ---------------------------------------------------------------------------
# Driven at the _llm_loop level (the loop is where the containment lives),
# with the scrape stubbed — either _collect_one itself, or the
# collectors.llm boundary so the real _collect_one runs when the test is
# about the per-target error naming/recovery it owns. No live host traffic:
# the root trigger (a ValueError from _parse_prometheus_labeled on a
# malformed response) is raised by the stub, never fetched.

def _drive_llm_loop(collector, cycles: int, monkeypatch) -> None:
    """Run ``_llm_loop`` synchronously for exactly ``cycles`` ticks.

    ``_llm_stop.wait`` is the loop's only blocking call, so replacing it
    with a tick counter ends the loop on the test thread: no background
    thread, no real sleeps, no live host.
    """
    left = cycles

    def fake_wait(_timeout):
        nonlocal left
        left -= 1
        if left <= 0:
            collector.running = False

    monkeypatch.setattr(collector._llm_stop, "wait", fake_wait)
    collector.running = True
    collector._llm_loop()


def _up_entry(target):
    """A minimal healthy scrape entry for ``target`` (the real
    _collect_one adds name/backend; a stub returns this directly)."""
    return {"name": target.name, "backend": target.backend, "status": "up",
            "gen_tokens_per_s": 42.0}


def test_w21_t1_health_latch_clears_after_successful_cycles(monkeypatch):
    """T1: a batch-level LLM failure must not latch /health at
    ``degraded`` forever. Nothing else ever clears the ``"llm"`` key —
    _clear_error is only called with target/upstream/``"main"`` names —
    so the loop itself has to, and a cycle that completed without raising
    does."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("a", "vllm", "http://a:8000")])
    real_snapshot = collector._targets_snapshot
    failed = []

    def snapshot():
        # A batch-level failure (outside _collect_one): the only path that
        # still records under the batch key "llm".
        if not failed:
            failed.append(True)
            raise RuntimeError("batch boom")
        return real_snapshot()

    monkeypatch.setattr(collector, "_targets_snapshot", snapshot)
    monkeypatch.setattr(collector, "_collect_one", _up_entry)
    # 1 failing cycle, then 3 fully successful ones.
    _drive_llm_loop(collector, 4, monkeypatch)
    errors = collector.health()["last_errors"]
    assert "llm" not in errors, f"the batch error latched: {errors}"
    assert collector.health()["status"] == "ok"


def test_w21_t2_one_raising_target_does_not_blank_the_tier(monkeypatch):
    """T2: two targets, one raising — BOTH must appear in the published
    tier, the healthy one carrying its real values. ``ex.map`` re-raises
    on consumption, so an unguarded scrape skips the whole batch
    assignment and the healthy engine disappears with the sick one."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("bad", "vllm", "http://b:8000"),
        LLMTarget("good", "strata", "http://g:8080")])

    def collect_one(target):
        if target.name == "bad":
            raise ValueError("unclosed brace")
        return _up_entry(target)

    monkeypatch.setattr(collector, "_collect_one", collect_one)
    _drive_llm_loop(collector, 1, monkeypatch)
    tier = collector._llm_latest
    assert tier is not None, "the whole batch assignment was skipped"
    assert [e["name"] for e in tier] == ["bad", "good"]
    assert tier[0]["status"] == "down"
    assert tier[1]["status"] == "up"
    assert tier[1]["gen_tokens_per_s"] == 42.0


def test_w21_t2_single_raising_target_publishes_down_not_stale(monkeypatch):
    """T2 (single-target path): the same containment applies to the
    ``len(targets) <= 1`` branch — and it must REPLACE the published
    sample. ``_llm_latest`` is assigned inside the try, so an escaping
    exception leaves the last good sample published: a dead endpoint kept
    reporting ``('v', 'up', 42.0)``."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("a", "vllm", "http://a:8000")])
    # The last good sample, which a dead endpoint must not keep publishing.
    collector._llm_latest = [_up_entry(collector.llm_targets[0])]

    def collect_one(target):
        raise ValueError("unclosed brace")

    monkeypatch.setattr(collector, "_collect_one", collect_one)
    _drive_llm_loop(collector, 1, monkeypatch)
    tier = collector._llm_latest
    assert tier == [{"name": "a", "backend": "vllm", "status": "down"}], (
        "the stale sample survived the failure (or the target vanished)")


def test_w21_t3_raising_target_keeps_its_name_and_backend(monkeypatch):
    """T3: the contained failure publishes the SAME placeholder shape
    _collect_one returns for a failed scrape — {name, backend, status:
    "down"}, plus the W2 exclusion flag when the target is not counted —
    so names stay stable in the UI and history gap-ticks instead of the
    target vanishing."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("loud", "vllm", "http://l:8000"),
        LLMTarget("quiet", "saber", "http://q:8080",
                  count_in_fleet_total=False)])

    def collect_one(target):
        raise ValueError("unclosed brace")

    monkeypatch.setattr(collector, "_collect_one", collect_one)
    _drive_llm_loop(collector, 1, monkeypatch)
    assert collector._llm_latest == [
        {"name": "loud", "backend": "vllm", "status": "down"},
        {"name": "quiet", "backend": "saber", "status": "down",
         "count_in_fleet_total": False},
    ]


def test_w21_t4_per_target_error_is_named_and_clears(monkeypatch):
    """T4: the failure is recorded under the TARGET's own name, not the
    batch key "llm" — that is what lets /health name the offending engine
    and lets the existing _clear_error(target.name) recover it. Runs the
    real _collect_one (only the collectors.llm scrape is stubbed) because
    the naming and the recovery both live there."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("bad", "vllm", "http://b:8000"),
        LLMTarget("good", "strata", "http://g:8080")])
    healthy = {"bad": False}

    def vllm_scrape(url, state_key=None):
        if not healthy["bad"]:
            raise ValueError("unclosed brace")
        return {"status": "up", "gen_tokens_per_s": 7.0}

    monkeypatch.setattr(llm, "collect_vllm_metrics", vllm_scrape)
    monkeypatch.setattr(llm, "collect_strata_metrics",
                        lambda url, token, state_key=None:
                        {"status": "up", "gen_tokens_per_s": 5.0})
    _drive_llm_loop(collector, 1, monkeypatch)
    errors = collector.health()["last_errors"]
    assert "bad" in errors, f"the failure is not named by its target: {errors}"
    assert "llm" not in errors, (
        'a per-target failure must not record under the batch key "llm"')
    assert collector.health()["status"] == "degraded"
    assert collector._llm_latest[0] == {"name": "bad", "backend": "vllm",
                                        "status": "down"}
    # The engine recovers: back to up, and its own error is gone.
    healthy["bad"] = True
    _drive_llm_loop(collector, 1, monkeypatch)
    assert [e["status"] for e in collector._llm_latest] == ["up", "up"]
    assert "bad" not in collector.health()["last_errors"]
    assert collector.health()["status"] == "ok"


# ---------------------------------------------------------------------------
# W22 — the two defects the W21 review found (batch-error clear guard,
# backend churn across a down tick) and the three hazards (F5c KeyError,
# F5a/b reserved names, F4 log flood). Same harness as the W21 block:
# _drive_llm_loop runs the loop synchronously on the test thread, so no
# background thread, no real sleeps, no live host traffic.
# ---------------------------------------------------------------------------

def test_w22_t1_batch_error_clears_while_one_engine_stays_down(monkeypatch):
    """T1 (F1): a completed cycle clears the batch "llm" error
    UNCONDITIONALLY. Reaching the clear already proves the cycle did not
    raise; a target that is down owns a separate key, recorded and
    cleared by _collect_one. W21 gated the clear on "no target failed",
    so one engine staying down skipped it forever and /health kept
    serving the ORIGINAL batch failure (the stale
    RuntimeError("can't start new thread")) as a live batch bug — in
    exactly the dead-engine profile that triggered it. RED with the W21
    guard restored."""
    from app import LLMTarget, MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_targets=[
        LLMTarget("bad", "vllm", "http://b:8000"),
        LLMTarget("good", "strata", "http://g:8080")])
    healthy = {"bad": False}

    def vllm_scrape(url, state_key=None):
        if not healthy["bad"]:
            return None  # past the stale-hold -> down placeholder
        return {"status": "up", "gen_tokens_per_s": 7.0}

    monkeypatch.setattr(llm, "collect_vllm_metrics", vllm_scrape)
    monkeypatch.setattr(llm, "collect_strata_metrics",
                        lambda url, token, state_key=None:
                        {"status": "up", "gen_tokens_per_s": 5.0})
    real_snapshot = collector._targets_snapshot
    failed = []

    def snapshot():
        # One batch-level failure (outside _collect_one) records "llm".
        if not failed:
            failed.append(True)
            raise RuntimeError("can't start new thread")
        return real_snapshot()

    monkeypatch.setattr(collector, "_targets_snapshot", snapshot)
    # 1 batch-failing cycle, then 3 cycles where "bad" stays down and
    # "good" is healthy.
    _drive_llm_loop(collector, 4, monkeypatch)

    errors = collector.health()["last_errors"]
    assert "llm" not in errors, (
        "the batch error survived a completed cycle because another "
        f"target is down: {errors}")
    assert "bad" in errors, (
        "the down engine must still report itself by name")
    assert collector.health()["status"] == "degraded"
    assert [e["name"] for e in collector._llm_latest] == ["bad", "good"]
    assert [e["status"] for e in collector._llm_latest] == ["down", "up"]
    # And when the engine recovers, the whole map is clean.
    healthy["bad"] = True
    _drive_llm_loop(collector, 1, monkeypatch)
    assert collector.health()["last_errors"] == {}
    assert collector.health()["status"] == "ok"


def test_w22_t2_down_placeholder_carries_the_resolved_backend():
    """T2 (F2) unit level: the placeholder's backend is what the client
    already saw, never the configured "auto". A pinned target is its own
    resolved backend; a never-resolved auto target omits the key
    (absent == unknown, the standing wire rule)."""
    from app import LLMTarget, _down_entry

    auto = LLMTarget("primary", "auto", None)
    assert _down_entry(auto) == {"name": "primary", "status": "down"}
    assert _down_entry(auto, "vllm") == {"name": "primary",
                                         "backend": "vllm",
                                         "status": "down"}
    assert _down_entry(LLMTarget("a", "vllm", "http://a:8000")) == \
        {"name": "a", "backend": "vllm", "status": "down"}
    # The W2 exclusion flag still rides the placeholder.
    assert _down_entry(LLMTarget("q", "auto", None, None, False), "llama") == \
        {"name": "q", "backend": "llama", "status": "down",
         "count_in_fleet_total": False}


def test_w22_t2_auto_down_tick_keeps_the_backend_string(monkeypatch):
    """T2 (F2) through the real _collect_one: for the implicit legacy
    target the CONFIGURED backend is "auto" while a healthy entry carries
    the RESOLVED "vllm". The client discards a target's whole trend buffer
    when the backend string changes (templates/index.html:
    `if (t.backend !== null && t.backend !== backend) t.hist =
    freshHist();`), and systemSumSeries feeds the fleet chart from that
    same buffer — so emitting "auto" blanked the engine's chart and its
    fleet line on every down→up transition. RED if the placeholder emits
    target.backend again."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llm_backend="auto")
    target = collector._targets_snapshot()[0]
    assert target.name == "primary" and target.backend == "auto"
    live = {"vllm": True}
    monkeypatch.setattr(llm, "collect_vllm_metrics",
                        lambda url, state_key=None:
                        ({"status": "up", "gen_tokens_per_s": 7.0}
                         if live["vllm"] else None))
    for name in ("collect_litellm_metrics", "collect_strata_metrics",
                 "collect_saber_metrics", "collect_llama_metrics"):
        monkeypatch.setattr(llm, name, lambda *a, **k: None)

    up = collector._collect_one(target)
    assert up["backend"] == "vllm", "the auto winner is the resolved backend"

    live["vllm"] = False
    down = collector._collect_one(target)
    assert down["status"] == "down"
    assert down.get("backend") == up["backend"], (
        f"the down tick changed the backend the client sees: "
        f"{up['backend']!r} -> {down.get('backend')!r}")
    assert "auto" not in json.dumps(down)
    # No measurements ride the placeholder either (unchanged contract).
    assert set(down) == {"name", "backend", "status"}

    live["vllm"] = True
    assert collector._collect_one(target)["backend"] == "vllm"


def test_w22_t2_card_down_branch_blanks_the_backend_label():
    """T2 (structural): carrying the resolved backend into the
    placeholder is only safe because the card's down branch never reads
    m.backend — it blanks the label and hides every per-backend sub-line.
    If that branch ever starts rendering m.backend, a down card would show
    a badge for an engine that is not answering."""
    html = _read_index_html()
    start = html.index("update(m, displayName, tstate) {")
    down = html.index("if (!m || m.status === 'down') {", start)
    branch = html[down:html.index("return;", down)]
    assert "this.q('.llm-backend').textContent = '';" in branch
    assert "m.backend" not in branch, (
        "the down branch must not read m.backend: the placeholder now "
        "carries the last resolved backend")


def test_w22_t3_clear_error_is_idempotent(monkeypatch, caplog):
    """T3 (F5c): _clear_error used to be an unlocked check-then-act, and
    one caller (the _upstream_loop success path) sits OUTSIDE its try — a
    losing race raised KeyError, killed the peer fetch thread and froze
    that system at its last published sample until restart. The racy dict
    below reproduces the loser's interleaving (the membership check
    passes, the key is already gone), so this is RED on the
    check-then-act build."""
    import logging

    from app import MetricsCollector

    class _RacyErrors(dict):
        """The membership check always passes: another thread holding the
        same key deleted it between the check and the delete."""

        def __contains__(self, key):
            return True

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    collector._record_error("up1", "down (fetch returned None)")
    with caplog.at_level(logging.INFO, logger="app"):
        collector._clear_error("up1", log_msg="Upstream up1")
        # Plain double clear (two recoveries landing on one key).
        collector._clear_error("up1", log_msg="Upstream up1")
        # A key that was never recorded.
        collector._clear_error("never-recorded")
        # And the race itself.
        collector._last_errors = _RacyErrors()
        collector._clear_error("up1", log_msg="Upstream up1")
    assert "up1" not in collector.health()["last_errors"]
    recovered = [r for r in caplog.records if "recovered" in r.getMessage()]
    assert len(recovered) == 1, (
        f"the recovery must be logged once, got {len(recovered)}")


def test_w22_t4_reserved_target_names_warn(monkeypatch, tmp_path, caplog):
    """T4 (F5a/b): "main" and "llm" are /health last_errors keys owned by
    the collection cycles. A target taking one of those names can erase
    another writer's failure (a false ok) or block the batch clear — so it
    is warned about, loudly, and still loads (non-fatal, W5 style)."""
    import logging

    import app as app_mod

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    p = tmp_path / "config.yaml"
    p.write_text(
        "llms:\n"
        "  - name: llm\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
        "  - name: main\n"
        "    backend: saber\n"
        "    url: http://127.0.0.1:8080\n"
    )
    with caplog.at_level(logging.ERROR, logger="app"):
        cfg = app_mod.load_config(str(p))
    settings = app_mod.resolve_settings(_ns(), cfg)
    # Warned, not fatal: both targets still load and scrape.
    assert [t.name for t in settings["llm_targets"]] == ["llm", "main"]
    warnings = app_mod._LLM_CONFIG_WARNINGS
    assert len(warnings) == 2, warnings
    assert any("'llm'" in w and "reserved" in w for w in warnings)
    assert any("'main'" in w and "reserved" in w for w in warnings)
    errors = [r for r in caplog.records
              if r.levelno == logging.ERROR and "reserved" in r.getMessage()]
    assert len(errors) == 2, "each collision is logged at error too"


def test_w22_t4_upstream_name_collision_warns(monkeypatch, tmp_path):
    """T4 (F5a/b): an upstream sharing a target's name writes the same
    flat last_errors key — the target's success clear can erase a genuine
    upstream failure (a false ok), and the upstream's error blocks the
    batch clear. Warned (config-level names; CLI --upstream is merged
    after load_config and is not visible here)."""
    import app as app_mod

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    p = tmp_path / "config.yaml"
    p.write_text(
        "upstreams:\n"
        "  - name: node-a\n"
        "    url: http://node-a.example.com:5000\n"
        "llms:\n"
        "  - name: node-a\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
    )
    cfg = app_mod.load_config(str(p))
    settings = app_mod.resolve_settings(_ns(), cfg)
    assert settings["llm_targets"][0].name == "node-a"
    assert settings["upstreams"][0]["name"] == "node-a"
    warnings = app_mod._LLM_CONFIG_WARNINGS
    assert len(warnings) == 1, warnings
    assert "'node-a'" in warnings[0]
    assert "upstream" in warnings[0]


def test_w22_t4_clean_config_stays_warning_free(monkeypatch, tmp_path):
    """T4: the ban must not cry wolf — an ordinary target set next to
    ordinary upstreams produces no config_warnings at all (the W5
    contract: the key stays ABSENT from /health when clean)."""
    import app as app_mod

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    p = tmp_path / "config.yaml"
    p.write_text(
        "upstreams:\n"
        "  - name: node-a\n"
        "    url: http://node-a.example.com:5000\n"
        "llms:\n"
        "  - name: node-a-gpu\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
        "  - name: primary\n"
        "    backend: llama\n"
        "    url: http://127.0.0.1:5001\n"
    )
    cfg = app_mod.load_config(str(p))
    app_mod.resolve_settings(_ns(), cfg)
    assert app_mod._LLM_CONFIG_WARNINGS == []


def test_w22_t5_recovery_does_not_reset_the_log_throttle(caplog):
    """T5 (F4): _clear_error popped _last_error_log_ts, so every recovery
    reset the 60 s suppression clock. An engine whose /metrics is
    intermittently malformed logged a full traceback per
    failure/recovery pair, up to 1 Hz — pre-W21 that engine logged once
    ever. The throttle bounds how often a key may LOG; clearing the error
    must not reset it. RED while the clear pops the timestamp."""
    import logging

    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    with caplog.at_level(logging.DEBUG, logger="app"):
        for _ in range(3):
            collector._record_error(
                "eng", "down (raised ValueError('unclosed brace'))",
                exc=ValueError("unclosed brace"),
                log_msg="LLM target eng raised")
            collector._clear_error("eng", log_msg="LLM target eng")
    tracebacks = [r for r in caplog.records
                  if "LLM target eng raised" in r.getMessage()
                  and r.exc_info is not None]
    assert len(tracebacks) == 1, (
        f"a flapping target must log its traceback once, not "
        f"{len(tracebacks)} times")
    # The error itself is still recorded on every failure (the throttle
    # suppresses the LOG, never the /health visibility).
    collector._record_error("eng", "down (scrape returned None)")
    assert collector.health()["last_errors"]["eng"] == \
        "down (scrape returned None)"


# ---------------------------------------------------------------------------
# W23 — the W22 follow-ups: the client half of the backend fix (F-A), the
# log-shape and recovery-throttle holes (F-C, F-B), the upstream side of the
# reserved-name check (F-D), and two latent precedence/reachability fixes.
# Same harness as the W21/W22 blocks: _drive_llm_loop runs the LLM loop
# synchronously on the test thread — no background thread, no real sleeps,
# no live host traffic.
# ---------------------------------------------------------------------------

def _js_code(text: str) -> str:
    """Strip JS comments so a structural pin asserts on CODE only.

    The W18b lesson: a bare substring search also matches the prose around
    a fix, and comments get reworded by the very next docs pass. (Neither
    body this module pins contains a ``//`` sequence in a string literal.)
    """
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"(?m)//.*$", "", text)


def _js_block_span(text: str, opener: str) -> tuple[str, int, int]:
    """The ``{…}`` body that follows *opener*, plus its ``[start, end)``.

    Slice, not count: relocating a statement inside the block, or adding a
    nested block, must not move the pin onto different code. Template
    literals are balanced (``${…}``), so they need no special case. The
    offsets are the same slice's absolute position, which is what lets a
    pin ask WHICH block a token sits in (W30) rather than only whether the
    token exists."""
    start = text.index("{", text.index(opener))
    depth = 0
    for m in re.finditer(r"[{}]", text[start:]):
        depth += 1 if m.group(0) == "{" else -1
        if depth == 0:
            end = start + m.start()
            return text[start + 1:end], start + 1, end
    raise AssertionError(f"unbalanced braces after {opener!r}")


def _js_block(text: str, opener: str) -> str:
    """The ``{…}`` body that follows *opener*, brace-matched."""
    return _js_block_span(text, opener)[0]


def _js_blocks_after(text: str, pattern: str) -> list[tuple[int, int]]:
    """``[start, end)`` of the block opened by every match of *pattern*.

    *pattern* must end on the opening ``{`` (``\\btry\\s*\\{``,
    ``\\bcatch\\b[^{]*\\{``), so the spans are the try body and the catch
    body of a guarded call site."""
    spans = []
    for m in re.finditer(pattern, text):
        start = m.end() - 1
        depth = 0
        for n in re.finditer(r"[{}]", text[start:]):
            depth += 1 if n.group(0) == "{" else -1
            if depth == 0:
                spans.append((start, start + n.end()))
                break
    return spans


def _update_system_entry_body() -> str:
    """The body of ``updateSystemEntry`` (the per-target buffer path),
    comments stripped."""
    html = _read_index_html()
    start = html.index("function updateSystemEntry(")
    end = html.index("function gapTick(", start)
    return _js_code(html[start:end])


def test_w23_t1_absent_backend_resolves_against_the_previous_value():
    """T1 (F-A, STRUCTURAL): an absent ``backend`` must mean UNCHANGED.

    W22 omitted ``backend`` for a never-resolved ``auto`` target on the
    theory that absent == unknown, and the client answered with
    ``entry.backend || 'llama'`` BEFORE the reset comparison — while
    ``sysState`` is module-level JS that survives a server restart
    (EventSource reconnects and the buffers are never cleared). So
    restarting the dashboard during an engine outage handed a fabricated
    ``llama`` to a target the client still held as ``vllm``, emptied that
    engine's card chart and its fleet-chart line, and refilled them from
    zero.

    Pinned as a relation, not a literal: the resolution must read the
    per-target state the comparison reads, must precede the comparison,
    and the comparison must consume the RESOLVED value. RED with
    ``entry.backend || 'llama'`` restored at the reset site (M1)."""
    body = _update_system_entry_body()
    resolved_m = re.search(
        r"const\s+(\w+)\s*=\s*entry\.backend\s*\|\|\s*(\w+)\.backend\b([^;]*);",
        body)
    assert resolved_m, (
        "an absent entry.backend must fall back to the backend the target "
        "already had, before any default is applied")
    resolved, fallback_src = resolved_m.group(1), resolved_m.group(2)
    assert fallback_src != resolved, (
        f"{resolved} cannot be its own previous value")

    cmp_m = re.search(
        r"if\s*\(\s*(\w+)\.backend\s*!==\s*null\s*&&\s*\1\.backend\s*!=="
        r"\s*(\w+)\s*\)", body)
    assert cmp_m, (
        "the buffer reset must compare the target's stored backend with "
        "the resolved value")
    compared_obj, compared_operand = cmp_m.group(1), cmp_m.group(2)
    assert compared_operand == resolved, (
        "the reset comparison must use the RESOLVED backend, not the raw "
        f"payload value ({compared_operand!r})")
    assert fallback_src == compared_obj, (
        "the fallback must read the same per-target state the comparison "
        f"reads: {fallback_src!r} vs {compared_obj!r}")
    assert resolved_m.end() <= cmp_m.start(), (
        "the backend must be resolved BEFORE the reset comparison")

    # No fabricated backend inside the comparison/reset statement.
    stmt = body[cmp_m.start():]
    stmt = stmt[:stmt.index(";") + 1]
    assert "'llama'" not in stmt, (
        f"the reset must not default a backend: {stmt.strip()!r}")


def test_w23_t1_normalize_llms_does_not_fabricate_a_backend():
    """T1 (F-A, STRUCTURAL): ``normalizeLlms`` must pass an absent backend
    through as unknown. It runs BEFORE updateSystemEntry resolves the
    backend (and on the fleet path, where there is no comparison at all),
    so a default invented here is invented ahead of the "unchanged"
    resolution too. RED with the fabrication restored (M2)."""
    html = _read_index_html()
    start = html.index("function normalizeLlms(")
    end = html.index("\n}", start)
    body = _js_code(html[start:end])
    assigns = re.findall(r"backend:\s*([^,}\n]+)", body)
    assert len(assigns) == 2, (
        "both return paths (llms[] and the llm shim) must still carry the "
        f"backend through, found {assigns}")
    for expr in assigns:
        assert "??" in expr and "null" in expr, (
            f"an absent backend must pass through as unknown, got {expr!r}")
    assert "'llama'" not in body, (
        "normalizeLlms must not default a backend: it runs ahead of the "
        "reset comparison")


def test_w23_t1_no_normalize_llms_consumer_needs_a_non_null_backend():
    """T1 (F-A, STRUCTURAL): the fix is only safe because nothing that
    consumes normalizeLlms output branches on the backend. The card's
    badge has its own fallback, but its ``down`` branch blanks the label
    first (pinned by test_w22_t2_card_down_branch_blanks_the_backend_label);
    the sums, the strip and the reporting status must stay backend-blind
    or a null would silently drop an engine from a fleet total."""
    html = _read_index_html()
    for fn, nxt in (("function systemSumSeries(", "function systemLabels("),
                    ("function fleetSum(", "function reportingStatus("),
                    ("function reportingStatus(",
                     "function partialTotalTitle("),
                    ("function engineTotals(", "function renderLlmSummary(")):
        start = html.index(fn)
        body = _js_code(html[start:html.index(nxt, start)])
        assert "backend" not in body, (
            f"{fn.rstrip('(')} must not branch on the backend: a null "
            "backend now flows through normalizeLlms by design")


def test_w23_t2_a_different_failure_mode_gets_its_own_traceback(caplog):
    """T2 (F-C): _record_error chose its log shape from ``last_log is not
    None`` rather than from whether the error CHANGED — and W22 made the
    timestamp survive clears — so after a key's FIRST-EVER failure it
    never logged a traceback again. A ConnectionRefused followed a week
    later by ``ValueError: unclosed brace`` left /health saying
    ``down (raised ValueError('unclosed brace'))`` with no traceback
    anywhere in the log, and for a parser bug the traceback IS the
    diagnosis. Keying on the error string separates a flap (same string,
    still suppressed) from a new failure mode. RED with
    ``last_log is not None`` restored (M3)."""
    import logging

    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    refused = "down (raised ConnectionRefusedError(111, 'refused'))"
    parser = "down (raised ValueError('unclosed brace'))"
    with caplog.at_level(logging.DEBUG, logger="app"):
        collector._record_error("eng", refused,
                                exc=ConnectionRefusedError(111, "refused"),
                                log_msg="LLM target eng raised")
        # A flap inside the window: the same string, still suppressed.
        collector._record_error("eng", refused,
                                exc=ConnectionRefusedError(111, "refused"),
                                log_msg="LLM target eng raised")
        # A DIFFERENT failure mode, still inside the window.
        collector._record_error("eng", parser, exc=ValueError("unclosed brace"),
                                log_msg="LLM target eng raised")
    logs = [r for r in caplog.records
            if "LLM target eng raised" in r.getMessage()]
    assert len(logs) == 2, (
        "the first failure and the new failure mode must both log, and "
        f"the repeat must stay suppressed; got {len(logs)}")
    assert all(r.exc_info is not None for r in logs), (
        "a new failure mode must log with exception info")
    assert "new failure mode" in logs[1].getMessage()
    assert "ConnectionRefusedError" in logs[1].getMessage(), (
        "the second record must name what it stopped being")
    # /health still carries the latest failure, suppressed or not.
    assert collector.health()["last_errors"]["eng"] == parser


def test_w23_t3_the_recovery_line_is_throttled(caplog):
    """T3 (F-B): _record_error is rate-limited and _clear_error's
    ``"%s recovered"`` was not, so a key flapping at poll rate logged
    ZERO failure lines (suppressed) and a "recovered" line at up to 1 Hz
    indefinitely — a log that appears to recover continuously from
    invisible failures. The recovery runs on its OWN clock, because
    sharing the failure stamp would swallow the first recovery after any
    logged failure (the T7 and W22 T3 contracts). RED when the recovery
    is un-throttled (M4)."""
    import logging

    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=1.0, llama_enabled=False)
    # One at_level block for the whole test: caplog resets the logger's
    # level when the context exits, so an INFO recovery logged outside it
    # is filtered away and the "resumed after the cooldown" assert below
    # would fail for the wrong reason.
    with caplog.at_level(logging.DEBUG, logger="app"):
        for _ in range(5):
            collector._record_error("eng", "down (scrape returned None)",
                                    log_msg="LLM target eng down")
            collector._clear_error("eng", log_msg="LLM target eng")
        recovered = [r for r in caplog.records
                     if "recovered" in r.getMessage()]
        assert len(recovered) == 1, (
            f"a flapping key must log one recovery line per cooldown, got "
            f"{len(recovered)}")
        # The throttle bounds the RATE: after a cooldown the next
        # recovery logs again.
        collector._last_recovery_log_ts["eng"] = time.monotonic() - 61.0
        collector._record_error("eng", "down (scrape returned None)")
        collector._clear_error("eng", log_msg="LLM target eng")
        assert len([r for r in caplog.records
                    if "recovered" in r.getMessage()]) == 2, (
            "the recovery line must resume after the cooldown")
        # A key that was never failing still logs nothing.
        collector._clear_error("never-recorded", log_msg="never-recorded")
        assert len([r for r in caplog.records
                    if "never-recorded" in r.getMessage()]) == 0


def test_w23_t4_reserved_upstream_names_warn(monkeypatch, tmp_path, caplog):
    """T4 (F-D): W22's reserved-name check is one-directional — it polices
    ``llms:`` names against the internal keys, never an UPSTREAM name. An
    upstream named ``main`` has its error erased every successful cycle by
    the main loop's ``_clear_error("main")``; one named ``llm`` is erased
    by W22's unconditional batch clear — the same false-``ok`` hazard,
    left open on the other side. ``local`` is a different namespace: the
    fleet's local SYSTEM key, which a peer taking that name overwrites.
    Warn-only (W5 style), and the target/upstream collision stays a
    SINGLE report (from _validate_llms, naming the llms index). RED with
    the upstream-side check removed (M5)."""
    import logging

    import app as app_mod

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    p = tmp_path / "config.yaml"
    p.write_text(
        "upstreams:\n"
        "  - name: main\n"
        "    url: http://127.0.0.1:5000\n"
        "  - name: llm\n"
        "    url: http://127.0.0.1:5001\n"
        "  - name: local\n"
        "    url: http://127.0.0.1:5002\n"
        "  - name: node-a\n"
        "    url: http://node-a.example.com:5000\n"
        "llms:\n"
        "  - name: node-a\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
    )
    with caplog.at_level(logging.ERROR, logger="app"):
        cfg = app_mod.load_config(str(p))
    settings = app_mod.resolve_settings(_ns(), cfg)
    # Warned, not fatal: the peer list and the target both load.
    assert [u["name"] for u in settings["upstreams"]] == \
        ["main", "llm", "local", "node-a"]
    assert settings["llm_targets"][0].name == "node-a"
    warnings = app_mod._LLM_CONFIG_WARNINGS
    assert len(warnings) == 4, warnings
    for name in ("main", "llm", "local"):
        hits = [w for w in warnings
                if w.startswith("upstreams[") and f"{name!r}" in w
                and "reserved" in w]
        assert len(hits) == 1, f"{name!r} must warn from the upstream side"
    collision = [w for w in warnings if "'node-a'" in w]
    assert len(collision) == 1, (
        f"the target/upstream collision is reported once, not twice: "
        f"{collision}")
    errors = [r for r in caplog.records
              if r.levelno == logging.ERROR and "reserved" in r.getMessage()]
    assert len(errors) == 3, "each reserved upstream name is logged at error"


def test_w23_t4_ordinary_upstream_names_stay_warning_free(monkeypatch,
                                                          tmp_path):
    """T4: the upstream-side ban must not cry wolf — names that merely
    share a prefix with a reserved one are fine (the check is exact, not a
    substring match), and neither is a peer named after a host."""
    import app as app_mod

    monkeypatch.setattr(app_mod, "_LLM_CONFIG_WARNINGS", [])
    p = tmp_path / "config.yaml"
    p.write_text(
        "upstreams:\n"
        "  - name: main-node\n"
        "    url: http://main-node.example.com:5000\n"
        "  - name: locals\n"
        "    url: http://locals.example.com:5000\n"
        "  - name: llms\n"
        "    url: http://llms.example.com:5000\n"
        "llms:\n"
        "  - name: node-a-gpu\n"
        "    backend: vllm\n"
        "    url: http://127.0.0.1:8000\n"
    )
    cfg = app_mod.load_config(str(p))
    app_mod.resolve_settings(_ns(), cfg)
    assert app_mod._LLM_CONFIG_WARNINGS == []


def test_w23_t5a_a_pinned_target_takes_its_backend_from_config():
    """T5a (LATENT — no live bug): ``resolved_backend or (None if
    target.backend == "auto" else target.backend)`` let a stale
    ``_resolved_backends`` entry override CONFIG for a PINNED target.
    Config is authoritative when the backend is pinned: check
    ``!= "auto"`` first, then the map. Unreachable today because a pinned
    target only ever records its own backend in that map."""
    from app import LLMTarget, _down_entry

    pinned = LLMTarget("a", "vllm", "http://a:8000")
    assert _down_entry(pinned, "saber") == {"name": "a", "backend": "vllm",
                                            "status": "down"}
    # An auto target still carries what the last good scrape measured.
    assert _down_entry(LLMTarget("p", "auto", None), "vllm")["backend"] == \
        "vllm"
    # And a never-resolved auto target still omits the key (absent ==
    # unknown; the client resolves it as "unchanged", W23 T1).
    assert "backend" not in _down_entry(LLMTarget("p", "auto", None))


def test_w23_t5b_the_batch_error_clears_with_the_tier_disabled(monkeypatch):
    """T5b (LATENT — no live bug): the unconditional ``"llm"`` clear sat
    INSIDE ``if self.llama_enabled:``. If that flag ever flipped off after
    a batch failure, /health latched at "degraded" on the original
    exception with nothing left to clear it — the W22 hazard one level up.
    Unreachable today because nothing rebinds ``llama_enabled`` after
    startup; this pins the position of the clear."""
    from app import MetricsCollector

    collector = MetricsCollector(poll_interval=0.1, llama_enabled=False)
    collector._record_error("llm", 'RuntimeError("can\'t start new thread")',
                            log_msg="Error collecting LLM metrics")
    _drive_llm_loop(collector, 1, monkeypatch)
    errors = collector.health()["last_errors"]
    assert "llm" not in errors, (
        f"a completed cycle with the tier disabled must clear the batch "
        f"error: {errors}")
    assert collector.health()["status"] == "ok"
    assert collector._llm_latest is None


# ---------------------------------------------------------------------------
# N8 — tile density control (templates/index.html)
# ---------------------------------------------------------------------------
# One control, three levels (Comfortable · Compact · Dense), applied to the
# current view and remembered per view. It is CSS plus a class toggle, and
# `templates/index.html` is never executed by CI, so a grep proving a string
# exists proves only that. Two executed checks carry the rest: a DOM stub
# that runs the control's own functions (class toggle, per-view persistence,
# the resize fan-out, and every disclosure element's text and display after
# a level change), and a headless-Chrome render of the real route that
# compares bounding boxes against the pre-control baseline and reads the
# grid tracks the browser actually resolved.
#
# What is pinned here is the half an executed check cannot pin cheaply: that
# a grid floor is a VARIABLE a level can move, rather than a number someone
# re-hardcodes the next time the layout is tidied.

def _index_css() -> str:
    """The stylesheet with comments stripped — a comment is not a
    declaration, and the block that states this file's density constraints
    is a comment."""
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent
            / "templates" / "index.html").read_text()
    style = re.search(r"<style>(.*?)</style>", html, re.S)
    assert style, "templates/index.html carries no <style> block"
    return re.sub(r"/\*.*?\*/", "", style.group(1), flags=re.S)


def _css_rules(css: str, selector_pattern: str) -> list[tuple[str, str]]:
    """``(selector, body)`` for every rule whose selector matches.

    The naive ``([^{}]+)\\{([^{}]*)\\}`` pair is deliberate: an ``@media``
    block cannot be matched by it (its body contains ``{``), so the scan
    lands on the rules INSIDE the media query — which is where the narrow
    screens re-value the same floors."""
    out = []
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selector = " ".join(match.group(1).split())
        if re.search(selector_pattern, selector):
            out.append((selector, match.group(2)))
    return out


def _declared(rule_body: str, prop: str) -> str | None:
    match = re.search(r"--" + re.escape(prop) + r"\s*:\s*([^;]+);", rule_body)
    return match.group(1).strip() if match else None


def _minmax_floors(css: str) -> list[str]:
    """The first argument of every ``repeat(auto-fit, minmax(…))``.

    The floor is itself a ``min()`` call (``min(100%, var(--tile-min))``, so
    a container narrower than the floor cannot overflow it), which is why the
    capture anchors on ``, 1fr)`` and not on the first comma."""
    return [m.group(1).strip()
            for m in re.finditer(r"minmax\((.+?), 1fr\)", css)]


_DENSITY_LEVELS = ("comfortable", "compact", "dense")
_DENSITY_PROPS = ("tile-min", "tile-min-gpu", "tile-min-slots",
                  "tile-min-engine", "tile-gauge")


def test_n8_every_grid_floor_reads_the_density_property():
    """N8 (STRUCTURAL): every auto-fit grid takes its floor from a density
    custom property; none carries a literal length.

    The control exists to reduce scrolling, and only a smaller minmax floor
    does that. ``transform: scale()`` shrinks glyphs without changing layout
    boxes, so it produces a page that looks denser and still scrolls — the
    failure mode this feature was specified against. A literal floor is the
    same defect wearing a different face: the level class changes a variable
    nothing reads.

    **M1:** change one rule back to ``minmax(360px, 1fr)`` → FAIL."""
    css = _index_css()
    floors = _minmax_floors(css)
    # Anti-vacuity: the four grids the control exists to move. A scan that
    # found no grid would pass every assertion below.
    assert len(floors) >= 4, (
        f"N8: only {len(floors)} auto-fit floor(s) found; the grids are "
        "the subject of this pin, so an empty scan is not a pass")
    literals = [f for f in floors if "var(--tile-min" not in f]
    assert not literals, (
        f"N8: these grid floors are literals, so no density level can move "
        f"them: {literals}. Read the floor from the level class "
        "(`min(100%, var(--tile-min…))`) instead of hardcoding it")
    for prop in ("tile-min", "tile-min-gpu", "tile-min-slots",
                 "tile-min-engine"):
        assert any(f"--{prop})" in f for f in floors), (
            f"N8: no grid reads --{prop}; the property is declared but "
            f"consumed by nothing. Floors found: {floors}")


def test_n8_a_level_is_one_body_class_that_remembers_its_view():
    """N8 (STRUCTURAL): a level is a set of numbers on one body class, and
    the remembered level is per view with today's layout as the default.

    Three things are pinned, because each is a way the control could be
    quietly wrong:
      * every level declares every density property, so a level cannot
        inherit one floor from the level before it (a cascade that depends
        on which class was applied last is the ``!important`` fight in a
        different costume — and ``!important`` appears nowhere in the
        stylesheet, which is asserted here rather than assumed);
      * Comfortable's values are the literals the grids carried before the
        control existed. That is what "nothing changes for anyone who never
        touches it" means in a file CI never executes. The rendered half of
        the claim — widths, heights and inter-card offsets identical to the
        pre-control baseline — is measured in headless Chrome, not here;
      * the store is keyed by view name and an unusable stored value falls
        back to Comfortable rather than leaving the body with no level class
        at all.

    **M1 (variant):** change ``body.tile-comfortable``'s ``--tile-min`` to
    anything but 360px → FAIL."""
    css = _index_css()
    assert "!important" not in css, (
        "N8: a density level must not win a cascade fight; one body class "
        "is the single source of truth")

    declared = {}
    for level in _DENSITY_LEVELS:
        rules = _css_rules(css, rf"body\.tile-{level}\b")
        assert rules, f"N8: no CSS rule for the level class tile-{level}"
        values = {}
        for prop in _DENSITY_PROPS:
            found = [_declared(body, prop) for _, body in rules]
            value = next((v for v in found if v), None)
            assert value, (f"N8: tile-{level} never declares --{prop}; a "
                           "level that inherits a floor from another "
                           "level is a cascade, not a setting")
            values[prop] = value
        declared[level] = values

    for prop in _DENSITY_PROPS:
        per_level = [declared[level][prop] for level in _DENSITY_LEVELS]
        assert len(set(per_level)) == 3, (
            f"N8: --{prop} is {per_level}; the three levels must be "
            "distinguishable by the properties the grids read")

    # Comfortable == the layout before the control (the literals this file
    # carried at HEAD: .grid 360px, .gpu-grid 340px, .llama-slots 220px,
    # .gauge-value 2.4rem, and no engine-card grid at all — 100% is one
    # column, which is what the block stack already gives).
    comfortable = declared["comfortable"]
    for prop, before in (("tile-min", "360px"), ("tile-min-gpu", "340px"),
                         ("tile-min-slots", "220px"),
                         ("tile-min-engine", "100%"),
                         ("tile-gauge", "2.4rem")):
        assert comfortable[prop] == before, (
            f"N8: Comfortable's --{prop} is {comfortable[prop]!r}, not the "
            f"{before!r} the layout had before the control existed. "
            "Default means nothing changed.")

    html = _read_index_html()
    code = _js_code(html)
    assert "DENSITY_STORE_PREFIX" in code and "localStorage" in code, (
        "N8: the level must survive reload")
    assert re.search(r"DENSITY_STORE_PREFIX\s*=\s*'tile-density:'", code), (
        "N8: the store key must be one named prefix, not a literal "
        "concatenated at each call site")
    assert "DENSITY_STORE_PREFIX + view" in code, (
        "N8: the key is per VIEW — a single unqualified key makes the "
        "fleet view and every system tab share one setting")
    fallback = _js_block(code, "function tileDensityFor(")
    assert "'comfortable'" in fallback, (
        "N8: an absent or unrecognised stored value must fall back to "
        "today's layout")


def test_n8_a_density_change_resizes_every_chart_holder():
    """N8 (STRUCTURAL): changing level calls ``Chart.resize()`` on every
    holder, and the enumeration is the module state that owns them.

    Chart.js measures its canvas when the instance is built and re-measures
    on a WINDOW resize. A density change moves the container without moving
    the window, so an instance left out of the enumeration keeps drawing at
    the old pixel width — stretched, or blank. The holders are
    ``fleetChart``, ``cpuChart`` and ``memChart`` (assigned with
    ``new Chart(`` / returned by ``makeLineChart``), the ``gpuCharts`` map,
    and one per ``LLMCard`` reached through ``llmCards`` as ``this.chart``.
    FV adds a second card registry: the fleet view's cards live in
    ``fleetLlmCards``, and a tab switch re-measures them too.

    A tab switch is included: the level is per view, so switching tabs can
    move the grid floors as well as which section is visible.

    **M2:** delete the ``chart.resize()`` call → FAIL."""
    html = _read_index_html()
    code = _js_code(html)

    # Anti-vacuity: the holders this file actually constructs.
    assigned = set(re.findall(r"(\w+)\s*=\s*new Chart\(", html))
    assert {"fleetChart", "cpuChart"} <= assigned, (
        f"N8: expected the chart holders to be enumerable from "
        f"`X = new Chart(`; found {sorted(assigned)}")

    resize = _js_block(code, "function resizeAllCharts()")
    for holder in ("fleetChart", "memChart", "cpuChart", "gpuCharts",
                   "llmCards", "fleetLlmCards"):
        assert holder in resize, (
            f"N8: resizeAllCharts does not enumerate {holder}; a holder "
            "left out keeps the pixel width it measured at construction")
    assert re.search(r"\.resize\(\)", resize), (
        "N8: resizeAllCharts enumerates the holders but never calls "
        "resize() on them")

    setter = _js_block(code, "function setTileDensity(")
    assert "resizeAllCharts()" in setter, (
        "N8: the control must re-measure the canvases its new floors just "
        "resized")
    # W30: this was `assert "resizeAllCharts()" in switch` — a substring
    # over the whole body, which stayed green while the re-click exit
    # skipped the resize (the string lives on the OTHER exit). The pin is
    # per exit now.
    switch = _js_block(code, "function selectSystem(")
    offenders = _exits_before_resize(switch)
    assert not offenders, (
        f"N8/W30: density is per view, so every exit from selectSystem can "
        f"change the level and must re-measure the canvases: {offenders}")

    # The initial pass must NOT resize: it runs before the instances below
    # it are constructed, and a Chart.js canvas measures itself correctly on
    # first layout.
    apply_body = _js_block(code, "function applyTileDensity(")
    assert "resizeAllCharts" not in apply_body, (
        "N8: applyTileDensity runs during the initial script pass, before "
        "the chart instances exist")


# A level rule may re-value a custom property or change grid geometry, and
# nothing else. `display` is allowed only as `grid` — the value that creates
# columns, never the one that removes an element.
_DENSITY_ALLOWED_PROPS = {"display", "grid-template-columns", "gap"}


def _density_declaration_offenders(css: str) -> list[str]:
    offenders = []
    for selector, body in _css_rules(css, r"\.tile-(comfortable|compact|dense)\b"):
        for declaration in body.split(";"):
            if not declaration.strip():
                continue
            prop, _, value = declaration.partition(":")
            prop, value = prop.strip().lower(), value.strip()
            if prop.startswith("--"):
                continue
            if prop not in _DENSITY_ALLOWED_PROPS:
                offenders.append(f"{selector}: {prop}: {value}")
            elif prop == "display" and value != "grid":
                offenders.append(f"{selector}: display: {value}")
    return offenders


def test_n8_no_density_level_hides_a_disclosure_or_a_value():
    """N8 (STRUCTURAL): a level rule changes geometry and hides nothing.

    The spec's rule is "hide chrome, never a disclosure". This markup has no
    element that is neither a value, a label, nor a disclosure — the W10
    reporting suffix, the W9 excludes badge, the W11 saturation tooltip and
    the W26 composed title are spans inside the same headers as the text
    beside them. So the enforceable form of that rule is the stricter one: a
    level may only re-value a custom property or change grid geometry. Any
    hiding at all has to update this pin and name what it is hiding, which is
    the conversation the spec asks for rather than a diff nobody notices.

    The disclosure elements are named here as well, so a rule written against
    a selector the scan above does not reach still has to answer for the
    element it touches.

    **M3:** add ``body.tile-compact #llm-summary-reporting { display: none }``
    → FAIL. **M3 (JS variant):** make ``applyTileDensity`` set that element's
    ``style.display`` → FAIL in the executed DOM check."""
    css = _index_css()
    offenders = _density_declaration_offenders(css)
    assert not offenders, (
        f"N8: a density level may only re-value a custom property or change "
        f"grid geometry; it may not hide or restyle: {offenders}. Compact "
        "must hide chrome, never a disclosure or a value.")

    for element in ("llm-summary-reporting", "llm-summary-excluded",
                    "llm-fleet-excluded", "gauge-value"):
        assert not _css_rules(
            css, rf"\.tile-(comfortable|compact|dense)\b[^{{}}]*{element}"), (
            f"N8: a density rule selects {element} at all; every disclosure "
            "and every value renders the same at every level")

    # The density code path must not touch the disclosure elements either:
    # the same defect through JS is the same defect.
    code = _js_code(_read_index_html())
    for name in ("applyTileDensity", "setTileDensity", "tileDensityFor",
                 "resizeAllCharts"):
        body = _js_block(code, f"function {name}(")
        for element in ("llm-summary", "llm-fleet-excluded", "gauge"):
            assert element not in body, (
                f"N8: {name} reaches for {element!r}; a level change is a "
                "geometry change and must not edit what is rendered")
        assert "removeAttribute" not in body and "textContent" not in body, (
            f"N8: {name} edits rendered content; a level change is a "
            "geometry change")

    # The W9 engine-total tile stays a SIBLING of the engine-card grid (W9
    # pins the nesting), so it can never be squeezed into a column beside an
    # engine card at Dense. Its own density comes from the gauge scale.
    assert not _css_rules(css, r"#llm-summary\b[^{}]*\{[^{}]*grid-column"), (
        "N8: the engine-total tile must span, never compete — it is not a "
        "grid item and must not be made one")
    gauge = _css_rules(css, r"^\.gauge-value$")
    assert any("font-size: var(--tile-gauge)" in " ".join(body.split())
               for _, body in gauge), (
        "N8: the gauge type scale must read --tile-gauge, so the "
        "full-width tiles get denser too")


def test_n8_the_engine_cards_reflow_from_the_engine_floor():
    """N8 (STRUCTURAL): the per-engine card container becomes a grid at
    Compact/Dense and stays today's block stack at Comfortable.

    This is the tile the feature exists for: full-size engine cards across N
    boxes are what makes a fleet view unusable before it starts. It is also
    the constraint most likely to be quietly false, because turning block
    children into grid items changes margin collapsing and introduces a row
    gap — so the container is left as a block at Comfortable rather than
    reconstructed with a 100% floor, and the claim is then MEASURED (card
    bounding boxes against the pre-control baseline), not asserted here.

    **M1 (variant):** give the bare ``#llm-cards-container`` rule
    ``display: grid`` → FAIL (Comfortable would stop being today's layout).
    """
    css = _index_css()
    grid_rules = [sel for sel, body in _css_rules(css, r"#llm-cards-container")
                  if re.search(r"display\s*:\s*grid", body)]
    assert grid_rules, (
        "N8: nothing ever makes the engine-card container a grid, so the "
        "control cannot reflow the one tile it was built for")
    for selector in grid_rules:
        assert "tile-comfortable" not in selector, (
            f"N8: {selector} puts the engine cards in a grid at "
            "Comfortable, which is not today's layout")
        assert "tile-compact" in selector and "tile-dense" in selector, (
            f"N8: {selector} must cover both Compact and Dense")
    floors = [floor for _, body in _css_rules(css, r"#llm-cards-container")
              for floor in _minmax_floors(body)]
    assert floors and all("--tile-min-engine" in f for f in floors), (
        f"N8: the engine-card grid must take its floor from "
        f"--tile-min-engine; found {floors}")
    # Compact/Dense floors must be real px floors (a column count above one),
    # while Comfortable's is 100% (one column, which the block stack already
    # gives).
    engine = {}
    for level in _DENSITY_LEVELS:
        for _, body in _css_rules(css, rf"body\.tile-{level}\b"):
            value = _declared(body, "tile-min-engine")
            if value:
                engine[level] = value
    assert engine["comfortable"] == "100%", (
        f"N8: Comfortable's engine-card floor is {engine['comfortable']!r}; "
        "100% is one column, which is what the block stack already is")
    for level in ("compact", "dense"):
        assert engine[level].endswith("px"), (
            f"N8: {level}'s engine-card floor must be a px floor for the "
            f"grid to create more than one column; got {engine[level]!r}")


# ---------------------------------------------------------------------------
# W30 — a CSS parse error, a resize an exit skips, a cosmetic preference
# that can take the page down (templates/index.html)
# ---------------------------------------------------------------------------
# All three defects sit in a file CI never executes, and two of them hid
# behind a pin that asserted the right STRING: `white-space: nowrap` was in
# the stylesheet but outside every selector (so `text-overflow: ellipsis`
# never fired), and `resizeAllCharts()` was in `selectSystem` but on the
# other exit. These pins read structure — brace depth, statement order,
# which block a token sits in — rather than membership.


def _css_scan(css: str) -> tuple[list[str], list[str]]:
    """(``unbalanced``, ``orphans``) for a comment-stripped stylesheet.

    ``unbalanced`` names a brace with no partner: a ``}`` that closes
    nothing, or a ``{`` still open at the end of the block. ``orphans``
    names a declaration at depth 0 — outside every rule, which is the shape
    that costs the browser both the declaration and whatever the stray ``}``
    was attached to.

    An at-rule prelude (``@media (max-width: 768px)``) is not a declaration
    and is skipped; this file has no ``@import``, whose ``url(scheme:…)``
    would look like one to this scan.
    """
    unbalanced: list[str] = []
    orphans: list[str] = []
    depth = 0
    start = 0
    for m in re.finditer(r"[{}]", css):
        head = " ".join(css[start:m.start()].split())
        if (depth == 0 and head and not head.startswith("@")
                and re.search(r"[-\w]+\s*:\s*[^;{}]*;", head)):
            orphans.append(head[:70])
        if m.group(0) == "{":
            depth += 1
        elif depth == 0:
            unbalanced.append(f"stray `}}` after {head[:70]!r}")
        else:
            depth -= 1
        start = m.end()
    tail = " ".join(css[start:].split())
    if depth == 0 and tail and re.search(r"[-\w]+\s*:\s*[^;{}]*;", tail):
        orphans.append(f"end of block: {tail[:70]}")
    if depth:
        unbalanced.append(f"{depth} `{{` left open at the end of the block")
    return unbalanced, orphans


def test_w30_the_stylesheet_parses_balanced_and_holds_no_orphan_declaration():
    """W30 (STRUCTURAL): every `{` in the `<style>` block has its `}`, and
    no declaration sits outside a selector.

    ``white-space: nowrap`` had drifted out of ``.llama-model`` into the gap
    after ``.llama-sub``, followed by a stray ``}``. Per stylesheet error
    recovery the malformed rule is dropped and the stray brace ignored, so
    the declaration applied to NOTHING — and without it ``text-overflow:
    ellipsis`` cannot fire. A grep for the string could not see that; brace
    depth can.

    What this catches: a declaration outside a rule, a ``}`` that closes
    nothing, a ``{`` left open. What it does NOT catch: a declaration in the
    wrong RULE — ``.llama-sub { white-space: nowrap }`` parses perfectly —
    or any semantic error inside a well-formed body. The ellipsis mechanism
    is the next test's job.

    **M2:** re-introduce the stray ``}`` after ``.llama-sub`` → FAIL."""
    unbalanced, orphans = _css_scan(_index_css())
    assert not unbalanced, (
        f"W30: the <style> block does not parse balanced: {unbalanced}. A "
        "browser drops the malformed rule and ignores the stray brace, so "
        "what is written there is applied at no density level")
    assert not orphans, (
        f"W30: these declarations sit outside every rule and are dropped: "
        f"{orphans}")


def _css_declaration(body: str, prop: str) -> str | None:
    """The value *prop* is declared with in a rule body, or None.

    Anchored on ``^``/``;`` so ``overflow`` cannot match inside
    ``text-overflow``."""
    match = re.search(r"(?:^|;)\s*" + re.escape(prop) + r"\s*:\s*([^;]+)",
                      body)
    return match.group(1).strip() if match else None


def test_w30_the_model_name_ellipsis_has_the_declarations_it_needs():
    """W30 (STRUCTURAL): `.llama-model` really truncates, which is the
    mechanism the `.llama-header` comment argues `flex-wrap: wrap` for.

    ``text-overflow: ellipsis`` only fires on a line that cannot wrap. With
    ``overflow: hidden`` and ``text-overflow: ellipsis`` but no
    ``white-space: nowrap``, a long model name wraps to extra lines and the
    header grows with the length of the name — which is what this file
    actually did until W30, while its own comment justified wrapping by the
    ellipsis. The three declarations are therefore pinned as one mechanism,
    not as three strings.

    **M1:** delete ``white-space: nowrap`` from ``.llama-model`` → FAIL.
    **M1 (variant):** revalue it to ``normal`` → FAIL."""
    html = _read_index_html()
    # Anti-vacuity: the class is on a real element (the model-name span).
    assert "llama-model" in html.split("</style>")[1], (
        "W30: nothing outside the stylesheet carries .llama-model, so this "
        "pin would be vacuous")
    rules = _css_rules(_index_css(), r"^\.llama-model$")
    assert rules, "W30: there is no .llama-model rule to pin"
    for selector, body in rules:
        got = {prop: _css_declaration(body, prop)
               for prop in ("white-space", "overflow", "text-overflow")}
        assert got == {"white-space": "nowrap", "overflow": "hidden",
                       "text-overflow": "ellipsis"}, (
            f"W30: {selector} declares {got}; the ellipsis needs all three, "
            "and nowrap is the one that makes text-overflow fire at all")


def _exits_before_resize(body: str) -> list[str]:
    """The exits of *body* that can return before an unconditional resize.

    ``resizeAllCharts()`` counts only at brace depth 0: a resize nested
    inside an ``if`` is skipped by the path that skips the condition, which
    is the same defect wearing a condition. A ``return`` before the first
    depth-0 call is an exit that may have just changed the level
    (``applySelectedView()`` is on every path) and leaves every canvas
    drawing at the pixel width the old level measured.

    A ``return`` belonging to a nested function literal would be reported
    too — the conservative direction, and this body has no callback.
    """
    calls: list[int] = []
    returns: list[int] = []
    depth = 0
    for m in re.finditer(r"[{}]|resizeAllCharts\(\)|\breturn\b", body):
        token = m.group(0)
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
        elif token == "resizeAllCharts()":
            if depth == 0:
                calls.append(m.start())
        else:
            returns.append(m.start())
    if not calls:
        return ["no resizeAllCharts() call at brace depth 0"]
    first = min(calls)
    return [f"return at {i} precedes the resize at {first}"
            for i in returns if i < first]


def test_w30_the_tab_switch_resizes_on_every_exit():
    """W30 (STRUCTURAL): every exit from `selectSystem` re-measures.

    The early return for a re-click of the CURRENT tab calls
    ``applySelectedView()`` — which calls ``applyTileDensity()`` and so CAN
    change the level (a second window on the dashboard, or an edited
    ``tile-density:local``) — and returned without resizing. The old pin,
    ``"resizeAllCharts()" in switch``, is a substring over the whole body
    and the string lives on the other exit, so "skip it on the re-click
    path" stayed green.

    The fix restructures the function so the resize sits on the one path
    through its middle, after the level is applied and before any exit.
    Pinned here: an unconditional (depth-0) resize, reached after
    ``applySelectedView()`` and before every ``return``.

    **M3:** move ``resizeAllCharts()`` below the ``if (!changed) return;``
    → FAIL. **M3 (variant):** delete it → FAIL."""
    code = _js_code(_read_index_html())
    body = _js_block(code, "function selectSystem(")
    offenders = _exits_before_resize(body)
    assert not offenders, (
        f"W30: selectSystem can change the density level and then exit "
        f"without re-measuring the canvases: {offenders}")

    # Anti-vacuity: the body has exits (a body with none would make the
    # order assertion above trivially true), and the level is applied at
    # exactly one place, before the resize that has to follow it.
    assert "return" in body, (
        "W30: selectSystem has no exit; this pin has nothing left to order")
    assert body.count("applySelectedView()") == 1, (
        "W30: more than one applySelectedView() call site means more than "
        "one place the level can change, and one of them may precede the "
        "resize")
    assert body.index("applySelectedView()") < body.index("resizeAllCharts()"), (
        "W30: the resize runs before the level is applied, so it measures "
        "the widths the old level had")


_STORAGE_HELPERS = ("readStoredDensity", "writeStoredDensity")


def test_w30_a_storage_failure_falls_back_instead_of_killing_the_page():
    """W30 (STRUCTURAL): a cosmetic preference cannot take the dashboard down.

    ``applySelectedView()`` runs at TOP LEVEL and reaches
    ``localStorage.getItem``. Storage access throws wherever it is blocked —
    a cookie-blocked iframe, a hardened browser config — and an exception in
    a top-level script stops every line after it: the page renders and never
    updates. Both accesses therefore go through helpers that swallow the
    error, and a failed read reads as "nothing stored", which the existing
    fallback turns into Comfortable.

    Pinned: every ``localStorage.*`` in the script is inside one of the two
    helpers, each call is inside a ``try`` block, and no ``catch`` re-raises.

    **M4:** make a helper re-raise (``catch (err) { throw err; }``) → FAIL.
    **M4 (variant):** drop the try/catch → FAIL."""
    code = _js_code(_read_index_html())
    accesses = list(re.finditer(r"localStorage\.\w+", code))
    assert len(accesses) >= 2, (
        "W30: no storage access found; the level is remembered in "
        "localStorage, so an empty scan is not a pass")

    helpers = {}
    for name in _STORAGE_HELPERS:
        body, start, end = _js_block_span(code, f"function {name}(")
        helpers[name] = (body, start, end)

    for m in accesses:
        owners = [name for name, (_, start, end) in helpers.items()
                  if start <= m.start() < end]
        assert len(owners) == 1, (
            f"W30: {m.group(0)} is "
            + ("outside every guarded helper" if not owners
               else f"in more than one helper: {owners}")
            + "; a bare localStorage access runs from applySelectedView() "
              "at top level, and one exception there stops every line "
              "after it")

    for name, (body, _, _) in helpers.items():
        for m in re.finditer(r"localStorage\.\w+", body):
            guarded = any(start <= m.start() < end for start, end
                          in _js_blocks_after(body, r"\btry\s*\{"))
            assert guarded, (
                f"W30: {name} calls {m.group(0)} outside a try block, so a "
                "blocked storage area throws through it")
        catches = _js_blocks_after(body, r"\bcatch\b[^{]*\{")
        assert catches, (
            f"W30: {name} has no catch block; the access is unguarded")
        for start, end in catches:
            caught = " ".join(body[start + 1:end - 1].split())
            assert "throw" not in caught, (
                f"W30: {name}'s catch re-raises ({caught}); a density "
                "preference must never be able to stop the page")

    # A failed read is "nothing stored", and nothing stored is Comfortable.
    read = _js_block(code, "function readStoredDensity(")
    assert "return null" in read, (
        "W30: a failed read must report nothing stored, so the fallback "
        "below is what the user gets")
    fallback = _js_block(code, "function tileDensityFor(")
    assert "readStoredDensity(DENSITY_STORE_PREFIX + view)" in fallback, (
        "W30: tileDensityFor must read through the guarded helper")
    assert re.search(
        r"DENSITY_LEVELS\.includes\(stored\)\s*\?\s*stored\s*:\s*'comfortable'",
        fallback), (
        "W30: a null or unrecognised stored level must fall back to "
        "Comfortable rather than leave the body with no level class")
    setter = _js_block(code, "function setTileDensity(")
    assert "writeStoredDensity(DENSITY_STORE_PREFIX" in setter, (
        "W30: setTileDensity must write through the guarded helper")


# ---------------------------------------------------------------------------
# FV — engine cards for every box on the fleet view (templates/index.html)
# ---------------------------------------------------------------------------
# Three claims, each with a failure mode that a substring search cannot see.
#
#   1. `gpu.index` is unique WITHIN a host, so two boxes reporting index 0
#      build the same DOM id. W31 corrects what this block originally
#      claimed: the two cards are NEVER in the document at once
#      (`#gpu-container` is inside `#detail-sections`, `updateGPUs` is only
#      ever called with `sysState.selected`, and every detail switch runs
#      `resetDetailCharts()`, which empties the container), so
#      `getElementById`'s first-match rule was never reached and no sequence
#      of tab switches reproduced a mispairing. The scoping is construction
#      hygiene — collision-free by construction, and load-bearing the day the
#      fleet view grows a GPU grid — and the pin reads every id SITE (markup
#      attribute, lookup argument, registry key) because "the string `gpu-`
#      appears" is true of the unscoped version too.
#   2. `resetDetailCharts()` emptied `gpuCharts` — which is exactly what the
#      fix also does, so a pin on the map being empty is green before and
#      after. The pin is on the `destroy()` CALL and on its ORDER relative to
#      the delete, inside the loop that deletes.
#   3. The fleet view reuses `LLMCard` rather than forking a card, names the
#      box on every label, and renders from `sysState` alone. A forked card
#      is how the W9/W10/W11 disclosures end up present in one view and
#      missing in the other; a fleet view that scrapes per box multiplies load
#      against N boxes.
#
# The behavioural half runs locally in node against a DOM stub whose
# getElementById resolves in document order (untracked, same harness shape as
# the W25/W26 checks). It calls `updateGPUs` twice WITHOUT a detail switch to
# force both boxes' cards into one document — a state the page cannot reach —
# so what it observes is that the scanner reads the scope, NOT that a
# mispairing was reproducible. W31 item 3 rewrote the claim this file
# originally shipped with; the harness header says the same. These pins are
# the half that has to hold in CI.

_GPU_ID_MARKUP = re.compile(r'id="([^"]+)"')
_GPU_ID_LOOKUP = re.compile(r"getElementById\(\s*`([^`]*)`")


def test_fv_every_gpu_element_id_is_scoped_by_system():
    """FV item 1 (STRUCTURAL): every id a GPU card builds or looks up carries
    the system key.

    ``gpu-${gpu.index}`` is unique per host, not per fleet, so two boxes both
    reporting index 0 build the same id. **W31 correction:** the original
    docstring asserted that this had already paired one box's numbers onto
    another box's card. It had not, and cannot be made to happen today —
    `#gpu-container` is inside `#detail-sections`, `updateGPUs` is called only
    with `sysState.selected`, and every detail switch runs
    `resetDetailCharts()`, which empties the container, so the document never
    holds two boxes' GPU cards and `getElementById` never has two candidates.
    The scope is construction hygiene: it keeps the id space collision-free by
    construction and forbids the fleet view from inheriting the collision the
    day it grows a GPU grid (DECISIONS.md).

    The pin enumerates the id SITES rather than the id string, because "the
    string `gpu-` appears" is true of the unscoped version too; the executed
    executed check (the untracked FV node harness) forces both boxes' cards
    into one document, which is a state the page cannot reach — it proves the
    scanner reads the scope, nothing more.

    **M1:** ``const scope = gpu.index`` (revert to the unscoped id) → FAIL.
    **M1 (variant):** scope the card id but leave one gauge lookup unscoped
    → FAIL, which is the point of enumerating sites instead of names."""
    code = _js_code(_read_index_html())
    body = _js_block(code, "function updateGPUs(")

    # The scope is one named function, not an expression re-typed per site.
    scope = _js_block(code, "function gpuScope(")
    assert "${sysKey}" in scope and "${index}" in scope, (
        f"FV: gpuScope must interpolate BOTH the system key and the index; "
        f"got {scope.strip()}")
    assert re.search(r"gpuScope\(sysKey, gpu, \w+\)", body), (
        "FV: updateGPUs does not derive its scope from gpuScope() "
        "(W31: the call passes the gpu and its position, so the scope can "
        "fall back when `index` is missing)")

    markup = _GPU_ID_MARKUP.findall(body)
    lookups = _GPU_ID_LOOKUP.findall(body)
    # Anti-vacuity: a GPU card carries ten id-bearing sites plus the card
    # itself, and five lookups before the badges. A scan that found nothing
    # would pass every assertion below.
    assert len(markup) >= 10, (
        f"FV: only {len(markup)} id(s) built in updateGPUs; the card markup "
        "is the subject of this pin, so an empty scan is not a pass")
    assert len(lookups) >= 5, (
        f"FV: only {len(lookups)} getElementById lookup(s) in updateGPUs")

    unscoped = [s for s in markup + lookups if "scope" not in s]
    assert not unscoped, (
        f"FV: these GPU ids are built or looked up WITHOUT the system key: "
        f"{unscoped}. Two boxes both reporting GPU index 0 then share a DOM "
        "id, getElementById returns the first match, and one box's card is "
        "written with the other box's numbers")
    assert "${gpu.index}" not in " ".join(markup + lookups), (
        "FV: a bare ${gpu.index} survives in an id site; scope it")

    # The registry key and the chart canvas are id sites too: a chart keyed
    # by index alone is the same collision one object further out.
    assert "gpuCharts[scope]" in body and "gpuCharts[gpu.index]" not in body, (
        "FV: the GPU chart registry is keyed by index, not by (system, index)")
    assert "card.id = `gpu-${scope}`" in body, (
        "FV: the card's own id is not scoped")

    # Call sites: the scope has to come from the selected system, and a
    # one-argument call would silently pass `gpus` as the system key.
    calls = re.findall(r"updateGPUs\(([^)]*)\)", code)
    two_arg = [c for c in calls if len(c.split(",")) == 2]
    assert len(two_arg) >= 2, (
        f"FV: updateGPUs call sites must pass (system, gpus); found {calls}")
    assert any("sysState.selected" in c for c in two_arg) and any(
        re.search(r"\bname\b", c) for c in two_arg), (
        f"FV: neither call site passes the selected system: {two_arg}")


def test_fv_a_view_switch_destroys_the_chart_before_it_forgets_it():
    """FV item 2 (STRUCTURAL): ``destroy()`` runs before the handle is dropped.

    Clearing ``gpuCharts`` is what the broken version already did — a pin on
    the map being empty is green before the fix and green after it. Chart.js
    keeps every live instance in its own registry, so the instance and its
    canvas survive the forgotten handle for the life of the page. Pre-existing
    and tolerable while one box owned a handful of charts; with engine cards
    for every box on the landing view, tab switching is the common path and
    the leak scales with boxes × engines.

    Pinned: a ``destroy()`` call INSIDE the loop that deletes each
    ``gpuCharts`` key, ordered before the delete, and one per ``llmCards``
    value ordered before the ``clear()``.

    **M2:** delete the ``destroy()`` calls (empty the maps only) → FAIL.
    **M2 (variant):** move ``destroy()`` after the delete → FAIL."""
    code = _js_code(_read_index_html())
    body = _js_block(code, "function resetDetailCharts(")

    assert "gpu-container').innerHTML = ''" in body, (
        "FV: the card container is no longer cleared; the next tick would "
        "find last system's cards in it")

    loop = _js_block(body, "for (const key of Object.keys(gpuCharts))")
    assert ".destroy()" in loop, (
        "FV: the gpuCharts loop deletes the handle without destroying the "
        "instance — the map is emptied and Chart.js still holds the chart")
    assert "delete gpuCharts[" in loop, (
        "FV: the gpuCharts loop destroys but never drops the key")
    assert loop.index(".destroy()") < loop.index("delete gpuCharts["), (
        "FV: destroy() runs after the delete, so it is unreachable for any "
        "key the loop drops")

    assert re.search(r"for \(const card of llmCards\.values\(\)\) "
                     r"card\.destroy\(\);", body), (
        "FV: llmCards is cleared without destroying the cards; "
        "LLMCard.destroy() is also what releases the chart before the DOM "
        "node goes away")
    assert body.index("card.destroy()") < body.index("llmCards.clear()"), (
        "FV: llmCards.clear() runs before the cards are destroyed")
    assert "llmCardsOwner = null" in body, (
        "FV: the owner stamp survives the cards it named, so the next "
        "render thinks a rebuilt set is already there")


# The functions the fleet landing view runs. Anything that reaches the
# network from this set is a request PER BOX per tick.
_FLEET_RENDER_PATH = ("renderFleetLlmCards", "fleetLlmEntries",
                      "updateFleetStrip", "syncFleetChart", "ensureFleetChart",
                      "normalizeLlms", "fleetSum", "systemSumSeries")
_NETWORK_CALLS = ("fetch(", "XMLHttpRequest", "EventSource", "sendBeacon",
                  ".ajax(", "axios")


def test_fv_the_fleet_render_path_issues_no_request_of_its_own():
    """FV item 3 (STRUCTURAL): the fleet view renders from ``sysState``.

    Every value on the landing view already arrives on the one ``/events``
    feed. A fleet view that fetched per box would multiply scrape load
    against N boxes — a bug against the fleet, not a feature — and the
    multiplication is invisible in a two-box demo.

    Pinned: no request construct anywhere in the fleet render path, exactly
    one ``EventSource`` in the whole script (the page's own feed), and the
    fleet card renderer reading its data from ``sysState`` /
    ``detailMetrics()`` rather than from a response.

    **M4:** add ``fetch('/api/metrics?sys=all')`` to ``renderFleetLlmCards``
    → FAIL. **M4 (variant):** add it to ``LLMCard.update`` → FAIL."""
    html = _read_index_html()
    code = _js_code(html)

    for name in _FLEET_RENDER_PATH:
        body = _js_block(code, f"function {name}(")
        for call in _NETWORK_CALLS:
            assert call not in body, (
                f"FV: {name} issues {call}; the fleet view must render from "
                "the payload the existing feed already delivered")

    # The LLMCard class is the fleet card renderer too (next pin), so its
    # update path is part of the fleet render path.
    card = _js_block(code, "class LLMCard {")
    for call in _NETWORK_CALLS:
        assert call not in card, (
            f"FV: LLMCard issues {call}; it renders on the fleet view for "
            "every box at once")

    # Anti-vacuity plus the ceiling: the page has ONE feed and nothing else.
    feeds = re.findall(r"new EventSource\(", code)
    assert len(feeds) == 1, (
        f"FV: {len(feeds)} EventSource constructions; the page owns exactly "
        "one feed, and a second one is a second scrape path")
    assert "new EventSource('/events')" in code, (
        "FV: the one feed must stay the single source the fleet renders from")

    # Where the fleet cards actually read from.
    render = _js_block(code, "function renderFleetLlmCards(")
    assert "sysState.systems" in render, (
        "FV: renderFleetLlmCards no longer enumerates sysState, so it is "
        "getting its fleet from somewhere else")
    assert "fleetLlmEntries(sys)" in render, (
        "FV: the fleet cards must take their entries through "
        "fleetLlmEntries(), the one path that picks the local payload vs a "
        "peer projection")
    entries = _js_block(code, "function fleetLlmEntries(")
    assert "detailMetrics(sys)" in entries, (
        "FV: fleetLlmEntries must reuse detailMetrics() — the same data path "
        "the box's own tab uses — instead of a second one")
    assert "llm_enabled === false" in entries, (
        "FV: a box running --no-llama must contribute no cards")


def test_fv_the_fleet_reuses_the_engine_card_renderer_and_names_its_box():
    """FV item 3 (STRUCTURAL): one card class, and a fleet card says which
    box it is.

    The reuse rule is the one that keeps the W9 exclusion badge, the W10
    reporting suffix, the W11 saturation tooltip, the W26 composed title and
    the W25 per-key note honest: they are rendered by ``LLMCard``, so a fleet
    view that builds its own card is a fleet view that silently lacks them.
    Pinned: the fleet container is filled by ``new LLMCard``, and
    ``renderFleetLlmCards`` contains no card markup of its own.

    The box name is pinned at each place a reader can see it — the header
    chip, the total chart line, and the per-model lines (a Chart.js tooltip
    prints the dataset label, so an unnamed line is an unnamed tooltip). Two
    boxes running the same model have to be tellable apart without clicking.

    **M3:** construct the fleet card without the box name → FAIL.
    **M3 (variant):** drop the ``chartLabel()`` prefix on the per-model lines
    → FAIL. **M3 (fork):** build the fleet card from an innerHTML template
    → FAIL."""
    code = _js_code(_read_index_html())
    render = _js_block(code, "function renderFleetLlmCards(")

    assert re.search(r"new LLMCard\(container,\s*\w+\.sys\)", render), (
        "FV: the fleet card is not constructed with its box name; every "
        "label on it would then read like the box's own tab")
    for fork in ("innerHTML", "createElement", "insertAdjacentHTML"):
        assert fork not in render, (
            f"FV: renderFleetLlmCards builds markup with {fork} — a second "
            "card implementation is how a disclosure ends up present in one "
            "view and missing in the other")
    assert "fleet-llm-cards-container" in render, (
        "FV: the fleet cards have no container of their own")
    # The reconcile order the detail view already pins: exit (chart FIRST).
    assert render.index("card.destroy()") < render.index(
        "fleetLlmCards.delete("), (
        "FV: a fleet card is removed from the map before its chart is "
        "destroyed, which is the leak item 2 closes")

    card = _js_block(code, "class LLMCard {")
    assert "constructor(container, sysLabel)" in card, (
        "FV: LLMCard takes no box name, so the fleet view has nothing to "
        "label with")
    assert "this.sysLabel = sysLabel || null" in card, (
        "FV: the box name must default to none — a detail card belongs to "
        "one box and saying so is noise")
    assert "sysEl.textContent = this.sysLabel" in card, (
        "FV: the header never shows the box name")
    assert "sysEl.style.display = ''" in card, (
        "FV: the box-name chip stays hidden, so the header carries no box")
    assert "selectSystem(this.sysLabel)" in card, (
        "FV: the card header does not click through to that box's tab")

    # One place where a label gains the box name, used by BOTH line kinds.
    label_fn = _js_block(card, "chartLabel(text)")
    assert "${this.sysLabel}" in label_fn, (
        f"FV: chartLabel does not interpolate the box name: {label_fn.strip()}")
    prefixed = re.findall(r"label:\s*this\.chartLabel\(", card)
    assert len(prefixed) >= 2, (
        f"FV: {len(prefixed)} chart label(s) go through chartLabel(); the "
        "total line and the per-model lines are both visible in a tooltip, "
        "so both have to name the box")
    bypassed = [m for m in re.findall(r"label:\s*([^,\n]+)", card)
                if "chartLabel" not in m]
    assert not bypassed, (
        f"FV: these chart labels bypass chartLabel(): {bypassed}")

    # The chip exists in the shipped markup, not only in JS.
    assert 'class="llm-sys"' in _read_index_html(), (
        "FV: the template has no box-name element, so the JS has nothing "
        "to write into")


def test_fv_the_fleet_engine_grid_is_a_density_grid_that_hides_nothing():
    """FV item 3 + N8 (STRUCTURAL): the fleet card grid obeys the density
    rules the per-system grid already obeys.

    Full-size engine cards for every box is exactly the tile N8 exists for,
    and the fleet is its own view key (``tile-density:fleet``), so its level
    is independent of any box's. Two things are pinned: the fleet grid takes
    its floor from ``--tile-min-engine`` and stays a block stack at
    Comfortable like its per-system twin, and no density rule reaches for a
    disclosure — including the new box-name chip, which is the only thing
    distinguishing two boxes on the same model and so is the most tempting
    thing to hide.

    **M3 (density variant):** add ``body.tile-dense .llm-sys { display:none }``
    → FAIL. **M1 (variant):** give the bare ``#fleet-llm-cards-container``
    rule ``display: grid`` → FAIL."""
    css = _index_css()
    fleet = "#fleet-llm-cards-container"
    grid_rules = [sel for sel, body in _css_rules(css, re.escape(fleet))
                  if re.search(r"display\s*:\s*grid", body)]
    assert grid_rules, (
        "FV: nothing ever makes the FLEET engine-card container a grid, so "
        "the density control cannot reflow the densest tile on the page")
    for selector in grid_rules:
        assert "tile-comfortable" not in selector, (
            f"FV: {selector} puts the fleet cards in a grid at Comfortable, "
            "which is not today's layout")
        assert "tile-compact" in selector and "tile-dense" in selector, (
            f"FV: {selector} must cover both Compact and Dense")
    floors = [floor for _, body in _css_rules(css, re.escape(fleet))
              for floor in _minmax_floors(body)]
    assert floors and all("--tile-min-engine" in f for f in floors), (
        f"FV: the fleet engine grid must read --tile-min-engine; found {floors}")

    # The fleet is a VIEW key, so its level is remembered independently.
    code = _js_code(_read_index_html())
    assert "DENSITY_STORE_PREFIX + sysState.selected" in code, (
        "FV: the density store must stay keyed by the selected view, of "
        "which 'fleet' is one")

    # No level hides the box name or any other disclosure.
    for element in ("llm-sys", "llm-fleet-excluded", "llm-summary-reporting",
                    "gauge-value"):
        assert not _css_rules(
            css, rf"\.tile-(comfortable|compact|dense)\b[^{{}}]*{element}"), (
            f"FV: a density rule selects {element}; every disclosure and "
            "every value renders the same at every level")


# ---------------------------------------------------------------------------
# W31 — a truncated name with no tooltip, another box's numbers under the
# wrong tab, a rationale that was wrong, and the fleet cards that never died
# (templates/index.html)
# ---------------------------------------------------------------------------
# Items 1 and 2 are user-visible wrong information, so each pins the STATE
# (what the reader ends up seeing), not the statement that produces it today.
# Item 3 pins the fallback the reviewer found beside the corrected rationale.
# Item 5 pins the construction rule the W31 Chart.js measurement (untracked
# working notes) proved necessary.

# The detail surfaces that keep their text when a tab switch renders nothing.
# Every one of these ids must exist in the markup: a clear that names invented
# ids passes every assertion below and fixes nothing.
_DETAIL_SURFACES = ("cpu-val", "mem-val", "mem-detail", "swap-val",
                    "swap-label", "swap-io", "host-health-line",
                    "llm-summary-gen", "llm-summary-prompt",
                    "llm-summary-active", "llm-summary-queued",
                    "llm-summary-deferred")


def test_w31_the_model_tooltip_carries_the_full_name_without_model_path():
    """W31 item 1 (STRUCTURAL): the tooltip is the recovery path for the
    ellipsis, so it carries the full model name on EVERY backend.

    W30 made ``text-overflow: ellipsis`` live for the first time (its own pin
    holds the three declarations in ``.llama-model``), and that turned a
    wrapping, fully readable name into one truncated line. The only recovery
    path was ``modelEl.title`` — which ``LLMCard.update`` set from
    ``m.model_path``, a key emitted ONLY by llama's ``/props``
    (``collectors/llm.py:532-535``). On vLLM, LiteLLM, strata and saber the
    reader got ``meta-llama/Llama-3.1-70B-Ins…`` and nothing on hover.

    Pinned: the name the reader sees and the name the tooltip holds come from
    ONE value, the title assignment is unconditional, and its no-``model_path``
    arm is that full name (the path is appended when present, never
    substituted for it). The existing CSS pin cannot see any of this — it
    checks that truncation happens, which is exactly why the tooltip has to
    survive it.

    **M1:** restore ``if (m.model_path) modelEl.title = m.model_path; else
    modelEl.removeAttribute('title');`` → FAIL.
    **M1 (variant):** keep the unconditional assignment but title it
    ``m.model_path || '–'`` → FAIL, because the no-path arm is the point."""
    html = _read_index_html()
    code = _js_code(html)
    body = _js_block(code, "update(m, displayName, tstate)")

    # Anti-vacuity: the truncation W30 pinned is still live, so the tooltip
    # is load-bearing rather than decorative.
    css = _index_css()
    model_rule = [b for sel, b in _css_rules(css, r"\.llama-model")
                  if "text-overflow" in b]
    assert model_rule, (
        "W31: .llama-model no longer truncates; if the ellipsis is gone this "
        "pin's premise is gone with it and both need rewriting together")

    # One value feeds the visible text and the tooltip, so they cannot drift.
    assert re.search(r"const modelName = m\.model != null \? m\.model : '–';",
                     body), (
        "W31: the model name is not derived once; the tooltip and the text "
        "would then be two expressions that can disagree")
    assert re.search(r"modelEl\.textContent = modelName;", body), (
        "W31: the card no longer renders the derived name")

    titles = re.findall(r"modelEl\.title\s*=\s*([^;]+);", body, flags=re.S)
    assert len(titles) == 1, (
        f"W31: {len(titles)} assignments to the model tooltip; exactly one, "
        "unconditional, is what keeps a backend without model_path readable")
    expr = " ".join(titles[0].split())
    assert "modelName" in expr and "m.model_path" in expr, (
        f"W31: the tooltip expression {expr!r} does not carry the full name "
        "plus the path when there is one")
    assert re.search(r":\s*modelName\s*$", expr), (
        f"W31: the no-model_path arm of {expr!r} is not the full name — that "
        "arm is the vLLM/LiteLLM/strata/saber card, four of five backends")
    assert not re.search(r"if\s*\(\s*m\.model_path\s*\)", body), (
        "W31: the tooltip is conditional on model_path again; model_path is "
        "llama-only, so the other four backends truncate with nothing on hover")


def test_w31_a_tab_switch_without_metrics_clears_the_detail_surfaces():
    """W31 item 2 (STRUCTURAL): a box with no metrics shows no box's numbers.

    ``selectSystem`` ran ``resetDetailCharts()`` — which destroys the GPU and
    engine cards — and then stopped, because ``if (s && s.metrics)`` is false
    for a box down past the stale hold. Everything the detail view renders
    OUTSIDE those two containers kept its text: CPU %, Memory %, the memory
    detail line, Swap, Host Health, and the whole W9 tile including its
    ``<h2>`` reading "All engines — <the box you were just on>". Click a
    red-dotted peer tab and that is the screen: blank GPU and engine areas
    under the new tab, with the previous box's numbers still printed. FV made
    tab switching the common path and the fleet view the landing view, so this
    stopped being theoretical.

    Pinned: the clear runs on the no-metrics path (the ``else`` arm, after the
    destroy), every surface named above returns to the markup's own '–', the
    two cards with nothing to say are hidden, and the W9 heading is rebound to
    the system that was selected.

    **M2:** restore the early return without clearing (delete the ``else``
    arm) → FAIL.
    **M2 (variant):** clear the values but leave ``#llm-summary-sys`` alone →
    FAIL, because the heading is the loudest instance of the defect."""
    html = _read_index_html()
    code = _js_code(html)
    for surf in _DETAIL_SURFACES + ("llm-summary-sys", "swap-card",
                                    "host-health-card", "llm-summary"):
        assert f'id="{surf}"' in html, (
            f"W31: #{surf} is not in the markup; the clear below would be "
            "resetting an id that never renders")

    sel = _js_block(code, "function selectSystem(")
    assert re.search(r"const sm = s && s\.metrics \? detailMetrics\(name\) : null;",
                     sel), (
        "W31: selectSystem no longer resolves metrics through one test; the "
        "clear has to hang off the same condition that skips the render")
    assert re.search(r"\}\s*else\s*\{\s*clearDetailSurfaces\(name\);\s*\}", sel), (
        "W31: nothing clears the detail surfaces when there are no metrics; "
        "resetDetailCharts() only empties the GPU and engine containers, so "
        "CPU/Memory/Swap/Host Health and the W9 tile keep the previous box's "
        "text under this box's tab")
    assert sel.index("resetDetailCharts()") < sel.index("clearDetailSurfaces(name)"), (
        "W31: the clear runs before resetDetailCharts(), so a later reset can "
        "still leave a card behind holding the old values")

    clear = _js_block(code, "function clearDetailSurfaces(")
    for surf in _DETAIL_SURFACES:
        assert f"'{surf}'" in clear, (
            f"W31: clearDetailSurfaces never resets #{surf}; it is one of the "
            "surfaces that keeps another box's number")
    assert re.search(r"el\.textContent = '–';", clear), (
        "W31: the surfaces are not returned to the markup's own '–' glyph")
    assert "document.getElementById('llm-summary-sys').textContent = sys" in clear, (
        "W31: the W9 heading keeps the box that was on screen before")
    for card in ("swapCard", "healthCard", "summary"):
        assert re.search(rf"{card}\.style\.display = 'none'", clear), (
            f"W31: {card} stays visible with no data behind it")


def test_w31_gpu_scope_falls_back_to_position_when_index_is_missing():
    """W31 item 3 (STRUCTURAL): a GPU with no ``index`` still gets its own id.

    ``gpuScope`` interpolated ``gpu.index`` with no fallback, so a payload
    carrying two GPUs without ``index`` produced ``gpu-A-undefined`` twice.
    **W32 correction:** W31 said the second card overwrote
    ``gpuCharts[scope]`` and leaked the first chart. It cannot — that
    assignment sits inside ``updateGPUs``' ``if (!card)``, so the second GPU
    finds the card the loop just created, skips construction, and writes its
    gauges into the FIRST GPU's card. A mislabelling defect, not a leak (the
    same one the positional-renumbering path produces; see
    ``test_w32_gpu_card_header_names_the_gpu_whose_numbers_it_shows``).
    Every collector sets ``index`` today, which is exactly why this is a
    fallback rather than a fix — and the title, unlike the id, had no fallback
    at all until W32, so this payload rendered "GPU undefined · …".

    Pinned: the fallback lives in ONE named helper so no call site can forget
    it, it distinguishes a missing index from index ``0``, ``gpuScope`` derives
    its id through that helper, and ``updateGPUs`` passes the position it
    enumerates.

    **M3:** ``const index = gpu.index;`` (drop the fallback) → FAIL: two GPUs
    with no index collide at one id again.
    **M3 (variant):** ``gpu.index || position`` → FAIL, because GPU 0 is a
    real index and would fall through to its position.

    W32 moved the expression out of ``gpuScope`` into ``gpuIndex``, because the
    card TITLE needs the same resolved value and a second spelling of the
    fallback is how the two drift apart. The pin follows the rule to its new
    home rather than loosening: the ``!= null`` test and the ``position``
    fallback are asserted on ``gpuIndex``, and ``gpuScope`` must delegate."""
    code = _js_code(_read_index_html())
    index = _js_block(code, "function gpuIndex(")
    assert re.search(r"gpu && gpu\.index != null \? gpu\.index : position", index), (
        f"W31: gpuIndex has no fallback that keeps index 0; got {index.strip()}")

    scope = _js_block(code, "function gpuScope(")
    assert "${sysKey}" in scope and "${index}" in scope, (
        f"W31: gpuScope must still interpolate both parts; got {scope.strip()}")
    assert re.search(r"gpuIndex\(gpu, position\)", scope), (
        "W31: gpuScope no longer derives its index from the one fallback "
        "helper, so a call site can disagree with the id about which index "
        "a GPU is at")

    body = _js_block(code, "function updateGPUs(")
    assert re.search(r"gpuScope\(sysKey, gpu, position\)", body), (
        "W31: updateGPUs does not hand gpuScope the gpu and its position")
    assert "gpuScope(sysKey, gpu.index)" not in body, (
        "W31: a call site still passes the raw index, bypassing the fallback")
    assert re.search(r"for \(const \[position, gpu\] of [\w.]+\.entries\(\)\)", body), (
        "W31: updateGPUs does not enumerate positions, so there is nothing "
        "for the fallback to fall back to")


def test_w31_leaving_the_fleet_view_destroys_its_engine_cards():
    """W31 item 4 (STRUCTURAL): the fleet exit destroys, like the detail exit.

    ``renderFleetLlmCards()`` reconciles against the CURRENT payload, so it is
    the only thing that ever destroys a fleet card — and it never runs again
    once you are on a box's tab. Both card sets then live at once: the detail
    set sits frozen-but-live while the reader is on the fleet view, every
    ``resizeAllCharts()`` fan-out walks both, and at N boxes × M engines the
    landing view holds N×M Chart instances with no bound (density reduces
    size, never count — logged in the untracked backlog).

    Pinned: ``resetFleetCards()`` destroys before it clears, and is called on
    the detail path — after the fleet branch's early return, so entering the
    fleet view never throws away the set it is about to render into.

    **M4:** remove the ``resetFleetCards()`` call → FAIL.
    **M4 (variant):** ``fleetLlmCards.clear()`` without ``destroy()`` → FAIL,
    which is the leak FV item 2 already named."""
    code = _js_code(_read_index_html())
    sel = _js_block(code, "function selectSystem(")
    assert "resetFleetCards()" in sel, (
        "W31: nothing destroys the fleet cards on leaving the fleet view; "
        "both card sets stay live at once and every resize walks both")
    assert sel.index("renderFleetLlmCards();") < sel.index("resetFleetCards()"), (
        "W31: resetFleetCards() runs on the fleet ENTER path, before "
        "renderFleetLlmCards() — it belongs on the detail path only")

    reset = _js_block(code, "function resetFleetCards(")
    assert re.search(r"for \(const card of fleetLlmCards\.values\(\)\) "
                     r"card\.destroy\(\);", reset), (
        "W31: the fleet cards are not destroyed; LLMCard.destroy() is also "
        "what removes the card's root from the container")
    assert reset.index("card.destroy()") < reset.index("fleetLlmCards.clear()"), (
        "W31: the map is cleared before the cards are destroyed, so the "
        "instances survive the handle — the FV item 2 leak")


def test_w31_no_chart_is_handed_the_shared_chart_defaults_plugins():
    """W31 item 5 (STRUCTURAL): ``chartDefaults`` is a template, never a live
    options object.

    **W32 correction — what was actually measured.** The W31 docstring recorded
    a probe that compared an options SUB-object against a ``Chart`` INSTANCE,
    and built a story on the answer. It answers false whatever Chart.js does
    internally, so nothing derived from it was a measurement. The tracked
    re-measurement is
    ``documentation/evidence/w32_chartjs_options_probe.mjs`` — real headless
    Chrome, the real vendored Chart.js 4.5.1, a sentinel key written THROUGH
    ``chart.options.plugins.<key>`` and read back off the object that was handed
    to the constructor (never off ``chart.options``). It found: ``chart.options``
    is not the object you passed and neither is ``chart.options.plugins``, at any
    depth; a write through ``chart.options`` DOES land in the object you passed;
    a chart whose options share that ``plugins`` object resolves the write —
    which is the pre-fix shape, because ``{...chartDefaults}`` copies the
    ``plugins`` REFERENCE — and a chart with its own ``plugins`` object does not.
    That is non-identity at every depth plus write-through to the retained
    object. It is NOT a finding of "proxy": non-identity alone does not
    establish one, and this pin does not need one.

    **What the probe extracts, and what it therefore cannot guard (W33).** It
    pulls the ``chartDefaults`` literal and ``makeLineChart`` out of this
    template at run time, but the "shipped shape" rows (2b, 3a) measure the
    probe's OWN one shipped-shape sibling — ``passedToB = {plugins:
    {...chartDefaults.plugins}}``, written in the probe. Delete ``plugins:
    {...chartDefaults.plugins}`` from ``makeLineChart``, or replace it with the
    forbidden ``plugins: chartDefaults.plugins``, and every row the probe prints
    is byte-identical. The probe is evidence about Chart.js; guarding the
    template is THIS pin's job alone.

    It also refuted the W31 sentence claiming the last ``LLMCard.setSeries`` of
    a tick retargeted the tooltip on a sibling chart: both writers in this file
    REPLACE ``plugins.legend``, and the probe compared a sibling chart's resolved
    ``plugins.tooltip`` BY VALUE across such a replacement and found it
    unchanged. A shared ``legend`` object cannot change a tooltip, and there is
    no writer of ``plugins.tooltip`` anywhere in the template — that structural
    fact is the load-bearing half of the refutation.

    **The invariant (DECISIONS.md), and why the pin is shaped like this.** The
    shallow spread separates the ``plugins`` objects, so a REPLACEMENT of
    ``plugins.legend`` stays local; it copies the REFERENCE to
    ``plugins.legend``, so a write BELOW that key lands in the one legend object
    every chart reads — the probe saw a ``legend.display`` write through one
    chart come back off two others. Row 3d is what excludes ``Chart.defaults``:
    ``Chart.defaults.plugins.legend.display`` still reads ``true`` after the
    write. (Row 3c, the control chart that never touched the literal, does NOT
    exclude it: it reads the raw object passed in, which nothing writes, so it
    reads ``D-own`` by construction and would read ``D-own`` under a
    global-registry theory too — an own value always wins.) Hence: replace the
    sub-object, never mutate it. A deep clone is equally correct and is now
    ACCEPTED — the W31 pin demanded the literal shallow-spread shape and
    therefore forbade the deeper fix, which is the defect W32 fixes here.

    Pinned: every construction site that reaches ``chartDefaults`` owns its
    ``plugins`` object (spread, ``Object.assign({}, …)``, or a deep clone),
    nothing hands ``plugins`` over by reference, no site assigns below
    ``chart.options.plugins.<key>``, and the two replacement writers that
    motivated the rule are still there (anti-vacuity — a scan of an empty page
    proves nothing).

    **This is a spelling scanner: documented, not enforceable.** It catches the
    three regressions W32 named and nothing else. Every one-step indirection
    stays GREEN, because the scan reads assignment shapes, not data flow:
    ``const {legend} = chart.options.plugins; legend.display = false``;
    ``Object.assign(chart.options.plugins.legend, {…})``; bracket notation
    (``chart.options.plugins['legend'].display = false``,
    ``for (const k of ['legend']) chart.options.plugins[k] = {}``); a helper
    taking the sub-object as a parameter; ``delete
    chart.options.plugins.legend``; and mutating the template directly
    (``chartDefaults.plugins.legend.display = true``). It binds a careless
    revert, not a writer that takes one step of indirection. Do not read a green
    run as "no chart mutates the shared literal" — DECISIONS.md states the rule
    because the suite cannot enforce it.

    **M5:** revert ``makeLineChart`` to ``options: chartDefaults`` → FAIL.
    **M5 (variant):** drop the ``plugins`` line from ``ensureFleetChart`` → FAIL.
    **M2 (W32):** ``plugins: structuredClone(chartDefaults.plugins)`` → GREEN.
    **M3 (W32):** add ``chart.options.plugins.legend.labels.padding = 4`` → FAIL.
    **M3 (W32 variant):** ``chart.options.plugins = chartDefaults.plugins``
    → FAIL.
    **W33 M5:** ``plugins: Object.assign({}, chartDefaults.plugins)`` and
    ``plugins: {...structuredClone(chartDefaults.plugins)}`` → GREEN. Both are
    correct copies; the W32 regex demanded two exact spellings and reded them."""
    code = _js_code(_read_index_html())

    # An assignment operator that is not a comparison: bare `=`, the compound
    # forms, and the logical-assignment forms.
    assign = r"\s*(?:[+\-*/&|^]|\|\||&&|\?\?)?=(?!=)"

    replacers = re.findall(rf"chart\.options\.plugins\.(\w+){assign}", code)
    assert len(replacers) >= 2, (
        f"W31: {len(replacers)} writer(s) assign into chart.options.plugins; "
        "this pin exists because syncFleetChart and LLMCard.setSeries do")

    # W32: the write the invariant forbids — anything BELOW a key, which lands
    # in the sub-object the shallow spread copied by reference. The W31 scan
    # could not see it, so the writer count stayed 2 with a level-3 writer in
    # the tree.
    deep = re.findall(rf"chart\.options\.plugins\.\w+(?:\.\w+)+{assign}", code)
    assert not deep, (
        f"W32: {len(deep)} assignment(s) BELOW chart.options.plugins.<key>: "
        f"{deep}. Every chart built off chartDefaults aliases the same "
        "plugins.legend object, so a mutation there is a mutation everywhere; "
        "replace the sub-object instead (DECISIONS.md)")

    # …and the whole-object handoff, which re-shares everything at once: an
    # assignment to `plugins` itself, or a construction site that names the
    # shared object instead of copying it.
    handoff = re.findall(rf"chart\.options\.plugins{assign}", code)
    assert not handoff, (
        f"W32: {len(handoff)} whole-object handoff(s) into "
        f"chart.options.plugins: {handoff}")

    # W33: any expression that produces a NEW plugins object is a copy — the
    # W32 regex listed two exact spellings and therefore reded correct code:
    # `Object.assign({}, chartDefaults.plugins)` and
    # `{...structuredClone(chartDefaults.plugins)}` are both fine. What stays
    # red is handing over the shared object itself (`plugins: chartDefaults.plugins`
    # — caught by `shared` above), which no copy form can accidentally become.
    own_plugins = re.compile(
        r"plugins:\s*(?:\{[^{}]*\.\.\.[^{}]*chartDefaults\.plugins[^{}]*\}"
        r"|structuredClone\(\s*chartDefaults\.plugins\s*\)"
        r"|Object\.assign\(\s*\{\s*\}\s*,\s*chartDefaults\.plugins\s*\))")
    shared = re.findall(r"plugins:\s*chartDefaults\.plugins\b", code)
    assert not shared, (
        f"W32: {len(shared)} construction site(s) hand chartDefaults.plugins "
        "over by reference instead of copying it")

    sites = {
        "makeLineChart": _js_block(code, "function makeLineChart("),
        "ensureFleetChart": _js_block(code, "function ensureFleetChart("),
        "LLMCard constructor": _js_block(code, "constructor(container, sysLabel)"),
    }
    for name, body in sites.items():
        assert own_plugins.search(body), (
            f"W31: {name} builds a chart off chartDefaults without its own "
            "plugins object (a spread or a deep clone both qualify), so a "
            "write through chart.options.plugins lands in the shared literal "
            "every other chart reads")
    assert "options: chartDefaults," not in code, (
        "W31: a site hands out the defaults object itself; that chart "
        "IS the shared literal, and the Memory card inherits whoever writes "
        "into it first")

    # The two charts that already own a plugins literal must keep owning it.
    for name in ("buildCpuChart", "makeGpuChart"):
        body = _js_block(code, f"function {name}(")
        assert re.search(r"plugins:\s*\{", body), (
            f"W31: {name} no longer declares its own plugins object")


def test_w32_gpu_card_header_names_the_gpu_whose_numbers_it_shows():
    """W32 item 3 (STRUCTURAL): a GPU card's ``<h3>`` is rewritten every tick.

    ``collectors/gpu.py:1133-1134`` renumbers the merged GPU list on every
    scrape (``for i, gpu in enumerate(kept): gpu["index"] = i``), so ``index``
    is POSITIONAL, not physical: it shifts whenever the merged list changes
    shape — the NVIDIA chain answers nothing on one tick, the 30 s AMD negative
    cache flips a mixed box between "both vendors" and "NVIDIA only", the
    BDF-collision guard drops a card on one tick and not the next. The card was
    reused by id and its title written ONLY inside ``if (!card)``, with no other
    h3 write anywhere in the file, so when the physical card behind
    ``gpu-nas-0`` changed the header kept naming the old GPU while every gauge
    below it read the new one. Label says X, value is Y — the class
    DECISIONS.md names.

    The same renumbering is what makes the mixed ``[{index: 1}, {no index}]``
    collision bite: both GPUs resolve to ``${sys}-1``, and the second one does
    NOT overwrite ``gpuCharts[scope]`` (that assignment is inside ``if (!card)``,
    and ``resetDetailCharts()`` is the only thing that empties the container —
    it destroys and deletes every handle, so no reachable path assigns over a
    live one). The second GPU finds the card the loop just made and writes its
    gauges into the FIRST GPU's card. W32 checked that before writing a
    ``destroy()`` guard for a path that does not exist.

    Pinned: the title is built from the SAME resolved index the id uses (so the
    payload the positional fallback exists for cannot render "GPU undefined ·
    …"), it is written into an id-scoped ``<h3>``, and — W34 — the write is
    pinned by PROPERTY: reachable on every iteration of the GPU loop with no
    condition guarding it, and writing the value the create path seeds.

    **W34 — why the property replaced the spelling.** The W32/W33 pin accepted
    any refresh that sat outside the create block, so moving the statement into
    ``else if (card.dataset.pci !== identity)`` left the suite at 483 passed
    (measured, not predicted). A conditional refresh is the W32 defect in a new
    costume: a card created on a degraded tick — pynvml's ``"Unknown GPU"`` at
    ``collectors/gpu.py:249-250``, or a name that changes while the BDF holds —
    never re-reads its own header. Two further axes were spelling-pinned and
    are pinned by property now: the lookup had to be exactly
    ``document.getElementById(`gpu-title-${scope}`)`` (a ``byId()`` helper or a
    selector reddened it), and the right-hand side had to be the identifier
    ``title`` (inlining the template literal reddened it). What is pinned is
    that the target is the element whose id is built from this iteration's
    ``scope``, and that the value written is the value the create path seeds.

    **M4:** delete the update-path write → FAIL (header never refreshes).
    **M5:** move it inside ``if (!card)`` → FAIL (creation-only, the defect).
    **W34 M5:** move it into the ``else if (card.dataset.pci !== identity)``
    branch → FAIL. It was GREEN under the W33 pin; that green was the hole.
    **M5 (variant):** ``GPU ${gpu.index}`` in the title → FAIL, the raw index
    the fallback was added for renders "undefined".
    **W34 M5 (control):** rename ``title``, resolve the header into a local, or
    inline the template literal at BOTH the seed and the refresh → GREEN."""
    code = _js_code(_read_index_html())
    body, _, _ = _js_block_span(code, "function updateGPUs(")

    # The index the title and the id must agree on.
    assert re.search(r"const index = gpuIndex\(gpu, position\);", body), (
        "W32: updateGPUs does not resolve the index through gpuIndex(), so "
        "the title and the id can disagree about which index a GPU is at")
    assert "GPU ${gpu.index}" not in body, (
        "W32: the title still interpolates the raw gpu.index; on the payload "
        "the positional fallback exists for it renders 'GPU undefined · …'")

    # The h3 is addressable, and the create path seeds it.
    assert 'id="gpu-title-${scope}"' in body, (
        "W32: the <h3> has no scoped id, so the update path cannot find it")

    # The loop the refresh has to be reachable inside, and every write to the
    # scoped header within it.
    loop = _js_block(body, "for (const [position, gpu] of report.gpus.entries())")
    refreshes = _gpu_header_refreshes(loop)
    assert refreshes, (
        "W32: nothing refreshes the GPU card header on the update path, so a "
        "card reused under a new physical GPU keeps the old GPU's name while "
        "its gauges read the new one")

    # THE PROPERTY: reachable on EVERY iteration, with nothing guarding it.
    # "Somewhere outside the create block" is what W33 pinned, and a refresh
    # sitting in the identity branch satisfies it while refreshing nothing on
    # the ticks the identity holds — which is most of them.
    nested = _js_blocks_after(loop, r"\{")

    def guarded(offset: int) -> bool:
        return any(open_at < offset < close for open_at, close in nested)

    unguarded = [start for start, _ in refreshes if not guarded(start)]
    assert unguarded, (
        "W34: every GPU-header refresh sits inside a condition, so a card "
        "created on a degraded tick keeps a stale header for as long as the "
        "condition stays false")
    early = [m.start() for m in
             re.finditer(r"\b(?:continue|return|throw)\b", loop[:min(unguarded)])
             if not guarded(m.start())]
    assert not early, (
        "W34: an unconditional continue/return/throw precedes the header "
        "refresh, so the iterations it skips never reach it")

    # THE VALUE: the update writes what the create path seeds, whatever either
    # is called. Two paths that disagree about the value is the defect; two
    # paths that disagree about the identifier is not.
    seed = re.search(
        r"<h3 id=\"gpu-title-\$\{scope\}\">\s*\$\{(.+?)\}\s*</h3>", loop)
    assert seed, (
        "W32: the create path no longer seeds the header from an interpolated "
        "value, so there is nothing for the update path to agree with")
    seeded = _js_resolve(loop, seed.group(1))
    assert any(_js_resolve(loop, rhs) == seeded for _, rhs in refreshes), (
        "W34: the header refresh writes a different value than the one the "
        "create path seeds, so the two paths can name different GPUs")
    assert "${index}" in seeded and "gpu.name ||" in seeded, (
        "W32: the header value is not built from the resolved index with a "
        "name fallback")


# The scoped ``<h3>``: an id built from the same ``scope`` as the card. The
# lookup FORM is free — ``getElementById``, a ``byId`` helper, a concatenated
# selector — because what makes it THE header is the id (W34).
_GPU_HEADER_ID = re.compile(r"gpu-title-\$\{scope\}|['\"]gpu-title-['\"]\s*\+")
_GPU_TEXT_WRITE = re.compile(r"(?:\?\.|\.)\s*textContent\s*=\s*")


def _js_resolve(block: str, expr: str, depth: int = 0) -> str:
    """*expr* with every locally bound identifier replaced by its value.

    Lets a pin compare what two paths WRITE rather than what they are CALLED:
    a renamed local or an inlined literal stays green, a different value does
    not. Bounded, because a self-referential binding has no normal form."""
    expr = expr.strip()
    if depth >= 4 or not re.fullmatch(r"[A-Za-z_$][\w$]*", expr):
        return expr
    m = re.search(rf"(?:const|let|var)\s+{re.escape(expr)}\s*=\s*(.+?);", block, re.S)
    return expr if not m else _js_resolve(block, m.group(1), depth + 1)


def _gpu_header_refreshes(loop: str) -> list[tuple[int, str]]:
    """``(line start, right-hand side)`` for every GPU-header write in *loop*.

    A write counts when its target resolves to the ``gpu-title-${scope}``
    element — assigned directly, or through the local the lookup was stored in.
    Offsets, not matches, so the caller can ask WHICH block a refresh sits in —
    the same question :func:`_js_block_span` answers for a token."""
    found: list[tuple[int, str]] = []
    for m in _GPU_TEXT_WRITE.finditer(loop):
        line_end = loop.find("\n", m.end())
        rhs = loop[m.end():line_end if line_end >= 0 else len(loop)].split(";")[0]
        line_start = loop.rfind("\n", 0, m.start()) + 1
        lhs = loop[line_start:m.start()]
        if not _GPU_HEADER_ID.search(lhs):
            target = lhs.strip()
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", target):
                continue
            alias = re.search(
                rf"(?:const|let|var)\s+{re.escape(target)}\s*=\s*([^;]+);", loop)
            if not alias or not _GPU_HEADER_ID.search(alias.group(1)):
                continue
        found.append((line_start, rhs.strip()))
    return found


def test_w33_update_gpus_reconciles_the_container_and_resets_a_spliced_series():
    """W33 item 1 (STRUCTURAL): a GPU card comes down when its GPU stops being
    reported, and its trend line is cleared when the physical card under a
    surviving scope changes.

    ``collectors/gpu.py:1133-1134`` renumbers the merged list every scrape, so
    ``index`` is positional. On a mixed box the tick where the NVIDIA chain
    answers nothing turns ``[nv0, amd0]`` (indices 0, 1) into ``[amd0]``
    (index 0). W32 made the header follow that change; this pin covers the two
    things W32 left open, which together were worse than the header defect it
    fixed:

    * ``updateGPUs`` only ever CREATED and UPDATED. ``gpu-nas-1`` was never
      touched again, so the operator kept looking at a third card for a
      two-GPU box, frozen at the last tick that reported it, with no staleness
      marker on it, for as long as they stayed on the tab.
    * ``gpuCharts['nas-0']`` is the SAME handle across that tick, so the trend
      line plotted the RTX's samples followed by the R9700's as one continuous
      series with no discontinuity marker. The header was honest about the
      current value while the chart beneath it spliced two physical cards —
      the label-says-X-value-is-Y class one level down, and the reason the W32
      header fix alone was not enough.

    Pinned: the scopes the reconcile works from are resolved up front from
    ``gpuReport`` through ``gpuScope`` (W34: from the HELD list, not the raw
    tick); every ``gpuCharts`` handle not in that set is destroyed
    (destroy BEFORE the delete, the FV item 2 order) and every card element not
    in it is removed, both BEFORE the create/update loop, the same
    exit-then-enter shape as ``renderLLMCards``/``renderFleetLlmCards``; the
    physical card under a scope is stashed on ``card.dataset.pci`` from
    ``gpuIdentityFor``, which normalizes the BDF the way the server's dedupe key
    ``_normalize_bdf`` does and falls back to the index when there is no BDF
    (JetPack's single SoC GPU, index-0-stable); and when that identity changes
    under a surviving scope the series is cleared rather than continued.

    The behavioural half is EXECUTED, in CI, by the tracked harness at
    ``documentation/evidence/w34_gpu_reconcile_harness.mjs`` — a DOM stub plus
    ``node:vm``, no browser and no Chart.js, so unlike the options probe it has
    no host dependency. ``test_w34_evidence_harness_executes_the_gpu_surface``
    runs it and requires the verdict; these pins are the half that holds
    whatever node does or does not exist on the runner.

    **W33 M1:** the harness's departed-GPU scenario → PASS (one card, series
    ``[11]``, not ``[42, 11]``).
    **W33 M2:** delete the two reconcile loops → FAIL (the departed card stays).
    **W33 M3:** delete the identity-change branch → FAIL (the series splices).
    **W33 M3 (variant):** keep the ``else if`` and drop the ``data.labels``
    clear → FAIL."""
    code = _js_code(_read_index_html())
    body = _js_block(code, "function updateGPUs(")

    # The set the reconcile works from is derived from the SAME scope helper as
    # the ids, not re-typed — otherwise the reconcile and the cards can
    # disagree about which scopes exist. W34: it is built from `report.gpus`,
    # the held list; `gpus`, the raw tick, is the regression this batch exists
    # for, and reading it here is what M1 re-introduces.
    assert re.search(r"const present = new Set\(\s*report\.gpus\.map\("
                     r"\(gpu, position\) => gpuScope\(sysKey, gpu, position\)\)\);",
                     body), (
        "W34: updateGPUs reconciles against the raw tick again, so one "
        "degraded tick — `gpus: []`, a missing key, `gpus: [null]` — destroys "
        "every chart and removes every card; or it no longer resolves the "
        "scopes through gpuScope(), so the reconcile can disagree with the ids")

    # Registry exit: destroy before delete (FV item 2), guarded by the set.
    reg = _js_block(body, "for (const key of Object.keys(gpuCharts))")
    assert "present.has(key)" in reg, (
        "W33: the gpuCharts reconcile loop no longer keys its decision on the "
        "scopes actually present")
    assert ".destroy()" in reg and "delete gpuCharts[" in reg, (
        "W33: the reconcile drops the handle without destroying the instance, "
        "or destroys without dropping the key")
    assert reg.index(".destroy()") < reg.index("delete gpuCharts["), (
        "W33: destroy() runs after the delete, so it is unreachable for any "
        "key the loop drops")

    # DOM exit, off the same set.
    dom = _js_block(body, "for (const el of [...container.children])")
    assert "present.has(scope)" in dom and "el.remove()" in dom, (
        "W33: the card elements are not reconciled against the scopes present, "
        "so a card whose GPU stopped being reported stays on screen frozen at "
        "its last tick's numbers")

    # Exit before enter: a card destroyed after the loop would still have been
    # read by getElementById during it, and a scope that changed physical card
    # would have been updated as though it were the same GPU.
    assert body.index("el.remove()") < body.index(
            "for (const [position, gpu] of report.gpus.entries())"), (
        "W33: the reconcile runs after the create/update loop instead of "
        "before it (the renderLLMCards exit-then-enter shape)")

    # The identity: one named value, from the one helper, stashed on the card.
    assert re.search(r"const identity = gpuIdentityFor\(card, gpu, index\);", body), (
        "W34: updateGPUs does not resolve the physical card under the scope "
        "through gpuIdentityFor(), so a failed BDF read is back to reading as "
        "a different card (see test_w34_a_failed_bdf_read_keeps_the_identity)")
    assert body.count("card.dataset.pci = identity;") == 2, (
        "W33: expected the identity to be stashed once on the create path and "
        "once when it changes; found "
        f"{body.count('card.dataset.pci = identity;')}")
    _, create_start, create_end = _js_block_span(body, "if (!card)")
    assert create_start < body.index("card.dataset.pci = identity;") < create_end, (
        "W33: a new card is not stamped with its physical identity, so the "
        "next tick cannot tell a renumber from a re-report")

    change = re.search(r"else if \(card\.dataset\.pci !== identity\) \{", body)
    assert change, (
        "W33: nothing compares the physical card under a surviving scope, so a "
        "renumber splices two cards into one trend line")
    assert not create_start < change.start() < create_end, (
        "W33: the identity comparison is inside the create block, where it "
        "cannot ever see a change")
    reset = _js_block(body[change.start():], "else if (card.dataset.pci !== identity)")
    assert "data.labels = []" in reset and "ds.data = []" in reset, (
        "W33: the identity change does not clear the series, so the surviving "
        "chart keeps plotting the departed card's samples ahead of the new "
        "card's — one continuous line, no discontinuity marker")

    # The helper itself: the server's canonical form, and the documented
    # no-BDF fallback.
    ident = _js_block(code, "function gpuIdentity(")
    assert "pci_bus_id" in ident, (
        "W33: gpuIdentity does not read the BDF the server dedupes on")
    assert re.search(r"return `idx-\$\{index\}`", ident), (
        "W33: a card with no BDF (JetPack's SoC GPU) has no identity fallback, "
        "so every tick would read as a card change and clear the series")
    assert "padStart(4, '0')" in ident, (
        "W33: the domain is not normalized to the server's 4-digit form "
        "(_normalize_bdf), so one card reported with two domain widths reads "
        "as two different cards")


def test_w34_a_degraded_gpu_tick_holds_the_cards_instead_of_dropping_them():
    """W34 item 1 (STRUCTURAL): an empty ``gpus`` is a gap, not a measurement.

    W33 shipped the reconcile reading the raw tick, and the raw tick lies.
    Both call sites collapse the payload with ``sm.gpus || []``, so ``[]``,
    ``undefined`` and a missing key reach the client as one value; and
    ``collectors/gpu.py:217-219`` returns ``[]`` when ``nvmlInit()`` or
    ``nvmlDeviceGetCount()`` raises, falling through to ``_gpu_cli()``, which
    is empty on a host with the driver and ``nvidia-ml-py`` but no
    ``nvidia-smi`` binary. One transient NVML failure therefore destroyed
    every chart and removed every card, synchronously — and ``gpus: [null]``
    was worse, because the destructive half ran before anything that could
    throw, and the throw escaped ``onmessage`` so the page never rebuilt them.

    That is the repo's own rule inverted: ``troubleshooting.md`` says a
    fabricated 0 is worse than a gap, and DECISIONS says absence must never be
    invented. W33 invented ABSENCE as a fact instead of a value.

    The fix is the pattern the same file already uses for a down LLM scrape:
    hold the last answer for a bounded number of ticks, mark the held surface
    ``stale`` in the LLM cards' own badge language, render an explicit line in
    an empty container, and never remove a card on a tick that produced no
    usable entry for it. The hold is bounded, so a GPU that really has gone is
    still removed.

    Pinned: the reconcile's input is ``gpuReport(sysKey, gpus)``; a tick is an
    answer only when it is a non-empty array of usable entries; the hold is
    bounded and keyed on the system; a held tick marks the card and skips the
    gauges and the series; and an empty container says so out loud.

    W36 item 2 re-spells two of these pins. The hold used to be TWO holds — a
    per-list one with its own ``staleTicks`` beside the per-scope one — and the
    list one is what made a held card's age run backwards across a whole-surface
    gap. There is one clock now, so the bound, the system key and the reset all
    live on ``gpuScopeHeld``; what each pin protects is unchanged, and
    ``staleTicks`` is asserted ABSENT, because a second counter is the defect.

    **W34 M1:** reconcile against the raw tick → FAIL (the ``report.gpus`` pin
    in the W33 test, and the harness's hold scenarios).
    **W34 M2:** remove the hold (``if (false)``, or drop the branch) → FAIL
    (``mutate=no-hold`` on the tracked harness).
    **W34 M2 (control):** change ``GPU_HOLD_TICKS`` to any other positive
    number → GREEN; the bound is a tuning choice, only its existence is
    pinned."""
    code = _js_code(_read_index_html())
    body = _js_block(code, "function updateGPUs(")

    # The reconcile reads the held answer, not the tick.
    assert re.search(r"const report = gpuReport\(sysKey, gpus\);", body), (
        "W34: updateGPUs has no gpuReport() step, so the reconcile is back to "
        "reading one tick as a fact about the hardware")

    # What counts as an answer: non-empty, and every entry usable. A list with
    # a malformed entry in it is a producer that threw part-way through, not a
    # box that lost a GPU.
    usable = _js_block(code, "function gpuTickUsable(")
    assert "Array.isArray(gpus)" in usable and "gpus.length > 0" in usable, (
        "W34: gpuTickUsable does not treat an empty or absent list as a gap")
    assert re.search(r"every\(g => g && typeof g === 'object'\)", usable), (
        "W34: gpuTickUsable accepts a list a producer left half-built, so "
        "`gpus: [null]` is back to reconciling against a partial answer")

    # The hold: bounded, per system, and reset by a real answer. W36 item 2
    # collapsed the per-list hold into the per-scope one, so all three
    # properties now live on the single clock.
    report = _js_block(code, "function gpuReport(")
    assert re.search(r"if \(held\.ticks > GPU_HOLD_TICKS\) continue;", report), (
        "W34: the hold is unbounded, so a GPU that is genuinely gone never "
        "comes off the page")
    assert re.search(r"if \(sysKey !== gpuScopeHeld\.sysKey\)", report), (
        "W34: the hold is not keyed on the system, so one box's cards can be "
        "held into another box's first tick")
    assert re.search(r"gpuScopeHeld = \{ sysKey, byScope: new Map\(\) \};", report), (
        "W34: a real answer does not reset the hold, so the bound counts "
        "degraded ticks since the page loaded rather than since the last one. "
        "W35 stores the MERGED answer (this tick's entries plus whatever is "
        "held per scope), so the property is the reset, not the identifier")
    # ONE clock (W36 item 2). The second counter used to age the whole surface
    # while the per-scope one aged one device, so a scope already held on its
    # own saw its reported age DROP across a gap (`2 of 3` → `1 of 3` → `2 of
    # 3`), and each counter only counted the other's ticks.
    assert "staleTicks" not in code, (
        "W36: a second staleness counter is back; a held card's age has to come "
        "from the one per-scope clock, or the badge can run backwards")
    assert code.count("held.ticks += 1") == 2, (
        "W36: expected exactly two age sites — the detail surface and the fleet "
        f"strip's, which are the two surfaces — found {code.count('held.ticks += 1')}")

    # A held card is a MARKED card: the LLM cards' badge language, not a new
    # one, and the gauges and the series are left alone (values held, not
    # invented — the same treatment a failed LLM scrape gets). W35 moved the
    # marker from the list onto the scope (`staleFor`), because a device-level
    # gap marks ONE card and the list-level gap marks all of them; the marker is
    # still driven by the report and still skips the writes.
    assert 'id="gpu-stale-${scope}" class="badge warn"' in body, (
        "W34: a held GPU card has no staleness marker, so a frozen card looks "
        "like a live one")
    assert re.search(r"const heldTicks = report\.staleFor\.get\(scope\);", body), (
        "W35: the staleness marker is not read per scope, so one card cannot "
        "read stale while its neighbour reads live")
    assert re.search(r"staleEl\.style\.display = heldTicks \? '' : 'none';", body), (
        "W34: the staleness marker is not driven by the report, so it cannot "
        "come back on when the surface is held")
    skip = re.search(r"if \(heldTicks\) continue;", body)
    assert skip, (
        "W34: a held tick falls through into the gauge and series writes, so "
        "the freeze renders '–' where it should hold the last values")
    assert skip.start() < body.index("utilEl.textContent"), (
        "W34: the held-tick skip sits after the gauge writes, so a degraded "
        "tick blanks the numbers it is supposed to hold")

    # An empty container is a statement, not blank space. Its id must stay
    # outside the `gpu-` prefix the card exit keys on, or the next tick removes
    # the line that explains why there is nothing to see.
    assert re.search(r"if \(report\.gpus\.length === 0\)", body), (
        "W34: nothing renders a line in an empty GPU container, so absence "
        "reads as a fact about the box")
    note_id = re.search(r"line\.id = '([^']+)';", body)
    assert note_id, "W34: the empty-container line is not addressable"
    assert not note_id.group(1).startswith("gpu-"), (
        f"W34: the empty-container line is id {note_id.group(1)!r}, which the "
        "card exit removes on the next tick (it reads a card by the `gpu-` "
        "prefix)")


def test_w34_a_failed_bdf_read_keeps_the_identity():
    """W34 item 2 (STRUCTURAL): ``idx-${index}`` must not overwrite a read BDF.

    ``gpuIdentity`` itself is correct — the reviewer checked it against
    ``_normalize_bdf`` clause by clause (domain width, case, leading zeros,
    missing domain, function digits) and could not break the port. The defect
    is what the client does with its output: ``updateGPUs`` compares the card's
    own previous ``dataset.pci`` stamp against the client's own recomputed
    identity, and the fallback state is indistinguishable from a real identity
    change.

    All three AMD paths emit their BDF key conditionally — ``if bus_id:`` at
    ``collectors/gpu.py:806``, :959, :1029 — and one failed symlink read
    (``_sysfs_pci_bus_id`` returns None on any ``OSError``) turns
    ``0000:2d:00.0`` into ``idx-0``, which mismatches, which clears the
    series; the next good read flips it back, which clears it again. Two series
    wipes for one telemetry blip, and a flapping read wipes every tick.
    pynvml's failure is the literal ``unknown`` (``collectors/gpu.py:236-243``),
    which is truthy and therefore reads as a BDF — the payload distinguishes
    the two cases and the client was flattening them.

    Pinned: the identity a card is compared against comes from
    ``gpuIdentityFor(card, gpu, index)``, which keeps the previous identity when
    this tick reported nothing readable and the card has already carried a real
    BDF; the card is looked up BEFORE the identity, or there is no previous to
    keep; and ``idx-`` stays reserved for producers that genuinely have no BDF.

    **W34 M3:** BDF present → absent → present must not clear the series →
    FAIL if the fallback is applied unconditionally (the harness's
    ``BDF present → absent → present`` scenario, and ``mutate=always-fallback``).
    **W34 M4:** restore the unconditional fallback in ``updateGPUs`` → FAIL.
    """
    code = _js_code(_read_index_html())
    body = _js_block(code, "function updateGPUs(")

    # The card has to exist before its identity is resolved, or there is no
    # previous identity to keep.
    assert body.index("let card = document.getElementById(`gpu-${scope}`);") < \
        body.index("const identity = gpuIdentityFor(card, gpu, index);"), (
        "W34: the identity is resolved before the card is looked up, so a "
        "surviving card has no previous identity to fall back to")

    ident = _js_block(code, "function gpuIdentityFor(")
    assert re.search(r"const reported = gpuIdentity\(gpu, index\);", ident), (
        "W34: gpuIdentityFor no longer derives from gpuIdentity(), so the "
        "canonical BDF form the server dedupes on is no longer the key")
    assert re.search(r"return gpuIsUnreadable\(reported\) && !gpuIsPositional\(previous\)",
                     ident), (
        "W34: a card that has already reported a real BDF no longer keeps it "
        "when this tick reads none — one failed sysfs read is back to "
        "clearing the trend line twice")
    unread = _js_block(code, "function gpuIsUnreadable(")
    assert "gpuIsPositional(identity)" in unread and "'unknown'" in unread, (
        "W34/W36: the unread test covers only one of the two ways a producer "
        "reports no BDF (the AMD paths omit the key, pynvml writes "
        "'unknown'), so the other one still wipes the series")

    fallback = _js_block(code, "function gpuIsPositional(")
    assert "startsWith('idx-')" in fallback, (
        "W34: gpuIsPositional no longer recognises the positional fallback "
        "gpuIdentity invents, so nothing can tell it apart from a read BDF")


def test_w35_the_gpu_hold_is_per_scope_not_per_list():
    """W35 item 1 (STRUCTURAL): a scope missing from an ANSWER is held, not removed.

    W34's hold is correct and it stays: it holds the LIST, which is what a tick
    that answers nothing at all is about. But GPUs fail one DEVICE at a time.
    `_gpu_pynvml` skips the card whose handle errors, the AMD negative cache
    flips a mixed box, the BDF-collision guard drops one entry
    (`collectors/gpu.py:1118-1131`), one vendor's chain answers one card short —
    and every one of those arrives as a non-empty array of objects. So
    `gpuTickUsable` returns true, the list-level hold never runs, `present`
    simply lacks that scope, and the reconcile removed the card and destroyed
    its chart on the spot with no hold and no marker: the failure mode the hold
    exists for still deleted cards whenever it hit one device instead of
    `nvmlInit()`.

    Pinned: a second hold beside the list-level one, per SCOPE — bounded by the
    same `GPU_HOLD_TICKS`, keyed on the same `sysKey`, cleared on the same
    system switch; a scope absent from this tick's answer is appended to the
    answer (which is what keeps the reconcile off it) and reported through
    `staleFor`, the per-scope age the render loop reads for its marker; the
    bound is spent per scope, so a GPU that has genuinely gone still comes down
    once; and the two failure shapes compose — W36 item 2 made them ONE hold, so
    a whole-surface gap ages whatever is held per scope instead of removing it.

    The behavioural half is executed by the tracked harness: three GPUs then two
    → the missing card is held with a stale badge; missing past the bound →
    removed once with `destroy()` called once; back again → same card, series
    not reset (same physical device, same BDF).

    **W35 M1:** reconcile per LIST again (never consult the per-scope map) →
    FAIL. **Re-measured after W36 item 1** (`mutate=no-scope-hold`): 20 of the
    harness's 34 scenarios, where the W35 docstring claimed 3. The list grew
    because the scenarios did — W36 added nine — and because the per-scope map is
    now the ONLY hold, so removing it also reddens every whole-surface hold
    scenario the list-level hold used to cover. The three W35 named are still in
    it, plus the middle-drop and first-drop scenarios, the strip scenario, and
    every scenario that asserts a held card's identity.
    **W35 M2:** never spend a per-scope hold → FAIL (`mutate=never-expire`: 6
    scenarios, re-measured after W36 — the same composition reason).
    **Control:** any other positive `GPU_HOLD_TICKS` → GREEN; the bound is a
    tuning choice, only its existence and its per-scope keying are pinned."""
    code = _js_code(_read_index_html())
    report = _js_block(code, "function gpuReport(")

    # The per-scope state, beside the list-level one and keyed the same way.
    assert re.search(
        r"let gpuScopeHeld = \{ sysKey: null, byScope: new Map\(\) \};", code), (
        "W35: there is no per-scope hold, so a device that stops being reported "
        "inside an otherwise normal tick is removed on the spot")
    assert re.search(r"gpuScopeHeld = \{ sysKey, byScope: new Map\(\) \};", report), (
        "W35: the per-scope hold is not keyed on the system, so one box's held "
        "scopes can be held into another box's first tick")

    # A scope this tick did not answer for is held — for the same bound, and no
    # longer: a GPU that has genuinely left still has to come off the page.
    assert re.search(r"for \(const \[scope, held\] of gpuScopeHeld\.byScope\)",
                     report), (
        "W35: nothing reconciles the previously held scopes against this tick, "
        "so the per-scope hold can neither hold nor expire")
    assert re.search(r"if \(held\.ticks > GPU_HOLD_TICKS\) continue;", report), (
        "W35: the per-scope hold is unbounded, so a GPU that has genuinely gone "
        "never comes off the page and a stale badge becomes permanent")
    assert re.search(r"staleFor\.set\(scope, held\.ticks\);", report), (
        "W35: a held scope carries no age, so the card cannot be marked stale "
        "(and cannot say how old it is)")
    assert re.search(r"answer\.push\(held\.gpu\);", report), (
        "W35: a held scope is not part of the list the reconcile works from, so "
        "its card and chart are still destroyed by the tick that stopped "
        "reporting it")

    # The two holds compose: W36 item 2 made them ONE, so the composition is
    # structural now — a gap is an answer about NOTHING (an empty `answered`),
    # which ages every held scope by one and appends all of them to the list the
    # reconcile works from. Neither half can drop a per-scope-held device.
    assert re.search(r"const answer = usable \? gpuResolveIdentities\(sysKey, gpus, "
                     r"known\) : \[\];", report), (
        "W36: a tick that answers nothing is no longer an empty answer, so the "
        "reconcile is back to reading a gap as a measurement of the box")
    assert re.search(r"const answered = new Map\(answer\.map\(", report), (
        "W36: the answered set is no longer derived from the resolved answer, so "
        "the reconcile and the render loop can disagree about which scopes exist")
    assert re.search(r"return \{ gpus: answer, staleFor \};", report), (
        "W36: the report no longer carries the merged list with the per-scope "
        "ages, which is the only shape where one card can read stale while its "
        "neighbour reads live")

    # The render loop reads the marker per scope, not per list.
    body = _js_block(code, "function updateGPUs(")
    assert re.search(r"const heldTicks = report\.staleFor\.get\(scope\);", body), (
        "W35: the render loop reads one list-level staleness flag, so one card "
        "cannot read stale while its neighbour reads live")


def test_w35_a_held_card_is_static_and_says_how_old_it_is():
    """W35 item 2 (STRUCTURAL): held state does not pulse, and it names its age.

    Two ways the hold lied by omission. (1) The throttle-badge writes sat
    BELOW the held-tick skip, so a card that was HW-throttling when the tick
    went degraded kept `badge active` — which is
    `animation: pulse 1.2s ease-in-out infinite` — blinking a live alarm over
    numbers of unknown age. Held state has to be static, which is what the LLM
    cards' held state is. (2) Nothing anywhere on a held card said how old it
    was: no `title`, no timestamp, so "3 ticks ago" and "a while ago" rendered
    identically, while the LLM card two sections down already carries its reason
    in `statusEl.title`.

    Pinned: the badge writes run on held ticks (above the skip, and nowhere
    else), through one helper that adds a `held` modifier instead of dropping
    the colour; a stylesheet rule that takes the pulse off `.held`; and an age
    on the badge's `title`, interpolated from `GPU_HOLD_TICKS`, that says which
    bound the reader is looking at — the GPU bound is client-side
    `GPU_HOLD_TICKS × poll_interval` counted in TICKS (the client never learns
    `poll_interval`), while an LLM card's `stale` is server-side wall-clock
    (`collectors/llm.py`). Two different clocks on one page must not share one
    word.

    **W35 M3:** drop the `held` modifier → FAIL (`mutate=pulse-held`: the held
    throttle scenario still reads `badge active`).
    **W35 M4:** no age on the held badge → FAIL (`mutate=no-age`: the age
    scenario, which also requires the count to ADVANCE between held ticks).
    """
    html = _read_index_html()
    code = _js_code(html)
    body = _js_block(code, "function updateGPUs(")
    skip = re.search(r"if \(heldTicks\) continue;", body)
    assert skip, "W35: no held-tick skip found to measure the badge writes against"

    for badge in ("hwBadge", "swBadge"):
        assert body.count(f"{badge}.className") == 1, (
            f"W35: more than one write to ${badge}.className; the held path and "
            "the live path must be one branch, not two that can disagree")
        assert body.index(f"{badge}.className") < skip.start(), (
            f"W35: {badge} is written below the held-tick skip, so a card that "
            "was throttling when the tick went degraded keeps pulsing an alarm "
            "over numbers of unknown age")
    assert "`badge ${gpu.throttle" not in body, (
        "W35: a throttle badge is back to being built from the raw throttle "
        "flag alone, which cannot tell a live alarm from a held one")

    helper = _js_block(code, "function gpuBadgeClass(")
    assert re.search(r"active \? 'active' : 'ok'", helper), (
        "W35: the held badge no longer keeps the active/ok colour — which "
        "throttle was lit when the numbers stopped arriving is still worth "
        "reading")
    assert re.search(r"heldTicks \? ' held' : ''", helper), (
        "W35: nothing marks a throttle badge as held, so nothing can take the "
        "pulse off it")
    assert re.search(r"\.badge\.active\.held\s*\{\s*animation:\s*none;", html), (
        "W35: `.badge.active` still owns `animation: pulse 1.2s infinite` for a "
        "held card too; the class is added but nothing reads it")

    age = re.search(r"staleEl\.title = heldTicks\s*\?([\s\S]*?):\s*'';", body)
    assert age, (
        "W35: a held badge carries no title, so the age of a held card is "
        "nowhere on it")
    assert "GPU_HOLD_TICKS" in age.group(1) and "ticks" in age.group(1), (
        "W35: the held badge's title does not state the age against the bound")
    assert "not seconds" in age.group(1), (
        "W35: the GPU badge's age does not say it is counted in ticks; an LLM "
        "card's stale badge beside it is server-side wall-clock, and one page "
        "must not use one word for two clocks")


def test_w35_the_degraded_state_is_reachable_from_the_ticks_that_skip_update_gpus():
    """W35 items 2 and 3 (STRUCTURAL): the hold is driven by ticks, not by renders.

    Three paths left GPU cards showing their last numbers with **no marker**
    while the conn dot read "Live" — DECISIONS' own W33 complaint, alive on the
    paths W34's hold never executes because `updateGPUs` is never called:
    `_collect()` raising publishes nothing (`app.py`), a peer that is down ships
    `metrics: null`, and on the Fleet tab the detail branch does not run at all.

    Pinned: (a) both detail branches that skip `updateGPUs` — no detail metrics,
    and a selected system whose metrics are null — go through
    `markGpuSurfaceDegraded`, which feeds the surface the same `[]` the render
    call sites collapse an absent `gpus` into, so the hold advances and expires
    on the TICK count rather than on a render; and (b) `resetDetailCharts()`
    drops the hold, because the hold is state about a DOM that has just been
    emptied — holding the pre-switch list into the first tick back created N
    cards with correct titles, every gauge `–`, an empty chart box and a stale
    badge, a third rendering of "degraded" that neither troubleshooting.md nor
    DECISIONS describes. That reset is also what makes the Fleet freeze
    harmless: `selectSystem('fleet')` returns before the reset, so the hold
    freezes there, and the reset on the way back discards it.

    **W35 M5:** the reset forgets to drop the hold → FAIL
    (`mutate=hold-across-reset`: the emptied-container scenario renders `–`
    shells with badges instead of the note).
    """
    code = _js_code(_read_index_html())

    handler = _js_block(code, "source.onmessage = (e) => {")
    marked = re.findall(r"\} else \{\s*markGpuSurfaceDegraded\(sysState\.selected\);",
                        handler)
    assert len(marked) == 2, (
        "W35: only one of the two detail branches that skip `updateGPUs` marks "
        "the GPU surface; the other leaves the cards at their last numbers with "
        "no marker while the conn dot reads Live")
    assert handler.index("updateGPUs(sysState.selected, sm.gpus || [])") < \
        handler.index("markGpuSurfaceDegraded"), (
        "W35: the degraded marker is not on the branch that skips the render, "
        "so it runs on every tick and the hold can never be spent")

    marker = _js_block(code, "function markGpuSurfaceDegraded(")
    assert re.search(r"updateGPUs\(sysKey, \[\]\);", marker), (
        "W35: the degraded path does not feed the surface the same empty answer "
        "the payload collapse produces, so it does not advance the hold")

    reset = _js_block(code, "function resetDetailCharts(")
    assert "resetGpuHold();" in reset, (
        "W35: the detail reset empties the GPU container and keeps the hold, so "
        "the first tick back rebuilds held cards into an emptied DOM")
    assert reset.index("innerHTML = ''") < reset.index("resetGpuHold();"), (
        "W35: the hold is dropped before the container is emptied")
    hold = _js_block(code, "function resetGpuHold(")
    assert re.search(r"gpuScopeHeld = \{ sysKey: null, byScope: new Map\(\) \};", hold), (
        "W35: the hold survives the reset, which is the half that re-creates a "
        "card for a device nobody reported")
    assert re.search(r"gpuLastIdentity = \{ sysKey: null, byPosition: \[\] \};", hold), (
        "W36: the resolved-identity memory survives the reset, so a card in box "
        "B can adopt an identity box A orphaned")


def test_w35_the_fleet_gpu_column_is_guarded_and_holds_like_the_detail_cards():
    """W35 item 4 (STRUCTURAL): one null must not freeze the fleet view, and the
    strip must not contradict the detail cards.

    `updateFleetStrip` mapped `g.utilization_pct` over the payload's `gpus` with
    no guard against a null ENTRY. `gpus: [null]` threw inside `onmessage`,
    which has no try/catch, so `syncFleetChart()` and `renderFleetLlmCards()`
    never ran and the ENTIRE fleet view froze with the conn dot reading "Live" —
    the same payload W34 hardened the detail path against, on its other half.
    Separately, a degraded tick made the strip render `–` immediately while the
    detail cards held their last numbers for `GPU_HOLD_TICKS`: two views of one
    box, saying different things.

    Pinned: the column text is built in one helper that treats a non-object
    entry as a gap rather than a throw; the column is produced by
    `fleetGpuColumn`, which reads a hold keyed per system AND per SCOPE on the
    same `gpuTickUsable` predicate, the same `gpuScope` key and the same
    `GPU_HOLD_TICKS` bound as the detail surface, and marks the held cell
    through the `title` attribute — the strip's existing language for a partial
    total, because the grid columns are too narrow for a badge.

    W36 item 3 re-spells most of these pins, because per-SYSTEM was one layer
    too coarse for the case the hold exists for: a device-level dropout is a
    usable tick, so the strip rendered a clean-looking `42%,11%` with no title
    at all while the detail view held three cards, one stale. The clock also
    moved out of the render into `advanceFleetGpu`, which only `onmessage`
    drives — `selectSystem('fleet')` renders from RETAINED metrics, so ageing
    where the row is drawn let mouse clicks burn the hold.

    **W35 M6:** render the raw tick with no hold and no guard → FAIL
    (`mutate=strip-raw`: the `gpus: [null]` scenario throws with
    `Cannot read properties of null`, which is the freeze).
    **W36 M4:** the strip's bound diverges from the detail bound → FAIL
    (`mutate=strip-bound`: the dropout scenario, on the tick the column blanks
    while the card is still held).
    **W36 M5:** age the clock where the row is rendered → FAIL
    (`mutate=strip-clock-render`: the re-render scenario, and the two strip
    scenarios that count ages).
    """
    code = _js_code(_read_index_html())

    text = _js_block(code, "function gpuColumnText(")
    assert re.search(r"g && g\.utilization_pct != null", text), (
        "W35: the fleet GPU column reads a non-object entry as an object again, "
        "and one `gpus: [null]` is back to throwing inside `onmessage` and "
        "freezing the whole fleet view")
    assert "gpus.map(g => g.utilization_pct" not in code, (
        "W35: an unguarded GPU map is back in the template")

    # The TICK half. W36: per scope, on the detail surface's own key, so one
    # dropout is the same event on both surfaces.
    tick = _js_block(code, "function advanceFleetGpu(")
    assert re.search(r"gpuTickUsable\(gpus\) \? gpuResolveIdentities\(s\.name, "
                     r"gpus, known\) : \[\]", tick), (
        "W35: the strip decides for itself what an answer is, so the two views "
        "can disagree about a degraded tick")
    assert re.search(r"gpuScope\(s\.name, gpu, position\)", tick), (
        "W36: the strip is holding per system again, so a device-level dropout "
        "is a usable tick to it and the row renders clean beside a stale card")
    assert re.search(r"if \(held\.ticks > GPU_HOLD_TICKS\) continue;", tick), (
        "W36: the strip's held column never expires, or it spends its bound on "
        "a different tick than the detail cards — which is the disagreement "
        "this item exists to remove")
    assert re.search(r"fleetGpuHeld\.set\(s\.name, next\)", tick), (
        "W35: the held column is not keyed per system, so one box's GPUs can be "
        "shown against another box's row")

    # The RENDER half: it reads the clock and never ages it.
    col = _js_block(code, "function fleetGpuColumn(")
    assert "held.ticks += 1" not in col and "gpuTickUsable" not in col, (
        "W36: the render ages the hold again, so clicking Fleet → a box → Fleet "
        "burns it on data no tick touched")
    assert "GPU not reported for" in col and "GPU_HOLD_TICKS} ticks" in col, (
        "W35: the held column carries no marker, so a held value and a live one "
        "render identically in the strip")
    assert "h.gpu.name" in col, (
        "W36: the marker does not name the devices that went quiet, so a reader "
        "comparing the cell with the box's cards cannot tell which GPU the strip "
        "thinks is missing")

    strip = _js_block(code, "function updateFleetStrip(")
    assert re.search(r"const gpuCol = fleetGpuColumn\(s\.name\);", strip), (
        "W36: the strip is back to reading the tick's `gpus` directly")
    assert "mm.gpus" not in strip, (
        "W36: the render still reads the payload's GPUs, which is the half that "
        "lets a render disagree with the clock")
    assert 'title="${gpuCol.title}"' in strip, (
        "W35: the GPU cell does not render its marker, so the strip holds "
        "silently and the detail cards do not")

    # Where the clock is driven: the tick, not the view.
    handler = _js_block(code, "source.onmessage = (e) => {")
    assert re.search(r"advanceFleetGpu\(systems\);", handler), (
        "W36: nothing advances the strip's clock on a payload, so the column's "
        "age is a function of when the operator last looked at the fleet view")
    assert "advanceFleetGpu" not in _js_block(code, "function selectSystem("), (
        "W36: `selectSystem` advances the strip's clock again — it renders from "
        "retained metrics, and a render is not a tick")


def test_w36_the_gpu_scope_is_the_physical_card_not_its_position():
    """W36 item 1 (STRUCTURAL): the scope is the card, so a renumber cannot move it.

    W35's hold is per scope, and W35's scope was ```${sysKey}-${index}`` — the
    position in a list that ``_merge_gpu_lists`` renumbers ``0..n-1`` on every
    scrape. So the scope that stopped being answered was always the previous
    tick's LAST entry, whoever it was, and the device that actually went quiet
    was answered by its neighbour's entry: ``if (answered.has(scope)) continue;``
    discarded the dropped device's held entry instead of holding it. On
    ``[nv0, amd1, arc2]`` with the AMD chain failing the operator saw the RTX
    live, "GPU 1 · Intel Arc B580" live and "GPU 2 · Intel Arc B580" STALE — the
    R9700 gone with no marker, the Arc twice, and the R9700's trend cleared
    twice inside one one-tick hiccup. Every W35 scenario dropped the LAST device,
    which is the one position a positional key gets right by accident; six green
    mutations and 24 green scenarios never asked the question.

    DECISIONS logged "key GPU scope on the BDF outright is the real redesign".
    This is that redesign, and `gpuIdentity` — the faithful `_normalize_bdf`
    port that already existed and was unused for keying — is its key.

    Pinned: `gpuScope` resolves through `gpuIdentity`, and takes the index
    fallback ONLY for an identity that fails to identify (`gpuIsUnreadable`: the
    `idx-` fallback, or pynvml's literal `unknown`, which would otherwise collide
    two failed reads onto one scope); a failed BDF read does not move a card,
    because `gpuResolveIdentities` adopts the orphaned identity — but only on
    evidence (exactly one unreadable entry, exactly one orphaned identity, and
    the SAME `name`), because one-and-one is also the signature of a flapping
    read beside a genuine removal; the memory that makes the adoption sticky is
    keyed on `sysKey` and reset with the hold; and `gpuIdentityFor` /
    `gpuIsPositional` stay, as the guard for the fallback the adoption declines
    to resolve — for a card with no readable BDF the identity IS the position
    and the old hazard genuinely remains.

    **W36 M1:** revert `gpuScope` to the index → FAIL (`mutate=index-scope`).
    **W36 M2:** remove the adoption → FAIL (`mutate=no-adopt`: the two W34 flap
    scenarios, which is the point — the naive one-liner re-opens them).
    **W36 M3:** drop the name match → FAIL (`mutate=no-name-guard`).
    """
    code = _js_code(_read_index_html())

    scope = _js_block(code, "function gpuScope(")
    assert re.search(r"const identity = gpuIdentity\(gpu, index\);", scope), (
        "W36: the scope is not derived from the physical identity, so a renumber "
        "still moves a card and the dropped device is answered by its neighbour")
    assert re.search(r"gpuIsUnreadable\(identity\) \? `idx-\$\{index\}` : identity",
                     scope), (
        "W36: gpuScope does not fall back to the index for an identity that "
        "identifies nothing — `unknown` as a scope key collides every card whose "
        "BDF read failed onto one card")
    assert "${sysKey}-${index}" not in scope, (
        "W36: the positional scope is back")

    unread = _js_block(code, "function gpuIsUnreadable(")
    assert "gpuIsPositional(identity)" in unread and "'unknown'" in unread, (
        "W36: only one of the two ways a producer reports no BDF is treated as "
        "unreadable")

    # The guard against the guard: a failed read must not move a card, and must
    # not borrow the identity of a card that is gone.
    adopt = _js_block(code, "function gpuResolveIdentities(")
    assert re.search(r"if \(unreadable\.length !== 1 \|\| orphaned\.length !== 1\) "
                     r"return gpus\.slice\(\);", adopt), (
        "W36: the adoption runs on an ambiguous tick, which is the double fault — "
        "a flapping read beside a real removal")
    assert "const name = gpuNameKey(gpus[position].name);" in adopt \
        and re.search(
            r"if \(!name \|\| name !== gpuNameKey\(orphaned\[0\]\.name\)\)",
            adopt), (
        "W36: the adoption does not require the names to match, so a surviving "
        "card can inherit the identity — and the trend line — of a device that "
        "is physically gone. Position alone is not evidence. (W38 retargeted this "
        "pin: BOTH sides of the comparison go through `gpuNameKey`, not raw `name`, "
        "because the board-vendor fold is computed from the BDF and disappears "
        "with it — pinning only the orphaned side would let one side drift back "
        "to raw and the guard would decline again.")
    # W38 item 2: the comparison must be fold-INDEPENDENT without becoming "no
    # evidence is evidence". A missing name still keys to '' and still declines.
    fold = _js_block(code, "function gpuNameKey(")
    assert (r"? name.replace(/\s*\([^()]*\)\s*$/, '').trim() : '';" in fold
            and "typeof name === 'string'" in fold), (
        "W38: the adoption compares raw `name` again. All five producers fold the "
        "board vendor into it using the card's own `bus_id` "
        "(`_fold_board_vendor_into_name`, collectors/gpu.py:178, :257, :340, :795, "
        ":948, :1018), so the tick whose BDF read failed is ALSO the tick that "
        "loses ` (Gigabyte)` — the guard declines on exactly the tick it exists "
        "for and the operator gets two cards for one GPU")
    assert "return gpus.slice()" not in fold, (
        "W38: `gpuNameKey` is no longer a pure key, so the guard's "
        "no-name-is-no-evidence rule can be bypassed from inside it")
    # W38 item 3: continuity. The `!gpuIsUnreadable(entry.identity)` filter above
    # keeps a never-readable entry out of `orphaned`, which is what let it ADOPT:
    # `[A(no BDF, 'X'), B(e1, 'X')] -> [A]` is one-and-one with matching names.
    assert re.search(r"const fallback = `idx-\$\{gpuIndex\(gpus\[position\], "
                     r"position\)\}`;", adopt) \
        and re.search(r"if \(known\.some\(entry => entry\.identity === "
                      r"fallback\)\) return gpus\.slice\(\);", adopt), (
        "W38: an entry that was NEVER readable can adopt a departed same-named "
        "card's identity again — it wears a gone card's BDF, inherits its trend "
        "line with no discontinuity marker (the W33 splice guard compares "
        "`card.dataset.pci`, which the adoption already rewrote), and the "
        "departed device is never marked stale because `answered` holds its "
        "scope. Adoption requires continuity: a readable identity lost THIS tick")
    assert adopt.index("const fallback =") < adopt.index("const name = "), (
        "W38: the continuity precondition runs after the name check, so a "
        "never-readable entry with a matching name adopts before it is asked")
    assert re.search(r"!gpuIsUnreadable\(entry\.identity\) && "
                     r"!reported\.includes\(entry\.identity\)", adopt), (
        "W36: the orphaned set is not derived from the identities this tick still "
        "answers for, so an adoption can target a card that is being reported")
    assert re.search(r"pci_bus_id: orphaned\[0\]\.identity", adopt), (
        "W36: the adopted identity is not written into the entry the scope, the "
        "held record and the stamp are all resolved from, so the three can "
        "disagree about which card this is")
    # Both surfaces resolve a flapping read through the SAME function, or they
    # disagree about a telemetry blip: the strip holds its own per-system record
    # and passes it in, rather than running a second, looser rule.
    strip = _js_block(code, "function advanceFleetGpu(")
    assert re.search(r"gpuResolveIdentities\(s\.name, gpus, known\)", strip), (
        "W36: the fleet strip resolves GPU identity by its own rule again, so one "
        "failed BDF read shows as two values in the cell and one live card in the "
        "detail view")

    # The memory: per system, reset with the surface it belongs to.
    assert re.search(r"let gpuLastIdentity = \{ sysKey: null, byPosition: \[\] \};",
                     code), (
        "W36: there is no per-system record of the last resolved identity, so a "
        "failed BDF read has nothing to adopt and the card duplicates itself")
    report = _js_block(code, "function gpuReport(")
    assert "gpuLastIdentity = { sysKey, byPosition: answer.map(" in report, (
        "W36: the identity memory is not refreshed from the merged answer, so a "
        "read that fails twice in a row loses the identity it needs to adopt")
    assert report.index("gpuResolveIdentities(sysKey, gpus, known)") < \
        report.index("gpuLastIdentity = { sysKey, byPosition: answer.map("), (
        "W36: the memory is overwritten before the adoption reads it")


def test_w36_a_held_scope_has_one_clock_and_ages_on_ticks_not_renders():
    """W36 item 2 (STRUCTURAL): one clock, for both failure shapes.

    The detail surface had two staleness counters: `gpuHeld.staleTicks`, advanced
    by the ticks that answered NOTHING, and `held.ticks`, advanced by the ticks
    that answered a shorter list. For a scope already held on its own, a
    whole-surface gap therefore LOWERED its reported age —
    ``answer(omit arc) → gap → answer(omit arc)`` rendered ``2 of 3`` →
    ``1 of 3`` → ``2 of 3`` — and because each counter only counted the other's
    ticks, ``A G A G A G A`` kept a device that had stopped reporting on screen
    for about 6 ticks while its own tooltip advertised a 3-tick bound. A badge
    that runs backwards is worse than no badge: the operator reads the number as
    the measurement.

    Pinned here (the behavioural half is the harness's `W36 M3` scenario): the
    second counter is GONE — `staleTicks` appears nowhere in the template — and
    the one age site per surface is `held.ticks += 1`, twice in the file: the
    detail surface and the fleet strip. Both read the same `GPU_HOLD_TICKS`, so
    the bound the tooltip advertises is the bound the removal obeys.

    **W36 M3 (control):** re-add a second counter under any name → the
    `staleTicks`-absent pin or the two-age-sites pin FAILs.
    """
    code = _js_code(_read_index_html())
    report = _js_block(code, "function gpuReport(")

    # One loop ages both failure shapes: on a gap nothing is in `answered`, so
    # every held scope ages; on a short answer only the dropped one does.
    assert re.search(r"for \(const \[scope, held\] of gpuScopeHeld\.byScope\)",
                     report), (
        "W36: nothing walks the held scopes, so there is no single place the age "
        "can advance once per tick")
    aging = _js_block(report, "for (const [scope, held] of gpuScopeHeld.byScope)")
    assert re.search(r"if \(answered\.has\(scope\)\) continue;", aging) \
        and re.search(r"held\.ticks \+= 1;", aging) \
        and aging.index("answered.has(scope)") < aging.index("held.ticks += 1"), (
        "W36: the per-scope age is no longer advanced by the single reconcile "
        "loop, which is where the second clock came from")
    assert code.count("held.ticks += 1") == 2, (
        "W36: expected exactly two age sites (detail surface + fleet strip), "
        f"found {code.count('held.ticks += 1')}")
    assert "staleTicks" not in code, (
        "W36: a second staleness counter is back")
    # The badge reads the same number the removal test obeys.
    body = _js_block(code, "function updateGPUs(")
    assert re.search(r"const heldTicks = report\.staleFor\.get\(scope\);", body) \
        and re.search(r"if \(heldTicks\) continue;", body), (
        "W36: the render no longer reads the per-scope age, so a held card can "
        "extend its series or lose its marker")


# The tracked harness (W34 item 4). `docs/` is gitignored, so the W33 harness
# that was the ONLY execution of the new destructive code could not be cited
# from a tracked file — the docstring cited its result while CI pinned
# spellings. This one has no host dependency, so pytest can simply run it.
_GPU_HARNESS = "documentation/evidence/w34_gpu_reconcile_harness.mjs"

# EVERY scenario the harness runs, in the harness's own order. W34 logged that
# the list named 11 of 14 scenarios while the count was printed and never
# asserted, which is how the departed-GPU case, the pynvml `"unknown"` case and
# the partial-answer case could each have been deleted with the suite green; the
# test below now asserts the printed total against this list's length, so the
# list cannot drift behind the scenarios again without a red test.
_GPU_HARNESS_SHAPES = [
    "departed GPU: held first, then down; chart destroyed, no spliced series",
    "gpus: [] on a box that has GPUs holds the cards, marked stale",
    "gpus missing from the payload holds the cards too",
    "gpus: undefined holds the cards too",
    "a GPU gone for longer than the hold is removed, once",
    "a card with no BDF at all (JetPack SoC) is stable, not a change",
    "BDF present → absent → present does not clear the series (W34)",
    "pynvml's literal \"unknown\" BDF does not clear the series either",
    "one card at two domain widths is one card",
    "an uppercase BDF is the same card as a lowercase one",
    "function digits are kept: .1 twice is one card, .7 is another",
    "two entries resolving to one scope: one card, one chart, no leak",
    "gpus: [null] neither throws nor takes the cards down",
    "one malformed entry among good ones holds the whole surface",
    # W35: the PARTIAL version of each failure — one device out of three, one
    # scope past its own bound, one card held while its siblings answer.
    "one of three GPUs missing from the next tick is held, not removed (W35)",
    # W36 item 1: WHICH position the fixture drops. Every W35 scenario dropped
    # the last device, the one position a positional key handled by accident.
    "the MIDDLE GPU of three dropping out is the card that is held (W36)",
    "the FIRST GPU of three dropping out is the card that is held (W36)",
    "a GPU missing past the per-scope hold is removed once (W35)",
    "a held scope that reports again keeps its card and its series (W35)",
    "a device that returns after a gap gets one card and an unbroken series (W36)",
    # W36 item 1's guard: a failed BDF read must not move a card, and must not
    # borrow the identity of one that is gone.
    "a flapping read beside a real removal names no card after a gone device (W36)",
    "an unreadable entry does not adopt a DIFFERENT device's identity (W36)",
    "two unreadable BDF reads in one tick do not collide on one scope (W36)",
    # W38 items 2 and 3: the adoption guard's EVIDENCE. These fixtures carry the
    # board-vendor fold the collectors actually write into `name`; the W36 set
    # passed on unfolded names the producer cannot emit, so it exercised a
    # payload that cannot arrive. Their red counterpart is `mutate=no-fold-strip`
    # on THIS tree (2 scenarios), not a run against the pre-W38 client — see
    # test_w34_evidence_harness_executes_the_gpu_surface.
    "a failed BDF read on a box whose names carry the vendor fold is one card (W38 M2)",
    "a folded-name flap does not split the fleet column either (W38)",
    "a name that changed outside the fold is not adoption evidence (W38)",
    "an entry that was never readable does not adopt a departed same-named card (W38 M4)",
    "a held throttle alarm is static, not pulsing (W35 M3)",
    "a held badge carries its age in its title (W35 M4)",
    # W36 item 2: one clock, so the age never decreases and removal happens at
    # the bound the badge advertises.
    "a held scope ages once per tick, whichever kind of tick it was (W36 M3)",
    "a tick that never reaches updateGPUs marks the cards stale (W35)",
    "a container emptied mid-run renders the note, not shells (W35 M5)",
    "the first tick back from Fleet renders values, not dashes (W35)",
    "gpus: [null] does not freeze the fleet strip (W35 M6)",
    "a box that never reported GPUs shows a gap, not a held column (W35)",
    # W36 item 3: the strip reads the same per-scope clock the cards do, and
    # only a TICK ages it.
    "a device dropout marks the fleet strip and the detail cards alike (W36 M4)",
    # W38 item 1: `local` is first in `systems` and its projection used to ship
    # `utilization_pct` alone, so the strip was positional for that one box.
    "the local box's fleet projection keeps one column per device across a dropout (W38 M1)",
    "a flapping BDF read does not split the fleet column either (W36)",
    "re-rendering the fleet strip does not burn the hold (W36 M5)",
]

# Every `mutate=` mode the harness implements. A mode that silently stopped
# existing would print a PASS for a regression that was never re-applied, so the
# list is asserted against the harness's own mode table below.
_GPU_HARNESS_MUTATIONS = [
    "raw-tick", "no-hold", "always-fallback", "no-scope-hold", "never-expire",
    "pulse-held", "no-age", "hold-across-reset", "strip-raw",
    # W36: the defect itself, its guard, and the two strip halves.
    "index-scope", "no-adopt", "no-name-guard", "strip-bound",
    "strip-clock-render",
    # W38: the two halves of the adoption evidence, each pinned separately —
    # `no-fold-strip` is the raw-`name` comparison, `no-continuity` is the
    # never-readable entry adopting a departed card's identity.
    "no-fold-strip", "no-continuity",
]


def test_w34_evidence_harness_executes_the_gpu_surface():
    """W34 item 4 (EXECUTED): the GPU surface's behaviour runs in CI.

    The reconcile is destructive — it destroys Chart.js instances and removes
    DOM nodes — and the only thing that ever executed it lived under ``docs/``,
    which is gitignored. The W33 docstring avoided citing the path (W28
    discipline) while citing its result, which is the worst of both: CI pinned
    spellings, and the operator-visible behaviour of brand-new destructive code
    rested on a script nobody runs.

    The harness is a DOM stub plus ``node:vm``: no browser, no Chart.js, no
    host GPU, unlike ``w32_chartjs_options_probe.mjs``. So it runs here.

    Pinned: the harness exists, every scenario passes, the verdict line is
    printed, the item 1 and item 2 shapes are among the scenarios, and each
    ``mutate=`` mode — which re-applies a known regression to the extracted
    source — FAILS. Without that last half a scenario that asserts nothing
    would pass forever.

    **W34 M6:** re-introduce the item 1 regression (reconcile against the raw
    tick) → FAIL, both here and in CI, from the tracked file alone.

    **W36 M1:** `gpuScope` back to the positional index → FAIL (28 of 34
    scenarios — the scope name is in every id, and the middle-drop, first-drop
    and double-fault scenarios fail on BEHAVIOUR, not spelling).
    **W36 M2:** remove the scope guard that keeps a failed BDF read on its own
    card (`mutate=no-adopt`) → FAIL (3 scenarios: the two W34 flap scenarios —
    the card duplicates itself and its series splits — and the fleet column,
    which resolves the same read through the same function).
    **W36 M3:** drop the name-match requirement (`mutate=no-name-guard`) → FAIL
    (the unreadable entry rides a departed card's scope and trend line).
    **W36 M4:** the strip's bound diverges from the detail bound
    (`mutate=strip-bound`) → FAIL. **W36 M5:** age the strip's clock on the
    render (`mutate=strip-clock-render`) → FAIL.

    **W39 retraction — there was no pre-fix harness run.** An earlier version of
    this docstring reported the three W38 guard scenarios red on the
    `2de39aa` `templates/index.html`. That run cannot be performed: `declOf`
    extracts `gpuNameKey` from the template and throws ``missing function gpuNameKey(``
    on any client source that predates W38 item 2, so no verdict can come out of
    a pre-fix tree. The evidence behind the three defects is the mutation set
    below — each mode re-applies one regression to THIS tree beside a green
    control (39/39) — plus the W36 review's reading of the collectors. The
    counts below were re-measured on this tree; where the commit body disagrees
    with them, the body is wrong (it says removing the continuity precondition
    reddens 2 scenarios — the observed number is 1, and `no-continuity` is
    pinned to exactly that count below).
    **W38 M1:** strip `pci_bus_id`/`name` from `_fleet_gpu_entry` → the local
    projection scenario FAILS (the cell repeats the healthy Arc and the marker
    names nothing) and ``test_w38_local_fleet_projection_carries_gpu_identity``
    FAILS. **W38 M2:** the fold-carrying flap fixture, one failed read → one
    card, no duplicate: GREEN here, and `here` IS HEAD — the regression it pins
    is re-applied by `mutate=no-fold-strip` (W38 M3), not by checking out the
    previous commit. **W38 M3:**
    (`mutate=no-fold-strip`) → FAIL (2: the detail flap and the fleet column).
    **W38 M4:** (`mutate=no-continuity`) → FAIL (1: the never-readable entry
    adopts the departed scope). **W38 M5:** a card that lost a readable BDF this
    tick still adopts — the continuity precondition reddens only the
    never-readable scenario, and the W34/W36/W38 flap scenarios stay green.

    The red lists above were RE-MEASURED on this commit, not copied forward: the
    W35 docstrings' counts were written against the positional scope and
    `no-scope-hold` in particular is entangled with the defect item 1 removes.
    Two counts moved for a reason worth stating: `no-adopt` now reddens 5
    scenarios rather than 3 (the two W38 flap scenarios run through the same
    adoption), and `no-name-guard` no longer reddens the W36 "different device"
    scenario — the continuity precondition covers that payload now — so the name
    guard's own evidence is pinned by the W38 "changed outside the fold"
    scenario instead. Each guard is still pinned by a scenario the other does
    not cover: `no-continuity` leaves the name-disagreement scenario green, and
    `no-name-guard` leaves the never-readable scenario green.
    """
    root = Path(__file__).resolve().parent.parent
    harness = root / _GPU_HARNESS
    assert harness.exists(), (
        f"W34: {_GPU_HARNESS} is missing; the executed half of the GPU "
        "reconcile has no artifact behind it")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this runner")

    def run(*args: str) -> tuple[int, str]:
        # `Popen`, not `subprocess.run`: the autouse `no_real_nvidia` fixture
        # replaces `run` with a mock for every test in this file, and that
        # patch is about GPU CLIs, not about node.
        with subprocess.Popen([node, str(harness), *args], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as proc:
            out, err = proc.communicate(timeout=120)
            return proc.returncode, out + err

    code, output = run()
    assert code == 0, f"W34: the GPU reconcile harness failed:\n{output}"
    assert "RESULT: PASS" in output, (
        "W34: the harness exits 0 without printing a verdict, so its exit code "
        "is not evidence of anything")
    for shape in _GPU_HARNESS_SHAPES:
        assert shape in output, (
            f"W34: the harness no longer runs the {shape!r} shape")
    # W36: the count is asserted, not printed-and-hoped. A scenario deleted from
    # the harness used to be able to leave this list satisfied by the survivors.
    total = re.search(r"(\d+)/(\d+) scenarios pass", output)
    assert total and int(total.group(2)) == len(_GPU_HARNESS_SHAPES), (
        f"W36: the harness runs {total and total.group(2)} scenarios and "
        f"_GPU_HARNESS_SHAPES names {len(_GPU_HARNESS_SHAPES)}; one of the two "
        "is lying about the evidence")
    harness_src = harness.read_text(encoding="utf-8")
    for mode in _GPU_HARNESS_MUTATIONS:
        assert f"mode === '{mode}'" in harness_src, (
            f"W36: {mode} is asserted as a mutation but the harness no longer "
            "implements it — a mode that silently disappeared prints a PASS for "
            "a regression that was never re-applied")

    for mode in _GPU_HARNESS_MUTATIONS:
        bad_code, bad_out = run(f"mutate={mode}")
        assert bad_code != 0, (
            f"W34: mutate={mode} re-applies a known regression and the "
            f"harness still passed — the scenarios do not pin it:\n{bad_out}")


def test_w33_chart_defaults_plugins_stays_cloneable():
    """W33 item 3 (STRUCTURAL): ``chartDefaults.plugins`` carries no functions.

    The copy forms this suite accepts are spreads, ``Object.assign({}, …)`` and
    deep clones. A deep clone is only safe while the object cloned is DATA:
    ``structuredClone`` throws ``DataCloneError`` on a function, and plugin
    objects in this very template carry them — ``labels.filter`` in
    ``buildCpuChart`` and ``tooltip.itemSort`` right beside it. Today
    ``chartDefaults.plugins`` is ``{legend: {display: false}}``, so the
    pin-green ``plugins: structuredClone(chartDefaults.plugins)`` clones
    cleanly. The day the literal grows a callback, it throws.

    Where it throws is what makes this a page-level defect rather than a card
    bug: ``const memChart = makeLineChart('memChart', …)`` is a TOP-LEVEL
    statement in the page's single ``<script>``, so the throw is not contained
    by anything — every statement after it never runs. The operator gets
    static markup, no SSE connection, and a conn dot reading "Disconnected",
    from a value added to a literal a few hundred lines away. The suite cannot
    see the throw because it never executes the template, and the spelling
    scanner is GREEN on the form that throws; this pin is the only thing in the
    path between "added a tooltip callback to the defaults" and "the page is
    dead".

    Pinned: no arrow function and no ``function`` keyword anywhere inside the
    ``plugins`` object of the ``chartDefaults`` literal. Narrow on purpose —
    ``scales`` and ``animation`` are aliased rather than cloned (DECISIONS.md),
    so a function there is a different hazard, not this one.

    **W33 M7:** put ``tooltip: {itemSort: (a, b) => 0}`` — or any function —
    inside ``chartDefaults.plugins`` → FAIL.
    **W33 M7 (control):** add a plain data key
    (``legend: {display: false, position: 'bottom'}``) → GREEN."""
    code = _js_code(_read_index_html())
    defaults = _js_block(code, "const chartDefaults =")
    plugins = _js_block(defaults, "plugins:")

    # Anti-vacuity: a scan of the wrong slice would pass every assertion below.
    assert "legend" in plugins, (
        "W33: the plugins slice holds no legend; this is not the plugins "
        "object the construction sites copy, so a clean scan proves nothing")
    functions = re.findall(r"=>|\bfunction\b", plugins)
    assert not functions, (
        f"W33: {len(functions)} function value(s) inside chartDefaults.plugins. "
        "structuredClone throws DataCloneError on a function, so "
        "`plugins: structuredClone(chartDefaults.plugins)` throws at "
        "`const memChart = makeLineChart(...)` — a top-level statement in the "
        "single <script>, which kills every statement after it: static markup, "
        "no SSE, conn dot 'Disconnected'. Keep callbacks at the construction "
        "site that needs them (buildCpuChart is where the two existing ones "
        "live), or move the copy to a form that tolerates functions in every "
        "site at once")

# The two W31 claims W32 deleted (item 1). A correction that lives only in
# prose is a correction that comes back on the next docs pass, so the shapes
# themselves are pinned out of every tracked file that could carry them. The
# patterns are built by concatenation so this file's own source cannot match
# them.
_W32_FORBIDDEN_CLAIMS = {
    # An options sub-object compared against a Chart instance: answers false
    # whatever Chart.js does internally, so it measures nothing.
    "identity probe through chart.options":
        re.compile("===\\s*Chart" + r"\.getChart\("),
    # The effect the shipped code cannot produce: both writers replace
    # plugins.legend, and a shared legend object cannot change a tooltip.
    "a shared legend changing a tooltip":
        re.compile("every card" + r".{0,3}tooltip", re.S),
}


def test_w32_no_tracked_note_resurrects_the_deleted_w31_claims():
    """W32 item 1 (STRUCTURAL): the void probe and the tooltip sentence stay
    deleted, in every tracked file that could carry them.

    W31 recorded a comparison of an options sub-object against a Chart
    instance, drew a conclusion about Chart.js internals from it, and shipped a
    second sentence claiming a tick's last ``setSeries`` retargeted the tooltip
    on every card. The first expression cannot measure what it was used to
    measure; the second describes an effect no writer in the template can
    produce. Both were corrected in W32 — the code comment, this module's
    docstring and DECISIONS.md — and the re-measurement is tracked at
    ``documentation/evidence/w32_chartjs_options_probe.mjs``.

    Pinned: neither shape appears in the template, the tracked docs, the
    evidence script or this file, and the evidence script the corrected claims
    cite actually exists (the W27 rule: a claim in a tracked doc points at
    tracked evidence).

    **M1:** restore the malformed comparison, or the tooltip effect sentence,
    in any tracked note → FAIL. The gitignored working-notes backlog this all
    came out of is corrected in place but is not scanned: a test that read a
    gitignored file would fail on a fresh clone."""
    root = Path(__file__).resolve().parent.parent
    files = ["templates/index.html", "tests/test_metrics.py",
             "documentation/evidence/w32_chartjs_options_probe.mjs"]
    files += [f"documentation/{p.name}"
              for p in sorted((root / "documentation").glob("*.md"))]
    assert len(files) >= 8, f"W32: only {len(files)} file(s) in scope to scan"

    texts = {}
    for rel in files:
        path = root / rel
        assert path.exists(), f"W32: {rel} is missing; the scan is not vacuous"
        texts[rel] = path.read_text()

    # Anti-vacuity: the scan reads real content, not empty strings.
    assert sum("chartDefaults" in t for t in texts.values()) >= 2, (
        "W32: fewer than two scanned files mention chartDefaults; the scan "
        "is reading the wrong files")

    for rel, text in texts.items():
        for label, pattern in _W32_FORBIDDEN_CLAIMS.items():
            hit = pattern.search(text)
            if hit:
                snippet = text[max(0, hit.start() - 60):hit.end() + 60]
                raise AssertionError(
                    f"W32: {rel} carries the deleted W31 claim ({label}): "
                    f"…{snippet}…")

# The five W32 overstatements W33 weakened (item 2). The rule W32 wrote for its
# own deleted claims applies here too: a correction that lives only in prose is
# a correction that comes back on the next docs pass. These pin the OVERSTATED
# PHRASES, not the claims — the limitation logged as W33-B1 applies verbatim, so
# a paraphrase of a restored overstatement passes and innocent prose that
# happens to collide reddens the suite. Patterns are built by concatenation so
# this file's own source cannot match them.
_W33_OVERSTATEMENTS = {
    # Weakening 1: that row reads a raw passed-in object nothing writes, so it
    # reads its own value by construction and excludes nothing. Row 3d does.
    "the control row ruling out Chart.defaults":
        re.compile("chart that never tou" + "ched"
                   + r".{0,80}kept its own va" + "lue", re.S),
    # Weakening 2: the "shipped shape" rows measure the probe's own replica.
    "the probe guarding the shipped construction site":
        re.compile("shipped `?chartDefaults`? and `?makeLineChart`?"
                   + r"\s*extracted", re.S),
    # Weakening 3: non-identity at every depth plus write-through is not a
    # measured proxy.
    "a proxy the probe measured":
        re.compile("[Pp]rox" + "y" + r".{0,120}is now measur" + "ed", re.S),
    # Weakening 5: all five GPU producers set `index` and the merge renumbers
    # unconditionally, so the mixed payload needs a non-conforming peer.
    "the index-less payload being reachable today":
        re.compile("both real tod" + "ay"),
}


def test_w33_no_tracked_note_restores_a_w32_overstatement():
    """W33 item 2 (STRUCTURAL): the five weakenings stay weakened.

    The W32 correction re-introduced the defect it was written to close: it
    credited rows with rulings they cannot make, and described the probe as
    guarding the shipped construction site when the rows it prints measure the
    probe's own replica. DECISIONS.md and this file now say what the artifact
    actually supports — row 3d excludes ``Chart.defaults`` (the control row
    reads ``D-own`` by construction and would read it under any theory, because
    an own value always wins); one shipped-shape sibling, with guarding the
    template left to the pin; non-identity plus write-through rather than the
    word for a resolver object; and the index-less payload needing a foreign
    peer rather than being reachable on this code.

    Pinned: none of the four overstated phrasings appears in the template, the
    tracked docs, the evidence script or this file, and the fifth weakening is
    pinned positively — row 4a must still be a VALUE comparison, because
    DECISIONS now claims it is one. A key-list read under a sentence that says
    "value" is the same defect in the other direction.

    **W33 M4:** restore any of the five overstatements (the four phrasings
    above, or revert row 4a to ``show(chartC.options.plugins.tooltip)`` while
    the prose calls it a value comparison) → FAIL.
    **W33 M4 (control):** reword the corrected passages freely — this scan
    matches the overstatements, not the corrections → GREEN."""
    root = Path(__file__).resolve().parent.parent
    files = ["templates/index.html", "tests/test_metrics.py",
             "documentation/evidence/w32_chartjs_options_probe.mjs"]
    files += [f"documentation/{p.name}"
              for p in sorted((root / "documentation").glob("*.md"))]
    assert len(files) >= 8, f"W33: only {len(files)} file(s) in scope to scan"

    texts = {}
    for rel in files:
        path = root / rel
        assert path.exists(), f"W33: {rel} is missing; the scan is not vacuous"
        texts[rel] = path.read_text()
    assert sum("chartDefaults" in t for t in texts.values()) >= 2, (
        "W33: fewer than two scanned files mention chartDefaults; the scan is "
        "reading the wrong files")

    for rel, text in texts.items():
        for label, pattern in _W33_OVERSTATEMENTS.items():
            hit = pattern.search(text)
            if hit:
                snippet = text[max(0, hit.start() - 60):hit.end() + 60]
                raise AssertionError(
                    f"W33: {rel} restores the {label} overstatement that W33 "
                    f"item 2 removed: …{snippet}…")

    # Weakening 4 was the reverse case: the prose called a key-list read a value
    # comparison. DECISIONS now says the row digests values, so the row has to.
    probe = texts["documentation/evidence/w32_chartjs_options_probe.mjs"]
    # Both sides of the before/after pair, not just one: a row that digests one
    # side and key-lists the other compares nothing.
    assert probe.count("digest(chartC.options.plugins.tooltip)") == 2, (
        "W33: row 4a no longer digests BOTH sides of the resolved tooltip, but "
        "DECISIONS.md says it compares values. A key-list read under a "
        "sentence that claims a value comparison is the same defect the other "
        "way round.")
    assert "changed=false" in probe, (
        "W33: row 4a lost the comparison the tooltip refutation rests on, so "
        "the harness would print a before/after pair nobody compares.")


# The four W39 claim-literals, in the words the retraction retracted. A
# correction that lives only in a commit message protects nothing: the reader
# who is misled is the reader of the file CI runs. Built by concatenation so
# this file's own source cannot match them (the W32/W33 rule).
_W39_RETRACTED_CLAIMS = {
    # The scenario count the impossible pre-fix run supposedly printed.
    "the pre-fix run's scenario count": "36" + "/39",
    # The same claim naming the commit it was supposedly run against.
    "the pre-fix run naming its source": "RED on " + "`2de39aa`",
    # Why the W38 fixtures were said to fail there.
    "the fold as the cause of a pre-fix red":
        "makes them " + "red on the pre-W38 source",
    # `here` IS HEAD, so no scenario can be green here and red on HEAD. A
    # named revision (`HEAD~1`) is not the self-reference and stays allowed.
    "green here and red on HEAD": "GREEN here, " + "RED on HEAD" + "(?!~)",
}


def test_w39_no_tracked_note_restores_the_retracted_pre_fix_run():
    """W39 item 1 (STRUCTURAL): the pre-fix run stays retracted, and the count
    the docstring carries is the count the harness prints.

    `31773d5`'s commit body was amended to say the three W38 guard scenarios
    were never red on the `2de39aa` template — the harness extracts `gpuNameKey`
    from the template with `declOf`, which throws on any client source that
    predates W38 item 2, so that tree cannot produce a verdict at all. The
    claim itself survived verbatim in this file, twice, which is the worst of
    both: the retraction protected nothing while the false evidence stayed
    where CI reads it.

    Pinned: none of the four claim-literals appears in this file, the template
    or the tracked docs; and `mutate=no-continuity` reddens exactly the number
    of scenarios the docstring now states (1 of 39, re-measured here — the
    commit body's "2 red" for the same mode is wrong, and since the body is
    already amended it is noted here instead of rewritten again).

    **W39 M1:** restore the pre-fix sentence, or the count it printed, in any
    tracked file → FAIL.
    **W39 M2:** restore the self-refuting pair — a scenario called green "here"
    and red on HEAD in the same breath — → FAIL.
    **W39 (control):** reword the corrected passages freely, or name a revision
    ("RED on HEAD~1") → GREEN; this scan matches the claims, not the prose."""
    root = Path(__file__).resolve().parent.parent
    files = ["templates/index.html", "tests/test_metrics.py"]
    files += [f"documentation/{p.name}"
              for p in sorted((root / "documentation").glob("*.md"))]
    assert len(files) >= 8, f"W39: only {len(files)} file(s) in scope to scan"

    texts = {}
    for rel in files:
        path = root / rel
        assert path.exists(), f"W39: {rel} is missing; the scan is not vacuous"
        texts[rel] = path.read_text()
    # Anti-vacuity: the scan read the suite it claims to scan.
    assert "no-continuity" in texts["tests/test_metrics.py"], (
        "W39: the file scanned as tests/test_metrics.py carries no mutation "
        "mode, so this is not the suite the retracted claim lived in")

    for rel, text in texts.items():
        for label, claim in _W39_RETRACTED_CLAIMS.items():
            hit = re.search(claim, text)
            if hit:
                snippet = text[max(0, hit.start() - 60):hit.end() + 60]
                raise AssertionError(
                    f"W39: {rel} restores the retracted claim ({label}): "
                    f"…{snippet}… — the pre-fix harness run never happened in a "
                    "form that could produce a verdict; cite a `mutate=` mode "
                    "run against this tree instead")

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this runner")

    def _harness(*args: str) -> tuple[int, str]:
        # `Popen`, not `subprocess.run`: the autouse `no_real_nvidia` fixture
        # replaces `run` with a mock for every test in this file, and that
        # patch is about GPU CLIs, not about node.
        with subprocess.Popen([node, str(root / _GPU_HARNESS), *args],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as proc:
            out, err = proc.communicate(timeout=120)
            return proc.returncode, out + err

    control_code, control = _harness()
    control_total = re.search(r"(\d+)/(\d+) scenarios pass", control)
    assert control_code == 0 and control_total, (
        f"W39: the control run is not green, so a red mutation proves nothing:"
        f"\n{control}")
    code, out = _harness("mutate=no-continuity")
    total = re.search(r"(\d+)/(\d+) scenarios pass", out)
    assert code != 0 and total, (
        f"W39: mutate=no-continuity did not fail, so the adoption continuity "
        f"precondition is no longer pinned:\n{out}")
    red = int(total.group(2)) - int(total.group(1))
    assert int(total.group(2)) == len(_GPU_HARNESS_SHAPES), (
        f"W39: the harness runs {total.group(2)} scenarios and "
        f"_GPU_HARNESS_SHAPES names {len(_GPU_HARNESS_SHAPES)}")
    assert red == 1, (
        f"W39: mutate=no-continuity reddens {red} scenarios, but "
        "test_w34_evidence_harness_executes_the_gpu_surface states 1. Fix the "
        "sentence to the observed number — do not leave the two disagreeing, "
        "which is the defect this item exists to remove")
