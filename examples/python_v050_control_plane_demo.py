#!/usr/bin/env python3
"""
Hermes-Net v0.5.0 Python Smoke Demo:
1. Encrypted Opaque Control-Plane Multiplexing (`send_control_frame` / `recv_control_frame`)
2. Subscription- & Alignment-Aware Broadcast Routing (`routing_policy="subscription"`, `skip_misaligned_broadcast`)
3. Runtime Hooks (`set_fec_config`, `queue_backlog`, `priority`, `PySemanticGate` live mutators)
4. Split Data / Control Wire Byte Observability (`stats()`) & Peer Liveness (`last_seen_ms`, `subscribed_tasks`)
"""

import time
import numpy as np
import hermes_net


def main() -> None:
    print("=== Hermes-Net v0.5.0 Python Demo: Control Plane, Routing & Runtime Policy Hooks ===")

    kb = hermes_net.compute_kb_hash(b"v050-shared-kb")
    kb_other = hermes_net.compute_kb_hash(b"v050-other-kb")

    worker_a = hermes_net.PyHermesPort(
        node_name="worker_a",
        task_id=101,
        listen_addr="127.0.0.1:0",
        kb_hash=kb,
        codebook_version=1,
        ontology_id=7001,
        telemetry_interval_ms=None,
    )
    worker_b = hermes_net.PyHermesPort(
        node_name="worker_b",
        task_id=101,
        listen_addr="127.0.0.1:0",
        kb_hash=kb_other,
        codebook_version=1,
        ontology_id=9999,  # intentionally mismatched ontology
        telemetry_interval_ms=None,
    )
    coordinator = hermes_net.PyHermesPort(
        node_name="coordinator",
        task_id=101,
        listen_addr="127.0.0.1:0",
        peer_addrs=[worker_a.local_addr, worker_b.local_addr],
        kb_hash=kb,
        codebook_version=1,
        ontology_id=7001,
        alignment_policy="warn",
        routing_policy="subscription",
        skip_misaligned_broadcast=True,
        telemetry_interval_ms=None,
    )

    coordinator.wait_peers(2, timeout_ms=3000)
    worker_a.wait_ready(3000)
    worker_b.wait_ready(3000)
    time.sleep(0.08)

    # 1. Verify enriched peers() with last_seen_ms & synchronized subscribed_tasks
    peers = coordinator.peers()
    assert len(peers) == 2
    for p in peers:
        assert p["last_seen_ms"] > 0
        assert 101 in p["subscribed_tasks"]
    print(f"[1] Synced peer views: {[(p['alignment'], p['subscribed_tasks']) for p in peers]}")

    # 2. Encrypted opaque control-plane frame roundtrip
    coordinator.send_control_frame(channel_id=42, payload=b"budget=32000", peer_node_id=worker_a.node_id)
    ctrl = worker_a.recv_control_frame(timeout_ms=2000)
    assert ctrl["channel_id"] == 42
    assert ctrl["payload"] == b"budget=32000"
    print(f"[2] Received encrypted control frame: ch={ctrl['channel_id']} payload={ctrl['payload']!r}")

    # 3. Runtime FEC hook + priority-tagged tensor broadcast (skips misaligned worker_b)
    coordinator.set_fec_config(prefix_ratio=0.5, parity_ratio=0.5)
    vec = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    coordinator.send_tensor(vec, priority=220)
    rx = worker_a.recv_tensor(timeout_ms=2000)
    assert np.allclose(vec, rx, atol=1e-6)
    assert coordinator.stats()["packets_skipped_routing"] >= 1
    assert coordinator.queue_backlog() == 0

    # Raw priority-tagged unicast to worker_b still honors explicit unicast intent
    coordinator.send_raw(b"explicit-unicast", peer_node_id=worker_b.node_id, priority=200)
    rx_b = worker_b.recv_tensor(timeout_ms=2000)
    assert rx_b == b"explicit-unicast"

    # 4. Split data vs control byte counters
    st = coordinator.stats()
    assert st["data_bytes_sent"] > 0
    assert st["control_bytes_sent"] > 0
    assert st["control_frames_sent"] >= 1
    print(
        f"[3] Split stats: data_bytes_sent={st['data_bytes_sent']}, "
        f"control_bytes_sent={st['control_bytes_sent']}, "
        f"packets_skipped_routing={st['packets_skipped_routing']}"
    )

    # 5. PySemanticGate runtime mutators preserve state continuity
    gate = hermes_net.PySemanticGate(budget_bytes_per_sec=1000.0, min_aois_threshold=0.05)
    assert gate.evaluate(vec, cost_bytes=1000)["should_send"]
    depth_before = gate.virtual_queue_depth()
    assert depth_before >= 999.0
    gate.set_budget_bytes_per_sec(64000.0)
    gate.set_min_aois_threshold(0.15)
    gate.set_aging_rate(2.0)
    gate.set_lyapunov_v(1.2)
    assert abs(gate.virtual_queue_depth() - depth_before) < 1e-6
    assert not gate.evaluate(vec, cost_bytes=512)["should_send"]
    print(f"[4] PySemanticGate runtime mutation verified (virtual_queue_depth={gate.virtual_queue_depth():.1f} B)")

    print("=== v0.5.0 Python Demo PASSED ===")


if __name__ == "__main__":
    main()
