#!/usr/bin/env python3
"""Hermes-Net v0.6.0 Python Demo:
- Native DLPack zero-copy tensor import & export (`np.from_dlpack`, `torch.from_dlpack`)
- `SemanticAgentBus` (ISC3 AoIS duty-cycle gating + Rx state continuity + predictor hook)
- Event-driven `PyPeerEventStream` (`connected`, `subscriptions_changed`, `profile_updated`)
- Co-located low-latency `unix://` IPC transport (`UnixDatagramTransport`)
"""

import os
import tempfile
import time
import numpy as np

from hermes_net import (
    DlpackTensor,
    PyHermesPort,
    PySemanticGate,
    SemanticAgentBus,
    compute_kb_hash,
)


def main() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="hermes_v060_")
    sock_a = f"unix://{os.path.join(tmp_dir, 'agent_a.sock')}"
    sock_b = f"unix://{os.path.join(tmp_dir, 'agent_b.sock')}"

    kb_v1 = compute_kb_hash(b"v060-codebook-v1")
    kb_v2 = compute_kb_hash(b"v060-codebook-v2")

    port_b = PyHermesPort(
        node_name="agent_b",
        task_id=101,
        listen_addr=sock_b,
        kb_hash=kb_v1,
        codebook_version=1,
        ontology_id=42,
        feature_dim=128,
        alignment_policy="warn",
    )
    events_b = port_b.subscribe_events()

    port_a = PyHermesPort(
        node_name="agent_a",
        task_id=101,
        listen_addr=sock_a,
        peer_addr=sock_b,
        kb_hash=kb_v1,
        codebook_version=1,
        ontology_id=42,
        feature_dim=128,
        alignment_policy="warn",
    )

    port_a.wait_ready(timeout_ms=3000)
    port_b.wait_ready(timeout_ms=3000)

    ev_connected = events_b.recv(timeout_ms=2000)
    print(f"[Event] B observed: {ev_connected['kind']} (alignment={ev_connected['alignment']})")
    assert ev_connected["kind"] == "connected"
    assert ev_connected["alignment"] == "aligned"

    # 1. Native DLPack zero-copy send & recv (NumPy 2.x implements __dlpack__ natively)
    tx_arr = np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(1, 128)
    port_a.send_tensor(tx_arr)

    rx_dl = port_b.recv_tensor(timeout_ms=2000, as_dlpack=True)
    assert isinstance(rx_dl, DlpackTensor)
    assert rx_dl.__dlpack_device__() == (1, 0)
    rx_view = np.from_dlpack(rx_dl)
    assert rx_view.shape == (1, 128)
    assert np.allclose(rx_view, tx_arr, atol=1e-6)
    print(f"[DLPack] Zero-copy roundtrip over Unix IPC verified: shape={rx_view.shape}, dtype={rx_view.dtype}")

    # 2. SemanticAgentBus (ISC3 duty-cycle gating + Rx state continuity + predictor)
    gate_a = PySemanticGate(
        budget_bytes_per_sec=16_000.0,
        min_aois_threshold=0.05,
        max_silence_ms=2000,
    )
    bus_a = SemanticAgentBus(port_a, gate=gate_a, auto_adapt=True, as_dlpack=True)
    bus_b = SemanticAgentBus(
        port_b,
        predictor=lambda prev, silence_ms: np.from_dlpack(prev) * 0.99
        if isinstance(prev, DlpackTensor)
        else prev * 0.99,
        as_dlpack=True,
    )

    base = np.ones((1, 128), dtype=np.float32)
    for step in range(10):
        # Small perturbation on steps 1..9 should be mostly suppressed by AoIS gate
        vec = base + (0.001 * step)
        if step == 5:
            # Sharp semantic shift triggers immediate transmission
            vec = -base
        bus_a.publish_state(vec.astype(np.float32))
        time.sleep(0.01)

    time.sleep(0.05)
    ingested = bus_b.poll_inbound(max_packets=32, first_timeout_ms=200)
    assert ingested >= 2, f"expected >=2 transmitted states, got {ingested}"

    node_a_id = bytes(port_a.node_id)
    cached_state = bus_b.get_peer_state(node_a_id, use_predictor=False)
    predicted_state = bus_b.get_peer_state(node_a_id, use_predictor=True)
    assert isinstance(cached_state, DlpackTensor)
    assert predicted_state.shape == (1, 128)

    bus_metrics = bus_a.metrics()
    print(
        f"[SemanticAgentBus] steps={bus_metrics['steps_evaluated']}, "
        f"sent={bus_metrics['steps_sent']}, suppressed={bus_metrics['steps_suppressed']}, "
        f"duty_cycle={bus_metrics['duty_cycle']*100:.1f}%, "
        f"bytes_saved={bus_metrics['estimated_bytes_saved']} B"
    )
    assert bus_metrics["duty_cycle"] < 0.6

    # 3. Hot codebook evolution triggers event-driven rehandshaken + profile_updated
    port_a.update_semantic_profile(kb_hash=kb_v2, codebook_version=2, ontology_id=42, feature_dim=128)
    seen_kinds = set()
    for _ in range(6):
        try:
            ev = events_b.recv(timeout_ms=1000)
            seen_kinds.add(ev["kind"])
            if {"rehandshaken", "profile_updated"}.issubset(seen_kinds):
                break
        except TimeoutError:
            break
    print(f"[Event] Post-evolution events observed on B: {sorted(seen_kinds)}")
    assert "rehandshaken" in seen_kinds and "profile_updated" in seen_kinds
    print("ALL v0.6.0 PYTHON DLPACK + BUS + EVENTS + UNIX IPC CHECKS PASSED!")


if __name__ == "__main__":
    main()
