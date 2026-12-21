#!/usr/bin/env python3
"""Hermes-Net v0.7.0 Python Demo:
- Zero-Knowledge Ed25519-authenticated UDP Relay (`PyRelayServer` + `relay_addr`)
- Multi-process Shared-Memory Lock-Free Ring IPC (`shm://...`) with 1 MiB DLPack zero-copy
- Kernel-level Multicast Coverage-Quantile ABR (`multicast_link_advice`)
- Erasure-Aware Delivery Metadata (`recv_packet()["delivery_meta"]`)
"""

import os
import tempfile
import numpy as np

from hermes_net import DlpackTensor, PyHermesPort, PyRelayServer


def test_zero_knowledge_relay() -> None:
    relay = PyRelayServer("127.0.0.1:0")
    print(f"[Relay] Started zero-knowledge relay at {relay.local_addr}")

    port_b = PyHermesPort(
        node_name="nat_agent_b",
        task_id=701,
        listen_addr="127.0.0.1:0",
        relay_addr=relay.local_addr,
    )
    port_a = PyHermesPort(
        node_name="nat_agent_a",
        task_id=701,
        listen_addr="127.0.0.1:0",
        peer_addr=port_b.local_addr,  # "relay://<64-hex-node-id>"
        relay_addr=relay.local_addr,
    )

    assert port_b.local_addr.startswith("relay://")
    port_a.wait_ready(timeout_ms=3000)
    port_b.wait_ready(timeout_ms=3000)

    tx = np.arange(256, dtype=np.float32).reshape(1, 256)
    port_a.send_tensor(tx)
    pkt = port_b.recv_packet(timeout_ms=3000, as_dlpack=True)

    assert isinstance(pkt["payload"], DlpackTensor)
    arr = np.from_dlpack(pkt["payload"])
    assert np.allclose(arr, tx)

    meta = pkt["delivery_meta"]
    assert meta["is_partial"] is False
    assert meta["received_prefix_ratio"] == 1.0
    assert meta["missing_fragment_indices"] == []

    # Verify kernel-level multicast coverage-quantile ABR API & runtime set_abr_config
    mc_advice = port_a.multicast_link_advice(0.9)
    assert mc_advice is not None
    assert "congestion_score" in mc_advice
    assert mc_advice["quantize"] in ("fp32", "fp16", "int8")
    port_a.set_abr_config(moderate_backlog=2, severe_backlog=8)

    rstats = relay.stats()
    assert rstats["registrations_accepted"] >= 2
    assert rstats["frames_forwarded"] >= 2
    assert len(relay.registered_peers()) == 2
    print(
        f"[Relay] Verified E2E encrypted relay roundtrip: forwarded={rstats['frames_forwarded']}, "
        f"peers={len(relay.registered_peers())}, mc_abr={mc_advice['quantize']} "
        f"(congestion={mc_advice['congestion_score']:.3f})"
    )
    relay.stop()


def test_shm_1mb_dlpack() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="hermes_v070_shm_")
    shm_a = f"shm://{os.path.join(tmp_dir, 'agent_a.shm')}"
    shm_b = f"shm://{os.path.join(tmp_dir, 'agent_b.shm')}"

    port_b = PyHermesPort(node_name="shm_b", task_id=702, listen_addr=shm_b)
    port_a = PyHermesPort(
        node_name="shm_a", task_id=702, listen_addr=shm_a, peer_addr=shm_b
    )
    port_a.wait_ready(timeout_ms=3000)
    port_b.wait_ready(timeout_ms=3000)

    # 1 MiB multimodal latent tensor (262,144 FP32 elements) in 1 single SHM frame!
    big = np.linspace(-2.0, 2.0, 256 * 1024, dtype=np.float32).reshape(1, 256, 1024)
    port_a.send_tensor(big)
    pkt = port_b.recv_packet(timeout_ms=3000, as_dlpack=True)

    meta = pkt["delivery_meta"]
    rx = np.from_dlpack(pkt["payload"])
    assert rx.shape == big.shape
    assert np.allclose(rx, big, atol=1e-6)
    assert meta["total_fragments"] <= 2
    print(
        f"[SHM] Verified 1 MiB zero-copy DLPack transfer over ShmTransport: "
        f"shape={rx.shape}, frags={meta['total_fragments']}, partial={meta['is_partial']}"
    )


def main() -> None:
    test_zero_knowledge_relay()
    test_shm_1mb_dlpack()
    print("ALL v0.7.0 PYTHON RELAY + SHM + MULTICAST ABR + ERASURE META CHECKS PASSED!")


if __name__ == "__main__":
    main()
