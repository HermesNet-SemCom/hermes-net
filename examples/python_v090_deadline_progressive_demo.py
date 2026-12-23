"""Hermes-Net v0.9.0 Python Demo:
1. Deadline-aware pre-encryption outbound TTL eviction (`ttl_ms`) + OpenMetrics `reason="expired"`.
2. ProSemComVLM-inspired progressive prefix delivery (`progressive_step_ratio`) returning
   monotonic intermediate partial snapshots before complete delivery.
3. GPU-aware DLPack tensor staging bridge (`stage_tensor_for_send` / `restore_tensor_to_device`)
   with automatic CPU / CUDA / Apple Silicon MPS support and zero-PyTorch NumPy fallback.
"""

from __future__ import annotations

import time
import numpy as np

from hermes_net import (
    PyHermesPort,
    SemanticAgentBus,
    restore_tensor_to_device,
    stage_tensor_for_send,
)


def main() -> None:
    print("=== Hermes-Net v0.9.0 Python Demo: Deadline TTL, Progressive Prefix & GPU Staging ===")

    # 1. Verify Deadline-Aware Pre-Encryption Eviction (`ttl_ms`)
    rx = PyHermesPort(
        node_name="vlm_receiver",
        task_id=101,
        listen_addr="127.0.0.1:0",
        max_fragment_payload=300,
        partial_delivery_ratio=0.25,
        progressive_step_ratio=0.25,
        assembly_timeout_ms=200,
        fragment_pacing_burst=None,
    )
    tx = PyHermesPort(
        node_name="edge_camera",
        task_id=101,
        listen_addr="127.0.0.1:0",
        max_fragment_payload=300,
        fragment_pacing_burst=None,
    )

    # Enqueue a stale 20ms-TTL update BEFORE connecting peer, plus a 5s-TTL valid update.
    tx.send_tokens([10, 20], ttl_ms=20)
    tx.send_tokens([99, 100], ttl_ms=5000)
    time.sleep(0.06)

    tx.add_peer(rx.local_addr)
    tx.wait_ready(timeout_ms=3000)
    rx.wait_ready(timeout_ms=3000)

    surviving = rx.recv_tensor(timeout_ms=2000)
    assert surviving == [99, 100], f"expected surviving tokens [99, 100], got {surviving}"
    tx_stats = tx.stats()
    assert tx_stats["packets_dropped_expired"] >= 1, f"expected expired drop, got {tx_stats}"
    metrics = tx.render_openmetrics()
    assert 'hermes_packets_dropped_total{reason="expired"}' in metrics
    print(
        f"[1/3] Deadline TTL OK: packets_dropped_expired={tx_stats['packets_dropped_expired']} "
        f"(expired update dropped pre-encryption; surviving={surviving})"
    )

    # 2. Verify Progressive Prefix Delivery + GPU-Aware DLPack Staging Bridge
    latent_np = np.arange(1, 1025, dtype=np.float32).reshape(16, 64)
    staged = stage_tensor_for_send(latent_np)
    assert staged.flags["C_CONTIGUOUS"]

    bus = SemanticAgentBus(tx, auto_adapt=False)
    pub = bus.publish_state(staged, ttl_ms=2000)
    assert pub["sent"] is True

    stages = []
    while True:
        pkt = rx.recv_packet(timeout_ms=2000, as_dlpack=True)
        meta = pkt["delivery_meta"]
        restored = restore_tensor_to_device(pkt["payload"], device="cpu")
        stages.append((meta["is_partial"], meta["contiguous_prefix_fragments"], meta["total_fragments"], restored))
        if not meta["is_partial"]:
            break

    assert len(stages) >= 3, f"expected >=2 progressive partials + 1 complete, got {len(stages)}"
    for i in range(len(stages) - 1):
        assert stages[i][0] is True
        assert stages[i + 1][1] > stages[i][1]

    final_tensor = stages[-1][3]
    final_np = final_tensor.numpy() if hasattr(final_tensor, "numpy") else np.asarray(final_tensor)
    assert np.array_equal(final_np, latent_np), "final progressive tensor mismatch"
    print(
        f"[2/3] Progressive Prefix OK: emitted {len(stages)} monotonic stages -> "
        + " -> ".join(f"{s[1]}/{s[2]}({'P' if s[0] else 'C'})" for s in stages)
    )

    # 3. Verify torch_bridge roundtrip (PyTorch if installed, otherwise zero-dependency NumPy)
    try:
        import torch  # type: ignore[import-not-found]

        dev = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        t_in = torch.randn(4, 32, dtype=torch.float32, device=dev)
        host_arr = stage_tensor_for_send(t_in, non_blocking=(dev == "cuda"))
        t_out = restore_tensor_to_device(host_arr, device=dev, non_blocking=(dev == "cuda"))
        assert t_out.device.type == dev
        assert torch.allclose(t_in, t_out)
        print(f"[3/3] PyTorch GPU/DLPack bridge OK on device={dev}")
    except ImportError:
        arr_out = restore_tensor_to_device(staged, device="cpu")
        assert np.array_equal(arr_out, staged)
        print("[3/3] GPU/DLPack bridge OK (NumPy zero-copy fallback; PyTorch not installed)")

    print("ALL v0.9.0 PYTHON CHECKS PASSED!")


if __name__ == "__main__":
    main()
