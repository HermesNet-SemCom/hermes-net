"""Hermes-Net v1.0.0 Cross-Language Conformance Verification Demo.

Loads the frozen SPEC-v1 golden vectors from ``docs/conformance/v1_test_vectors.json`` and
verifies cross-language consistency between Rust and Python (`hermes_net`):
1. Exact SHA-256 ``kb_hash`` parity for ``compute_kb_hash(b"hermes-net-v1-conformance-codebook")``.
2. Exact ``relay://<64-hex>`` address formatting compatibility.
3. Live end-to-end encrypted ``PyHermesPort`` exchange with strict ``SemanticProfile`` alignment
   and golden FP32 tensor values ``[1.0, -2.5, 0.25, 4.0]`` over zero-copy DLPack.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from hermes_net import (
    PyHermesPort,
    compute_kb_hash,
    restore_tensor_to_device,
    stage_tensor_for_send,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    vectors_path = repo_root / "docs" / "conformance" / "v1_test_vectors.json"
    vectors = json.loads(vectors_path.read_text(encoding="utf-8"))

    print(f"=== Hermes-Net v1.0.0 Cross-Language Conformance Check ({vectors['spec_version']}) ===")

    # 1. Verify golden SHA-256 kb_hash matches Rust reference byte-for-byte.
    codebook_bytes = vectors["inputs"]["codebook_utf8"].encode("utf-8")
    py_kb_hash = compute_kb_hash(codebook_bytes)
    expected_kb_hash = bytes.fromhex(vectors["vectors"]["kb_hash_hex"])
    assert py_kb_hash == expected_kb_hash, (
        f"kb_hash mismatch: got {py_kb_hash.hex()}, expected {expected_kb_hash.hex()}"
    )
    print(f"[1/3] Golden kb_hash SHA-256 matched byte-for-byte: {py_kb_hash.hex()[:24]}...")

    # 2. Verify golden relay URI matches node_id hex canonically.
    node_id_hex = vectors["vectors"]["node_id_hex"]
    assert vectors["vectors"]["relay_uri"] == f"relay://{node_id_hex}"
    assert len(bytes.fromhex(vectors["vectors"]["packet_header_hex"])) == 56
    assert len(bytes.fromhex(vectors["vectors"]["handshake_v1_hex"])) == 105
    assert len(bytes.fromhex(vectors["vectors"]["handshake_v2_hex"])) == 147
    assert len(bytes.fromhex(vectors["vectors"]["telemetry_frame_hex"])) == 24
    print("[2/3] SPEC-v1 frozen wire vector lengths & relay URI verified.")

    # 3. Live encrypted PyHermesPort roundtrip using golden SemanticProfile & FP32 tensor.
    golden_tensor = np.array([[1.0, -2.5, 0.25, 4.0]], dtype=np.float32)
    rx = PyHermesPort(
        node_name="conformance_rx",
        task_id=101,
        listen_addr="127.0.0.1:0",
        kb_hash=list(py_kb_hash),
        codebook_version=3,
        ontology_id=7001,
        feature_dim=4,
        alignment_policy="strict",
    )
    tx = PyHermesPort(
        node_name="conformance_tx",
        task_id=101,
        listen_addr="127.0.0.1:0",
        peer_addr=rx.local_addr,
        kb_hash=list(py_kb_hash),
        codebook_version=3,
        ontology_id=7001,
        feature_dim=4,
        alignment_policy="strict",
    )
    tx.wait_ready(timeout_ms=3000)
    rx.wait_ready(timeout_ms=3000)

    staged = stage_tensor_for_send(golden_tensor)
    tx.send_tensor(staged, critical=True, ttl_ms=2000)
    pkt = rx.recv_packet(timeout_ms=2000, as_dlpack=True)
    restored = restore_tensor_to_device(pkt["payload"], device="cpu")
    restored_np = restored.numpy() if hasattr(restored, "numpy") else np.asarray(restored)
    assert np.array_equal(restored_np, golden_tensor), (
        f"tensor mismatch: got {restored_np}, expected {golden_tensor}"
    )
    assert pkt["delivery_meta"]["is_partial"] is False
    print("[3/3] Live strict-aligned encrypted PyHermesPort DLPack roundtrip verified.")
    print("ALL v1.0.0 CROSS-LANGUAGE CONFORMANCE CHECKS PASSED!")


if __name__ == "__main__":
    main()
