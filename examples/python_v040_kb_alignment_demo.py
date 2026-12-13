#!/usr/bin/env python3
"""
Hermes-Net v0.4.0 Python End-to-End Demo:
1. Authenticated Knowledge-Base / Codebook Profile Handshake (`compute_kb_hash`, `alignment_policy`)
2. Hot Online Codebook Evolution & Forward-Secret Re-Handshake (`update_semantic_profile`)
3. Ed25519-Signed LAN Peer Discovery Auto-Mesh (`start_lan_discovery`)
"""

import time
import numpy as np
import hermes_net


def main() -> None:
    print("=== Hermes-Net v0.4.0 Python Demo: KB Alignment + Hot Evolution + Signed Discovery ===")

    kb_v1 = hermes_net.compute_kb_hash(b"metacom-discrete-codebook-epoch-1")
    kb_v2 = hermes_net.compute_kb_hash(b"metacom-discrete-codebook-epoch-2")

    # 1. Spawn two strict-alignment MARL agents with NO manual peer_addr!
    agent_a = hermes_net.PyHermesPort(
        node_name="agent_a",
        task_id=404,
        listen_addr="127.0.0.1:0",
        kb_hash=kb_v1,
        codebook_version=1,
        ontology_id=7001,
        feature_dim=128,
        alignment_policy="strict",
    )
    agent_b = hermes_net.PyHermesPort(
        node_name="agent_b",
        task_id=404,
        listen_addr="127.0.0.1:0",
        kb_hash=kb_v1,
        codebook_version=1,
        ontology_id=7001,
        feature_dim=128,
        alignment_policy="strict",
    )

    # 2. Signed LAN peer discovery (ephemeral loopback targets for zero-collision local demo)
    disc_a = agent_a.start_lan_discovery(
        bind_addr="127.0.0.1:0",
        multicast_group=None,
        announce_targets=[],
        announce_interval_ms=50,
    )
    disc_b = agent_b.start_lan_discovery(
        bind_addr="127.0.0.1:0",
        multicast_group=None,
        announce_targets=[disc_a.local_addr],
        announce_interval_ms=50,
    )

    agent_a.wait_ready(3000)
    agent_b.wait_ready(3000)
    print(f"[1] Auto-discovered & aligned peers on A: {agent_a.peers()[0]['alignment']}")
    assert agent_a.peers()[0]["alignment"] == "aligned"
    assert disc_a.stats()["peers_auto_dialed"] == 1

    # 3. Exchange encrypted latent tensor on codebook v1
    vec_v1 = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    agent_a.send_tensor(vec_v1, quantize="fp16")
    rx_v1 = agent_b.recv_tensor(timeout_ms=2000)
    assert np.allclose(vec_v1, rx_v1, atol=1e-2)
    print(f"[2] Exchanged FP16 tensor under codebook v1 (shape={rx_v1.shape})")

    # 4. Online MetaCom codebook evolution: both nodes upgrade to v2 with hot PFS re-handshake
    agent_a.update_semantic_profile(
        kb_hash=kb_v2, codebook_version=2, ontology_id=7001, feature_dim=128
    )
    time.sleep(0.1)
    assert not agent_a.is_ready(), "StrictMatch pauses misaligned session during rollover"

    agent_b.update_semantic_profile(
        kb_hash=kb_v2, codebook_version=2, ontology_id=7001, feature_dim=128
    )
    agent_a.wait_ready(3000)
    agent_b.wait_ready(3000)
    peer_info = agent_b.peers()[0]
    assert peer_info["alignment"] == "aligned"
    assert peer_info["semantic_profile"]["codebook_version"] == 2
    print(f"[3] Hot re-handshake converged on codebook v{peer_info['semantic_profile']['codebook_version']}")

    # 5. Send tensor under newly rotated forward-secret session keys
    vec_v2 = np.cos(np.linspace(0.0, 3.14, 128, dtype=np.float32))
    agent_b.send_tensor(vec_v2)
    rx_v2 = agent_a.recv_tensor(timeout_ms=2000)
    assert np.allclose(vec_v2, rx_v2, atol=1e-6)
    print(f"[4] Verified post-evolution AEAD tensor delivery! stats(B)={agent_b.stats()}")

    disc_a.stop()
    disc_b.stop()
    print("=== v0.4.0 Python Demo PASSED ===")


if __name__ == "__main__":
    main()
