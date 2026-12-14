//! End-to-end integration tests for Hermes-Net v0.4.0:
//! - Backward-compatible legacy (105B) vs. extended (147B) KB/codebook handshake negotiation
//! - Semantic alignment policy gates (`WarnAndAllow`, `OntologyMatchOnly`, `StrictMatch`)
//! - Hot `update_semantic_profile()` forward-secret re-handshake (MetaCom online evolution)
//! - Deterministic `ChannelSimTransport` ResiGLC 3-state Markov burst loss + Prefix UEP-FEC
//! - Ed25519-signed `LanDiscovery` auto-mesh with spoofed beacon interception

use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use hermes_net::core::{
    quantize_fp32_to_fp16, AlignmentPolicy, AlignmentStatus, DeliveryPolicy, FecConfig,
    HermesPort, HermesPortConfig, LanDiscovery, LanDiscoveryConfig, SemanticPayload,
    SemanticProfile, DTYPE_FP16, DTYPE_FP32,
};
use hermes_net::guard::NodeIdentity;
use hermes_net::transport::{ChannelSimConfig, ChannelSimTransport, Transport, UdpTransport};
use tokio::net::UdpSocket;

#[tokio::test]
async fn legacy_and_extended_handshake_backward_compatibility() {
    let profile_v1 = SemanticProfile::from_codebook_bytes(b"metacom-v1-weights", 1, 7001, 256);

    // Legacy v0.1-v0.3 peer: semantic_profile = None (emits 105-byte v1 handshake)
    let legacy_tx = UdpTransport::bind("127.0.0.1:0").await.expect("bind legacy");
    let mut legacy = HermesPort::spawn(legacy_tx, HermesPortConfig::new(101)).expect("spawn");

    // v0.4 peer: advertises 42-byte SemanticProfile (emits 147-byte v2 handshake)
    let modern_tx = UdpTransport::bind("127.0.0.1:0").await.expect("bind modern");
    let modern_cfg = HermesPortConfig::new(101)
        .with_peer_addr(legacy.local_addr().to_string())
        .with_semantic_profile(Some(profile_v1))
        .with_alignment_policy(AlignmentPolicy::WarnAndAllow);
    let modern = HermesPort::spawn(modern_tx, modern_cfg).expect("spawn");

    modern.wait_ready(Duration::from_secs(2)).await.expect("modern ready");
    legacy.wait_ready(Duration::from_secs(2)).await.expect("legacy ready");

    // Both sides classify the session as LegacyUnadvertised and still exchange AEAD tensors cleanly.
    let modern_peers = modern.peers();
    assert_eq!(modern_peers.len(), 1);
    assert_eq!(modern_peers[0].alignment, AlignmentStatus::LegacyUnadvertised);
    assert_eq!(modern_peers[0].semantic_profile, None);

    let legacy_peers = legacy.peers();
    assert_eq!(legacy_peers.len(), 1);
    assert_eq!(legacy_peers[0].alignment, AlignmentStatus::LegacyUnadvertised);
    assert_eq!(legacy_peers[0].semantic_profile, Some(profile_v1));

    let payload: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_le_bytes()).collect();
    modern
        .send_latent([1, 16, 0, 0], DTYPE_FP32, Bytes::from(payload.clone()))
        .await
        .expect("send");
    let pkt = legacy.recv_timeout(Duration::from_secs(2)).await.expect("recv");
    match pkt.payload {
        SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes.as_ref(), payload.as_slice()),
        other => panic!("unexpected payload: {other:?}"),
    }
}

#[tokio::test]
async fn alignment_policy_strict_and_ontology_enforcement() {
    let p_v1 = SemanticProfile::from_codebook_bytes(b"kb-alpha-v1", 1, 500, 128);
    let p_v2 = SemanticProfile::from_codebook_bytes(b"kb-alpha-v2", 2, 500, 128);
    let p_other_ont = SemanticProfile::from_codebook_bytes(b"kb-beta-v1", 1, 999, 128);

    // 1. StrictMatch receiver rejects VersionDrift peer
    let strict_rx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind"),
        HermesPortConfig::new(202)
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::StrictMatch),
    )
    .expect("spawn strict");

    let drifted_tx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind"),
        HermesPortConfig::new(202)
            .with_peer_addr(strict_rx.local_addr().to_string())
            .with_semantic_profile(Some(p_v2))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow),
    )
    .expect("spawn drifted");

    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(!strict_rx.is_ready(), "StrictMatch must reject VersionDrift");
    assert!(!drifted_tx.is_ready());
    assert!(
        strict_rx.stats().packets_dropped_alignment > 0,
        "expected packets_dropped_alignment > 0, got {:?}",
        strict_rx.stats()
    );

    // 2. OntologyMatchOnly allows VersionDrift but rejects OntologyMismatch
    let ont_rx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind"),
        HermesPortConfig::new(203)
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly),
    )
    .expect("spawn ont_rx");

    let mismatch_tx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind"),
        HermesPortConfig::new(203)
            .with_peer_addr(ont_rx.local_addr().to_string())
            .with_semantic_profile(Some(p_other_ont))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow),
    )
    .expect("spawn mismatch");

    let drift_ok_tx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind"),
        HermesPortConfig::new(203)
            .with_peer_addr(ont_rx.local_addr().to_string())
            .with_semantic_profile(Some(p_v2))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly),
    )
    .expect("spawn drift_ok");

    drift_ok_tx.wait_ready(Duration::from_secs(2)).await.expect("drift_ok ready");
    ont_rx.wait_ready(Duration::from_secs(2)).await.expect("ont_rx ready");
    tokio::time::sleep(Duration::from_millis(100)).await;

    assert!(!mismatch_tx.is_ready(), "OntologyMatchOnly must reject OntologyMismatch");
    assert_eq!(ont_rx.peers().len(), 1);
    assert_eq!(
        ont_rx.peers()[0].alignment,
        AlignmentStatus::VersionDrift {
            local_version: 1,
            remote_version: 2,
        }
    );
    assert!(ont_rx.stats().packets_dropped_alignment > 0);
}

#[tokio::test]
async fn hot_semantic_profile_update_and_strict_realignment() {
    let p_v1 = SemanticProfile::from_codebook_bytes(b"metacom-epoch-1", 1, 808, 64);
    let p_v2 = SemanticProfile::from_codebook_bytes(b"metacom-epoch-2", 2, 808, 64);

    let mut beta = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind beta"),
        HermesPortConfig::new(303)
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::StrictMatch),
    )
    .expect("spawn beta");

    let alpha = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind alpha"),
        HermesPortConfig::new(303)
            .with_peer_addr(beta.local_addr().to_string())
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::StrictMatch),
    )
    .expect("spawn alpha");

    alpha.wait_ready(Duration::from_secs(2)).await.expect("alpha v1 ready");
    beta.wait_ready(Duration::from_secs(2)).await.expect("beta v1 ready");
    assert_eq!(alpha.peers()[0].alignment, AlignmentStatus::Aligned);
    let initial_hs = beta.stats().handshakes_completed;

    // Alpha evolves its codebook to v2; under StrictMatch, misaligned session is suspended
    // until Beta also evolves to v2, then pending re-handshake automatically converges!
    alpha.update_semantic_profile(Some(p_v2)).await.expect("alpha update");
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        !alpha.is_ready() && !beta.is_ready(),
        "StrictMatch must pause misaligned sessions during codebook rollover"
    );

    beta.update_semantic_profile(Some(p_v2)).await.expect("beta update");
    alpha.wait_ready(Duration::from_secs(2)).await.expect("alpha v2 re-aligned");
    beta.wait_ready(Duration::from_secs(2)).await.expect("beta v2 re-aligned");

    assert_eq!(alpha.peers()[0].alignment, AlignmentStatus::Aligned);
    assert_eq!(beta.peers()[0].alignment, AlignmentStatus::Aligned);
    assert_eq!(beta.peers()[0].semantic_profile, Some(p_v2));
    assert!(beta.stats().handshakes_completed > initial_hs);

    // Verify fresh forward-secret session keys deliver encrypted tensors cleanly
    alpha.send_tokens(vec![42, 7, 99]).await.expect("send v2 tokens");
    let pkt = beta.recv_timeout(Duration::from_secs(2)).await.expect("recv v2 tokens");
    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![42, 7, 99]));
}

#[tokio::test]
async fn channel_sim_resiglc_burst_loss_with_prefix_uep_fec() {
    let rx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind rx");
    let rx_addr = rx_udp.local_addr().unwrap();

    // Wrap sender UDP socket in deterministic ResiGLC EP1 (WLAN) 3-state Markov burst channel
    let tx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind tx");
    let tx_sim = ChannelSimTransport::new(tx_udp, ChannelSimConfig::ep1_wlan(2026));
    let sim_stats = tx_sim.stats_handle();

    let mut receiver = HermesPort::spawn(
        rx_udp,
        HermesPortConfig::new(404)
            .with_delivery_policy(DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(80),
            })
            .with_telemetry_interval(None),
    )
    .expect("spawn rx");

    let sender = HermesPort::spawn(
        tx_sim,
        HermesPortConfig::new(404)
            .with_peer_addr(rx_addr)
            .with_fec(Some(FecConfig::new(0.5, 0.75)))
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    sender.wait_ready(Duration::from_secs(3)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(3)).await.expect("rx ready");

    // Send 20 multi-fragment FP16 embeddings (each ~8 KiB -> 7 fragments + prefix FEC shards)
    let fp32: Vec<u8> = (0..4096)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let fp16 = quantize_fp32_to_fp16(&fp32).expect("fp16");

    let total_sent = 20usize;
    for _ in 0..total_sent {
        sender
            .send_latent([1, 4096, 0, 0], DTYPE_FP16, fp16.clone())
            .await
            .expect("send");
        tokio::time::sleep(Duration::from_millis(8)).await;
    }

    let mut received = 0usize;
    while let Ok(_pkt) = receiver.recv_timeout(Duration::from_millis(250)).await {
        received += 1;
        if received >= total_sent {
            break;
        }
    }

    let stats = receiver.stats();
    let ch = sim_stats.snapshot();
    assert!(ch.packets_dropped_loss > 0, "expected burst drops on EP1 WLAN: {ch:?}");
    assert!(ch.packets_forwarded > 0 && ch.bytes_forwarded > 0);
    assert!(
        received >= 14,
        "expected >=70% delivery over EP1 WLAN with Prefix UEP-FEC + PrefixPartial, got {received}/{total_sent} (stats={stats:?})"
    );
    assert!(
        stats.fec_fragments_recovered > 0 || stats.partial_packets_delivered > 0,
        "expected burst loss resilience mechanisms to activate under EP1 WLAN, stats={stats:?}"
    );
}

#[tokio::test]
async fn signed_lan_discovery_auto_mesh_and_spoof_rejection() {
    let profile = SemanticProfile::from_codebook_bytes(b"swarm-kb-v1", 1, 1001, 128);
    let id_a = NodeIdentity::generate();
    let id_b = NodeIdentity::generate();

    let mut port_a = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind A"),
        HermesPortConfig::new(505)
            .with_identity(id_a.clone())
            .with_semantic_profile(Some(profile))
            .with_alignment_policy(AlignmentPolicy::StrictMatch),
    )
    .expect("spawn A");

    let port_b = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind B"),
        HermesPortConfig::new(505)
            .with_identity(id_b.clone())
            .with_semantic_profile(Some(profile))
            .with_alignment_policy(AlignmentPolicy::StrictMatch),
    )
    .expect("spawn B");

    let addr_a: SocketAddr = port_a.local_addr().parse().unwrap();
    let addr_b: SocketAddr = port_b.local_addr().parse().unwrap();

    // Start listener A on an ephemeral loopback port (deterministic in CI without SO_REUSEPORT)
    let disc_a = LanDiscovery::spawn_with_sender(
        LanDiscoveryConfig::new(id_a, addr_a, 505)
            .with_semantic_profile(Some(profile))
            .with_alignment_policy(AlignmentPolicy::StrictMatch)
            .with_bind_addr("127.0.0.1:0")
            .with_multicast_group(None)
            .with_announce_targets(Vec::<String>::new())
            .with_announce_interval(Duration::from_millis(50)),
        port_a.sender(),
    )
    .await
    .expect("spawn disc A");

    // Inject a forged/spoofed UDP beacon at disc_a before legitimate peer B announces
    let attacker = UdpSocket::bind("127.0.0.1:0").await.expect("bind attacker");
    let mut forged = vec![0u8; 164];
    forged[0..4].copy_from_slice(b"HDSC");
    forged[4] = 1;
    attacker.send_to(&forged, disc_a.local_addr()).await.expect("send forged");

    // Start peer B discovery targeting disc_a
    let _disc_b = LanDiscovery::spawn_with_sender(
        LanDiscoveryConfig::new(id_b.clone(), addr_b, 505)
            .with_semantic_profile(Some(profile))
            .with_alignment_policy(AlignmentPolicy::StrictMatch)
            .with_bind_addr("127.0.0.1:0")
            .with_multicast_group(None)
            .with_announce_targets([disc_a.local_addr().to_string()])
            .with_announce_interval(Duration::from_millis(50)),
        port_b.sender(),
    )
    .await
    .expect("spawn disc B");

    // Without any manual add_peer(), A discovers B via signed beacon and establishes PFS AEAD!
    port_a.wait_ready(Duration::from_secs(3)).await.expect("A auto-discovered B");
    port_b.wait_ready(Duration::from_secs(3)).await.expect("B connected to A");

    let d_stats = disc_a.stats();
    assert!(d_stats.beacons_dropped_invalid >= 1, "forged beacon must be rejected: {d_stats:?}");
    assert!(d_stats.beacons_accepted >= 1);
    assert_eq!(d_stats.peers_auto_dialed, 1);

    let discovered = disc_a.discovered_peers();
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].node_id, id_b.node_id());
    assert_eq!(discovered[0].alignment, AlignmentStatus::Aligned);

    // Hot-updating LanDiscovery's profile propagates into subsequent signed beacons
    let profile_v2 = SemanticProfile::from_codebook_bytes(b"swarm-kb-v2", 2, 1001, 128);
    disc_a.update_semantic_profile(Some(profile_v2));
    _disc_b.update_semantic_profile(Some(profile_v2));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    loop {
        if disc_a
            .discovered_peers()
            .first()
            .and_then(|p| p.semantic_profile)
            == Some(profile_v2)
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "updated LanDiscovery profile did not propagate in time: {:?}",
            disc_a.discovered_peers()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    port_b.send_tokens(vec![7, 8, 9]).await.expect("send over discovered mesh");
    let pkt = port_a.recv_timeout(Duration::from_secs(2)).await.expect("recv");
    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![7, 8, 9]));
}
