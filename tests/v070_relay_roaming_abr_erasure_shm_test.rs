//! Integration tests for Hermes-Net `v0.7.0`:
//! - Zero-Knowledge Authenticated UDP Relay (`RelayServer` + `RelayTransport`), forged
//!   registration rejection, and Byzantine relay bit-flip defense
//! - Authenticated Peer Address Roaming (`PeerEvent::AddressMigrated` + spoof rejection)
//! - Queue-Aware & Multicast Coverage-Quantile Semantic ABR (`QueueAwareAbrConfig`)
//! - Erasure-Aware Partial Delivery Metadata (`recv_with_meta()` / `DeliveryMeta`)
//! - Multi-Process Shared-Memory Lock-Free Ring IPC (`ShmTransport` + `HermesPort::bind_shm`)

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    compute_link_advice_with_config, compute_multicast_link_advice, DeliveryPolicy, FecConfig,
    HermesPort, HermesPortConfig, LinkMetrics, PeerEvent, QueueAwareAbrConfig,
    RecommendedQuantize, SemanticPayload, DTYPE_FP32, FLAG_FRAGMENTED, FLAG_HANDSHAKE,
};
use hermes_net::transport::{
    format_relay_addr, relay::RELAY_KIND_REGISTER, LocalBus, RelayServer, RelayServerConfig,
    Transport, TransportResult, UdpTransport, RELAY_MAGIC, RELAY_VERSION,
};
use tokio::sync::broadcast;

async fn next_event(
    rx: &mut broadcast::Receiver<PeerEvent>,
    timeout: Duration,
) -> Option<PeerEvent> {
    tokio::time::timeout(timeout, async {
        loop {
            match rx.recv().await {
                Ok(ev) => return Some(ev),
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    })
    .await
    .ok()
    .flatten()
}

#[tokio::test]
async fn zero_knowledge_relay_end_to_end_and_forged_registration_rejected() {
    let relay = RelayServer::bind("127.0.0.1:0", RelayServerConfig::default())
        .await
        .expect("bind relay");
    let relay_addr = relay.local_addr().to_string();

    // Send a forged 112-byte registration frame (bad signature) and verify rejection.
    let attacker = UdpTransport::bind("127.0.0.1:0").await.expect("attacker");
    let mut forged = vec![0u8; 112];
    forged[0..2].copy_from_slice(&RELAY_MAGIC.to_be_bytes());
    forged[2] = RELAY_VERSION;
    forged[3] = RELAY_KIND_REGISTER;
    attacker
        .send_packet(&relay_addr, Bytes::from(forged))
        .await
        .expect("send forged");

    let cfg_b = HermesPortConfig::new(301);
    let node_b_relay_addr = format_relay_addr(&cfg_b.identity.node_id());
    let mut port_b = HermesPort::bind_relay("127.0.0.1:0", &relay_addr, cfg_b)
        .await
        .expect("bind relay port b");
    assert_eq!(port_b.local_addr(), node_b_relay_addr);

    let cfg_a = HermesPortConfig::new(301).with_peer_addr(node_b_relay_addr.clone());
    let port_a = HermesPort::bind_relay("127.0.0.1:0", &relay_addr, cfg_a)
        .await
        .expect("bind relay port a");

    port_a
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("port a ready via relay");
    port_b
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("port b ready via relay");

    let latent = Bytes::from(vec![0x3Cu8; 4096]);
    port_a
        .send_latent([1, 1024, 0, 0], DTYPE_FP32, latent.clone())
        .await
        .expect("send latent via relay");

    let received = port_b
        .recv_with_meta_timeout(Duration::from_secs(3))
        .await
        .expect("recv latent via relay");
    assert!(!received.meta.is_partial);
    assert_eq!(received.meta.missing_fragment_indices.len(), 0);
    match received.packet.payload {
        SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes, latent),
        other => panic!("expected LatentTensor, got {other:?}"),
    }

    let stats = relay.stats();
    assert!(
        stats.registrations_rejected >= 1,
        "forged registration must be rejected: {stats:?}"
    );
    assert!(
        stats.registrations_accepted >= 2,
        "both nodes must register: {stats:?}"
    );
    assert!(
        stats.frames_forwarded >= 2,
        "relay must have forwarded opaque frames: {stats:?}"
    );
}

/// Wrapper simulating a mobile agent whose network interface roams from `addr_v1` to `addr_v2`
/// mid-session (e.g., Wi-Fi -> 5G or NAT port rebinding) while keeping the same local endpoint.
struct RoamingRewriteTransport<T: Transport> {
    inner: T,
    roamed: Arc<AtomicBool>,
    v1_addr: String,
    v2_addr: String,
}

#[async_trait]
impl<T: Transport> Transport for RoamingRewriteTransport<T> {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        // Rewrite outbound destination back to the underlying LocalBus address when replying to v2.
        let physical = if peer_addr == self.v2_addr {
            &self.v1_addr
        } else {
            peer_addr
        };
        self.inner.send_packet(physical, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let (src, data) = self.inner.recv_packet().await?;
        if src == self.v1_addr && self.roamed.load(Ordering::Acquire) {
            Ok((self.v2_addr.clone(), data))
        } else {
            Ok((src, data))
        }
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn authenticated_peer_address_roaming_migrates_and_rejects_spoof() {
    let bus = LocalBus::new();
    let tx_a = bus.bind("inproc://roam-a-wifi").expect("bind a");
    let tx_b_raw = bus.bind("inproc://roam-b").expect("bind b");
    let tx_attacker = bus.bind("inproc://attacker").expect("bind attacker");

    let roamed = Arc::new(AtomicBool::new(false));
    let tx_b = RoamingRewriteTransport {
        inner: tx_b_raw,
        roamed: Arc::clone(&roamed),
        v1_addr: "inproc://roam-a-wifi".to_string(),
        v2_addr: "inproc://roam-a-5g".to_string(),
    };

    let mut port_b = HermesPort::spawn(tx_b, HermesPortConfig::new(404)).expect("spawn b");
    let mut events_b = port_b.subscribe_events();

    let mut port_a = HermesPort::spawn(
        tx_a,
        HermesPortConfig::new(404).with_peer_addr("inproc://roam-b"),
    )
    .expect("spawn a");

    port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b");
    assert_eq!(port_b.peers()[0].peer_addr, "inproc://roam-a-wifi");

    // 1. Unauthenticated spoofed frame claiming A's node_id with fresh timestamp & sequence_id
    //    from attacker address must fail AEAD authentication and must NOT migrate `peer_addr`.
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let mut spoof = vec![0u8; 96];
    spoof[0..2].copy_from_slice(&hermes_net::core::HERMES_MAGIC.to_be_bytes());
    spoof[2] = hermes_net::core::CURRENT_VERSION;
    spoof[4..8].copy_from_slice(&404u32.to_be_bytes());
    spoof[8..16].copy_from_slice(&9_999u64.to_be_bytes());
    spoof[16..24].copy_from_slice(&now_ms.to_be_bytes());
    spoof[24..56].copy_from_slice(&port_a.node_id());
    tx_attacker
        .send_packet("inproc://roam-b", Bytes::from(spoof))
        .await
        .expect("send spoof");
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        port_b.peers()[0].peer_addr,
        "inproc://roam-a-wifi",
        "spoofed unauthenticated packet must not hijack peer_addr"
    );
    assert!(port_b.stats().packets_dropped_crypto >= 1);

    // 2. Flip A onto 5G address and send an authenticated AEAD packet -> seamless migration!
    roamed.store(true, Ordering::Release);
    port_a
        .send_raw(Bytes::from_static(b"roamed-to-5g"))
        .await
        .expect("send from new addr");

    let pkt = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv after roam");
    assert_eq!(
        pkt.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"roamed-to-5g"))
    );

    let mut saw_migrated = false;
    for _ in 0..8 {
        if let Some(PeerEvent::AddressMigrated {
            node_id,
            old_addr,
            new_addr,
        }) = next_event(&mut events_b, Duration::from_millis(500)).await
        {
            if node_id == port_a.node_id()
                && old_addr == "inproc://roam-a-wifi"
                && new_addr == "inproc://roam-a-5g"
            {
                saw_migrated = true;
                break;
            }
        }
    }
    assert!(saw_migrated, "expected PeerEvent::AddressMigrated");
    assert_eq!(port_b.peers()[0].peer_addr, "inproc://roam-a-5g");
    assert_eq!(port_b.stats().peer_migrations, 1);

    // 3. Verify B's reply routes cleanly to the migrated peer without any re-handshake.
    port_b
        .send_raw(Bytes::from_static(b"reply-on-5g"))
        .await
        .expect("reply");
    let reply = port_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv reply");
    assert_eq!(
        reply.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"reply-on-5g"))
    );
}

#[test]
fn queue_aware_and_multicast_coverage_quantile_abr_behavior() {
    let cfg = QueueAwareAbrConfig::default();

    // 1. Backlog-driven escalation even with 0% loss and 5ms RTT (Queue-Aware SemCom).
    let healthy = LinkMetrics::new([1; 32], 5.0, 1.0, 0.0, 0, 5);
    let mut queued_mid = healthy;
    queued_mid.outbound_backlog = 6;
    let mut queued_high = healthy;
    queued_high.outbound_backlog = 20;

    let adv_low = compute_link_advice_with_config(healthy, cfg);
    let adv_mid = compute_link_advice_with_config(queued_mid, cfg);
    let adv_high = compute_link_advice_with_config(queued_high, cfg);
    assert_eq!(adv_low.quantize, RecommendedQuantize::Fp32);
    assert_eq!(adv_mid.quantize, RecommendedQuantize::Fp16);
    assert_eq!(adv_high.quantize, RecommendedQuantize::QInt8);
    assert!(adv_low.congestion_score < adv_mid.congestion_score);
    assert!(adv_mid.congestion_score < adv_high.congestion_score);

    // 2. RQ-NAC multicast coverage-quantile selection across 10 peers (9 healthy + 1 outlier).
    let mut peers = Vec::new();
    for i in 0..9u8 {
        peers.push(LinkMetrics::new([i; 32], 8.0, 1.0, 0.0, 0, 10));
    }
    peers.push(LinkMetrics::new([0xFF; 32], 250.0, 40.0, 0.25, 0, 10));

    // At 90% coverage quantile, 9 healthy peers qualify -> stays at Fp32 (not throttled by 1 outlier).
    let mc90 = compute_multicast_link_advice(&peers, 0.90, cfg).expect("mc90");
    assert_eq!(mc90.quantize, RecommendedQuantize::Fp32);

    // At 100% coverage quantile, worst outlier governs -> drops to QInt8.
    let mc100 = compute_multicast_link_advice(&peers, 1.00, cfg).expect("mc100");
    assert_eq!(mc100.quantize, RecommendedQuantize::QInt8);
    assert_eq!(mc100.peer_node_id, [0xFF; 32]);

    // NaN coverage quantile safely defaults to conservative 1.0 (worst peer) without panicking.
    let mc_nan = compute_multicast_link_advice(&peers, f32::NAN, cfg).expect("mc_nan");
    assert_eq!(mc_nan.quantize, RecommendedQuantize::QInt8);

    // Non-finite telemetry metrics are safely sanitized into `[0.0, 1.0]`.
    let nan_metrics = LinkMetrics::new([7; 32], f32::NAN, -5.0, f32::INFINITY, 0, 1);
    let adv_nan = compute_link_advice_with_config(nan_metrics, cfg);
    assert!(adv_nan.congestion_score.is_finite());
    assert!((0.0..=1.0).contains(&adv_nan.congestion_score));
}

/// Transport dropping fragment 0 (to force FEC prefix recovery) AND trailing fragments >= 4
/// (to force erasure-aware partial delivery with non-empty `missing_fragment_indices`).
struct PrefixFecAndTailErasureTransport<T: Transport> {
    inner: T,
    frag_seen: AtomicUsize,
}

#[async_trait]
impl<T: Transport> Transport for PrefixFecAndTailErasureTransport<T> {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if data.len() >= 4
            && (data[3] & FLAG_HANDSHAKE) == 0
            && (data[3] & FLAG_FRAGMENTED) != 0
        {
            let idx = self.frag_seen.fetch_add(1, Ordering::Relaxed);
            // Drop fragment 0 (recovered by FEC!) and trailing fragments 4.. (partial delivery!)
            if idx == 0 || idx >= 4 {
                return Ok(());
            }
        }
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn erasure_aware_partial_delivery_exposes_exact_prefix_and_missing_indices() {
    let bus = LocalBus::new();
    let tx_a_raw = bus.bind("inproc://erasure-a").expect("bind a");
    let tx_b = bus.bind("inproc://erasure-b").expect("bind b");

    let tx_a = PrefixFecAndTailErasureTransport {
        inner: tx_a_raw,
        frag_seen: AtomicUsize::new(0),
    };

    let cfg_b = HermesPortConfig::new(505)
        .with_delivery_policy(DeliveryPolicy::PrefixPartial {
            min_prefix_ratio: 0.4,
            assembly_timeout: Duration::from_millis(80),
        })
        .with_fragment_pacing(None);
    let mut port_b = HermesPort::spawn(tx_b, cfg_b).expect("spawn b");

    let cfg_a = HermesPortConfig::new(505)
        .with_peer_addr("inproc://erasure-b")
        .with_max_fragment_payload(512)
        .with_fec(Some(FecConfig::new(0.5, 0.5)))
        .with_fragment_pacing(None);
    let port_a = HermesPort::spawn(tx_a, cfg_a).expect("spawn a");

    port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

    // 4096 bytes + tensor header -> 9 fragments; FecConfig(0.5, 0.5) protects prefix 0..5 with
    // 3 RS parity shards. Transport drops fragment 0 and fragments 4..9, so RS-FEC recovers both
    // fragment 0 and fragment 4 zero-RTT (`fec_recovered_fragments == 2`), yielding contiguous
    // prefix 0..5 and exact missing tail `[5, 6, 7, 8]`.
    let tensor: Vec<u8> = (0..1024u32)
        .flat_map(|i| ((i + 1) as f32).to_le_bytes())
        .collect();
    port_a
        .send_latent([1, 1024, 0, 0], DTYPE_FP32, Bytes::from(tensor))
        .await
        .expect("send fragmented tensor");

    let received = port_b
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv partial with erasure metadata");

    assert!(received.meta.is_partial, "must report partial delivery");
    assert_eq!(
        received.meta.fec_recovered_fragments, 2,
        "dropped prefix fragments 0 and 4 must both be recovered zero-RTT via Prefix UEP-FEC"
    );
    assert_eq!(received.meta.contiguous_prefix_fragments, 5);
    assert!(received.meta.received_prefix_bytes > 0);
    assert!(received.meta.received_prefix_bytes < received.meta.total_payload_bytes);
    assert!(received.meta.received_prefix_ratio() >= 0.5 && received.meta.received_prefix_ratio() < 1.0);
    assert_eq!(received.meta.missing_fragment_indices, vec![5, 6, 7, 8]);
}

#[cfg(unix)]
#[tokio::test]
async fn shm_transport_1_5mb_tensor_roundtrip_and_raii_cleanup() {
    let pid = std::process::id();
    let path_a = std::env::temp_dir().join(format!("hermes-v070-shm-a-{pid}.shm"));
    let path_b = std::env::temp_dir().join(format!("hermes-v070-shm-b-{pid}.shm"));

    {
        let mut port_b = HermesPort::bind_shm(&path_b, 909, None).expect("bind shm b");
        let port_a =
            HermesPort::bind_shm(&path_a, 909, Some(port_b.local_addr().to_string()))
                .expect("bind shm a");

        port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
        port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

        // 1.5 MiB multimodal/VLA tensor (393,216 FP32 elements).
        let total_bytes = 384 * 1024 * 4;
        let payload: Vec<u8> = (0..total_bytes).map(|i| (i % 251) as u8).collect();
        let expected = Bytes::from(payload);

        port_a
            .send_latent([1, 384, 1024, 0], DTYPE_FP32, expected.clone())
            .await
            .expect("send 1.5 MiB over SHM");

        let received = port_b
            .recv_with_meta_timeout(Duration::from_secs(3))
            .await
            .expect("recv 1.5 MiB over SHM");
        assert!(!received.meta.is_partial);
        assert!(
            received.meta.total_fragments <= 2,
            "1 MiB SHM max_fragment_payload should send 1.5 MiB in at most 2 fragments, got {}",
            received.meta.total_fragments
        );
        match received.packet.payload {
            SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes, expected),
            other => panic!("expected LatentTensor, got {other:?}"),
        }
    }

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!path_a.exists(), "shm file a should be cleaned up on drop");
    assert!(!path_b.exists(), "shm file b should be cleaned up on drop");
}

#[tokio::test]
async fn relay_rejects_replayed_signed_registration_and_port_hot_updates_abr() {
    use hermes_net::guard::NodeIdentity;

    let relay = RelayServer::bind("127.0.0.1:0", RelayServerConfig::default())
        .await
        .expect("bind relay");
    let raw_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind raw udp");

    // Craft a valid Ed25519-signed Register frame with fixed (ts, nonce).
    let identity = NodeIdentity::generate();
    let node_id = identity.node_id();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let mut reg = Vec::with_capacity(112);
    reg.extend_from_slice(&RELAY_MAGIC.to_be_bytes());
    reg.push(RELAY_VERSION);
    reg.push(RELAY_KIND_REGISTER);
    reg.extend_from_slice(&node_id);
    reg.extend_from_slice(&now_ms.to_be_bytes());
    reg.extend_from_slice(&7u32.to_be_bytes());
    let sig = identity.sign(&reg[..48]);
    reg.extend_from_slice(&sig.to_bytes());
    let reg_bytes = Bytes::from(reg);

    // 1st submission accepted.
    raw_udp
        .send_packet(relay.local_addr(), reg_bytes.clone())
        .await
        .expect("send reg 1");
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(relay.stats().registrations_accepted, 1);
    assert_eq!(relay.stats().registrations_rejected, 0);

    // Exact replay of the same signed frame within clock-drift window MUST be rejected!
    raw_udp
        .send_packet(relay.local_addr(), reg_bytes)
        .await
        .expect("send replay");
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(relay.stats().registrations_accepted, 1);
    assert_eq!(
        relay.stats().registrations_rejected,
        1,
        "replayed signed registration with non-increasing (ts, nonce) must be rejected"
    );

    // Runtime hot-update of QueueAwareAbrConfig on a live HermesPort.
    let bus = LocalBus::new();
    let tx_a = bus.bind("inproc://abr-hot-a").expect("bind a");
    let tx_b = bus.bind("inproc://abr-hot-b").expect("bind b");
    let port_b = HermesPort::spawn(tx_b, HermesPortConfig::new(808)).expect("spawn b");
    let port_a = HermesPort::spawn(
        tx_a,
        HermesPortConfig::new(808).with_peer_addr("inproc://abr-hot-b"),
    )
    .expect("spawn a");
    port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

    // Default config sees healthy Fp32.
    let adv_before = port_a.multicast_link_advice(0.9).expect("adv before");
    assert_eq!(adv_before.quantize, RecommendedQuantize::Fp32);

    // Hot-tighten severe_backlog=0 -> immediately downshifts to QInt8 without restart.
    let mut strict = port_a.abr_config();
    strict.severe_backlog = 0;
    port_a.set_abr_config(strict);
    let adv_after = port_a.multicast_link_advice(0.9).expect("adv after");
    assert_eq!(adv_after.quantize, RecommendedQuantize::QInt8);
}
