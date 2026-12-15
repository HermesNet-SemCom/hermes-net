//! End-to-end integration tests for Hermes-Net v0.5.0:
//! - Encrypted `FLAG_CONTROL_PLANE` (`OpaqueControl`, `SubscriptionSync`, `PeerHeartbeat`) + forgery rejection
//! - `RoutingPolicy::SubscriptionAware` dynamic task routing & backward compatibility
//! - `skip_misaligned_broadcast` alignment-aware broadcast skipping + explicit unicast preservation
//! - `peer_timeout` liveness eviction & heartbeat keepalive
//! - Multi-level priority scheduling (`SendOptions::with_priority`) under backpressure
//! - Runtime `set_fec_config` mid-session Prefix UEP-FEC activation
//! - Split data vs. control wire byte observability counters

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    AlignmentPolicy, DeliveryPolicy, FecConfig, HermesPort, HermesPortConfig, OutboundQueuePolicy,
    PacketHeader, RoutingPolicy, SemanticPayload, SemanticProfile, SendOptions, DTYPE_FP32,
    FLAG_CONTROL_PLANE, MAX_OPAQUE_CONTROL_PAYLOAD,
};
use hermes_net::transport::{Transport, TransportResult, UdpTransport};
use tokio::net::UdpSocket;

/// Transport wrapper injecting fixed per-send serialization delay to create deterministic backpressure.
struct SlowSendTransport {
    inner: UdpTransport,
    send_delay: Duration,
}

#[async_trait]
impl Transport for SlowSendTransport {
    async fn send_packet(&self, target_addr: &str, payload: Bytes) -> TransportResult<()> {
        // Don't delay handshakes so initial setup completes fast; delay encrypted data frames.
        if payload.len() >= 4 && (payload[3] & hermes_net::core::FLAG_HANDSHAKE) == 0 {
            tokio::time::sleep(self.send_delay).await;
        }
        self.inner.send_packet(target_addr, payload).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

/// Transport wrapper dropping the first encrypted fragment of every fragmented message once armed.
struct DropFirstFragTransport {
    inner: UdpTransport,
    armed: Arc<AtomicUsize>,
    dropped_once: AtomicUsize,
}

#[async_trait]
impl Transport for DropFirstFragTransport {
    async fn send_packet(&self, target_addr: &str, payload: Bytes) -> TransportResult<()> {
        if self.armed.load(Ordering::Relaxed) > 0
            && payload.len() >= 4
            && (payload[3] & hermes_net::core::FLAG_FRAGMENTED) != 0
            && self.dropped_once.fetch_add(1, Ordering::Relaxed) == 0
        {
            return Ok(());
        }
        self.inner.send_packet(target_addr, payload).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn opaque_control_unicast_broadcast_and_forged_rejection() {
    let mut beta = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind beta"),
        HermesPortConfig::new(101).with_telemetry_interval(None),
    )
    .expect("spawn beta");

    let mut gamma = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind gamma"),
        HermesPortConfig::new(101).with_telemetry_interval(None),
    )
    .expect("spawn gamma");

    let alpha = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind alpha"),
        HermesPortConfig::new(101)
            .with_peer_addrs([beta.local_addr(), gamma.local_addr()])
            .with_telemetry_interval(None),
    )
    .expect("spawn alpha");

    alpha.wait_peers(2, Duration::from_secs(2)).await.expect("alpha ready");
    beta.wait_ready(Duration::from_secs(2)).await.expect("beta ready");
    gamma.wait_ready(Duration::from_secs(2)).await.expect("gamma ready");

    // Oversized opaque control payload is rejected immediately before hitting the wire.
    assert!(alpha
        .broadcast_control_frame(1, Bytes::from(vec![0u8; MAX_OPAQUE_CONTROL_PAYLOAD + 1]))
        .await
        .is_err());

    // Take independent control receiver on beta to verify decoupled concurrency from data recv().
    let mut beta_ctrl_rx = beta.take_control_rx().expect("take control_rx");
    assert!(beta.take_control_rx().is_none());

    // 1. Unicast control frame to beta only.
    alpha
        .send_control_frame(beta.node_id(), 7, Bytes::from_static(b"unicast-policy-v1"))
        .await
        .expect("send unicast control");
    let msg_b = tokio::time::timeout(Duration::from_secs(2), beta_ctrl_rx.recv())
        .await
        .expect("timeout")
        .expect("msg");
    assert_eq!(msg_b.source_node, alpha.node_id());
    assert_eq!(msg_b.channel_id, 7);
    assert_eq!(msg_b.payload, Bytes::from_static(b"unicast-policy-v1"));
    assert!(gamma.try_recv_control().is_err());

    // 2. Broadcast control frame reaches both beta and gamma.
    alpha
        .broadcast_control_frame(99, Bytes::from_static(b"global-budget:32000"))
        .await
        .expect("broadcast control");
    let bc_b = tokio::time::timeout(Duration::from_secs(2), beta_ctrl_rx.recv())
        .await
        .expect("timeout")
        .expect("msg");
    let bc_g = gamma
        .recv_control_timeout(Duration::from_secs(2))
        .await
        .expect("gamma ctrl");
    assert_eq!(bc_b.channel_id, 99);
    assert_eq!(bc_b.payload, Bytes::from_static(b"global-budget:32000"));
    assert_eq!(bc_g.channel_id, 99);
    assert_eq!(bc_g.payload, Bytes::from_static(b"global-budget:32000"));

    // 3. Inject forged FLAG_CONTROL_PLANE datagram impersonating alpha -> silently dropped!
    let attacker = UdpSocket::bind("127.0.0.1:0").await.expect("bind attacker");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let forged_hdr = PacketHeader::new(FLAG_CONTROL_PLANE, 101, 9999, now, alpha.node_id());
    let mut forged = forged_hdr.to_bytes().to_vec();
    forged.extend_from_slice(&[0xDE; 48]); // bogus nonce + tag + ciphertext
    attacker
        .send_to(&forged, gamma.local_addr())
        .await
        .expect("inject forged");

    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(gamma.stats().packets_dropped_crypto >= 1);
    assert!(gamma.try_recv_control().is_err());
}

#[tokio::test]
async fn subscription_aware_routing_dynamic_updates_and_misaligned_skip() {
    let prof_a = SemanticProfile::from_codebook_bytes(b"ont-A", 1, 7001, 64);
    let prof_other = SemanticProfile::from_codebook_bytes(b"ont-B", 1, 9999, 64);

    // Peer 1: aligned, initially subscribed only to task 101
    let mut peer1 = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind p1"),
        HermesPortConfig::new(101)
            .with_semantic_profile(Some(prof_a))
            .with_telemetry_interval(None),
    )
    .expect("spawn p1");

    // Peer 2: aligned, subscribed to task 101 + 202
    let mut peer2 = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind p2"),
        HermesPortConfig::new(101)
            .with_extra_tasks([202])
            .with_semantic_profile(Some(prof_a))
            .with_telemetry_interval(None),
    )
    .expect("spawn p2");

    // Peer 3: ontology mismatch (9999), subscribed to 101 + 202
    let mut peer3 = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind p3"),
        HermesPortConfig::new(101)
            .with_extra_tasks([202])
            .with_semantic_profile(Some(prof_other))
            .with_telemetry_interval(None),
    )
    .expect("spawn p3");

    // Coordinator: SubscriptionAware + skip_misaligned_broadcast = true
    let coord = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind coord"),
        HermesPortConfig::new(101)
            .with_extra_tasks([202])
            .with_peer_addrs([peer1.local_addr(), peer2.local_addr(), peer3.local_addr()])
            .with_semantic_profile(Some(prof_a))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
            .with_routing_policy(RoutingPolicy::SubscriptionAware {
                include_legacy_peers: true,
            })
            .with_skip_misaligned_broadcast(true)
            .with_telemetry_interval(None),
    )
    .expect("spawn coord");

    coord.wait_peers(3, Duration::from_secs(2)).await.expect("coord 3 peers");
    peer1.wait_ready(Duration::from_secs(2)).await.expect("p1 ready");
    peer2.wait_ready(Duration::from_secs(2)).await.expect("p2 ready");
    peer3.wait_ready(Duration::from_secs(2)).await.expect("p3 ready");

    // Wait briefly for initial encrypted SubscriptionSync frames to populate coordinator's peer table
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let peers = coord.peers();
        if peers.len() == 3 && peers.iter().all(|p| !p.subscribed_tasks.is_empty()) {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "SubscriptionSync did not converge: {peers:?}");
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    // Broadcast on task 202: ONLY peer2 should receive it (peer1 lacks task 202; peer3 is misaligned).
    coord
        .send_tokens_with_options(vec![2020], SendOptions::new().with_task_id(202))
        .await
        .expect("broadcast 202");

    let pkt2 = peer2.recv_timeout(Duration::from_secs(2)).await.expect("peer2 recv");
    assert_eq!(pkt2.payload, SemanticPayload::DiscreteTokens(vec![2020]));
    assert!(peer1.recv_timeout(Duration::from_millis(100)).await.is_err());
    assert!(peer3.recv_timeout(Duration::from_millis(100)).await.is_err());
    assert!(coord.stats().packets_skipped_routing >= 2);

    // Explicit unicast to misaligned peer3 MUST still honor explicit caller intent!
    coord
        .send_tokens_to(
            peer3.node_id(),
            vec![3030],
            SendOptions::new().with_task_id(202),
        )
        .await
        .expect("unicast to peer3");
    let pkt3 = peer3.recv_timeout(Duration::from_secs(2)).await.expect("peer3 unicast recv");
    assert_eq!(pkt3.payload, SemanticPayload::DiscreteTokens(vec![3030]));

    // Dynamic subscription update: peer1 subscribes to 202, peer2 unsubscribes from 202.
    peer1.subscribe_task(202).await.expect("p1 sub 202");
    peer2.unsubscribe_task(202).await.expect("p2 unsub 202");
    tokio::time::sleep(Duration::from_millis(100)).await;

    let p1_info = coord.peers().into_iter().find(|p| p.node_id == peer1.node_id()).unwrap();
    let p2_info = coord.peers().into_iter().find(|p| p.node_id == peer2.node_id()).unwrap();
    assert!(p1_info.subscribed_tasks.contains(&202));
    assert!(!p2_info.subscribed_tasks.contains(&202));

    coord
        .send_tokens_with_options(vec![2021], SendOptions::new().with_task_id(202))
        .await
        .expect("broadcast 202 updated");
    let pkt1 = peer1.recv_timeout(Duration::from_secs(2)).await.expect("peer1 now receives 202");
    assert_eq!(pkt1.payload, SemanticPayload::DiscreteTokens(vec![2021]));
    assert!(peer2.recv_timeout(Duration::from_millis(100)).await.is_err());

    // Broadcast on task 9999 subscribed by ZERO peers short-circuits cleanly without sending data bytes.
    let data_bytes_before = coord.stats().data_bytes_sent;
    let skipped_before = coord.stats().packets_skipped_routing;
    coord
        .send_tokens_with_options(vec![9999], SendOptions::new().with_task_id(9999))
        .await
        .expect("broadcast unsubscribed task");
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(coord.stats().data_bytes_sent, data_bytes_before);
    assert_eq!(coord.stats().packets_skipped_routing, skipped_before + 3);
}

#[tokio::test]
async fn aggressive_peer_timeout_under_default_telemetry_auto_derives_heartbeat() {
    // Both peers keep the default telemetry_interval = Some(250ms) while setting an aggressive
    // peer_timeout = Some(140ms) with heartbeat_interval = None. Auto-derived heartbeats (~46ms)
    // must keep both peers alive well past 140ms without false timeout eviction.
    let beta = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind beta"),
        HermesPortConfig::new(304).with_peer_timeout(Some(Duration::from_millis(140))),
    )
    .expect("spawn beta");

    let alpha = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind alpha"),
        HermesPortConfig::new(304)
            .with_peer_addr(beta.local_addr())
            .with_peer_timeout(Some(Duration::from_millis(140))),
    )
    .expect("spawn alpha");

    alpha.wait_ready(Duration::from_secs(2)).await.expect("alpha ready");
    beta.wait_ready(Duration::from_secs(2)).await.expect("beta ready");

    // Sleep 320ms (> 2x peer_timeout, > default 250ms telemetry_interval) with zero data traffic.
    tokio::time::sleep(Duration::from_millis(320)).await;

    assert_eq!(alpha.stats().peers_evicted_timeout, 0);
    assert_eq!(beta.stats().peers_evicted_timeout, 0);
    assert_eq!(alpha.peers().len(), 1);
    assert_eq!(beta.peers().len(), 1);
    assert!(
        beta.stats().control_frames_recv >= 3,
        "expected auto-derived PeerHeartbeat frames, got {:?}",
        beta.stats()
    );
}

#[tokio::test]
async fn peer_timeout_evicts_silent_peers_and_heartbeats_keep_active_alive() {
    let hub = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind hub"),
        HermesPortConfig::new(303)
            .with_telemetry_interval(None)
            .with_peer_timeout(Some(Duration::from_millis(180))),
    )
    .expect("spawn hub");

    // Active peer sends heartbeats every 40ms
    let active_peer = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind active"),
        HermesPortConfig::new(303)
            .with_peer_addr(hub.local_addr())
            .with_telemetry_interval(None)
            .with_heartbeat_interval(Some(Duration::from_millis(40))),
    )
    .expect("spawn active");

    // Silent peer sends no heartbeats and no telemetry, then drops
    let silent_peer = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind silent"),
        HermesPortConfig::new(303)
            .with_peer_addr(hub.local_addr())
            .with_telemetry_interval(None),
    )
    .expect("spawn silent");

    hub.wait_peers(2, Duration::from_secs(2)).await.expect("hub 2 peers");
    let initial_seen = hub
        .peers()
        .into_iter()
        .find(|p| p.node_id == active_peer.node_id())
        .unwrap()
        .last_seen_ms;

    drop(silent_peer);

    // Wait beyond peer_timeout (180ms) for liveness sweep to evict silent_peer
    tokio::time::sleep(Duration::from_millis(320)).await;

    let remaining = hub.peers();
    assert_eq!(remaining.len(), 1, "only active_peer should remain: {remaining:?}");
    assert_eq!(remaining[0].node_id, active_peer.node_id());
    assert!(remaining[0].last_seen_ms >= initial_seen);
    assert_eq!(hub.stats().peers_evicted_timeout, 1);
    assert_eq!(hub.stats().active_peers, 1);
}

#[tokio::test]
async fn multi_level_priority_scheduling_and_queue_backlog_under_backpressure() {
    let mut rx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        HermesPortConfig::new(10)
            .with_extra_tasks([20, 30, 40])
            .with_telemetry_interval(None),
    )
    .expect("spawn rx");

    let slow_tx = SlowSendTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        send_delay: Duration::from_millis(25),
    };
    let tx = HermesPort::spawn(
        slow_tx,
        HermesPortConfig::new(10)
            .with_extra_tasks([20, 30, 40])
            .with_peer_addr(rx.local_addr())
            .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // Saturate the 2-slot writer channel first, then enqueue low(20), med(128), high(240), critical
    for idx in 0..3u32 {
        tx.send_tokens_with_options(
            vec![idx],
            SendOptions::new().with_task_id(10).with_priority(10),
        )
        .await
        .expect("fill");
    }
    tx.send_tokens_with_options(vec![100], SendOptions::new().with_task_id(10).with_priority(20))
        .await
        .expect("low");
    tx.send_tokens_with_options(vec![200], SendOptions::new().with_task_id(20).with_priority(128))
        .await
        .expect("med");
    tx.send_tokens_with_options(vec![300], SendOptions::new().with_task_id(30).with_priority(240))
        .await
        .expect("high");
    tx.send_tokens_with_options(
        vec![400],
        SendOptions::new()
            .with_task_id(40)
            .with_critical(true)
            .with_priority(1),
    )
    .await
    .expect("crit");

    let mut received = Vec::new();
    while let Ok(pkt) = rx.recv_timeout(Duration::from_millis(300)).await {
        if let SemanticPayload::DiscreteTokens(v) = pkt.payload {
            received.push(v[0]);
        }
    }

    let pos_crit = received.iter().position(|&x| x == 400).expect("crit received");
    let pos_high = received.iter().position(|&x| x == 300).expect("high received");
    let pos_med = received.iter().position(|&x| x == 200).expect("med received");
    let pos_low = received.iter().position(|&x| x == 100).expect("low received");
    assert!(
        pos_crit < pos_high && pos_high < pos_med && pos_med < pos_low,
        "expected Critical < High < Med < Low order, got {received:?}"
    );
    assert_eq!(tx.queue_backlog(), 0);
}

#[tokio::test]
async fn runtime_set_fec_config_and_split_data_control_byte_counters() {
    let mut rx = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        HermesPortConfig::new(505)
            .with_delivery_policy(DeliveryPolicy::CompleteOnly {
                assembly_timeout: Duration::from_millis(120),
            })
            .with_telemetry_interval(None),
    )
    .expect("spawn rx");

    let armed = Arc::new(AtomicUsize::new(0));
    let tx_transport = DropFirstFragTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        armed: Arc::clone(&armed),
        dropped_once: AtomicUsize::new(0),
    };
    let tx = HermesPort::spawn(
        tx_transport,
        HermesPortConfig::new(505)
            .with_peer_addr(rx.local_addr())
            .with_fec(None) // starts with FEC disabled
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");
    tokio::time::sleep(Duration::from_millis(40)).await;

    // 1. Verify split control vs. data byte observability
    let s_before = tx.stats();
    assert!(s_before.control_bytes_sent > 0, "handshakes + sync count as control bytes");
    assert_eq!(s_before.data_bytes_sent, 0);

    tx.broadcast_control_frame(11, Bytes::from_static(b"ctrl-probe"))
        .await
        .expect("send ctrl");
    let ctrl_msg = rx.recv_control_timeout(Duration::from_secs(2)).await.expect("recv ctrl");
    assert_eq!(ctrl_msg.payload, Bytes::from_static(b"ctrl-probe"));

    let s_after_ctrl = tx.stats();
    assert!(s_after_ctrl.control_bytes_sent > s_before.control_bytes_sent);
    assert!(s_after_ctrl.control_frames_sent > s_before.control_frames_sent);
    assert_eq!(s_after_ctrl.data_bytes_sent, 0, "control frames must not pollute data_bytes_sent");
    assert!(rx.stats().control_bytes_recv > 0);
    assert!(rx.stats().control_frames_recv > 0);

    // 2. Dynamically enable Prefix UEP-FEC mid-session and arm fragment-0 drop
    tx.set_fec_config(Some(FecConfig::new(0.5, 1.0)))
        .await
        .expect("enable fec dynamically");
    tokio::time::sleep(Duration::from_millis(30)).await;
    armed.store(1, Ordering::Relaxed);

    // Send 8 KiB FP32 latent (7 fragments); fragment 0 will be dropped and recovered via FEC!
    let data: Vec<u8> = (0..2048).flat_map(|i| (i as f32).to_le_bytes()).collect();
    tx.send_latent([1, 2048, 0, 0], DTYPE_FP32, Bytes::from(data.clone()))
        .await
        .expect("send fragmented with dynamic fec");

    let pkt = rx.recv_timeout(Duration::from_secs(2)).await.expect("recovered packet");
    match pkt.payload {
        SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes.as_ref(), data.as_slice()),
        other => panic!("unexpected payload: {other:?}"),
    }
    assert!(rx.stats().fec_fragments_recovered >= 1);
    assert!(tx.stats().data_bytes_sent >= data.len() as u64);
    assert!(rx.stats().data_bytes_recv > 0);
}

/// Transport wrapper that deterministically drops the next `drop_remaining` outbound
/// `FLAG_CONTROL_PLANE` datagrams to simulate severe wireless burst loss erasing `SubscriptionSync`.
struct DropControlPlaneBurstTransport {
    inner: UdpTransport,
    drop_remaining: Arc<AtomicUsize>,
    dropped_total: Arc<AtomicUsize>,
}

fn take_drop_token(counter: &AtomicUsize) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
    false
}

#[async_trait]
impl Transport for DropControlPlaneBurstTransport {
    async fn send_packet(&self, target_addr: &str, payload: Bytes) -> TransportResult<()> {
        if payload.len() >= 4
            && (payload[3] & FLAG_CONTROL_PLANE) != 0
            && take_drop_token(&self.drop_remaining)
        {
            self.dropped_total.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.inner.send_packet(target_addr, payload).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn subscription_sync_self_heals_after_burst_loss_under_strict_subscription_routing() {
    let drop_remaining = Arc::new(AtomicUsize::new(2));
    let dropped_total = Arc::new(AtomicUsize::new(0));

    // Worker drops its initial handshake SubscriptionSync AND 1st retry (2 consecutive frames),
    // simulating an EP1_WLAN / EP3_GSM burst erasing post-handshake control sync.
    let worker_tx = DropControlPlaneBurstTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind worker"),
        drop_remaining: Arc::clone(&drop_remaining),
        dropped_total: Arc::clone(&dropped_total),
    };
    let mut worker = HermesPort::spawn(
        worker_tx,
        HermesPortConfig::new(101)
            .with_extra_tasks([202])
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(Some(Duration::from_millis(120))),
    )
    .expect("spawn worker");

    // Coordinator enforces strict SubscriptionAware routing with include_legacy_peers = false:
    // without anti-entropy recovery, worker would stay permanently blackholed.
    let coord = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind coord"),
        HermesPortConfig::new(101)
            .with_extra_tasks([202, 303])
            .with_peer_addr(worker.local_addr())
            .with_routing_policy(RoutingPolicy::SubscriptionAware {
                include_legacy_peers: false,
            })
            .with_telemetry_interval(None),
    )
    .expect("spawn coord");

    coord.wait_ready(Duration::from_secs(2)).await.expect("coord ready");
    worker.wait_ready(Duration::from_secs(2)).await.expect("worker ready");

    // Wait for staggered retry to heal the erased initial SubscriptionSync automatically.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if coord
            .peers()
            .first()
            .map(|p| p.subscribed_tasks.contains(&202))
            .unwrap_or(false)
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "initial SubscriptionSync did not self-heal after burst loss: {:?}",
            coord.peers()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(dropped_total.load(Ordering::Relaxed), 2);

    coord
        .send_tokens_with_options(vec![2020], SendOptions::new().with_task_id(202))
        .await
        .expect("broadcast 202");
    let pkt = worker
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("worker receives 202 after self-heal");
    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![2020]));

    // Now erase ALL 3 burst frames (initial + 2 retries) of a dynamic subscribe_task(303)
    // to verify periodic soft-state refresh heals even multi-burst blackouts.
    drop_remaining.store(3, Ordering::Relaxed);
    worker.subscribe_task(303).await.expect("subscribe 303");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if coord
            .peers()
            .first()
            .map(|p| p.subscribed_tasks.contains(&303))
            .unwrap_or(false)
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "periodic SubscriptionSync did not heal dynamic subscribe_task(303): {:?}",
            coord.peers()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(dropped_total.load(Ordering::Relaxed), 5);

    coord
        .send_tokens_with_options(vec![3030], SendOptions::new().with_task_id(303))
        .await
        .expect("broadcast 303");
    let pkt303 = worker
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("worker receives 303 after periodic refresh");
    assert_eq!(pkt303.payload, SemanticPayload::DiscreteTokens(vec![3030]));
}

#[tokio::test]
async fn asymmetric_multitask_hot_rehandshake_converges_without_control_storm() {
    let p_v1 = SemanticProfile::from_codebook_bytes(b"a2-codebook-v1", 1, 700, 128);
    let p_v2 = SemanticProfile::from_codebook_bytes(b"a2-codebook-v2", 2, 700, 128);

    // Agent primary task_id = 101, extra task = 0 (control/coordination domain).
    let agent = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind agent"),
        HermesPortConfig::new(101)
            .with_extra_tasks([0])
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(None),
    )
    .expect("spawn agent");

    // Coordinator only subscribes to task 0; Collector2 subscribes to [0, 102] (NOT 101!).
    let coord = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind coord"),
        HermesPortConfig::new(0)
            .with_peer_addr(agent.local_addr())
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(None),
    )
    .expect("spawn coord");

    let collector2 = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind col2"),
        HermesPortConfig::new(0)
            .with_extra_tasks([102])
            .with_peer_addr(agent.local_addr())
            .with_semantic_profile(Some(p_v1))
            .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(None),
    )
    .expect("spawn col2");

    agent.wait_peers(2, Duration::from_secs(2)).await.expect("agent 2 peers");
    coord.wait_ready(Duration::from_secs(2)).await.expect("coord ready");
    collector2.wait_ready(Duration::from_secs(2)).await.expect("col2 ready");

    // Agent evolves its codebook online: hot re-handshakes must reuse handshake_task_id=0
    // so Coordinator ([0]) and Collector2 ([0, 102]) accept instead of silently dropping!
    agent.update_semantic_profile(Some(p_v2)).await.expect("agent update v2");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let coord_v2 = coord
            .peers()
            .first()
            .and_then(|p| p.semantic_profile)
            == Some(p_v2);
        let col2_v2 = collector2
            .peers()
            .first()
            .and_then(|p| p.semantic_profile)
            == Some(p_v2);
        if coord_v2 && col2_v2 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "asymmetric hot re-handshake failed to converge: coord={:?}, col2={:?}",
            coord.peers(),
            collector2.peers()
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    assert_eq!(coord.stats().packets_dropped_malformed, 0);
    assert_eq!(collector2.stats().packets_dropped_malformed, 0);

    // Wait past the 2-shot SubscriptionSync retry window (~350ms), then verify zero ongoing
    // handshake storm (pending_dials must be completely drained).
    tokio::time::sleep(Duration::from_millis(400)).await;
    let ctrl_bytes_after_settle = agent.stats().control_bytes_sent;
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(
        agent.stats().control_bytes_sent,
        ctrl_bytes_after_settle,
        "expected zero residual handshake retry traffic after asymmetric hot re-handshake"
    );
}

#[tokio::test]
async fn pending_dials_exponential_backoff_and_peer_timeout_eviction() {
    // Part A: Without peer_timeout, retries back off exponentially (25->50->100->200->400->500ms)
    // instead of flooding at 40 Hz (~18 packets in 450ms).
    let sink_a = UdpSocket::bind("127.0.0.1:0").await.expect("bind sink_a");
    let sink_a_addr = sink_a.local_addr().unwrap().to_string();

    let _dialer_a = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind dialer_a"),
        HermesPortConfig::new(10)
            .with_peer_addr(sink_a_addr)
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(None),
    )
    .expect("spawn dialer_a");

    let mut count_a = 0usize;
    let mut buf = [0u8; 512];
    let end_a = tokio::time::Instant::now() + Duration::from_millis(450);
    while tokio::time::Instant::now() < end_a {
        let rem = end_a.saturating_duration_since(tokio::time::Instant::now());
        if let Ok(Ok(_)) = tokio::time::timeout(rem, sink_a.recv_from(&mut buf)).await {
            count_a += 1;
        }
    }
    assert!(
        (3..=7).contains(&count_a),
        "expected exponential backoff (3..=7 handshakes in 450ms, not 40 Hz flood), got {count_a}"
    );

    // Part B: With peer_timeout = 140ms, unresponsive pending_dials are evicted and go completely silent.
    let sink_b = UdpSocket::bind("127.0.0.1:0").await.expect("bind sink_b");
    let sink_b_addr = sink_b.local_addr().unwrap().to_string();

    let _dialer_b = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind dialer_b"),
        HermesPortConfig::new(10)
            .with_peer_addr(sink_b_addr)
            .with_peer_timeout(Some(Duration::from_millis(140)))
            .with_telemetry_interval(None)
            .with_subscription_sync_interval(None),
    )
    .expect("spawn dialer_b");

    // Wait beyond peer_timeout and drain any packets emitted before eviction.
    tokio::time::sleep(Duration::from_millis(220)).await;
    while sink_b.try_recv_from(&mut buf).is_ok() {}

    // After eviction, no more handshake datagrams should arrive.
    let extra = tokio::time::timeout(Duration::from_millis(220), sink_b.recv_from(&mut buf)).await;
    assert!(
        extra.is_err(),
        "expected zero handshake retries after peer_timeout evicted unresponsive pending_dial"
    );
}
