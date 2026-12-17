//! Integration tests for Hermes-Net `v0.6.0`:
//! - Event-driven `PeerEvent` lifecycle stream (`Connected`, `SubscriptionsChanged`,
//!   `Rehandshaken`, `ProfileUpdated`, `Removed`, `EvictedTimeout`)
//! - Optional automatic PFS session key rotation (`KeyRotationPolicy::by_packets` & `by_age`)
//! - Configurable `FragmentPacingConfig` + `UdpTransport::bind_with_buffers`
//! - Local low-latency IPC transports (`LocalBus`/`InProcessTransport` and `UnixDatagramTransport`)

use std::time::Duration;

use bytes::Bytes;
use hermes_net::core::{
    AlignmentPolicy, AlignmentStatus, FecConfig, FragmentPacingConfig, HermesPort,
    HermesPortConfig, KeyRotationPolicy, PeerEvent, SemanticPayload, SemanticProfile, SendOptions,
    DTYPE_FP32,
};
use hermes_net::transport::{LocalBus, Transport, UdpTransport};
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
async fn peer_event_stream_emits_full_lifecycle_without_polling() {
    let bus = LocalBus::new();
    let tx_a = bus.bind("inproc://ev-a").expect("bind a");
    let tx_b = bus.bind("inproc://ev-b").expect("bind b");

    let profile_v1 = SemanticProfile::from_codebook_bytes(b"codebook-v1", 1, 7, 128);
    let profile_v2 = SemanticProfile::from_codebook_bytes(b"codebook-v2", 2, 7, 128);

    let cfg_b = HermesPortConfig::new(101)
        .with_semantic_profile(Some(profile_v1))
        .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
        .with_fragment_pacing(None);
    let port_b = HermesPort::spawn(tx_b, cfg_b).expect("spawn b");
    let mut events_b = port_b.subscribe_events();
    let mut events_b_clone = port_b.sender().subscribe_events();

    let cfg_a = HermesPortConfig::new(101)
        .with_peer_addr("inproc://ev-b")
        .with_semantic_profile(Some(profile_v1))
        .with_alignment_policy(AlignmentPolicy::WarnAndAllow)
        .with_fragment_pacing(None);
    let port_a = HermesPort::spawn(tx_a, cfg_a).expect("spawn a");

    // 1. Connected event arrives on both independent subscribers.
    let ev1 = next_event(&mut events_b, Duration::from_secs(2))
        .await
        .expect("Connected event");
    let ev1_clone = next_event(&mut events_b_clone, Duration::from_secs(2))
        .await
        .expect("Connected event on second subscriber");
    assert_eq!(ev1, ev1_clone);
    match ev1 {
        PeerEvent::Connected {
            node_id,
            peer_addr,
            semantic_profile,
            alignment,
        } => {
            assert_eq!(node_id, port_a.node_id());
            assert_eq!(peer_addr, "inproc://ev-a");
            assert_eq!(semantic_profile, Some(profile_v1));
            assert_eq!(alignment, AlignmentStatus::Aligned);
        }
        other => panic!("expected Connected, got {other:?}"),
    }

    // 2. SubscriptionsChanged event fires on initial sync + dynamic subscribe_task.
    port_a.subscribe_task(202).await.expect("subscribe 202");
    let mut saw_202 = false;
    for _ in 0..4 {
        if let Some(PeerEvent::SubscriptionsChanged {
            node_id,
            subscribed_tasks,
        }) = next_event(&mut events_b, Duration::from_secs(2)).await
        {
            assert_eq!(node_id, port_a.node_id());
            if subscribed_tasks == vec![101, 202] {
                saw_202 = true;
                break;
            }
        }
    }
    assert!(saw_202, "expected SubscriptionsChanged with [101, 202]");

    // 3. Online codebook evolution emits Rehandshaken + ProfileUpdated with VersionDrift.
    port_a
        .update_semantic_profile(Some(profile_v2))
        .await
        .expect("update profile");
    let mut saw_rehandshake = false;
    let mut saw_profile_update = false;
    for _ in 0..6 {
        let Some(ev) = next_event(&mut events_b, Duration::from_secs(2)).await else {
            break;
        };
        match ev {
            PeerEvent::Rehandshaken {
                node_id,
                semantic_profile,
                ..
            } if node_id == port_a.node_id() && semantic_profile == Some(profile_v2) => {
                saw_rehandshake = true;
            }
            PeerEvent::ProfileUpdated {
                node_id,
                semantic_profile,
                alignment,
                ..
            } if node_id == port_a.node_id()
                && semantic_profile == Some(profile_v2)
                && matches!(alignment, AlignmentStatus::VersionDrift { .. }) =>
            {
                saw_profile_update = true;
            }
            _ => {}
        }
        if saw_rehandshake && saw_profile_update {
            break;
        }
    }
    assert!(saw_rehandshake, "expected Rehandshaken event");
    assert!(saw_profile_update, "expected ProfileUpdated event");

    // 4. Explicit remove_peer emits Removed event.
    port_b
        .remove_peer(port_a.node_id())
        .await
        .expect("remove peer");
    let mut saw_removed = false;
    for _ in 0..4 {
        if let Some(PeerEvent::Removed { node_id, peer_addr }) =
            next_event(&mut events_b, Duration::from_secs(2)).await
        {
            if node_id == port_a.node_id() && peer_addr == "inproc://ev-a" {
                saw_removed = true;
                break;
            }
        }
    }
    assert!(saw_removed, "expected Removed event");
}

#[tokio::test]
async fn peer_event_stream_emits_evicted_timeout() {
    let bus = LocalBus::new();
    let tx_a = bus.bind("inproc://to-a").expect("bind a");
    let tx_b = bus.bind("inproc://to-b").expect("bind b");

    let cfg_b = HermesPortConfig::new(101)
        .with_peer_timeout(Some(Duration::from_millis(160)))
        .with_telemetry_interval(None)
        .with_subscription_sync_interval(None);
    let port_b = HermesPort::spawn(tx_b, cfg_b).expect("spawn b");
    let mut events_b = port_b.subscribe_events();

    let cfg_a = HermesPortConfig::new(101)
        .with_peer_addr("inproc://to-b")
        .with_telemetry_interval(None)
        .with_subscription_sync_interval(None);
    let port_a = HermesPort::spawn(tx_a, cfg_a).expect("spawn a");
    let node_a = port_a.node_id();

    port_b
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("ready");
    // Drop port A immediately so it stops sending frames.
    drop(port_a);

    let mut saw_evicted = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline {
        if let Some(PeerEvent::EvictedTimeout { node_id, peer_addr }) =
            next_event(&mut events_b, Duration::from_millis(400)).await
        {
            if node_id == node_a && peer_addr == "inproc://to-a" {
                saw_evicted = true;
                break;
            }
        }
    }
    assert!(saw_evicted, "expected EvictedTimeout event");
    assert_eq!(port_b.stats().peers_evicted_timeout, 1);
}

#[tokio::test]
async fn pfs_key_rotation_by_packets_and_age_in_asymmetric_mesh() {
    let bus = LocalBus::new();
    let tx_agent = bus.bind("inproc://rot-agent").expect("bind agent");
    let tx_coord = bus.bind("inproc://rot-coord").expect("bind coord");

    // Asymmetric mesh: coordinator subscribes only to task 0; agent primary task is 101 + extra 0.
    let cfg_coord = HermesPortConfig::new(0)
        .with_peer_addr("inproc://rot-agent")
        .with_key_rotation(Some(KeyRotationPolicy::by_age(Duration::from_millis(120))))
        .with_fragment_pacing(None);
    let mut coord = HermesPort::spawn(tx_coord, cfg_coord).expect("spawn coord");
    let mut coord_events = coord.subscribe_events();

    let cfg_agent = HermesPortConfig::new(101)
        .with_extra_tasks([0])
        .with_key_rotation(Some(KeyRotationPolicy::by_packets(8)))
        .with_fragment_pacing(None);
    let agent = HermesPort::spawn(tx_agent, cfg_agent).expect("spawn agent");

    coord
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("coord ready");
    agent
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("agent ready");

    // Send 12 packets on task 0 -> exceeds agent's 8-packet threshold -> triggers PFS rotation.
    for i in 0u32..12 {
        agent
            .send_tokens_with_options(vec![i], SendOptions::new().with_task_id(0))
            .await
            .expect("send");
    }

    // Wait briefly for silent re-handshake and verify traffic continues seamlessly afterward.
    let mut saw_rehandshake = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline {
        if let Some(PeerEvent::Rehandshaken { node_id, .. }) =
            next_event(&mut coord_events, Duration::from_millis(300)).await
        {
            if node_id == agent.node_id() {
                saw_rehandshake = true;
                break;
            }
        }
    }
    assert!(saw_rehandshake, "expected Rehandshaken event from PFS rotation");
    assert!(
        coord.stats().key_rotations_completed >= 1,
        "coord should record at least one key rotation"
    );

    // Send another sentinel packet after rotation and verify decryption succeeds under new keys.
    agent
        .send_tokens_with_options(vec![999_999], SendOptions::new().with_task_id(0))
        .await
        .expect("send post-rotation");

    let mut got_sentinel = false;
    for _ in 0..20 {
        if let Ok(pkt) = coord.recv_timeout(Duration::from_secs(2)).await {
            if let SemanticPayload::DiscreteTokens(toks) = pkt.payload {
                if toks == vec![999_999] {
                    got_sentinel = true;
                    break;
                }
            }
        }
    }
    assert!(got_sentinel, "post-rotation AEAD traffic must flow seamlessly");
}

#[tokio::test]
async fn inproc_large_256kb_comvla_tensor_with_unthrottled_pacing() {
    let bus = LocalBus::new();
    let tx_a = bus.bind("inproc://vla-a").expect("bind a");
    let tx_b = bus.bind("inproc://vla-b").expect("bind b");

    let cfg_b = HermesPortConfig::new(77).with_fragment_pacing(None);
    let mut port_b = HermesPort::spawn(tx_b, cfg_b).expect("spawn b");

    let cfg_a = HermesPortConfig::new(77)
        .with_peer_addr("inproc://vla-b")
        .with_fec(Some(FecConfig::new(0.5, 0.25)))
        .with_fragment_pacing(Some(FragmentPacingConfig::new(64, Duration::ZERO)));
    let port_a = HermesPort::spawn(tx_a, cfg_a).expect("spawn a");

    port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

    // ComVLA 256 KiB split-inference step (65,536 FP32 floats).
    let payload: Vec<u8> = (0u32..65_536)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let expected = Bytes::from(payload);

    port_a
        .send_latent([1, 256, 256, 0], DTYPE_FP32, expected.clone())
        .await
        .expect("send 256KB");

    let pkt = port_b
        .recv_timeout(Duration::from_secs(3))
        .await
        .expect("recv 256KB");
    match pkt.payload {
        SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } => {
            assert_eq!(dims, [1, 256, 256, 0]);
            assert_eq!(dtype, DTYPE_FP32);
            assert_eq!(raw_bytes, expected);
        }
        other => panic!("expected LatentTensor, got {other:?}"),
    }
}

#[cfg(unix)]
#[tokio::test]
async fn unix_datagram_ipc_end_to_end_and_cleanup() {
    let pid = std::process::id();
    let path_a = std::env::temp_dir().join(format!("hermes-v060-ipc-a-{pid}.sock"));
    let path_b = std::env::temp_dir().join(format!("hermes-v060-ipc-b-{pid}.sock"));

    {
        let mut port_b = HermesPort::bind_unix(&path_b, 88, None).expect("bind unix b");
        let port_a =
            HermesPort::bind_unix(&path_a, 88, Some(port_b.local_addr().to_string()))
                .expect("bind unix a");

        port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
        port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

        let data = Bytes::from(vec![0x5Au8; 16 * 1024]);
        port_a
            .send_latent([1, 4096, 0, 0], DTYPE_FP32, data.clone())
            .await
            .expect("send over unix ipc");

        let pkt = port_b
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv over unix ipc");
        match pkt.payload {
            SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes, data),
            other => panic!("expected LatentTensor, got {other:?}"),
        }
    }

    // Give the aborted background driver tasks a brief tick to drop their Arc<UnixDatagramTransport>.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!path_a.exists(), "unix socket a should be removed on drop");
    assert!(!path_b.exists(), "unix socket b should be removed on drop");
}

#[tokio::test]
async fn udp_bind_with_buffers_roundtrip() {
    let t_b = UdpTransport::bind_with_buffers("127.0.0.1:0", Some(1024 * 1024), Some(1024 * 1024))
        .await
        .expect("bind b with buffers");
    let b_addr = t_b.local_addr().expect("b addr");
    let t_a = UdpTransport::bind_with_buffers("127.0.0.1:0", Some(1024 * 1024), Some(1024 * 1024))
        .await
        .expect("bind a with buffers");

    let mut port_b = HermesPort::spawn(t_b, HermesPortConfig::new(55)).expect("spawn b");
    let port_a =
        HermesPort::spawn(t_a, HermesPortConfig::new(55).with_peer_addr(b_addr)).expect("spawn a");

    port_a.wait_ready(Duration::from_secs(2)).await.expect("a");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b");

    port_a
        .send_raw(Bytes::from_static(b"buffered-udp-ok"))
        .await
        .expect("send");
    let pkt = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv");
    assert_eq!(
        pkt.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"buffered-udp-ok"))
    );
}
