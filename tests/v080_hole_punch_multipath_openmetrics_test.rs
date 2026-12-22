//! Integration tests for Hermes-Net `v0.8.0`:
//! - Automatic UDP NAT Hole-Punching & Relay-to-Direct P2P Upgrade (`EndpointOffer` + `DirectProbe`)
//! - Automatic Direct-to-Relay Fallback on silent direct path blackhole
//! - `MultiPathTransport` Active-Standby Failover & Selective `FLAG_CRITICAL_CONTROL` Duplication
//!   with zero-cost receiver `ReplayFilter` deduplication
//! - Zero-Dependency OpenMetrics / Prometheus Observability (`render_openmetrics`)
//! - Optional RFC 9221 QUIC Datagram Transport (`--features quic`)

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    HermesPort, HermesPortConfig, PeerEvent, SemanticPayload, SendOptions, DTYPE_FP32,
};
use hermes_net::transport::{
    format_relay_addr, LocalBus, MultiPathConfig, MultiPathTransport, PathSpec, RelayServer,
    RelayServerConfig, Transport, TransportError, TransportResult,
};
use tokio::sync::broadcast;

async fn wait_for_event(
    rx: &mut broadcast::Receiver<PeerEvent>,
    timeout: Duration,
    predicate: impl Fn(&PeerEvent) -> bool,
) -> Option<PeerEvent> {
    tokio::time::timeout(timeout, async {
        loop {
            match rx.recv().await {
                Ok(ev) if predicate(&ev) => return Some(ev),
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    })
    .await
    .ok()
    .flatten()
}

#[tokio::test]
async fn automatic_nat_hole_punching_upgrades_relay_session_to_direct_p2p() {
    let relay = RelayServer::bind("127.0.0.1:0", RelayServerConfig::default())
        .await
        .expect("bind relay");
    let relay_addr = relay.local_addr().to_string();

    let cfg_b = HermesPortConfig::new(801)
        .with_direct_upgrade_interval(Some(Duration::from_millis(120)));
    let node_b_relay_addr = format_relay_addr(&cfg_b.identity.node_id());
    let mut port_b = HermesPort::bind_relay("127.0.0.1:0", &relay_addr, cfg_b)
        .await
        .expect("bind relay b");
    let mut events_b = port_b.subscribe_events();

    let cfg_a = HermesPortConfig::new(801)
        .with_peer_addr(node_b_relay_addr)
        .with_direct_upgrade_interval(Some(Duration::from_millis(120)));
    let port_a = HermesPort::bind_relay("127.0.0.1:0", &relay_addr, cfg_a)
        .await
        .expect("bind relay a");
    let mut events_a = port_a.subscribe_events();

    port_a.wait_ready(Duration::from_secs(3)).await.expect("a ready");
    port_b.wait_ready(Duration::from_secs(3)).await.expect("b ready");

    // Both nodes automatically exchange encrypted EndpointOffer + DirectProbe and upgrade
    // from "relay://<64-hex>" onto direct "127.0.0.1:<port>" P2P!
    let ev_b = wait_for_event(&mut events_b, Duration::from_secs(3), |ev| {
        matches!(
            ev,
            PeerEvent::AddressMigrated { old_addr, new_addr, .. }
                if old_addr.starts_with("relay://") && !new_addr.starts_with("relay://")
        )
    })
    .await;
    assert!(ev_b.is_some(), "port B must upgrade from relay:// to direct IP:port");

    let ev_a = wait_for_event(&mut events_a, Duration::from_secs(3), |ev| {
        matches!(
            ev,
            PeerEvent::AddressMigrated { old_addr, new_addr, .. }
                if old_addr.starts_with("relay://") && !new_addr.starts_with("relay://")
        )
    })
    .await;
    assert!(ev_a.is_some(), "port A must upgrade symmetrically to direct IP:port");

    assert!(port_a.stats().direct_upgrades_completed >= 1);
    assert!(port_b.stats().direct_upgrades_completed >= 1);
    assert!(!port_a.peers()[0].peer_addr.starts_with("relay://"));
    assert!(!port_b.peers()[0].peer_addr.starts_with("relay://"));

    // Snapshot relay forwarding count after upgrade; subsequent data frames bypass the relay!
    tokio::time::sleep(Duration::from_millis(50)).await;
    let forwarded_before = relay.stats().frames_forwarded;

    for i in 0..5u8 {
        let payload = Bytes::from(vec![i; 512]);
        port_a
            .send_latent([1, 128, 0, 0], DTYPE_FP32, payload.clone())
            .await
            .expect("send direct after upgrade");
        let pkt = port_b
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv direct after upgrade");
        match pkt.payload {
            SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes, payload),
            other => panic!("unexpected payload: {other:?}"),
        }
    }

    assert_eq!(
        relay.stats().frames_forwarded,
        forwarded_before,
        "post-upgrade P2P data traffic must completely bypass the relay server"
    );

    // Verify OpenMetrics rendering on both HermesPort and RelayServer.
    let port_metrics = port_a.render_openmetrics();
    assert!(port_metrics.contains("hermes_direct_upgrades_completed_total 1"));
    assert!(port_metrics.contains("hermes_packets_sent_total "));
    assert!(port_metrics.contains("hermes_active_peers 1"));
    assert!(port_metrics.contains("hermes_peer_aligned{peer=\""));

    let relay_metrics = relay.render_openmetrics();
    assert!(relay_metrics.contains("hermes_relay_registrations_accepted_total "));
    assert!(relay_metrics.contains("hermes_relay_frames_forwarded_total "));
    assert!(relay_metrics.contains("hermes_relay_active_peers 2"));
}

/// Fault-injecting wrapper that can blackhole all sends or silently drop all datagrams on a link.
struct SwitchableDropTransport<T: Transport> {
    inner: T,
    fail_with_error: Arc<AtomicBool>,
    silent_drop: Arc<AtomicBool>,
}

#[async_trait]
impl<T: Transport> Transport for SwitchableDropTransport<T> {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if self.fail_with_error.load(Ordering::Acquire) {
            return Err(TransportError::SendFailed {
                peer_addr: peer_addr.to_string(),
                source: std::io::Error::new(std::io::ErrorKind::NetworkUnreachable, "link down"),
            });
        }
        if self.silent_drop.load(Ordering::Acquire) {
            return Ok(());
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
async fn multipath_critical_redundancy_and_active_standby_failover_e2e() {
    let bus = LocalBus::new();
    let wifi_fail = Arc::new(AtomicBool::new(false));
    let wifi_silent_drop = Arc::new(AtomicBool::new(false));

    let a_wifi = Arc::new(SwitchableDropTransport {
        inner: bus.bind("inproc://e2e-a-wifi").expect("a wifi"),
        fail_with_error: Arc::clone(&wifi_fail),
        silent_drop: Arc::clone(&wifi_silent_drop),
    });
    let a_5g = Arc::new(bus.bind("inproc://e2e-a-5g").expect("a 5g"));

    let b_wifi = Arc::new(bus.bind("inproc://e2e-b-wifi").expect("b wifi"));
    let b_5g = Arc::new(bus.bind("inproc://e2e-b-5g").expect("b 5g"));

    let mp_a = MultiPathTransport::new(
        vec![
            PathSpec::new("wifi", 10, a_wifi),
            PathSpec::new("5g", 5, a_5g),
        ],
        MultiPathConfig::default(),
    )
    .expect("mp a");
    mp_a.set_peer_path_addr("5g", "inproc://e2e-b-wifi", "inproc://e2e-b-5g");

    let mp_b = MultiPathTransport::new(
        vec![
            PathSpec::new("wifi", 10, b_wifi),
            PathSpec::new("5g", 5, b_5g),
        ],
        MultiPathConfig::default(),
    )
    .expect("mp b");
    mp_b.set_peer_path_addr("5g", "inproc://e2e-a-wifi", "inproc://e2e-a-5g");

    let mp_a_handle = mp_a.clone();

    let mut port_b = HermesPort::spawn(mp_b, HermesPortConfig::new(802)).expect("spawn b");
    let port_a = HermesPort::spawn(
        mp_a,
        HermesPortConfig::new(802).with_peer_addr("inproc://e2e-b-wifi"),
    )
    .expect("spawn a");

    port_a.wait_ready(Duration::from_secs(2)).await.expect("a ready");
    port_b.wait_ready(Duration::from_secs(2)).await.expect("b ready");

    // 1. Both paths healthy: send a FLAG_CRITICAL_CONTROL frame -> duplicated across wifi + 5g,
    //    and receiver ReplayFilter deduplicates so application receives it EXACTLY ONCE!
    port_a
        .send_raw_with_options(
            Bytes::from_static(b"critical-both-healthy"),
            SendOptions::default().with_critical(true),
        )
        .await
        .expect("send critical 1");
    let pkt1 = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv critical 1");
    assert_eq!(
        pkt1.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"critical-both-healthy"))
    );
    assert!(
        port_b.recv_timeout(Duration::from_millis(80)).await.is_err(),
        "duplicate copy on secondary path must be deduplicated by ReplayFilter"
    );
    assert!(mp_a_handle.stats().critical_duplications >= 1);

    // 2. Primary Wi-Fi suffers 100% SILENT drop (no error returned yet):
    //    Critical control frame STILL arrives instantaneously via redundant 5G path!
    wifi_silent_drop.store(true, Ordering::Release);
    port_a
        .send_raw_with_options(
            Bytes::from_static(b"critical-survives-wifi-blackhole"),
            SendOptions::default().with_critical(true),
        )
        .await
        .expect("send critical 2");
    let pkt2 = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv critical 2 over 5g");
    assert_eq!(
        pkt2.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"critical-survives-wifi-blackhole"))
    );

    // 3. Primary Wi-Fi raises hard link errors -> ActiveStandby automatically fails over
    //    normal non-critical latent traffic to 5G without dropping the session!
    wifi_silent_drop.store(false, Ordering::Release);
    wifi_fail.store(true, Ordering::Release);
    port_a
        .send_raw(Bytes::from_static(b"normal-after-wifi-failover"))
        .await
        .expect("send normal after failover");
    let pkt3 = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv normal over 5g failover");
    assert_eq!(
        pkt3.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"normal-after-wifi-failover"))
    );

    let mp_om = mp_a_handle.render_openmetrics();
    assert!(mp_om.contains("hermes_multipath_critical_duplications_total "));
    assert!(mp_om.contains("hermes_multipath_path_healthy{path=\"wifi\"} "));
    assert!(mp_om.contains("hermes_multipath_packets_sent_total{path=\"5g\"} "));
}

/// Wrapper over `RelayTransport` that can blackhole direct IP:port traffic on demand while keeping
/// `"relay://"` forwarding intact — simulating a sudden NAT pinhole expiration or firewall drop.
struct DirectBlackholeRelay<T: Transport> {
    inner: T,
    block_direct: Arc<AtomicBool>,
}

#[async_trait]
impl<T: Transport> Transport for DirectBlackholeRelay<T> {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if self.block_direct.load(Ordering::Acquire) && !peer_addr.starts_with("relay://") {
            return Ok(());
        }
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        loop {
            let (src, data) = self.inner.recv_packet().await?;
            if self.block_direct.load(Ordering::Acquire) && !src.starts_with("relay://") {
                continue;
            }
            return Ok((src, data));
        }
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }

    fn direct_candidates(&self) -> Vec<String> {
        self.inner.direct_candidates()
    }
}

#[tokio::test]
async fn direct_path_blackhole_automatically_falls_back_to_relay() {
    use hermes_net::transport::{RelayTransport, RelayTransportConfig};

    let relay = RelayServer::bind("127.0.0.1:0", RelayServerConfig::default())
        .await
        .expect("bind relay");
    let relay_addr = relay.local_addr().to_string();

    let block_direct = Arc::new(AtomicBool::new(false));

    let cfg_b = HermesPortConfig::new(804)
        .with_telemetry_interval(None)
        .with_direct_upgrade_interval(Some(Duration::from_millis(120)))
        .with_direct_fallback_timeout(Some(Duration::from_millis(250)));
    let node_b_relay = format_relay_addr(&cfg_b.identity.node_id());
    let mut port_b = HermesPort::bind_relay("127.0.0.1:0", &relay_addr, cfg_b)
        .await
        .expect("bind relay b");

    let cfg_a = HermesPortConfig::new(804)
        .with_peer_addr(node_b_relay.clone())
        .with_telemetry_interval(None)
        .with_direct_upgrade_interval(Some(Duration::from_secs(5)))
        .with_direct_fallback_timeout(Some(Duration::from_millis(220)));
    let tx_a_raw = RelayTransport::bind(
        "127.0.0.1:0",
        &relay_addr,
        cfg_a.identity.to_secret_bytes(),
        RelayTransportConfig::default(),
    )
    .await
    .expect("bind relay tx a");
    let tx_a = DirectBlackholeRelay {
        inner: tx_a_raw,
        block_direct: Arc::clone(&block_direct),
    };
    let port_a = HermesPort::spawn(tx_a, cfg_a).expect("spawn a");
    let mut events_a = port_a.subscribe_events();

    port_a.wait_ready(Duration::from_secs(3)).await.expect("a ready");
    port_b.wait_ready(Duration::from_secs(3)).await.expect("b ready");

    // 1. Wait for automatic relay -> direct upgrade on A.
    let upgraded = wait_for_event(&mut events_a, Duration::from_secs(3), |ev| {
        matches!(
            ev,
            PeerEvent::AddressMigrated { old_addr, new_addr, .. }
                if old_addr.starts_with("relay://") && !new_addr.starts_with("relay://")
        )
    })
    .await;
    assert!(upgraded.is_some(), "A must upgrade to direct P2P first");

    // 2. Blackhole direct UDP path: A must detect silence within ~220ms (even though
    //    direct_upgrade_interval is 5s!) and automatically fall back to "relay://...".
    block_direct.store(true, Ordering::Release);
    let fell_back = wait_for_event(&mut events_a, Duration::from_secs(2), |ev| {
        matches!(
            ev,
            PeerEvent::AddressMigrated { old_addr, new_addr, .. }
                if !old_addr.starts_with("relay://") && new_addr == &node_b_relay
        )
    })
    .await;
    assert!(
        fell_back.is_some(),
        "A must automatically fall back from blackholed direct IP:port to relay://"
    );
    assert_eq!(port_a.peers()[0].peer_addr, node_b_relay);

    // 3. Subsequent semantic payload delivers cleanly over the recovered relay path!
    port_a
        .send_raw(Bytes::from_static(b"survived-direct-blackhole-via-relay"))
        .await
        .expect("send over fallback relay");
    let pkt = port_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv over fallback relay");
    assert_eq!(
        pkt.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"survived-direct-blackhole-via-relay"))
    );
}

#[cfg(feature = "quic")]
#[tokio::test]
async fn quic_datagram_transport_end_to_end_encrypted_hermes_port() {
    use hermes_net::transport::{QuicTransport, QuicTransportConfig};

    let q_b = QuicTransport::bind("127.0.0.1:0", QuicTransportConfig::default())
        .await
        .expect("bind quic b");
    let b_addr = q_b.local_addr().expect("b addr");
    let q_a = QuicTransport::bind("127.0.0.1:0", QuicTransportConfig::default())
        .await
        .expect("bind quic a");

    let mut port_b = HermesPort::spawn(q_b, HermesPortConfig::new(803)).expect("spawn b");
    let port_a = HermesPort::spawn(
        q_a,
        HermesPortConfig::new(803).with_peer_addr(b_addr),
    )
    .expect("spawn a");

    port_a.wait_ready(Duration::from_secs(3)).await.expect("quic a ready");
    port_b.wait_ready(Duration::from_secs(3)).await.expect("quic b ready");

    let tensor = Bytes::from(vec![0x7Au8; 2048]);
    port_a
        .send_latent([1, 512, 0, 0], DTYPE_FP32, tensor.clone())
        .await
        .expect("send latent over QUIC");
    let pkt = port_b
        .recv_timeout(Duration::from_secs(3))
        .await
        .expect("recv latent over QUIC");
    match pkt.payload {
        SemanticPayload::LatentTensor { raw_bytes, .. } => assert_eq!(raw_bytes, tensor),
        other => panic!("unexpected payload: {other:?}"),
    }
}
