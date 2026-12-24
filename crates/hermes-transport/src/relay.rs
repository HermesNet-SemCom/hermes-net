//! Zero-knowledge Ed25519-authenticated UDP Relay (`RelayServer` & `RelayTransport`) for
//! NAT-traversing semantic overlay deployments.
//!
//! Inspired by **Relay SemCom Security** (*arXiv:2611.08155*, Sagduyu et al., Nov 2026) and its
//! privacy companion (*arXiv:2606.31973*), untrusted relays that inspect or transform plaintext
//! semantic latents suffer both semantic leakage and `-89.4%` Byzantine accuracy collapse.
//!
//! Hermes-Net's relay operates strictly as an **opaque ciphertext forwarder**:
//! - Nodes register their `(NodeId -> public UDP SocketAddr)` binding using Ed25519-signed
//!   `Register` beacons (defeating unauthenticated route hijacking and reflection).
//! - The relay forwards opaque `GuardedPacket<Encrypted>` payloads solely by 32-byte `NodeId`,
//!   observing **0% semantic plaintext** while end-to-end ChaCha20-Poly1305 AEAD immediately
//!   drops any Byzantine bit-flip or injection at the destination.
//! - [`RelayTransport`] also transparently bypasses the relay for direct `IP:port` destinations
//!   and passes inbound direct UDP datagrams upward so `PortDriver` can seamlessly roam from
//!   relayed paths onto direct P2P links.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::{BufMut, Bytes, BytesMut};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use tokio::net::UdpSocket;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{debug, trace, warn};

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;
use crate::udp::MAX_UDP_DATAGRAM_LEN;

/// Two-byte magic prefix (`"HR"`, `0x4852`) distinguishing relay control/forwarding envelopes from
/// Hermes-Net data frames (`"HN"`, `0x484E`).
pub const RELAY_MAGIC: u16 = 0x4852;
/// Relay wire envelope version.
pub const RELAY_VERSION: u8 = 1;
/// Relay frame kind: signed node registration (`112` bytes).
pub const RELAY_KIND_REGISTER: u8 = 0x01;
/// Relay frame kind: server acknowledgement echoing observed UDP port (`40` bytes).
pub const RELAY_KIND_REGISTER_ACK: u8 = 0x02;
/// Relay frame kind: client-to-relay opaque forwarding envelope (`36 + N` bytes).
pub const RELAY_KIND_FORWARD: u8 = 0x03;
/// Relay frame kind: relay-to-client opaque delivery envelope (`36 + N` bytes).
pub const RELAY_KIND_DELIVER: u8 = 0x04;

/// Exact byte length of a signed `Register` frame (`4B hdr + 32B node_id + 8B ts + 4B nonce + 64B sig`).
pub const RELAY_REGISTER_LEN: usize = 112;
/// Legacy `v0.7.0` byte length of a `RegisterAck` frame (`4B hdr + 32B node_id + 2B port + 2B reserved`).
pub const RELAY_REGISTER_ACK_LEN: usize = 40;
/// Extended `v0.8.0` byte length of a reflexive `RegisterAck` frame echoing the full observed
/// public IPv4/IPv6 + port (`40B legacy prefix + 16B IP address`).
pub const RELAY_REGISTER_ACK_V2_LEN: usize = 56;
/// Header length in bytes of `Forward` and `Deliver` frames (`4B hdr + 32B node_id`).
pub const RELAY_ENVELOPE_HEADER_LEN: usize = 36;
/// Maximum inner Hermes-Net payload size that fits inside a relayed UDP datagram.
pub const MAX_RELAY_PAYLOAD_LEN: usize = MAX_UDP_DATAGRAM_LEN - RELAY_ENVELOPE_HEADER_LEN;

const RELAY_ADDR_PREFIX: &str = "relay://";

/// Formats a 32-byte Ed25519 `node_id` into its canonical `"relay://<64-hex>"` transport address.
pub fn format_relay_addr(node_id: &[u8; 32]) -> String {
    let mut out = String::with_capacity(RELAY_ADDR_PREFIX.len() + 64);
    out.push_str(RELAY_ADDR_PREFIX);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in node_id {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Parses a `"relay://<64-hex>"` endpoint string back into its 32-byte `node_id`.
///
/// Returns `None` if `addr` is not a `"relay://"` URI or contains invalid hex.
pub fn parse_relay_addr(addr: &str) -> Option<[u8; 32]> {
    let hex = addr.strip_prefix(RELAY_ADDR_PREFIX)?;
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for (i, &[hi_b, lo_b]) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn encode_signed_register(signing_key: &SigningKey, timestamp_ms: u64, nonce: u32) -> Bytes {
    let node_id = signing_key.verifying_key().to_bytes();
    let mut buf = BytesMut::with_capacity(RELAY_REGISTER_LEN);
    buf.put_u16(RELAY_MAGIC);
    buf.put_u8(RELAY_VERSION);
    buf.put_u8(RELAY_KIND_REGISTER);
    buf.put_slice(&node_id);
    buf.put_u64(timestamp_ms);
    buf.put_u32(nonce);
    let sig = signing_key.sign(&buf[..48]);
    buf.put_slice(&sig.to_bytes());
    buf.freeze()
}

fn verify_register(buf: &[u8], now: u64, max_clock_drift_ms: u64) -> Option<([u8; 32], u64, u32)> {
    if buf.len() != RELAY_REGISTER_LEN {
        return None;
    }
    if u16::from_be_bytes([buf[0], buf[1]]) != RELAY_MAGIC
        || buf[2] != RELAY_VERSION
        || buf[3] != RELAY_KIND_REGISTER
    {
        return None;
    }
    let node_id: [u8; 32] = buf[4..36].try_into().ok()?;
    let ts = u64::from_be_bytes(buf[36..44].try_into().ok()?);
    let nonce = u32::from_be_bytes(buf[44..48].try_into().ok()?);
    if now.abs_diff(ts) > max_clock_drift_ms {
        return None;
    }
    let sig_bytes: [u8; 64] = buf[48..112].try_into().ok()?;
    let vk = VerifyingKey::from_bytes(&node_id).ok()?;
    let sig = Signature::from_bytes(&sig_bytes);
    vk.verify(&buf[..48], &sig).ok()?;
    Some((node_id, ts, nonce))
}

fn encode_register_ack(
    node_id: &[u8; 32],
    observed_addr: SocketAddr,
) -> [u8; RELAY_REGISTER_ACK_V2_LEN] {
    let mut out = [0u8; RELAY_REGISTER_ACK_V2_LEN];
    out[0..2].copy_from_slice(&RELAY_MAGIC.to_be_bytes());
    out[2] = RELAY_VERSION;
    out[3] = RELAY_KIND_REGISTER_ACK;
    out[4..36].copy_from_slice(node_id);
    out[36..38].copy_from_slice(&observed_addr.port().to_be_bytes());
    match observed_addr.ip() {
        IpAddr::V4(v4) => {
            out[38] = 4;
            out[40..44].copy_from_slice(&v4.octets());
        }
        IpAddr::V6(v6) => {
            out[38] = 6;
            out[40..56].copy_from_slice(&v6.octets());
        }
    }
    out
}

fn decode_register_ack_addr(buf: &[u8]) -> Option<SocketAddr> {
    if buf.len() != RELAY_REGISTER_ACK_V2_LEN {
        return None;
    }
    let port = u16::from_be_bytes([buf[36], buf[37]]);
    match buf[38] {
        4 => {
            let octets: [u8; 4] = buf[40..44].try_into().ok()?;
            Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::from(octets)), port))
        }
        6 => {
            let octets: [u8; 16] = buf[40..56].try_into().ok()?;
            Some(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(octets)), port))
        }
        _ => None,
    }
}

fn write_envelope_into(buf: &mut Vec<u8>, kind: u8, node_id: &[u8; 32], payload: &[u8]) {
    buf.clear();
    buf.reserve(RELAY_ENVELOPE_HEADER_LEN + payload.len());
    buf.extend_from_slice(&RELAY_MAGIC.to_be_bytes());
    buf.push(RELAY_VERSION);
    buf.push(kind);
    buf.extend_from_slice(node_id);
    buf.extend_from_slice(payload);
}

/// Configuration for [`RelayServer`].
#[derive(Debug, Clone)]
pub struct RelayServerConfig {
    /// Maximum allowed clock skew in milliseconds for signed registration beacons (`30_000` default).
    pub max_clock_drift_ms: u64,
    /// Time-to-live for registered `(NodeId -> SocketAddr)` entries before eviction (`60s` default).
    pub registration_ttl: Duration,
    /// Maximum simultaneous registered peers held in the routing table (`10_000` default).
    pub max_registrations: usize,
}

impl Default for RelayServerConfig {
    fn default() -> Self {
        Self {
            max_clock_drift_ms: 30_000,
            registration_ttl: Duration::from_secs(60),
            max_registrations: 10_000,
        }
    }
}

/// Runtime telemetry snapshot exported by [`RelayServer::stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RelayServerStats {
    /// Total valid Ed25519-signed registrations processed.
    pub registrations_accepted: u64,
    /// Total invalid, forged, or clock-drifted registrations rejected.
    pub registrations_rejected: u64,
    /// Total opaque ciphertext frames successfully forwarded to registered destinations.
    pub frames_forwarded: u64,
    /// Total frames dropped due to unregistered sender or unknown/expired destination `NodeId`.
    pub frames_dropped_unroutable: u64,
    /// Number of currently active registered peers.
    pub active_peers: u64,
}

#[derive(Default)]
struct RelayServerCounters {
    registrations_accepted: AtomicU64,
    registrations_rejected: AtomicU64,
    frames_forwarded: AtomicU64,
    frames_dropped_unroutable: AtomicU64,
    active_peers: AtomicU64,
}

impl RelayServerCounters {
    fn snapshot(&self) -> RelayServerStats {
        RelayServerStats {
            registrations_accepted: self.registrations_accepted.load(Ordering::Relaxed),
            registrations_rejected: self.registrations_rejected.load(Ordering::Relaxed),
            frames_forwarded: self.frames_forwarded.load(Ordering::Relaxed),
            frames_dropped_unroutable: self.frames_dropped_unroutable.load(Ordering::Relaxed),
            active_peers: self.active_peers.load(Ordering::Relaxed),
        }
    }
}

struct PeerEntry {
    addr: SocketAddr,
    last_seen: Instant,
    last_reg_order: (u64, u32),
}

/// Lightweight, zero-knowledge UDP relay server forwarding opaque AEAD-encrypted Hermes-Net
/// frames strictly by authenticated Ed25519 `NodeId`.
pub struct RelayServer {
    local_addr: String,
    counters: Arc<RelayServerCounters>,
    peer_count_view: Arc<RwLock<Vec<[u8; 32]>>>,
    task_handle: JoinHandle<()>,
}

impl Drop for RelayServer {
    fn drop(&mut self) {
        self.task_handle.abort();
    }
}

impl RelayServer {
    /// Binds and launches a background [`RelayServer`] on `listen_addr` (e.g. `"0.0.0.0:48520"`).
    pub async fn bind(listen_addr: &str, config: RelayServerConfig) -> TransportResult<Self> {
        let socket = UdpSocket::bind(listen_addr)
            .await
            .map_err(|source| TransportError::BindFailed {
                addr: listen_addr.to_string(),
                source,
            })?;
        let local_addr = socket.local_addr()?.to_string();
        let counters = Arc::new(RelayServerCounters::default());
        let peer_count_view = Arc::new(RwLock::new(Vec::new()));

        let task_handle = tokio::spawn(run_relay_server(
            socket,
            config,
            Arc::clone(&counters),
            Arc::clone(&peer_count_view),
        ));

        Ok(Self {
            local_addr,
            counters,
            peer_count_view,
            task_handle,
        })
    }

    /// Returns the bound UDP socket address string of this relay server.
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Returns a snapshot of relay registration and forwarding counters.
    pub fn stats(&self) -> RelayServerStats {
        self.counters.snapshot()
    }

    /// Returns the list of currently registered 32-byte Ed25519 `NodeId`s.
    pub fn registered_peers(&self) -> Vec<[u8; 32]> {
        self.peer_count_view
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Renders relay counters in Prometheus / OpenMetrics 1.0 text exposition format with zero
    /// external dependencies.
    pub fn render_openmetrics(&self) -> String {
        let s = self.stats();
        format!(
            "# HELP hermes_relay_registrations_accepted_total Valid Ed25519-signed registrations accepted.\n\
             # TYPE hermes_relay_registrations_accepted_total counter\n\
             hermes_relay_registrations_accepted_total {}\n\
             # HELP hermes_relay_registrations_rejected_total Invalid, forged, or replayed registrations rejected.\n\
             # TYPE hermes_relay_registrations_rejected_total counter\n\
             hermes_relay_registrations_rejected_total {}\n\
             # HELP hermes_relay_frames_forwarded_total Opaque AEAD ciphertext frames forwarded.\n\
             # TYPE hermes_relay_frames_forwarded_total counter\n\
             hermes_relay_frames_forwarded_total {}\n\
             # HELP hermes_relay_frames_dropped_unroutable_total Frames dropped due to unknown sender/destination.\n\
             # TYPE hermes_relay_frames_dropped_unroutable_total counter\n\
             hermes_relay_frames_dropped_unroutable_total {}\n\
             # HELP hermes_relay_active_peers Currently registered active peers.\n\
             # TYPE hermes_relay_active_peers gauge\n\
             hermes_relay_active_peers {}\n",
            s.registrations_accepted,
            s.registrations_rejected,
            s.frames_forwarded,
            s.frames_dropped_unroutable,
            s.active_peers,
        )
    }
}

async fn run_relay_server(
    socket: UdpSocket,
    config: RelayServerConfig,
    counters: Arc<RelayServerCounters>,
    peer_view: Arc<RwLock<Vec<[u8; 32]>>>,
) {
    let mut by_node: HashMap<[u8; 32], PeerEntry> = HashMap::new();
    let mut by_addr: HashMap<SocketAddr, [u8; 32]> = HashMap::new();
    let mut buf = vec![0u8; MAX_UDP_DATAGRAM_LEN];

    let sweep_period = (config.registration_ttl / 4).clamp(Duration::from_millis(200), Duration::from_secs(10));
    let mut sweep_tick = tokio::time::interval_at(
        tokio::time::Instant::now() + sweep_period,
        sweep_period,
    );
    sweep_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let sync_view = |by_node: &HashMap<[u8; 32], PeerEntry>,
                     counters: &RelayServerCounters,
                     peer_view: &RwLock<Vec<[u8; 32]>>| {
        counters
            .active_peers
            .store(by_node.len() as u64, Ordering::Relaxed);
        if let Ok(mut g) = peer_view.write() {
            *g = by_node.keys().copied().collect();
        }
    };

    loop {
        tokio::select! {
            recv_res = socket.recv_from(&mut buf) => {
                let (n, src_addr) = match recv_res {
                    Ok(v) => v,
                    Err(err) => {
                        warn!(%err, "RelayServer recv_from error");
                        continue;
                    }
                };
                if n < 4 || u16::from_be_bytes([buf[0], buf[1]]) != RELAY_MAGIC || buf[2] != RELAY_VERSION {
                    continue;
                }
                match buf[3] {
                    RELAY_KIND_REGISTER => {
                        if let Some((node_id, ts, nonce)) =
                            verify_register(&buf[..n], now_ms(), config.max_clock_drift_ms)
                        {
                            let reg_order = (ts, nonce);
                            // Reject stale or replayed registrations within the clock-drift window.
                            if let Some(existing) = by_node.get(&node_id) {
                                if reg_order <= existing.last_reg_order {
                                    counters
                                        .registrations_rejected
                                        .fetch_add(1, Ordering::Relaxed);
                                    debug!(%src_addr, "RelayServer rejected replayed/stale registration");
                                    continue;
                                }
                            }

                            let is_new_node = !by_node.contains_key(&node_id);
                            // Evict oldest entry if routing table reached capacity for a new node.
                            if is_new_node && by_node.len() >= config.max_registrations {
                                if let Some((&oldest_id, _)) =
                                    by_node.iter().min_by_key(|(_, e)| e.last_seen)
                                {
                                    if let Some(removed) = by_node.remove(&oldest_id) {
                                        if by_addr.get(&removed.addr) == Some(&oldest_id) {
                                            by_addr.remove(&removed.addr);
                                        }
                                    }
                                }
                            }

                            if let Some(prev) = by_node.insert(
                                node_id,
                                PeerEntry {
                                    addr: src_addr,
                                    last_seen: Instant::now(),
                                    last_reg_order: reg_order,
                                },
                            ) {
                                if prev.addr != src_addr
                                    && by_addr.get(&prev.addr) == Some(&node_id)
                                {
                                    by_addr.remove(&prev.addr);
                                }
                            }
                            by_addr.insert(src_addr, node_id);
                            counters
                                .registrations_accepted
                                .fetch_add(1, Ordering::Relaxed);
                            if is_new_node {
                                sync_view(&by_node, &counters, &peer_view);
                            }

                            let ack = encode_register_ack(&node_id, src_addr);
                            let _ = socket.send_to(&ack, src_addr).await;
                            trace!(%src_addr, "RelayServer accepted signed node registration");
                        } else {
                            counters
                                .registrations_rejected
                                .fetch_add(1, Ordering::Relaxed);
                            debug!(%src_addr, "RelayServer rejected invalid/forged registration");
                        }
                    }
                    RELAY_KIND_FORWARD if n >= RELAY_ENVELOPE_HEADER_LEN => {
                        let Some(&src_node_id) = by_addr.get(&src_addr) else {
                            counters
                                .frames_dropped_unroutable
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if let Some(sender_entry) = by_node.get_mut(&src_node_id) {
                            sender_entry.last_seen = Instant::now();
                        }
                        let dest_node_id: [u8; 32] = buf[4..36].try_into().expect("32 bytes");
                        let Some(dest_addr) = by_node.get(&dest_node_id).map(|e| e.addr) else {
                            counters
                                .frames_dropped_unroutable
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        // Zero-allocation in-place rewrite: FORWARD and DELIVER share the exact
                        // 36-byte envelope layout, so we only swap kind + 32B source NodeId.
                        buf[3] = RELAY_KIND_DELIVER;
                        buf[4..36].copy_from_slice(&src_node_id);
                        if socket.send_to(&buf[..n], dest_addr).await.is_ok() {
                            counters.frames_forwarded.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    _ => {}
                }
            }
            _ = sweep_tick.tick() => {
                let now = Instant::now();
                let before = by_node.len();
                by_node.retain(|node_id, entry| {
                    let alive =
                        now.saturating_duration_since(entry.last_seen) <= config.registration_ttl;
                    if !alive && by_addr.get(&entry.addr) == Some(node_id) {
                        by_addr.remove(&entry.addr);
                    }
                    alive
                });
                if by_node.len() != before {
                    sync_view(&by_node, &counters, &peer_view);
                }
            }
        }
    }
}

/// Configuration for [`RelayTransport`].
#[derive(Debug, Clone)]
pub struct RelayTransportConfig {
    /// Periodic interval between signed registration keepalives (`15s` default).
    pub register_interval: Duration,
    /// Fast initial retry interval until the relay acknowledges registration (`50ms` default).
    pub initial_retry_interval: Duration,
}

impl Default for RelayTransportConfig {
    fn default() -> Self {
        Self {
            register_interval: Duration::from_secs(15),
            initial_retry_interval: Duration::from_millis(50),
        }
    }
}

struct RelayKeepaliveGuard(JoinHandle<()>);

impl Drop for RelayKeepaliveGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Client-side NAT-traversing zero-knowledge UDP [`Transport`] backed by a [`RelayServer`].
///
/// - Addresses of the form `"relay://<64-hex-node-id>"` are forwarded via the relay as opaque
///   AEAD ciphertext.
/// - Direct `"IP:port"` peer addresses bypass the relay completely over the same UDP socket,
///   enabling zero-downtime P2P hole-punching and peer address roaming.
#[derive(Clone)]
pub struct RelayTransport {
    socket: Arc<UdpSocket>,
    relay_addr: String,
    relay_socket_addr: SocketAddr,
    local_relay_addr: String,
    udp_local_addr: String,
    observed_public_addr: Arc<RwLock<Option<SocketAddr>>>,
    node_id: [u8; 32],
    send_buf: Arc<tokio::sync::Mutex<Vec<u8>>>,
    recv_buf: Arc<tokio::sync::Mutex<Vec<u8>>>,
    registered_tx: Arc<watch::Sender<bool>>,
    registered_rx: watch::Receiver<bool>,
    _keepalive: Arc<RelayKeepaliveGuard>,
}

impl std::fmt::Debug for RelayTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelayTransport")
            .field("local_relay_addr", &self.local_relay_addr)
            .field("udp_local_addr", &self.udp_local_addr)
            .field("relay_addr", &self.relay_addr)
            .finish()
    }
}

impl RelayTransport {
    /// Binds a local UDP socket, registers `secret_key_bytes`'s Ed25519 identity with `relay_addr`,
    /// and starts periodic signed registration keepalives.
    pub async fn bind(
        local_udp_addr: &str,
        relay_addr: impl Into<String>,
        secret_key_bytes: [u8; 32],
        config: RelayTransportConfig,
    ) -> TransportResult<Self> {
        let socket = UdpSocket::bind(local_udp_addr)
            .await
            .map_err(|source| TransportError::BindFailed {
                addr: local_udp_addr.to_string(),
                source,
            })?;
        let udp_local_addr = socket.local_addr()?.to_string();
        let relay_addr = relay_addr.into();
        let relay_socket_addr = tokio::net::lookup_host(&relay_addr)
            .await
            .map_err(|err| TransportError::InvalidAddress {
                addr: relay_addr.clone(),
                reason: err.to_string(),
            })?
            .next()
            .ok_or_else(|| TransportError::InvalidAddress {
                addr: relay_addr.clone(),
                reason: "relay address resolved to no socket addresses".to_string(),
            })?;
        let signing_key = SigningKey::from_bytes(&secret_key_bytes);
        let node_id = signing_key.verifying_key().to_bytes();
        let local_relay_addr = format_relay_addr(&node_id);

        let socket = Arc::new(socket);
        let (registered_tx, registered_rx) = watch::channel(false);
        let registered_tx = Arc::new(registered_tx);

        // Send initial signed registration immediately.
        let initial_frame = encode_signed_register(&signing_key, now_ms(), 1);
        let _ = socket.send_to(&initial_frame, relay_socket_addr).await;

        let keepalive_handle = tokio::spawn({
            let socket = Arc::clone(&socket);
            let reg_rx = registered_rx.clone();
            async move {
                let mut nonce: u32 = 2;
                let fast_delay = config.initial_retry_interval.max(Duration::from_millis(15));
                let steady_delay = config.register_interval.max(Duration::from_secs(1));
                loop {
                    let wait = if *reg_rx.borrow() {
                        steady_delay
                    } else {
                        fast_delay
                    };
                    tokio::time::sleep(wait).await;
                    let frame = encode_signed_register(&signing_key, now_ms(), nonce);
                    nonce = nonce.wrapping_add(1);
                    let _ = socket.send_to(&frame, relay_socket_addr).await;
                }
            }
        });

        Ok(Self {
            socket,
            relay_addr,
            relay_socket_addr,
            local_relay_addr,
            udp_local_addr,
            observed_public_addr: Arc::new(RwLock::new(None)),
            node_id,
            send_buf: Arc::new(tokio::sync::Mutex::new(Vec::with_capacity(2048))),
            recv_buf: Arc::new(tokio::sync::Mutex::new(vec![0u8; MAX_UDP_DATAGRAM_LEN])),
            registered_tx,
            registered_rx,
            _keepalive: Arc::new(RelayKeepaliveGuard(keepalive_handle)),
        })
    }

    /// Returns the local bound UDP `"IP:port"` address (used for direct P2P bypass / hole-punching).
    pub fn udp_local_addr(&self) -> &str {
        &self.udp_local_addr
    }

    /// Returns the reflexive public `SocketAddr` most recently echoed by [`RelayServer`] in a
    /// `v0.8.0` `RegisterAck`, or `None` if registration has not yet been acknowledged.
    pub fn observed_public_addr(&self) -> Option<SocketAddr> {
        self.observed_public_addr.read().ok().and_then(|g| *g)
    }

    /// Returns the configured relay server UDP address string.
    pub fn relay_addr(&self) -> &str {
        &self.relay_addr
    }

    /// Returns this endpoint's 32-byte Ed25519 `NodeId`.
    pub fn node_id(&self) -> [u8; 32] {
        self.node_id
    }

    /// Returns `true` once the relay server has acknowledged this node's signed registration.
    pub fn is_registered(&self) -> bool {
        *self.registered_rx.borrow()
    }

    /// Waits up to `timeout` for the relay server to acknowledge registration.
    pub async fn wait_registered(&self, timeout: Duration) -> TransportResult<()> {
        let mut rx = self.registered_rx.clone();
        if *rx.borrow() {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while !*rx.borrow() {
                if rx.changed().await.is_err() {
                    return Err(TransportError::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "relay registration channel closed",
                    )));
                }
            }
            Ok(())
        })
        .await
        .map_err(|_| {
            TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "timed out waiting for relay registration acknowledgement",
            ))
        })?
    }
}

#[async_trait]
impl Transport for RelayTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if let Some(dest_node_id) = parse_relay_addr(peer_addr) {
            if data.len() > MAX_RELAY_PAYLOAD_LEN {
                return Err(TransportError::PacketTooLarge {
                    len: data.len(),
                    max: MAX_RELAY_PAYLOAD_LEN,
                });
            }
            let mut send_buf = self.send_buf.lock().await;
            write_envelope_into(&mut send_buf, RELAY_KIND_FORWARD, &dest_node_id, &data);
            self.socket
                .send_to(&send_buf, self.relay_socket_addr)
                .await
                .map_err(|source| TransportError::SendFailed {
                    peer_addr: peer_addr.to_string(),
                    source,
                })?;
            return Ok(());
        }

        // Direct P2P bypass for non-relay IP:port addresses.
        if data.len() > MAX_UDP_DATAGRAM_LEN {
            return Err(TransportError::PacketTooLarge {
                len: data.len(),
                max: MAX_UDP_DATAGRAM_LEN,
            });
        }
        self.socket
            .send_to(&data, peer_addr)
            .await
            .map_err(|source| TransportError::SendFailed {
                peer_addr: peer_addr.to_string(),
                source,
            })?;
        Ok(())
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut buf = self.recv_buf.lock().await;
        loop {
            let (n, src) = self
                .socket
                .recv_from(&mut buf)
                .await
                .map_err(TransportError::RecvFailed)?;

            if src == self.relay_socket_addr
                && n >= 4
                && u16::from_be_bytes([buf[0], buf[1]]) == RELAY_MAGIC
                && buf[2] == RELAY_VERSION
            {
                match buf[3] {
                    RELAY_KIND_REGISTER_ACK
                        if n == RELAY_REGISTER_ACK_LEN || n == RELAY_REGISTER_ACK_V2_LEN =>
                    {
                        if buf[4..36] == self.node_id {
                            if let Some(observed) = decode_register_ack_addr(&buf[..n]) {
                                if let Ok(mut guard) = self.observed_public_addr.write() {
                                    *guard = Some(observed);
                                }
                            }
                            self.registered_tx.send_replace(true);
                        }
                        continue;
                    }
                    RELAY_KIND_DELIVER if n >= RELAY_ENVELOPE_HEADER_LEN => {
                        let src_node: [u8; 32] = buf[4..36].try_into().expect("32 bytes");
                        let payload = Bytes::copy_from_slice(&buf[RELAY_ENVELOPE_HEADER_LEN..n]);
                        return Ok((format_relay_addr(&src_node), payload));
                    }
                    _ => continue,
                }
            }

            // Direct P2P datagram (e.g. hole-punched or same-LAN traffic).
            return Ok((src.to_string(), Bytes::copy_from_slice(&buf[..n])));
        }
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_relay_addr.clone())
    }

    fn direct_candidates(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(2);
        if let Some(pub_addr) = self.observed_public_addr() {
            out.push(pub_addr.to_string());
        }
        if let Ok(local_sa) = self.udp_local_addr.parse::<SocketAddr>() {
            if !local_sa.ip().is_unspecified() {
                let s = local_sa.to_string();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relay_addr_hex_format_and_parse_roundtrip() {
        let mut id = [0u8; 32];
        for (i, b) in id.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let addr = format_relay_addr(&id);
        assert!(addr.starts_with("relay://"));
        assert_eq!(addr.len(), 8 + 64);
        assert_eq!(parse_relay_addr(&addr), Some(id));
        assert_eq!(parse_relay_addr("127.0.0.1:8001"), None);
        assert_eq!(parse_relay_addr("relay://short"), None);
    }

    #[test]
    fn signed_register_verifies_and_rejects_forgery() {
        let sk = SigningKey::from_bytes(&[0x33u8; 32]);
        let now = now_ms();
        let frame = encode_signed_register(&sk, now, 42);
        assert_eq!(frame.len(), RELAY_REGISTER_LEN);
        assert_eq!(
            verify_register(&frame, now, 30_000),
            Some((sk.verifying_key().to_bytes(), now, 42))
        );

        // Tampering any byte invalidates Ed25519 signature.
        let mut tampered = frame.to_vec();
        tampered[40] ^= 0x01;
        assert_eq!(verify_register(&tampered, now, 30_000), None);

        // Stale timestamp beyond drift window is rejected.
        assert_eq!(verify_register(&frame, now + 60_000, 30_000), None);
    }
}
