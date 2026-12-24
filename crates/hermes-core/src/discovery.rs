//! Ed25519-signed zero-dependency LAN peer discovery for **Hermes-Net**.
//!
//! [`LanDiscovery`] enables autonomous multi-agent clusters to discover same-task peers on a
//! local network (via UDP multicast `239.255.72.78:48480` or explicit unicast/broadcast targets)
//! without central registries and without trusting unauthenticated LAN datagrams:
//!
//! - Every [`DiscoveryBeacon`] is signed with the announcing node's Ed25519 [`NodeIdentity`] over
//!   domain `"hermes-net-discovery-v1"`, binding `node_id`, advertised `listen_addr`, `task_id`,
//!   `timestamp_ms`, and optional [`SemanticProfile`].
//! - Forged, tampered, or clock-drifted beacons are cryptographically rejected before reaching
//!   any session table.
//! - [`LanDiscovery::spawn_with_sender`] automatically dials verified, policy-compatible peers
//!   via [`HermesSender::add_peer`].

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_net_guard::{
    AlignmentPolicy, AlignmentStatus, NodeIdentity, SemanticProfile, PUBLIC_KEY_LEN,
    SEMANTIC_PROFILE_LEN, SIGNATURE_LEN,
};
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;
use tracing::{debug, trace, warn};

use crate::error::{HermesError, HermesResult};
use crate::port::HermesSender;

/// Magic bytes identifying a signed Hermes-Net LAN discovery beacon.
pub const DISCOVERY_MAGIC: [u8; 4] = *b"HDSC";
/// Current discovery beacon wire version.
pub const DISCOVERY_VERSION: u8 = 1;
/// Default IPv4 LAN multicast group (`239.255.72.78`, ASCII `"HN"`).
pub const DEFAULT_DISCOVERY_MULTICAST: Ipv4Addr = Ipv4Addr::new(239, 255, 72, 78);
/// Default UDP port for Hermes-Net LAN peer discovery.
pub const DEFAULT_DISCOVERY_PORT: u16 = 48480;

const DISCOVERY_SIG_DOMAIN: &[u8] = b"hermes-net-discovery-v1";
const FLAG_HAS_PROFILE: u8 = 0x01;
const ADDR_KIND_V4: u8 = 4;
const ADDR_KIND_V6: u8 = 6;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Cryptographically signed LAN peer announcement frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveryBeacon {
    /// Announcing peer's 32-byte Ed25519 verifying key (Node ID).
    pub node_id: [u8; PUBLIC_KEY_LEN],
    /// Advertised `HermesPort` transport listen address (`0.0.0.0`/`::` resolves via packet source IP).
    pub listen_addr: SocketAddr,
    /// Primary semantic task domain identifier advertised by this peer.
    pub task_id: u32,
    /// Beacon creation timestamp in UNIX milliseconds (bound under the signature).
    pub timestamp_ms: u64,
    /// Optional semantic knowledge-base / codebook profile advertised by this peer.
    pub semantic_profile: Option<SemanticProfile>,
    /// 64-byte Ed25519 signature over `"hermes-net-discovery-v1" || wire_body`.
    pub signature: [u8; SIGNATURE_LEN],
}

impl DiscoveryBeacon {
    /// Constructs, signs with `identity`, and encodes a compact binary [`DiscoveryBeacon`].
    pub fn sign_and_encode(
        identity: &NodeIdentity,
        listen_addr: SocketAddr,
        task_id: u32,
        timestamp_ms: u64,
        semantic_profile: Option<SemanticProfile>,
    ) -> Vec<u8> {
        let mut body = Vec::with_capacity(
            4 + 1 + 1 + 1 + 1 + 18 + 4 + 8 + PUBLIC_KEY_LEN + SEMANTIC_PROFILE_LEN,
        );
        body.extend_from_slice(&DISCOVERY_MAGIC);
        body.push(DISCOVERY_VERSION);
        body.push(if semantic_profile.is_some() {
            FLAG_HAS_PROFILE
        } else {
            0
        });
        match listen_addr {
            SocketAddr::V4(v4) => {
                body.push(ADDR_KIND_V4);
                body.push(0); // reserved
                body.extend_from_slice(&v4.ip().octets());
                body.extend_from_slice(&v4.port().to_be_bytes());
            }
            SocketAddr::V6(v6) => {
                body.push(ADDR_KIND_V6);
                body.push(0); // reserved
                body.extend_from_slice(&v6.ip().octets());
                body.extend_from_slice(&v6.port().to_be_bytes());
            }
        }
        body.extend_from_slice(&task_id.to_be_bytes());
        body.extend_from_slice(&timestamp_ms.to_be_bytes());
        body.extend_from_slice(&identity.node_id());
        if let Some(profile) = &semantic_profile {
            body.extend_from_slice(&profile.encode());
        }

        let mut transcript = Vec::with_capacity(DISCOVERY_SIG_DOMAIN.len() + body.len());
        transcript.extend_from_slice(DISCOVERY_SIG_DOMAIN);
        transcript.extend_from_slice(&body);
        let sig = identity.sign(&transcript);

        body.extend_from_slice(&sig.to_bytes());
        body
    }

    /// Decodes a binary beacon frame, verifies its Ed25519 signature, and enforces `max_time_drift_ms`.
    pub fn decode_and_verify(
        bytes: &[u8],
        current_time_ms: u64,
        max_time_drift_ms: u64,
    ) -> HermesResult<Self> {
        if bytes.len() < 8 + SIGNATURE_LEN {
            return Err(HermesError::MalformedPacket(
                "discovery beacon shorter than minimum frame".into(),
            ));
        }
        if bytes[0..4] != DISCOVERY_MAGIC {
            return Err(HermesError::MalformedPacket(
                "invalid discovery beacon magic".into(),
            ));
        }
        if bytes[4] != DISCOVERY_VERSION {
            return Err(HermesError::MalformedPacket(format!(
                "unsupported discovery beacon version: {}",
                bytes[4]
            )));
        }
        let flags = bytes[5];
        let has_profile = (flags & FLAG_HAS_PROFILE) != 0;
        let addr_kind = bytes[6];
        let addr_len = match addr_kind {
            ADDR_KIND_V4 => 6usize,
            ADDR_KIND_V6 => 18usize,
            other => {
                return Err(HermesError::MalformedPacket(format!(
                    "unsupported discovery address kind: {other}"
                )))
            }
        };

        let profile_len = if has_profile { SEMANTIC_PROFILE_LEN } else { 0 };
        let body_len = 8 + addr_len + 4 + 8 + PUBLIC_KEY_LEN + profile_len;
        let expected_len = body_len + SIGNATURE_LEN;
        if bytes.len() != expected_len {
            return Err(HermesError::MalformedPacket(format!(
                "discovery beacon length mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut offset = 8usize;
        let listen_addr = match addr_kind {
            ADDR_KIND_V4 => {
                let ip = Ipv4Addr::new(
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                );
                let port = u16::from_be_bytes([bytes[offset + 4], bytes[offset + 5]]);
                offset += 6;
                SocketAddr::new(IpAddr::V4(ip), port)
            }
            ADDR_KIND_V6 => {
                let raw_ip: [u8; 16] = bytes[offset..offset + 16].try_into().expect("16 bytes");
                let port = u16::from_be_bytes([bytes[offset + 16], bytes[offset + 17]]);
                offset += 18;
                SocketAddr::new(IpAddr::V6(Ipv6Addr::from(raw_ip)), port)
            }
            _ => unreachable!(),
        };

        let task_id = u32::from_be_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"));
        offset += 4;
        let timestamp_ms =
            u64::from_be_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"));
        offset += 8;

        let mut node_id = [0u8; PUBLIC_KEY_LEN];
        node_id.copy_from_slice(&bytes[offset..offset + PUBLIC_KEY_LEN]);
        offset += PUBLIC_KEY_LEN;

        let semantic_profile = if has_profile {
            let p = SemanticProfile::decode(&bytes[offset..offset + SEMANTIC_PROFILE_LEN])?;
            offset += SEMANTIC_PROFILE_LEN;
            Some(p)
        } else {
            None
        };

        let mut signature = [0u8; SIGNATURE_LEN];
        signature.copy_from_slice(&bytes[offset..offset + SIGNATURE_LEN]);

        // Verify cryptographic authenticity before checking or trusting any payload fields.
        let mut transcript = Vec::with_capacity(DISCOVERY_SIG_DOMAIN.len() + body_len);
        transcript.extend_from_slice(DISCOVERY_SIG_DOMAIN);
        transcript.extend_from_slice(&bytes[..body_len]);
        if !NodeIdentity::verify_bytes(&node_id, &transcript, &signature) {
            return Err(HermesError::Guard(hermes_net_guard::GuardError::InvalidSignature));
        }

        let drift = current_time_ms.abs_diff(timestamp_ms);
        if drift > max_time_drift_ms {
            return Err(HermesError::Guard(
                hermes_net_guard::GuardError::TimeDriftExceeded {
                    timestamp_ms,
                    current_time_ms,
                    max_drift_ms: max_time_drift_ms,
                },
            ));
        }

        Ok(Self {
            node_id,
            listen_addr,
            task_id,
            timestamp_ms,
            semantic_profile,
            signature,
        })
    }
}

/// Snapshot of a cryptographically verified peer discovered on the LAN.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct DiscoveredPeer {
    /// Peer's authenticated 32-byte Ed25519 Node ID.
    pub node_id: [u8; PUBLIC_KEY_LEN],
    /// Resolved transport socket address string to dial via `HermesPort::add_peer`.
    pub listen_addr: String,
    /// Primary semantic task domain advertised by this peer.
    pub task_id: u32,
    /// Optional semantic knowledge-base / codebook profile advertised by this peer.
    pub semantic_profile: Option<SemanticProfile>,
    /// Semantic alignment relative to the local node's configured profile.
    pub alignment: AlignmentStatus,
    /// UNIX timestamp in milliseconds when the latest valid beacon was received.
    pub last_seen_ms: u64,
}

/// Cumulative runtime telemetry for [`LanDiscovery`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LanDiscoveryStats {
    /// Total signed beacons transmitted across all configured announce targets.
    pub beacons_sent: u64,
    /// Total cryptographically valid peer beacons accepted (excluding self).
    pub beacons_accepted: u64,
    /// Total inbound datagrams rejected due to bad magic, bad signature, or clock drift.
    pub beacons_dropped_invalid: u64,
    /// Total valid beacons ignored due to task filter or `AlignmentPolicy` mismatch.
    pub beacons_dropped_filtered: u64,
    /// Total peers automatically dialed into the attached [`HermesSender`].
    pub peers_auto_dialed: u64,
}

#[derive(Default)]
struct DiscoveryStatsAtomic {
    beacons_sent: AtomicU64,
    beacons_accepted: AtomicU64,
    beacons_dropped_invalid: AtomicU64,
    beacons_dropped_filtered: AtomicU64,
    peers_auto_dialed: AtomicU64,
}

impl DiscoveryStatsAtomic {
    fn snapshot(&self) -> LanDiscoveryStats {
        LanDiscoveryStats {
            beacons_sent: self.beacons_sent.load(Ordering::Relaxed),
            beacons_accepted: self.beacons_accepted.load(Ordering::Relaxed),
            beacons_dropped_invalid: self.beacons_dropped_invalid.load(Ordering::Relaxed),
            beacons_dropped_filtered: self.beacons_dropped_filtered.load(Ordering::Relaxed),
            peers_auto_dialed: self.peers_auto_dialed.load(Ordering::Relaxed),
        }
    }
}

/// Configuration for [`LanDiscovery`].
#[derive(Debug, Clone)]
pub struct LanDiscoveryConfig {
    /// Ed25519 identity used to sign outbound beacons (should match the associated `HermesPort`).
    pub identity: NodeIdentity,
    /// Local `HermesPort` UDP listen address advertised in beacons.
    pub advertise_listen_addr: SocketAddr,
    /// Primary semantic task domain advertised in beacons.
    pub task_id: u32,
    /// Optional semantic knowledge-base / codebook profile advertised in beacons.
    pub semantic_profile: Option<SemanticProfile>,
    /// Alignment policy applied when filtering discovered peers before auto-dialing.
    pub alignment_policy: AlignmentPolicy,
    /// Local UDP bind address for the discovery socket (default `"0.0.0.0:48480"`).
    pub bind_addr: String,
    /// Optional IPv4 multicast group to join (`Some(239.255.72.78)` by default; `None` for unicast).
    pub multicast_group: Option<Ipv4Addr>,
    /// Destination `ip:port` targets to which signed beacons are periodically transmitted.
    pub announce_targets: Vec<String>,
    /// Optional task-ID allowlist (`Some(vec![task_id])` by default; `None` accepts all tasks).
    pub filter_task_ids: Option<Vec<u32>>,
    /// Interval between periodic signed beacon broadcasts (default `500ms`).
    pub announce_interval: Duration,
    /// Time after which a silent peer expires from the discovered table (default `10s`).
    pub peer_ttl: Duration,
    /// Maximum allowed clock drift on inbound beacons (default `5000ms`).
    pub max_time_drift_ms: u64,
}

impl LanDiscoveryConfig {
    /// Creates a LAN discovery configuration using the default IPv4 multicast group
    /// (`239.255.72.78:48480`) and same-`task_id` filtering.
    pub fn new(identity: NodeIdentity, advertise_listen_addr: SocketAddr, task_id: u32) -> Self {
        let default_target = format!("{DEFAULT_DISCOVERY_MULTICAST}:{DEFAULT_DISCOVERY_PORT}");
        Self {
            identity,
            advertise_listen_addr,
            task_id,
            semantic_profile: None,
            alignment_policy: AlignmentPolicy::WarnAndAllow,
            bind_addr: format!("0.0.0.0:{DEFAULT_DISCOVERY_PORT}"),
            multicast_group: Some(DEFAULT_DISCOVERY_MULTICAST),
            announce_targets: vec![default_target],
            filter_task_ids: Some(vec![task_id]),
            announce_interval: Duration::from_millis(500),
            peer_ttl: Duration::from_secs(10),
            max_time_drift_ms: 5_000,
        }
    }

    /// Attaches a [`SemanticProfile`] to outbound beacons and alignment checks.
    pub fn with_semantic_profile(mut self, profile: Option<SemanticProfile>) -> Self {
        self.semantic_profile = profile;
        self
    }

    /// Sets the [`AlignmentPolicy`] used to filter discovered peers.
    pub fn with_alignment_policy(mut self, policy: AlignmentPolicy) -> Self {
        self.alignment_policy = policy;
        self
    }

    /// Overrides the discovery socket bind address (e.g., `"127.0.0.1:0"` for loopback testing).
    pub fn with_bind_addr(mut self, bind_addr: impl Into<String>) -> Self {
        self.bind_addr = bind_addr.into();
        self
    }

    /// Sets or disables IPv4 multicast group membership (`None` for unicast/loopback).
    pub fn with_multicast_group(mut self, group: Option<Ipv4Addr>) -> Self {
        self.multicast_group = group;
        self
    }

    /// Sets explicit UDP targets (`ip:port`) to receive periodic signed beacons.
    pub fn with_announce_targets<I, S>(mut self, targets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.announce_targets = targets.into_iter().map(Into::into).collect();
        self
    }

    /// Overrides the task-ID allowlist (`None` disables task filtering).
    pub fn with_filter_task_ids(mut self, task_ids: Option<Vec<u32>>) -> Self {
        self.filter_task_ids = task_ids;
        self
    }

    /// Sets the periodic beacon transmission interval.
    pub fn with_announce_interval(mut self, interval: Duration) -> Self {
        self.announce_interval = interval.max(Duration::from_millis(20));
        self
    }

    /// Sets the peer expiration TTL.
    pub fn with_peer_ttl(mut self, ttl: Duration) -> Self {
        self.peer_ttl = ttl;
        self
    }

    /// Sets the maximum allowed clock drift for inbound beacons.
    pub fn with_max_time_drift_ms(mut self, max_time_drift_ms: u64) -> Self {
        self.max_time_drift_ms = max_time_drift_ms;
        self
    }
}

/// Asynchronous Ed25519-signed LAN peer discovery runtime.
///
/// Automatically aborts its background UDP announce/listen task when dropped.
pub struct LanDiscovery {
    local_addr: String,
    semantic_profile: Arc<RwLock<Option<SemanticProfile>>>,
    discovered: Arc<RwLock<Vec<DiscoveredPeer>>>,
    stats: Arc<DiscoveryStatsAtomic>,
    handle: JoinHandle<()>,
}

impl Drop for LanDiscovery {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl LanDiscovery {
    /// Starts signed LAN peer discovery without automatically dialing discovered peers.
    pub async fn spawn(config: LanDiscoveryConfig) -> HermesResult<Self> {
        Self::spawn_internal(config, None).await
    }

    /// Starts signed LAN peer discovery and automatically calls `sender.add_peer(...)` for every
    /// cryptographically verified, task-matching, alignment-compatible peer discovered.
    pub async fn spawn_with_sender(
        config: LanDiscoveryConfig,
        sender: HermesSender,
    ) -> HermesResult<Self> {
        Self::spawn_internal(config, Some(sender)).await
    }

    async fn spawn_internal(
        config: LanDiscoveryConfig,
        auto_sender: Option<HermesSender>,
    ) -> HermesResult<Self> {
        let socket = UdpSocket::bind(&config.bind_addr)
            .await
            .map_err(hermes_net_transport::TransportError::Io)?;
        if let Some(group) = config.multicast_group {
            socket
                .join_multicast_v4(group, Ipv4Addr::UNSPECIFIED)
                .map_err(hermes_net_transport::TransportError::Io)?;
            let _ = socket.set_multicast_loop_v4(true);
            let _ = socket.set_multicast_ttl_v4(1);
        }
        let local_addr = socket
            .local_addr()
            .map_err(hermes_net_transport::TransportError::Io)?
            .to_string();

        let semantic_profile = Arc::new(RwLock::new(config.semantic_profile));
        let discovered = Arc::new(RwLock::new(Vec::new()));
        let stats = Arc::new(DiscoveryStatsAtomic::default());

        let profile_bg = Arc::clone(&semantic_profile);
        let discovered_bg = Arc::clone(&discovered);
        let stats_bg = Arc::clone(&stats);
        let handle = tokio::spawn(run_discovery_loop(
            socket,
            config,
            auto_sender,
            profile_bg,
            discovered_bg,
            stats_bg,
        ));

        Ok(Self {
            local_addr,
            semantic_profile,
            discovered,
            stats,
            handle,
        })
    }

    /// Returns the local UDP address bound by this discovery listener.
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Updates the [`SemanticProfile`] advertised in future signed beacons and used for
    /// alignment evaluation (e.g., after online MetaCom codebook evolution).
    pub fn update_semantic_profile(&self, profile: Option<SemanticProfile>) {
        if let Ok(mut guard) = self.semantic_profile.write() {
            *guard = profile;
        }
    }

    /// Returns a snapshot of currently active, cryptographically verified peers.
    pub fn discovered_peers(&self) -> Vec<DiscoveredPeer> {
        self.discovered
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Returns a snapshot of beacon transmission and security filtering telemetry.
    pub fn stats(&self) -> LanDiscoveryStats {
        self.stats.snapshot()
    }
}

fn resolve_peer_addr(advertised: SocketAddr, src_addr: SocketAddr) -> String {
    let ip = if advertised.ip().is_unspecified() {
        src_addr.ip()
    } else {
        advertised.ip()
    };
    SocketAddr::new(ip, advertised.port()).to_string()
}

async fn run_discovery_loop(
    socket: UdpSocket,
    config: LanDiscoveryConfig,
    auto_sender: Option<HermesSender>,
    semantic_profile: Arc<RwLock<Option<SemanticProfile>>>,
    discovered_view: Arc<RwLock<Vec<DiscoveredPeer>>>,
    stats: Arc<DiscoveryStatsAtomic>,
) {
    let my_node_id = config.identity.node_id();
    let allowed_tasks: Option<HashSet<u32>> = config
        .filter_task_ids
        .as_ref()
        .map(|list| list.iter().copied().collect());
    let mut table: HashMap<[u8; PUBLIC_KEY_LEN], DiscoveredPeer> = HashMap::new();
    let mut dialed_addrs: HashMap<[u8; PUBLIC_KEY_LEN], String> = HashMap::new();
    let mut recv_buf = vec![0u8; 2048];

    let mut announce_tick = tokio::time::interval(config.announce_interval);
    announce_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = announce_tick.tick() => {
                let ts = now_ms();
                let current_profile = semantic_profile.read().map(|g| *g).unwrap_or(None);
                let wire = DiscoveryBeacon::sign_and_encode(
                    &config.identity,
                    config.advertise_listen_addr,
                    config.task_id,
                    ts,
                    current_profile,
                );
                for target in &config.announce_targets {
                    if let Err(err) = socket.send_to(&wire, target).await {
                        trace!(%target, %err, "LAN discovery beacon send failed");
                    } else {
                        stats.beacons_sent.fetch_add(1, Ordering::Relaxed);
                    }
                }

                // Prune expired peers beyond TTL and clear their dial cache so restarting peers
                // on the same (node_id, listen_addr) are automatically re-dialed upon return.
                let ttl_ms = config.peer_ttl.as_millis() as u64;
                let before = table.len();
                table.retain(|_, p| ts.saturating_sub(p.last_seen_ms) <= ttl_ms);
                if table.len() != before {
                    dialed_addrs.retain(|id, _| table.contains_key(id));
                    sync_discovered(&table, &discovered_view);
                }
            }

            recv_res = socket.recv_from(&mut recv_buf) => {
                let (n, src_addr) = match recv_res {
                    Ok(v) => v,
                    Err(err) => {
                        warn!(%err, "LAN discovery recv error");
                        continue;
                    }
                };
                let now = now_ms();
                let beacon = match DiscoveryBeacon::decode_and_verify(
                    &recv_buf[..n],
                    now,
                    config.max_time_drift_ms,
                ) {
                    Ok(b) => b,
                    Err(err) => {
                        stats.beacons_dropped_invalid.fetch_add(1, Ordering::Relaxed);
                        debug!(%src_addr, %err, "dropped unauthenticated/invalid LAN beacon");
                        continue;
                    }
                };

                if beacon.node_id == my_node_id {
                    continue;
                }

                if let Some(allowed) = &allowed_tasks {
                    if !allowed.contains(&beacon.task_id) {
                        stats.beacons_dropped_filtered.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                }

                let current_profile = semantic_profile.read().map(|g| *g).unwrap_or(None);
                let alignment = AlignmentStatus::evaluate(
                    current_profile.as_ref(),
                    beacon.semantic_profile.as_ref(),
                );
                if !config.alignment_policy.allows(alignment) {
                    stats.beacons_dropped_filtered.fetch_add(1, Ordering::Relaxed);
                    debug!(%src_addr, ?alignment, "filtered LAN beacon by AlignmentPolicy");
                    continue;
                }

                let peer_addr = resolve_peer_addr(beacon.listen_addr, src_addr);
                stats.beacons_accepted.fetch_add(1, Ordering::Relaxed);

                table.insert(
                    beacon.node_id,
                    DiscoveredPeer {
                        node_id: beacon.node_id,
                        listen_addr: peer_addr.clone(),
                        task_id: beacon.task_id,
                        semantic_profile: beacon.semantic_profile,
                        alignment,
                        last_seen_ms: now,
                    },
                );
                sync_discovered(&table, &discovered_view);

                if let Some(sender) = &auto_sender {
                    let needs_dial = dialed_addrs
                        .get(&beacon.node_id)
                        .map(|prev| prev != &peer_addr)
                        .unwrap_or(true);
                    if needs_dial && sender.add_peer(peer_addr.clone()).await.is_ok() {
                        dialed_addrs.insert(beacon.node_id, peer_addr);
                        stats.peers_auto_dialed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
}

fn sync_discovered(
    table: &HashMap<[u8; PUBLIC_KEY_LEN], DiscoveredPeer>,
    view: &Arc<RwLock<Vec<DiscoveredPeer>>>,
) {
    if let Ok(mut guard) = view.write() {
        *guard = table.values().cloned().collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_beacon_sign_verify_and_tamper_rejection() {
        let id = NodeIdentity::generate();
        let addr: SocketAddr = "192.168.1.42:9001".parse().unwrap();
        let profile = SemanticProfile::from_codebook_bytes(b"lan-kb-v1", 1, 77, 128);
        let now = 1_700_000_000_000;

        let encoded = DiscoveryBeacon::sign_and_encode(&id, addr, 101, now, Some(profile));
        let decoded = DiscoveryBeacon::decode_and_verify(&encoded, now + 50, 5_000).expect("valid");
        assert_eq!(decoded.node_id, id.node_id());
        assert_eq!(decoded.listen_addr, addr);
        assert_eq!(decoded.task_id, 101);
        assert_eq!(decoded.semantic_profile, Some(profile));

        // Mutating advertised port breaks Ed25519 verification
        let mut tampered_port = encoded.clone();
        tampered_port[12] ^= 0xFF;
        assert!(DiscoveryBeacon::decode_and_verify(&tampered_port, now, 5_000).is_err());

        // Mutating task_id breaks Ed25519 verification
        let mut tampered_task = encoded.clone();
        tampered_task[14] ^= 0x01;
        assert!(DiscoveryBeacon::decode_and_verify(&tampered_task, now, 5_000).is_err());

        // Stale / replayed beacon beyond clock drift is rejected
        assert!(DiscoveryBeacon::decode_and_verify(&encoded, now + 10_000, 5_000).is_err());
    }

    #[test]
    fn discovery_beacon_without_profile_and_ipv6_roundtrip() {
        let id = NodeIdentity::generate();
        let addr: SocketAddr = "[::1]:9002".parse().unwrap();
        let now = 1_700_000_000_000;

        let encoded = DiscoveryBeacon::sign_and_encode(&id, addr, 202, now, None);
        let decoded = DiscoveryBeacon::decode_and_verify(&encoded, now, 5_000).expect("valid v6");
        assert_eq!(decoded.listen_addr, addr);
        assert_eq!(decoded.semantic_profile, None);
    }
}
