//! `HermesPort`: High-cohesion black-box multi-peer semantic communication runtime.
//!
//! Encapsulates:
//! - Multi-peer Ed25519-authenticated X25519/HKDF forward-secret session table (`HashMap<NodeId, PeerSession>`)
//! - Task-domain semantic Pub/Sub filtering (`subscribe_task` / `unsubscribe_task`)
//! - Compile-time Typestate ChaCha20-Poly1305 AEAD encryption (`GuardedPacket<Encrypted>`) across
//!   data, fragments, FEC parity shards, and link telemetry probes
//! - Per-peer 64-bit sliding-window replay defense & silent drop of adversarial frames
//! - Optional LZ4 compression (`FLAG_COMPRESSED`), MTU-safe fragmentation (`FLAG_FRAGMENTED`),
//!   pure-Rust GF(2⁸) Prefix UEP-FEC (`FLAG_FEC_PARITY`), and ISFR prefix-partial delivery
//! - AoIS freshness-first outbound scheduling (`OutboundQueuePolicy::FreshnessLatestPerTask`) and
//!   encrypted cross-layer link telemetry (`FLAG_TELEMETRY` -> `link_metrics()` / `link_advice()`)

mod driver;
mod scheduler;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net_guard::{AlignmentPolicy, AlignmentStatus, NodeIdentity, SemanticProfile};
use hermes_net_transport::{
    RelayTransport, RelayTransportConfig, Transport, UdpTransport,
};
#[cfg(unix)]
use hermes_net_transport::{ShmTransport, UnixDatagramTransport};
use tokio::sync::{broadcast, mpsc, watch};
use tokio::task::JoinHandle;

use crate::aois::OutboundQueuePolicy;
use crate::control::{ControlMessage, MAX_OPAQUE_CONTROL_PAYLOAD};
use crate::error::{HermesError, HermesResult};
use crate::fec::FecConfig;
use crate::fragment::{DeliveryPolicy, ReassembledPacket, DEFAULT_MAX_FRAGMENT_PAYLOAD};
use crate::observability::{monotonic_now_us, RecvStageTimestamps};
use crate::packet::{
    SemanticPacket, SemanticPayload, FLAG_COMPRESSED, FLAG_CRITICAL_CONTROL,
};
use crate::policy::PortPolicies;
use crate::port::driver::PortDriver;
use crate::telemetry::{
    compute_link_advice_with_config, compute_multicast_link_advice, LinkAdvice, LinkMetrics,
    QueueAwareAbrConfig,
};

/// Default numeric scheduling priority assigned to [`SendOptions`] (`128` = neutral midpoint).
pub const DEFAULT_SEND_PRIORITY: u8 = 128;

/// Cooperative burst-pacing configuration for multi-fragment large tensor transmissions.
///
/// Inserting a brief pause after every `burst_fragments` datagrams prevents overflowing small
/// OS default UDP receive buffers (e.g. Linux `rmem_default` ~ 208 KiB) when streaming large
/// fragmented tensors (`68–272 KiB` per step). Set `fragment_pacing` to `None` on
/// [`HermesPortConfig`] for unthrottled gigabit LAN, Unix IPC, or in-process streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentPacingConfig {
    /// Number of consecutive fragments emitted before inserting [`Self::pace_delay`].
    pub burst_fragments: usize,
    /// Delay inserted between consecutive bursts of fragments.
    pub pace_delay: Duration,
}

impl Default for FragmentPacingConfig {
    fn default() -> Self {
        Self {
            burst_fragments: 24,
            pace_delay: Duration::from_millis(1),
        }
    }
}

impl FragmentPacingConfig {
    /// Creates a custom fragment burst-pacing policy.
    pub fn new(burst_fragments: usize, pace_delay: Duration) -> Self {
        Self {
            burst_fragments: burst_fragments.max(1),
            pace_delay,
        }
    }
}

/// Optional automatic forward-secret (PFS) session key rotation policy for long-lived peer links.
///
/// When enabled on [`HermesPortConfig`], the runtime silently re-handshakes using fresh ephemeral
/// X25519 keypairs (reusing each peer's `handshake_task_id` to preserve asymmetric multi-task
/// meshes without disrupting data-plane traffic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyRotationPolicy {
    /// Maximum session age before initiating a silent forward-secret re-handshake.
    pub max_session_age: Option<Duration>,
    /// Maximum outbound encrypted frames (`send_seq`) per session before triggering re-keying.
    pub max_packets_per_session: Option<u64>,
}

impl KeyRotationPolicy {
    /// Creates a policy rotating session keys after `max_age`.
    pub fn by_age(max_age: Duration) -> Self {
        Self {
            max_session_age: Some(max_age),
            max_packets_per_session: None,
        }
    }

    /// Creates a policy rotating session keys after `max_packets` outbound encrypted frames.
    pub fn by_packets(max_packets: u64) -> Self {
        Self {
            max_session_age: None,
            max_packets_per_session: Some(max_packets.max(1)),
        }
    }

    /// Combines both session-age and packet-count rotation thresholds (whichever triggers first).
    pub fn new(max_session_age: Option<Duration>, max_packets_per_session: Option<u64>) -> Self {
        Self {
            max_session_age,
            max_packets_per_session: max_packets_per_session.map(|n| n.max(1)),
        }
    }

    /// Returns `true` if at least one rotation threshold is configured.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_session_age.is_some() || self.max_packets_per_session.is_some()
    }
}

/// Asynchronous lifecycle event emitted by [`HermesPort`] whenever peer membership, forward-secret
/// session keys, semantic alignment profiles, or task subscriptions change.
///
/// Subscribe via [`HermesPort::subscribe_events`] or [`HermesSender::subscribe_events`]. When no
/// subscribers are attached, event dispatch is short-circuited with zero allocation overhead.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PeerEvent {
    /// A new remote peer completed its initial authenticated X25519 + Ed25519 handshake.
    Connected {
        /// Authenticated 32-byte Ed25519 Node ID of the peer.
        node_id: [u8; 32],
        /// Remote transport address string.
        peer_addr: String,
        /// Semantic knowledge-base/codebook profile advertised by the peer (`None` for legacy).
        semantic_profile: Option<SemanticProfile>,
        /// Evaluated semantic alignment status relative to this port.
        alignment: AlignmentStatus,
    },
    /// An already connected peer completed a forward-secret hot re-handshake (e.g. online
    /// codebook evolution or automatic PFS key rotation).
    Rehandshaken {
        /// Authenticated 32-byte Ed25519 Node ID of the peer.
        node_id: [u8; 32],
        /// Remote transport address string.
        peer_addr: String,
        /// Latest semantic profile advertised by the peer.
        semantic_profile: Option<SemanticProfile>,
        /// Re-evaluated semantic alignment status.
        alignment: AlignmentStatus,
    },
    /// A connected peer's semantic profile or alignment status changed.
    ProfileUpdated {
        /// Authenticated 32-byte Ed25519 Node ID of the peer.
        node_id: [u8; 32],
        /// Remote transport address string.
        peer_addr: String,
        /// Updated semantic profile advertised by the peer.
        semantic_profile: Option<SemanticProfile>,
        /// Updated semantic alignment status.
        alignment: AlignmentStatus,
    },
    /// A connected peer's synchronized semantic `task_id` subscription table changed.
    SubscriptionsChanged {
        /// Authenticated 32-byte Ed25519 Node ID of the peer.
        node_id: [u8; 32],
        /// Sorted list of currently subscribed semantic task IDs.
        subscribed_tasks: Vec<u32>,
    },
    /// A silent peer session was automatically evicted after exceeding `peer_timeout`.
    EvictedTimeout {
        /// Evicted peer's 32-byte Ed25519 Node ID.
        node_id: [u8; 32],
        /// Last known remote transport address string.
        peer_addr: String,
    },
    /// A peer session was removed explicitly via `remove_peer` or rejected on alignment policy
    /// re-evaluation.
    Removed {
        /// Removed peer's 32-byte Ed25519 Node ID.
        node_id: [u8; 32],
        /// Last known remote transport address string.
        peer_addr: String,
    },
    /// An already authenticated peer seamlessly migrated to a new transport source address
    /// (e.g. Wi-Fi to 5G mobility, NAT port rebinding, or relay-to-direct P2P upgrade).
    ///
    /// Emitted strictly *after* ChaCha20-Poly1305 AEAD and sliding-window replay verification pass.
    AddressMigrated {
        /// Authenticated 32-byte Ed25519 Node ID of the peer.
        node_id: [u8; 32],
        /// Previous transport address string.
        old_addr: String,
        /// Newly authenticated transport address string.
        new_addr: String,
    },
}

/// Receiver-side erasure, prefix-boundary, and FEC recovery metadata accompanying a delivered
/// [`SemanticPacket`].
///
/// Inspired by **LGSemCom** (*arXiv:2609.06989*) and **SkillCom** (*arXiv:2605.02333*), this
/// zero-wire-cost metadata allows neural decoders to apply erasure-aware weighting or localized
/// repair over partially delivered `LatentTensor` payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct DeliveryMeta {
    /// `true` if delivered via [`DeliveryPolicy::PrefixPartial`] with zero-filled trailing chunks.
    pub is_partial: bool,
    /// Exact byte length of the intact contiguous leading prefix in the serialized payload.
    pub received_prefix_bytes: usize,
    /// Total serialized payload byte length expected by the sender.
    pub total_payload_bytes: usize,
    /// Total number of distinct fragments available at delivery (received + FEC recovered).
    pub received_fragments: u16,
    /// Total number of fragments transmitted (`1` for non-fragmented single-datagram packets).
    pub total_fragments: u16,
    /// Length of the intact contiguous leading fragment prefix (`0..k`).
    pub contiguous_prefix_fragments: u16,
    /// Number of missing leading fragments reconstructed zero-RTT via Prefix UEP-FEC.
    pub fec_recovered_fragments: u16,
    /// Sorted indices of fragments missing at delivery time (empty when complete).
    pub missing_fragment_indices: Vec<u16>,
    /// Unified monotonic microsecond receive-side stage timestamps (`wire_rx -> reassemble -> deliver`)
    /// and wire sequence correlation metadata.
    pub stages: RecvStageTimestamps,
}

impl DeliveryMeta {
    /// Creates metadata for a complete, single-datagram (non-fragmented) packet.
    pub fn complete_single(payload_bytes: usize) -> Self {
        Self::complete_single_with_stages(payload_bytes, RecvStageTimestamps::default())
    }

    /// Creates metadata for a complete single-datagram packet with explicit stage timestamps.
    pub fn complete_single_with_stages(payload_bytes: usize, stages: RecvStageTimestamps) -> Self {
        Self {
            is_partial: false,
            received_prefix_bytes: payload_bytes,
            total_payload_bytes: payload_bytes,
            received_fragments: 1,
            total_fragments: 1,
            contiguous_prefix_fragments: 1,
            fec_recovered_fragments: 0,
            missing_fragment_indices: Vec::new(),
            stages,
        }
    }

    /// Creates metadata from a [`ReassembledPacket`] emitted by [`crate::ReassemblyBuffer`].
    pub fn from_reassembled(r: &ReassembledPacket) -> Self {
        Self {
            is_partial: r.is_partial,
            received_prefix_bytes: r.received_prefix_bytes,
            total_payload_bytes: r.total_payload_bytes,
            received_fragments: r.received_fragments,
            total_fragments: r.total_fragments,
            contiguous_prefix_fragments: r.contiguous_prefix_fragments,
            fec_recovered_fragments: r.fec_recovered_fragments,
            missing_fragment_indices: r.missing_fragment_indices.clone(),
            stages: RecvStageTimestamps::default(),
        }
    }

    /// Fraction in `[0.0, 1.0]` of payload bytes covered by the intact leading contiguous prefix.
    pub fn received_prefix_ratio(&self) -> f32 {
        if self.total_payload_bytes == 0 {
            1.0
        } else {
            (self.received_prefix_bytes as f32 / self.total_payload_bytes as f32).clamp(0.0, 1.0)
        }
    }
}

/// Authenticated [`SemanticPacket`] bundled with its receiver-side erasure & FEC [`DeliveryMeta`].
#[derive(Debug, Clone)]
pub struct ReceivedPacket {
    /// Decrypted and authenticated semantic packet.
    pub packet: SemanticPacket,
    /// Erasure, prefix-boundary, and FEC recovery metadata.
    pub meta: DeliveryMeta,
}

impl ReceivedPacket {
    /// Moves a [`ReassembledPacket`] into a [`ReceivedPacket`] without cloning
    /// `missing_fragment_indices`.
    pub fn from_reassembled(r: ReassembledPacket) -> Self {
        Self::from_reassembled_with_stages(r, RecvStageTimestamps::default())
    }

    /// Moves a [`ReassembledPacket`] into a [`ReceivedPacket`] with explicit receive stage timestamps.
    pub fn from_reassembled_with_stages(
        r: ReassembledPacket,
        stages: RecvStageTimestamps,
    ) -> Self {
        Self {
            packet: r.packet,
            meta: DeliveryMeta {
                is_partial: r.is_partial,
                received_prefix_bytes: r.received_prefix_bytes,
                total_payload_bytes: r.total_payload_bytes,
                received_fragments: r.received_fragments,
                total_fragments: r.total_fragments,
                contiguous_prefix_fragments: r.contiguous_prefix_fragments,
                fec_recovered_fragments: r.fec_recovered_fragments,
                missing_fragment_indices: r.missing_fragment_indices,
                stages,
            },
        }
    }
}

/// Broadcast routing policy governing which authenticated peers receive outbound broadcast packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RoutingPolicy {
    /// Broadcasts to all currently authenticated peers (default; 100% compatible with `v0.1`–`v0.4`).
    #[default]
    BroadcastAll,
    /// Only replicates and encrypts broadcast messages for peers whose synchronized
    /// `subscribed_tasks` set contains the message's `task_id`.
    SubscriptionAware {
        /// If `true`, legacy `v0.1`–`v0.4` peers that have never sent a `SubscriptionSync` frame
        /// continue receiving broadcasts; if `false`, only explicitly subscribed peers receive them.
        include_legacy_peers: bool,
    },
}

/// Public descriptor of an authenticated peer currently connected to a [`HermesPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PeerInfo {
    /// Peer's authenticated 32-byte Ed25519 public key (Node ID).
    pub node_id: [u8; 32],
    /// Remote socket address string where the peer is reachable.
    pub peer_addr: String,
    /// UNIX timestamp in milliseconds when the current forward-secret session was established.
    pub established_at_ms: u64,
    /// UNIX timestamp in milliseconds of the most recent cryptographically authenticated frame
    /// received from this peer (handshake, data, fragment, FEC parity, telemetry, or control).
    pub last_seen_ms: u64,
    /// Authenticated semantic knowledge-base / codebook profile advertised by this peer (`None` for legacy peers).
    pub semantic_profile: Option<SemanticProfile>,
    /// Semantic alignment status between this port and the remote peer.
    pub alignment: AlignmentStatus,
    /// Sorted list of semantic `task_id`s advertised by this peer via `SubscriptionSync`
    /// (empty for legacy `v0.1`–`v0.4` peers that have not synced subscriptions).
    pub subscribed_tasks: Vec<u32>,
}

/// Internal lock-free peer view slot enabling zero-contention atomic `last_seen_ms` updates on
/// the hot inbound packet path while `HermesSender::peers()` always reads live timestamps.
#[derive(Clone)]
pub(super) struct PeerViewSlot {
    pub(super) node_id: [u8; 32],
    pub(super) peer_addr: String,
    pub(super) established_at_ms: u64,
    pub(super) last_seen_ms: Arc<AtomicU64>,
    pub(super) semantic_profile: Option<SemanticProfile>,
    pub(super) alignment: AlignmentStatus,
    pub(super) subscribed_tasks: Vec<u32>,
}

impl PeerViewSlot {
    fn to_peer_info(&self) -> PeerInfo {
        PeerInfo {
            node_id: self.node_id,
            peer_addr: self.peer_addr.clone(),
            established_at_ms: self.established_at_ms,
            last_seen_ms: self.last_seen_ms.load(Ordering::Relaxed),
            semantic_profile: self.semantic_profile,
            alignment: self.alignment,
            subscribed_tasks: self.subscribed_tasks.clone(),
        }
    }
}

/// Per-message transmission options controlling compression, criticality, priority, task routing,
/// and optional deadline-aware pre-encryption expiration.
#[derive(Debug, Clone, Copy)]
pub struct SendOptions {
    /// Override target semantic task domain (defaults to the port's primary `task_id`).
    pub task_id: Option<u32>,
    /// Enable LZ4 payload compression (`FLAG_COMPRESSED`, auto-skipped if incompressible).
    pub compress: bool,
    /// Mark as critical control frame (`FLAG_CRITICAL_CONTROL`, disables partial delivery & staleness eviction).
    pub critical: bool,
    /// Multi-level scheduling priority (`0..=255`, higher dequeues first under
    /// `OutboundQueuePolicy::FreshnessLatestPerTask`; default [`DEFAULT_SEND_PRIORITY`] = `128`).
    pub priority: u8,
    /// Optional monotonic transmission deadline (inspired by CAPS-TDPC *arXiv:2604.11849*):
    /// if the packet is still waiting in the outbound scheduler when `Instant::now() >= deadline`,
    /// it is dropped **before** AEAD encryption and sequence-number allocation.
    pub deadline: Option<Instant>,
}

impl Default for SendOptions {
    fn default() -> Self {
        Self {
            task_id: None,
            compress: false,
            critical: false,
            priority: DEFAULT_SEND_PRIORITY,
            deadline: None,
        }
    }
}

impl SendOptions {
    /// Creates default [`SendOptions`] (`priority = 128`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit target semantic `task_id` override.
    pub fn with_task_id(mut self, task_id: u32) -> Self {
        self.task_id = Some(task_id);
        self
    }

    /// Enables or disables LZ4 payload compression for this message.
    pub fn with_compress(mut self, compress: bool) -> Self {
        self.compress = compress;
        self
    }

    /// Marks this message as a critical control frame.
    pub fn with_critical(mut self, critical: bool) -> Self {
        self.critical = critical;
        self
    }

    /// Sets the numeric scheduling priority (`0..=255`, higher value = higher priority).
    pub fn with_priority(mut self, priority: u8) -> Self {
        self.priority = priority;
        self
    }

    /// Sets an explicit monotonic transmission deadline; messages past this deadline are pruned
    /// before AEAD encryption and sequence allocation.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Convenience helper setting [`Self::deadline`] to `Instant::now().checked_add(ttl)`.
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.deadline = Instant::now().checked_add(ttl);
        self
    }
}

/// Configuration for spawning a [`HermesPort`].
#[derive(Debug, Clone)]
pub struct HermesPortConfig {
    /// Primary semantic task domain identifier (automatically subscribed).
    pub task_id: u32,
    /// Additional subscribed semantic task domains for multi-task Pub/Sub.
    pub extra_task_ids: Vec<u32>,
    /// Persistent Ed25519 identity for this node.
    pub identity: NodeIdentity,
    /// Initial remote peer socket addresses to dial automatically.
    pub peer_addrs: Vec<String>,
    /// Maximum allowed timestamp drift in milliseconds for replay/freshness checks.
    pub max_time_drift_ms: u64,
    /// Internal bounded ring/channel capacity for outbound and inbound packets.
    pub channel_capacity: usize,
    /// Interval between UDP handshake retries while establishing pending peer sessions.
    pub handshake_retry_interval: Duration,
    /// Maximum encoded payload size in bytes before automatic fragmentation (`1200` default).
    pub max_fragment_payload: usize,
    /// Fragment delivery policy (complete-only vs. ISFR-inspired prefix-partial delivery).
    pub delivery_policy: DeliveryPolicy,
    /// Whether to attempt LZ4 compression on outbound payloads by default.
    pub compress_by_default: bool,
    /// Outbound queue scheduling policy (FIFO vs. AoIS freshness-first latest-wins).
    pub queue_policy: OutboundQueuePolicy,
    /// Optional ISFR Prefix UEP-FEC configuration protecting leading fragments of large tensors.
    pub fec_config: Option<FecConfig>,
    /// Optional interval for encrypted in-band link telemetry probes (default `Some(250ms)`).
    pub telemetry_interval: Option<Duration>,
    /// Optional semantic knowledge-base / codebook profile advertised in signed handshakes.
    pub semantic_profile: Option<SemanticProfile>,
    /// Handshake gate policy governing version drift, ontology mismatch, and legacy peers.
    pub alignment_policy: AlignmentPolicy,
    /// Optional peer inactivity timeout after which silent sessions are automatically evicted
    /// (default `None` to preserve `v0.1`–`v0.4` behavior).
    pub peer_timeout: Option<Duration>,
    /// Optional interval for authenticated `ControlFrame::PeerHeartbeat` keepalives (default `None`;
    /// auto-derived when `peer_timeout` is `Some` and `telemetry_interval` is `None` or
    /// `>= peer_timeout / 2`).
    pub heartbeat_interval: Option<Duration>,
    /// Broadcast routing policy (`BroadcastAll` default vs. `SubscriptionAware`).
    pub routing_policy: RoutingPolicy,
    /// When `true`, broadcast sends skip peers whose `AlignmentStatus` is not `Aligned`
    /// (default `false`; explicit unicasts always honor caller intent).
    pub skip_misaligned_broadcast: bool,
    /// Optional interval for periodic encrypted `ControlFrame::SubscriptionSync` soft-state
    /// refreshes (default `Some(2s)`). Together with staggered post-handshake and post-mutation
    /// convergence retries, this prevents permanent routing blackholes when initial UDP sync
    /// frames are erased by wireless burst loss (e.g. `EP1_WLAN` / `EP3_GSM`).
    pub subscription_sync_interval: Option<Duration>,
    /// Optional cooperative burst-pacing policy for large fragmented messages (default
    /// `Some(FragmentPacingConfig { burst_fragments: 24, pace_delay: 1ms })`). Set to `None`
    /// for unthrottled high-speed LAN, Unix IPC, or in-process transport streaming.
    pub fragment_pacing: Option<FragmentPacingConfig>,
    /// Optional automatic forward-secret session key rotation policy (default `None`).
    pub key_rotation: Option<KeyRotationPolicy>,
    /// Queue- and congestion-aware Semantic ABR thresholds used by `link_advice()` and
    /// `multicast_link_advice()` (defaults to [`QueueAwareAbrConfig::default`]).
    pub abr_config: QueueAwareAbrConfig,
    /// Interval between automatic encrypted NAT hole-punching / relay-to-direct P2P upgrade
    /// attempts when a peer is connected over a `"relay://"` path (default `Some(2s)`).
    /// Set to `None` to keep relayed sessions strictly on the relay path.
    pub direct_upgrade_interval: Option<Duration>,
    /// Silence threshold after which an upgraded direct P2P session with a known `"relay://"`
    /// fallback transparently falls back to the relay path (default `Some(4s)`).
    pub direct_fallback_timeout: Option<Duration>,
}

impl HermesPortConfig {
    /// Creates a configuration with sensible production defaults and a fresh Ed25519 identity.
    pub fn new(task_id: u32) -> Self {
        Self {
            task_id,
            extra_task_ids: Vec::new(),
            identity: NodeIdentity::generate(),
            peer_addrs: Vec::new(),
            max_time_drift_ms: 5_000,
            channel_capacity: 256,
            handshake_retry_interval: Duration::from_millis(25),
            max_fragment_payload: DEFAULT_MAX_FRAGMENT_PAYLOAD,
            delivery_policy: DeliveryPolicy::default(),
            compress_by_default: false,
            queue_policy: OutboundQueuePolicy::default(),
            fec_config: None,
            telemetry_interval: Some(Duration::from_millis(250)),
            semantic_profile: None,
            alignment_policy: AlignmentPolicy::default(),
            peer_timeout: None,
            heartbeat_interval: None,
            routing_policy: RoutingPolicy::default(),
            skip_misaligned_broadcast: false,
            subscription_sync_interval: Some(Duration::from_secs(2)),
            fragment_pacing: Some(FragmentPacingConfig::default()),
            key_rotation: None,
            abr_config: QueueAwareAbrConfig::default(),
            direct_upgrade_interval: Some(Duration::from_secs(2)),
            direct_fallback_timeout: Some(Duration::from_secs(4)),
        }
    }

    /// Adds an initial remote peer address to dial automatically.
    pub fn with_peer_addr(mut self, peer_addr: impl Into<String>) -> Self {
        self.peer_addrs.push(peer_addr.into());
        self
    }

    /// Adds multiple initial remote peer addresses for multi-agent mesh startup.
    pub fn with_peer_addrs<I, S>(mut self, addrs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.peer_addrs.extend(addrs.into_iter().map(Into::into));
        self
    }

    /// Subscribes to additional semantic task domains at startup.
    pub fn with_extra_tasks<I: IntoIterator<Item = u32>>(mut self, tasks: I) -> Self {
        self.extra_task_ids.extend(tasks);
        self
    }

    /// Sets a custom Ed25519 [`NodeIdentity`].
    pub fn with_identity(mut self, identity: NodeIdentity) -> Self {
        self.identity = identity;
        self
    }

    /// Sets the maximum allowed clock drift in milliseconds.
    pub fn with_max_time_drift_ms(mut self, max_time_drift_ms: u64) -> Self {
        self.max_time_drift_ms = max_time_drift_ms;
        self
    }

    /// Configures the fragment reassembly / partial delivery policy.
    pub fn with_delivery_policy(mut self, policy: DeliveryPolicy) -> Self {
        self.delivery_policy = policy;
        self
    }

    /// Configures the maximum single-packet payload threshold before fragmentation.
    pub fn with_max_fragment_payload(mut self, max_bytes: usize) -> Self {
        self.max_fragment_payload = max_bytes.max(128);
        self
    }

    /// Enables or disables default LZ4 payload compression.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.compress_by_default = enabled;
        self
    }

    /// Configures the outbound scheduling policy (`Fifo` vs. `FreshnessLatestPerTask`).
    pub fn with_queue_policy(mut self, policy: OutboundQueuePolicy) -> Self {
        self.queue_policy = policy;
        self
    }

    /// Enables or disables ISFR Prefix UEP-FEC for fragmented messages.
    pub fn with_fec(mut self, fec: Option<FecConfig>) -> Self {
        self.fec_config = fec;
        self
    }

    /// Sets the encrypted link telemetry probe interval (`None` disables periodic probes).
    pub fn with_telemetry_interval(mut self, interval: Option<Duration>) -> Self {
        self.telemetry_interval = interval;
        self
    }

    /// Configures the node's authenticated semantic knowledge-base / codebook profile.
    pub fn with_semantic_profile(mut self, profile: Option<SemanticProfile>) -> Self {
        self.semantic_profile = profile;
        self
    }

    /// Configures the handshake semantic [`AlignmentPolicy`].
    pub fn with_alignment_policy(mut self, policy: AlignmentPolicy) -> Self {
        self.alignment_policy = policy;
        self
    }

    /// Configures an inactivity timeout after which silent peers are automatically evicted.
    pub fn with_peer_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.peer_timeout = timeout;
        self
    }

    /// Configures the authenticated `PeerHeartbeat` keepalive transmission interval.
    pub fn with_heartbeat_interval(mut self, interval: Option<Duration>) -> Self {
        self.heartbeat_interval = interval;
        self
    }

    /// Configures the broadcast [`RoutingPolicy`] (`BroadcastAll` vs. `SubscriptionAware`).
    pub fn with_routing_policy(mut self, policy: RoutingPolicy) -> Self {
        self.routing_policy = policy;
        self
    }

    /// Enables or disables skipping non-`Aligned` peers during broadcast replication.
    pub fn with_skip_misaligned_broadcast(mut self, skip: bool) -> Self {
        self.skip_misaligned_broadcast = skip;
        self
    }

    /// Configures the periodic `ControlFrame::SubscriptionSync` anti-entropy refresh interval
    /// (`None` disables periodic background refreshes while keeping initial convergence retries).
    pub fn with_subscription_sync_interval(mut self, interval: Option<Duration>) -> Self {
        self.subscription_sync_interval = interval;
        self
    }

    /// Configures cooperative burst pacing for large fragmented tensors (`None` disables pacing
    /// for unthrottled gigabit LAN, Unix IPC, or in-process transport throughput).
    pub fn with_fragment_pacing(mut self, pacing: Option<FragmentPacingConfig>) -> Self {
        self.fragment_pacing = pacing;
        self
    }

    /// Configures optional automatic forward-secret session key rotation (`None` disables
    /// periodic key rotation).
    pub fn with_key_rotation(mut self, policy: Option<KeyRotationPolicy>) -> Self {
        self.key_rotation = policy;
        self
    }

    /// Configures queue- and congestion-aware Semantic ABR thresholds.
    pub fn with_abr_config(mut self, config: QueueAwareAbrConfig) -> Self {
        self.abr_config = config;
        self
    }

    /// Configures automatic NAT hole-punching / relay-to-direct P2P upgrade attempts (`None` disables).
    pub fn with_direct_upgrade_interval(mut self, interval: Option<Duration>) -> Self {
        self.direct_upgrade_interval = interval;
        self
    }

    /// Configures silence threshold before an upgraded direct session falls back to its relay path.
    pub fn with_direct_fallback_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.direct_fallback_timeout = timeout;
        self
    }
}

/// Atomic telemetry counters maintained internally by [`HermesPort`].
#[derive(Debug, Default)]
pub(super) struct HermesPortStats {
    pub(super) packets_sent: AtomicU64,
    pub(super) packets_received: AtomicU64,
    pub(super) packets_dropped_crypto: AtomicU64,
    pub(super) packets_dropped_replay: AtomicU64,
    pub(super) packets_dropped_malformed: AtomicU64,
    pub(super) packets_dropped_alignment: AtomicU64,
    pub(super) handshakes_completed: AtomicU64,
    pub(super) partial_packets_delivered: AtomicU64,
    pub(super) packets_superseded_stale: AtomicU64,
    pub(super) fec_fragments_recovered: AtomicU64,
    pub(super) active_peers: AtomicU64,
    pub(super) data_bytes_sent: AtomicU64,
    pub(super) data_bytes_recv: AtomicU64,
    pub(super) control_bytes_sent: AtomicU64,
    pub(super) control_bytes_recv: AtomicU64,
    pub(super) control_frames_sent: AtomicU64,
    pub(super) control_frames_recv: AtomicU64,
    pub(super) peers_evicted_timeout: AtomicU64,
    pub(super) packets_skipped_routing: AtomicU64,
    pub(super) key_rotations_completed: AtomicU64,
    pub(super) peer_migrations: AtomicU64,
    pub(super) direct_upgrades_completed: AtomicU64,
    pub(super) packets_dropped_expired: AtomicU64,
    pub(super) queue_backlog: AtomicUsize,
}

/// Immutable snapshot of [`HermesPort`] runtime and security telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct HermesPortStatsSnapshot {
    /// Total semantic messages encrypted and transmitted across all peers.
    pub packets_sent: u64,
    /// Total authenticated semantic messages delivered to the upper agent layer.
    pub packets_received: u64,
    /// Inbound datagrams silently dropped due to AEAD authentication, signature, or unknown-peer failures.
    pub packets_dropped_crypto: u64,
    /// Inbound datagrams silently dropped due to sliding-window replay or clock-drift violations.
    pub packets_dropped_replay: u64,
    /// Inbound datagrams silently dropped due to bad magic, version, task filter, or malformed structure.
    pub packets_dropped_malformed: u64,
    /// Authenticated handshakes rejected by the configured [`AlignmentPolicy`].
    pub packets_dropped_alignment: u64,
    /// Total forward-secret peer handshakes completed since startup (including reconnects).
    pub handshakes_completed: u64,
    /// Fragmented `LatentTensor` messages delivered via ISFR prefix-partial delivery.
    pub partial_packets_delivered: u64,
    /// Queued non-critical outbound messages superseded by fresher updates under AoIS scheduling.
    pub packets_superseded_stale: u64,
    /// Missing leading prefix fragments reconstructed zero-RTT via Prefix UEP-FEC.
    pub fec_fragments_recovered: u64,
    /// Number of currently established authenticated peer sessions.
    pub active_peers: u64,
    /// Total encrypted wire bytes transmitted for data payloads, fragments, and FEC parity shards.
    pub data_bytes_sent: u64,
    /// Total authenticated wire bytes received for data payloads, fragments, and FEC parity shards.
    pub data_bytes_recv: u64,
    /// Total wire bytes transmitted for handshakes, `FLAG_TELEMETRY`, and `FLAG_CONTROL_PLANE` frames.
    pub control_bytes_sent: u64,
    /// Total authenticated wire bytes received for handshakes, `FLAG_TELEMETRY`, and `FLAG_CONTROL_PLANE` frames.
    pub control_bytes_recv: u64,
    /// Total encrypted `FLAG_CONTROL_PLANE` frames transmitted.
    pub control_frames_sent: u64,
    /// Total authenticated `FLAG_CONTROL_PLANE` frames received and decoded.
    pub control_frames_recv: u64,
    /// Total peer sessions evicted due to exceeding `peer_timeout`.
    pub peers_evicted_timeout: u64,
    /// Total per-peer broadcast replications skipped by `SubscriptionAware` or `skip_misaligned_broadcast`.
    pub packets_skipped_routing: u64,
    /// Total forward-secret hot re-handshakes / key rotations completed on existing peer sessions.
    pub key_rotations_completed: u64,
    /// Total seamless authenticated peer address migrations (Wi-Fi/5G roaming or NAT rebinding).
    pub peer_migrations: u64,
    /// Total automatic relay-to-direct P2P upgrades completed via encrypted NAT hole-punching.
    pub direct_upgrades_completed: u64,
    /// Outbound messages pruned before encryption because their [`SendOptions::deadline`] expired.
    pub packets_dropped_expired: u64,
}

impl HermesPortStats {
    pub(super) fn snapshot(&self) -> HermesPortStatsSnapshot {
        HermesPortStatsSnapshot {
            packets_sent: self.packets_sent.load(Ordering::Relaxed),
            packets_received: self.packets_received.load(Ordering::Relaxed),
            packets_dropped_crypto: self.packets_dropped_crypto.load(Ordering::Relaxed),
            packets_dropped_replay: self.packets_dropped_replay.load(Ordering::Relaxed),
            packets_dropped_malformed: self.packets_dropped_malformed.load(Ordering::Relaxed),
            packets_dropped_alignment: self.packets_dropped_alignment.load(Ordering::Relaxed),
            handshakes_completed: self.handshakes_completed.load(Ordering::Relaxed),
            partial_packets_delivered: self.partial_packets_delivered.load(Ordering::Relaxed),
            packets_superseded_stale: self.packets_superseded_stale.load(Ordering::Relaxed),
            fec_fragments_recovered: self.fec_fragments_recovered.load(Ordering::Relaxed),
            active_peers: self.active_peers.load(Ordering::Relaxed),
            data_bytes_sent: self.data_bytes_sent.load(Ordering::Relaxed),
            data_bytes_recv: self.data_bytes_recv.load(Ordering::Relaxed),
            control_bytes_sent: self.control_bytes_sent.load(Ordering::Relaxed),
            control_bytes_recv: self.control_bytes_recv.load(Ordering::Relaxed),
            control_frames_sent: self.control_frames_sent.load(Ordering::Relaxed),
            control_frames_recv: self.control_frames_recv.load(Ordering::Relaxed),
            peers_evicted_timeout: self.peers_evicted_timeout.load(Ordering::Relaxed),
            packets_skipped_routing: self.packets_skipped_routing.load(Ordering::Relaxed),
            key_rotations_completed: self.key_rotations_completed.load(Ordering::Relaxed),
            peer_migrations: self.peer_migrations.load(Ordering::Relaxed),
            direct_upgrades_completed: self.direct_upgrades_completed.load(Ordering::Relaxed),
            packets_dropped_expired: self.packets_dropped_expired.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum SendTarget {
    Broadcast,
    Peer([u8; 32]),
}

pub(super) struct OutboundRequest {
    pub(super) target: SendTarget,
    pub(super) task_id: u32,
    pub(super) flags: u8,
    pub(super) priority: u8,
    pub(super) deadline: Option<Instant>,
    pub(super) enqueue_us: u64,
    pub(super) payload: SemanticPayload,
}

pub(super) enum RuntimeCommand {
    Send(OutboundRequest),
    AddPeer(String),
    RemovePeer([u8; 32]),
    SubscribeTask(u32),
    UnsubscribeTask(u32),
    UpdateSemanticProfile(Option<SemanticProfile>),
    SendControl {
        target: SendTarget,
        channel_id: u16,
        payload: Bytes,
    },
    SetFecConfig(Option<FecConfig>),
    SetRoutingPolicy(RoutingPolicy),
}

/// Black-box semantic communication port encapsulating multi-peer handshake, AEAD pipeline,
/// replay defense, compression, fragmentation, control-plane multiplexing, and transport I/O.
pub struct HermesPort {
    sender: HermesSender,
    inbound_rx: mpsc::Receiver<ReceivedPacket>,
    control_rx: Option<mpsc::Receiver<ControlMessage>>,
    driver_handle: JoinHandle<()>,
}

/// Cloneable, lock-free outbound and control handle for a [`HermesPort`].
///
/// Allows concurrent sending, peer management, and readiness/telemetry checks without locking
/// the receiver side.
#[derive(Clone)]
pub struct HermesSender {
    node_id: [u8; 32],
    task_id: u32,
    local_addr: String,
    compress_by_default: bool,
    abr_config: Arc<RwLock<QueueAwareAbrConfig>>,
    cmd_tx: mpsc::Sender<RuntimeCommand>,
    event_tx: broadcast::Sender<PeerEvent>,
    ready_count_rx: watch::Receiver<usize>,
    peer_list: Arc<RwLock<Vec<PeerViewSlot>>>,
    link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
    stats: Arc<HermesPortStats>,
}

impl HermesSender {
    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.node_id
    }

    /// Returns the primary semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.task_id
    }

    /// Returns the local bound transport address string.
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Connects/adds a remote peer address and initiates a forward-secret authenticated handshake.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.add_peer(peer_addr).await
    }

    /// Adds a remote peer address to this port's mesh and initiates a forward-secret handshake.
    pub async fn add_peer(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::AddPeer(peer_addr.into()))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Removes an authenticated peer session by its 32-byte Ed25519 `node_id`.
    pub async fn remove_peer(&self, peer_node_id: [u8; 32]) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::RemovePeer(peer_node_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Subscribes this port to accept packets on an additional semantic `task_id`.
    pub async fn subscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::SubscribeTask(task_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Unsubscribes this port from `task_id`.
    pub async fn unsubscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::UnsubscribeTask(task_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Updates this node's [`SemanticProfile`] (e.g., after online MetaCom codebook evolution)
    /// and initiates an authenticated forward-secret re-handshake with all active/pending peers.
    pub async fn update_semantic_profile(
        &self,
        profile: Option<SemanticProfile>,
    ) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::UpdateSemanticProfile(profile))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Sends an AEAD-encrypted opaque control-plane frame (`FLAG_CONTROL_PLANE`) to a specific
    /// authenticated peer (`peer_node_id`) over the high-priority control lane.
    pub async fn send_control_frame(
        &self,
        peer_node_id: [u8; 32],
        channel_id: u16,
        payload: Bytes,
    ) -> HermesResult<()> {
        if payload.len() > MAX_OPAQUE_CONTROL_PAYLOAD {
            return Err(HermesError::MalformedPacket(format!(
                "OpaqueControl payload {} bytes exceeds cap {MAX_OPAQUE_CONTROL_PAYLOAD}",
                payload.len()
            )));
        }
        self.cmd_tx
            .send(RuntimeCommand::SendControl {
                target: SendTarget::Peer(peer_node_id),
                channel_id,
                payload,
            })
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Broadcasts an AEAD-encrypted opaque control-plane frame (`FLAG_CONTROL_PLANE`) to all
    /// currently authenticated peers over the high-priority control lane.
    pub async fn broadcast_control_frame(&self, channel_id: u16, payload: Bytes) -> HermesResult<()> {
        if payload.len() > MAX_OPAQUE_CONTROL_PAYLOAD {
            return Err(HermesError::MalformedPacket(format!(
                "OpaqueControl payload {} bytes exceeds cap {MAX_OPAQUE_CONTROL_PAYLOAD}",
                payload.len()
            )));
        }
        self.cmd_tx
            .send(RuntimeCommand::SendControl {
                target: SendTarget::Broadcast,
                channel_id,
                payload,
            })
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Dynamically updates the Prefix UEP-FEC configuration at runtime (`None` disables FEC).
    pub async fn set_fec_config(&self, config: Option<FecConfig>) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::SetFecConfig(config))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Dynamically updates the broadcast [`RoutingPolicy`] at runtime.
    pub async fn set_routing_policy(&self, policy: RoutingPolicy) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::SetRoutingPolicy(policy))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Lock-free atomic snapshot of the current pre-encryption outbound scheduler backlog.
    pub fn queue_backlog(&self) -> usize {
        self.stats.queue_backlog.load(Ordering::Relaxed)
    }

    /// Returns a snapshot of currently established authenticated peers (including live `last_seen_ms`
    /// and synchronized `subscribed_tasks`).
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.peer_list
            .read()
            .map(|guard| guard.iter().map(PeerViewSlot::to_peer_info).collect())
            .unwrap_or_default()
    }

    /// Subscribes to asynchronous [`PeerEvent`] lifecycle notifications (connect, re-handshake,
    /// profile update, subscription change, timeout eviction, removal).
    ///
    /// Multiple independent subscribers are supported; if no subscribers exist, event emission
    /// incurs zero allocation overhead.
    pub fn subscribe_events(&self) -> broadcast::Receiver<PeerEvent> {
        self.event_tx.subscribe()
    }

    /// Returns `true` if at least one forward-secret authenticated peer session is established.
    pub fn is_ready(&self) -> bool {
        *self.ready_count_rx.borrow() > 0
    }

    /// Waits up to `timeout` until at least one peer session reaches `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        self.wait_peers(1, timeout).await
    }

    /// Waits up to `timeout` until at least `min_peers` authenticated sessions are established.
    pub async fn wait_peers(&self, min_peers: usize, timeout: Duration) -> HermesResult<()> {
        let mut rx = self.ready_count_rx.clone();
        if *rx.borrow() >= min_peers {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while *rx.borrow() < min_peers {
                if rx.changed().await.is_err() {
                    return Err(HermesError::ChannelClosed);
                }
            }
            Ok(())
        })
        .await
        .map_err(|_| HermesError::Timeout)?
    }

    /// Returns a snapshot of runtime packet and security interception counters.
    pub fn stats(&self) -> HermesPortStatsSnapshot {
        self.stats.snapshot()
    }

    /// Renders live port counters, queue backlog, and per-peer telemetry in zero-dependency
    /// Prometheus / OpenMetrics 1.0 text exposition format.
    pub fn render_openmetrics(&self) -> String {
        let stats = self.stats();
        let backlog = self.queue_backlog();
        let peers = self.peers();
        let advices = self.link_advice();
        crate::observability::render_port_openmetrics(&stats, backlog, &peers, &advices)
    }

    /// Returns real-time per-peer network telemetry snapshots (EWMA RTT, jitter, loss rate, backlog).
    pub fn link_metrics(&self) -> Vec<LinkMetrics> {
        self.link_metrics
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Returns the currently active [`QueueAwareAbrConfig`] thresholds and weights.
    pub fn abr_config(&self) -> QueueAwareAbrConfig {
        self.abr_config
            .read()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Hot-updates the [`QueueAwareAbrConfig`] used by [`Self::link_advice`] and
    /// [`Self::multicast_link_advice`] without restarting the port.
    pub fn set_abr_config(&self, config: QueueAwareAbrConfig) {
        if let Ok(mut g) = self.abr_config.write() {
            *g = config;
        }
    }

    /// Computes actionable queue- and congestion-aware Semantic ABR advice for each connected peer.
    pub fn link_advice(&self) -> Vec<LinkAdvice> {
        let cfg = self.abr_config();
        self.link_metrics()
            .into_iter()
            .map(|m| compute_link_advice_with_config(m, cfg))
            .collect()
    }

    /// Computes a single **RQ-NAC** coverage-quantile multicast [`LinkAdvice`] across all
    /// connected peers (`coverage_quantile` in `(0.0, 1.0]`, e.g. `0.90`).
    pub fn multicast_link_advice(&self, coverage_quantile: f32) -> Option<LinkAdvice> {
        let metrics = self.link_metrics();
        compute_multicast_link_advice(&metrics, coverage_quantile, self.abr_config())
    }

    /// Broadcasts a continuous latent tensor to all connected peers using default send options.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        self.send_latent_with_options(
            shape,
            dtype,
            tensor_data,
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    /// Broadcasts a continuous latent tensor to all connected peers with explicit [`SendOptions`].
    pub async fn send_latent_with_options(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::LatentTensor {
                dims: shape,
                dtype,
                raw_bytes: tensor_data,
            },
            options,
        )
        .await
    }

    /// Unicasts a continuous latent tensor to a specific authenticated peer (`peer_node_id`).
    pub async fn send_latent_to(
        &self,
        peer_node_id: [u8; 32],
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.enqueue(
            SendTarget::Peer(peer_node_id),
            SemanticPayload::LatentTensor {
                dims: shape,
                dtype,
                raw_bytes: tensor_data,
            },
            options,
        )
        .await
    }

    /// Broadcasts a discrete semantic token sequence to all connected peers.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.send_tokens_with_options(
            tokens,
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    /// Broadcasts a discrete token sequence with explicit [`SendOptions`].
    pub async fn send_tokens_with_options(
        &self,
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::DiscreteTokens(tokens),
            options,
        )
        .await
    }

    /// Unicasts a discrete token sequence to a specific authenticated peer (`peer_node_id`).
    pub async fn send_tokens_to(
        &self,
        peer_node_id: [u8; 32],
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Peer(peer_node_id),
            SemanticPayload::DiscreteTokens(tokens),
            options,
        )
        .await
    }

    /// Broadcasts raw binary payload bytes to all connected peers.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.send_raw_with_options(
            raw,
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    /// Broadcasts raw binary payload bytes with explicit [`SendOptions`].
    pub async fn send_raw_with_options(&self, raw: Bytes, options: SendOptions) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::RawBytes(raw),
            options,
        )
        .await
    }

    /// Unicasts raw binary payload bytes to a specific authenticated peer (`peer_node_id`).
    pub async fn send_raw_to(
        &self,
        peer_node_id: [u8; 32],
        raw: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Peer(peer_node_id),
            SemanticPayload::RawBytes(raw),
            options,
        )
        .await
    }

    async fn enqueue(
        &self,
        target: SendTarget,
        payload: SemanticPayload,
        options: SendOptions,
    ) -> HermesResult<()> {
        let mut flags = 0u8;
        if options.compress {
            flags |= FLAG_COMPRESSED;
        }
        if options.critical {
            flags |= FLAG_CRITICAL_CONTROL;
        }
        let req = OutboundRequest {
            target,
            task_id: options.task_id.unwrap_or(self.task_id),
            flags,
            priority: options.priority,
            deadline: options.deadline,
            enqueue_us: monotonic_now_us(),
            payload,
        };
        self.cmd_tx
            .send(RuntimeCommand::Send(req))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }
}

impl Drop for HermesPort {
    fn drop(&mut self) {
        self.driver_handle.abort();
    }
}

impl HermesPort {
    /// Convenience constructor binding an asynchronous [`UdpTransport`] on `listen_addr`
    /// and starting the background security & I/O runtime immediately.
    pub async fn bind_udp(
        listen_addr: &str,
        task_id: u32,
        peer_addr: Option<String>,
    ) -> HermesResult<Self> {
        let transport = UdpTransport::bind(listen_addr).await?;
        let mut config = HermesPortConfig::new(task_id);
        if let Some(peer) = peer_addr {
            config = config.with_peer_addr(peer);
        }
        Self::spawn(transport, config)
    }

    /// Convenience constructor binding an asynchronous [`UdpTransport`] with custom OS socket
    /// receive/send buffer sizes (`SO_RCVBUF` / `SO_SNDBUF`) and an explicit [`HermesPortConfig`].
    pub async fn bind_udp_with_buffers(
        listen_addr: &str,
        recv_buf_bytes: Option<usize>,
        send_buf_bytes: Option<usize>,
        config: HermesPortConfig,
    ) -> HermesResult<Self> {
        let transport =
            UdpTransport::bind_with_buffers(listen_addr, recv_buf_bytes, send_buf_bytes).await?;
        Self::spawn(transport, config)
    }

    /// Convenience constructor binding an asynchronous [`UdpTransport`] with pluggable
    /// [`PortPolicies`] (`FecPolicy`, `PacingPolicy`, `RecoveryPolicy`, `SendStageHook`).
    pub async fn bind_udp_with_policies(
        listen_addr: &str,
        config: HermesPortConfig,
        policies: PortPolicies,
    ) -> HermesResult<Self> {
        let transport = UdpTransport::bind(listen_addr).await?;
        Self::spawn_with_policies(transport, config, policies)
    }

    /// Convenience constructor binding a low-latency co-located Unix Domain Datagram socket
    /// (`AF_UNIX` `SOCK_DGRAM`) with fragment pacing disabled by default for maximum local IPC
    /// throughput.
    #[cfg(unix)]
    pub fn bind_unix(
        listen_path: impl AsRef<std::path::Path>,
        task_id: u32,
        peer_path: Option<String>,
    ) -> HermesResult<Self> {
        let transport = UnixDatagramTransport::bind(listen_path)?;
        let mut config = HermesPortConfig::new(task_id).with_fragment_pacing(None);
        if let Some(peer) = peer_path {
            config = config.with_peer_addr(peer);
        }
        Self::spawn(transport, config)
    }

    /// Convenience constructor binding a co-located multi-process Shared-Memory Lock-Free Ring
    /// (`ShmTransport`, default `8 MiB` ring) configured for unthrottled single-frame delivery up
    /// to `1 MiB` without UDP fragmentation.
    #[cfg(unix)]
    pub fn bind_shm(
        listen_path: impl AsRef<std::path::Path>,
        task_id: u32,
        peer_path: Option<String>,
    ) -> HermesResult<Self> {
        let mut config = HermesPortConfig::new(task_id)
            .with_fragment_pacing(None)
            .with_max_fragment_payload(1024 * 1024);
        if let Some(peer) = peer_path {
            config = config.with_peer_addr(peer);
        }
        Self::bind_shm_with_config(
            listen_path,
            hermes_net_transport::DEFAULT_SHM_RING_CAPACITY,
            config,
        )
    }

    /// Full-control constructor binding a [`ShmTransport`] with explicit ring capacity and custom
    /// [`HermesPortConfig`] (e.g., persistent identity, semantic profile, alignment policy, or ABR).
    #[cfg(unix)]
    pub fn bind_shm_with_config(
        listen_path: impl AsRef<std::path::Path>,
        ring_capacity_bytes: usize,
        config: HermesPortConfig,
    ) -> HermesResult<Self> {
        let transport = ShmTransport::bind_with_capacity(listen_path, ring_capacity_bytes, true)?;
        Self::spawn(transport, config)
    }

    /// Convenience constructor binding a zero-knowledge Ed25519-authenticated NAT-traversing
    /// [`RelayTransport`] registered against `relay_addr` using `config.identity`.
    pub async fn bind_relay(
        local_udp_addr: &str,
        relay_addr: impl Into<String>,
        config: HermesPortConfig,
    ) -> HermesResult<Self> {
        Self::bind_relay_with_config(
            local_udp_addr,
            relay_addr,
            RelayTransportConfig::default(),
            config,
        )
        .await
    }

    /// Full-control constructor binding a [`RelayTransport`] with explicit [`RelayTransportConfig`]
    /// and [`HermesPortConfig`].
    pub async fn bind_relay_with_config(
        local_udp_addr: &str,
        relay_addr: impl Into<String>,
        relay_config: RelayTransportConfig,
        config: HermesPortConfig,
    ) -> HermesResult<Self> {
        let mut secret = config.identity.to_secret_bytes();
        let transport = RelayTransport::bind(local_udp_addr, relay_addr, secret, relay_config).await;
        secret.fill(0);
        Self::spawn(transport?, config)
    }

    /// Spawns a [`HermesPort`] over any hot-pluggable [`Transport`] driver with default policies.
    pub fn spawn<T: Transport>(transport: T, config: HermesPortConfig) -> HermesResult<Self> {
        Self::spawn_with_policies(transport, config, PortPolicies::default())
    }

    /// Spawns a [`HermesPort`] over any hot-pluggable [`Transport`] driver with custom pluggable
    /// [`PortPolicies`] (`FecPolicy`, `PacingPolicy`, `RecoveryPolicy`, `SendStageHook`).
    pub fn spawn_with_policies<T: Transport>(
        transport: T,
        config: HermesPortConfig,
        policies: PortPolicies,
    ) -> HermesResult<Self> {
        let local_addr = transport.local_addr()?;
        let node_id = config.identity.node_id();
        let task_id = config.task_id;
        let compress_by_default = config.compress_by_default;
        let abr_config = config.abr_config;
        let capacity = config.channel_capacity.max(16);

        let (cmd_tx, cmd_rx) = mpsc::channel(capacity);
        let (inbound_tx, inbound_rx) = mpsc::channel(capacity);
        let (control_tx, control_rx) = mpsc::channel(capacity);
        let (event_tx, _) = broadcast::channel(capacity.max(64));
        let (ready_count_tx, ready_count_rx) = watch::channel(0usize);
        let peer_list = Arc::new(RwLock::new(Vec::new()));
        let link_metrics = Arc::new(RwLock::new(Vec::new()));
        let stats = Arc::new(HermesPortStats::default());

        let driver = PortDriver::new(
            transport,
            local_addr.clone(),
            config,
            policies,
            cmd_rx,
            inbound_tx,
            control_tx,
            event_tx.clone(),
            ready_count_tx,
            Arc::clone(&peer_list),
            Arc::clone(&link_metrics),
            Arc::clone(&stats),
        );
        let driver_handle = tokio::spawn(driver.run());

        let sender = HermesSender {
            node_id,
            task_id,
            local_addr,
            compress_by_default,
            abr_config: Arc::new(RwLock::new(abr_config)),
            cmd_tx,
            event_tx,
            ready_count_rx,
            peer_list,
            link_metrics,
            stats,
        };

        Ok(Self {
            sender,
            inbound_rx,
            control_rx: Some(control_rx),
            driver_handle,
        })
    }

    /// Creates a cloneable [`HermesSender`] handle sharing this port's outbound channel and state.
    pub fn sender(&self) -> HermesSender {
        self.sender.clone()
    }

    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.sender.node_id()
    }

    /// Returns the primary semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.sender.task_id()
    }

    /// Returns the local bound transport address string (e.g. `"127.0.0.1:8001"`).
    pub fn local_addr(&self) -> &str {
        self.sender.local_addr()
    }

    /// Connects or adds a peer address, initiating a forward-secret authenticated handshake.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.sender.connect(peer_addr).await
    }

    /// Adds a peer address to this port's multi-peer session mesh.
    pub async fn add_peer(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.sender.add_peer(peer_addr).await
    }

    /// Removes an authenticated peer session by its `node_id`.
    pub async fn remove_peer(&self, peer_node_id: [u8; 32]) -> HermesResult<()> {
        self.sender.remove_peer(peer_node_id).await
    }

    /// Subscribes to an additional semantic `task_id`.
    pub async fn subscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.sender.subscribe_task(task_id).await
    }

    /// Unsubscribes from `task_id`.
    pub async fn unsubscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.sender.unsubscribe_task(task_id).await
    }

    /// Updates this node's [`SemanticProfile`] and initiates authenticated hot re-handshakes
    /// with all active and pending peers.
    pub async fn update_semantic_profile(
        &self,
        profile: Option<SemanticProfile>,
    ) -> HermesResult<()> {
        self.sender.update_semantic_profile(profile).await
    }

    /// Sends an AEAD-encrypted opaque control-plane frame to a specific peer.
    pub async fn send_control_frame(
        &self,
        peer_node_id: [u8; 32],
        channel_id: u16,
        payload: Bytes,
    ) -> HermesResult<()> {
        self.sender
            .send_control_frame(peer_node_id, channel_id, payload)
            .await
    }

    /// Broadcasts an AEAD-encrypted opaque control-plane frame to all connected peers.
    pub async fn broadcast_control_frame(&self, channel_id: u16, payload: Bytes) -> HermesResult<()> {
        self.sender
            .broadcast_control_frame(channel_id, payload)
            .await
    }

    /// Dynamically updates Prefix UEP-FEC configuration at runtime (`None` disables FEC).
    pub async fn set_fec_config(&self, config: Option<FecConfig>) -> HermesResult<()> {
        self.sender.set_fec_config(config).await
    }

    /// Dynamically switches broadcast [`RoutingPolicy`] at runtime.
    pub async fn set_routing_policy(&self, policy: RoutingPolicy) -> HermesResult<()> {
        self.sender.set_routing_policy(policy).await
    }

    /// Returns a lock-free snapshot of the current pre-encryption outbound scheduler backlog.
    pub fn queue_backlog(&self) -> usize {
        self.sender.queue_backlog()
    }

    /// Renders live port counters, queue backlog, and per-peer telemetry in zero-dependency
    /// Prometheus / OpenMetrics 1.0 text exposition format.
    pub fn render_openmetrics(&self) -> String {
        self.sender.render_openmetrics()
    }

    /// Returns currently established authenticated peers.
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.sender.peers()
    }

    /// Subscribes to asynchronous [`PeerEvent`] lifecycle notifications.
    pub fn subscribe_events(&self) -> broadcast::Receiver<PeerEvent> {
        self.sender.subscribe_events()
    }

    /// Returns `true` if at least one authenticated session is established.
    pub fn is_ready(&self) -> bool {
        self.sender.is_ready()
    }

    /// Waits up to `timeout` until at least one peer session reaches `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        self.sender.wait_ready(timeout).await
    }

    /// Waits up to `timeout` until at least `min_peers` authenticated sessions are established.
    pub async fn wait_peers(&self, min_peers: usize, timeout: Duration) -> HermesResult<()> {
        self.sender.wait_peers(min_peers, timeout).await
    }

    /// Returns a snapshot of runtime packet and security interception counters.
    pub fn stats(&self) -> HermesPortStatsSnapshot {
        self.sender.stats()
    }

    /// Returns real-time per-peer network telemetry snapshots (EWMA RTT, jitter, loss rate, backlog).
    pub fn link_metrics(&self) -> Vec<LinkMetrics> {
        self.sender.link_metrics()
    }

    /// Returns the currently active [`QueueAwareAbrConfig`] thresholds and weights.
    pub fn abr_config(&self) -> QueueAwareAbrConfig {
        self.sender.abr_config()
    }

    /// Hot-updates the [`QueueAwareAbrConfig`] used by [`Self::link_advice`] and
    /// [`Self::multicast_link_advice`] without restarting the port.
    pub fn set_abr_config(&self, config: QueueAwareAbrConfig) {
        self.sender.set_abr_config(config);
    }

    /// Computes actionable queue- and congestion-aware Semantic ABR advice for each connected peer.
    pub fn link_advice(&self) -> Vec<LinkAdvice> {
        self.sender.link_advice()
    }

    /// Computes a single **RQ-NAC** coverage-quantile multicast [`LinkAdvice`] across all
    /// connected peers (`coverage_quantile` in `(0.0, 1.0]`, e.g. `0.90`).
    pub fn multicast_link_advice(&self, coverage_quantile: f32) -> Option<LinkAdvice> {
        self.sender.multicast_link_advice(coverage_quantile)
    }

    /// Enqueues a continuous latent tensor for AEAD-encrypted transmission to connected peers.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        self.sender.send_latent(shape, dtype, tensor_data).await
    }

    /// Enqueues a continuous latent tensor with explicit [`SendOptions`].
    pub async fn send_latent_with_options(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_latent_with_options(shape, dtype, tensor_data, options)
            .await
    }

    /// Unicasts a continuous latent tensor to a specific authenticated peer (`peer_node_id`).
    pub async fn send_latent_to(
        &self,
        peer_node_id: [u8; 32],
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_latent_to(peer_node_id, shape, dtype, tensor_data, options)
            .await
    }

    /// Enqueues a discrete semantic token sequence for AEAD-encrypted transmission.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.sender.send_tokens(tokens).await
    }

    /// Enqueues a discrete semantic token sequence with explicit [`SendOptions`].
    pub async fn send_tokens_with_options(
        &self,
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender.send_tokens_with_options(tokens, options).await
    }

    /// Unicasts a discrete semantic token sequence to a specific authenticated peer.
    pub async fn send_tokens_to(
        &self,
        peer_node_id: [u8; 32],
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_tokens_to(peer_node_id, tokens, options)
            .await
    }

    /// Enqueues raw binary payload bytes for AEAD-encrypted transmission.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.sender.send_raw(raw).await
    }

    /// Enqueues raw binary payload bytes with explicit [`SendOptions`].
    pub async fn send_raw_with_options(&self, raw: Bytes, options: SendOptions) -> HermesResult<()> {
        self.sender.send_raw_with_options(raw, options).await
    }

    /// Unicasts raw binary payload bytes to a specific authenticated peer.
    pub async fn send_raw_to(
        &self,
        peer_node_id: [u8; 32],
        raw: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender.send_raw_to(peer_node_id, raw, options).await
    }

    /// Receives the next authenticated and decrypted [`SemanticPacket`].
    pub async fn recv(&mut self) -> Option<SemanticPacket> {
        self.inbound_rx.recv().await.map(|r| r.packet)
    }

    /// Receives the next authenticated and decrypted [`SemanticPacket`] within `timeout`.
    pub async fn recv_timeout(&mut self, timeout: Duration) -> HermesResult<SemanticPacket> {
        self.recv_with_meta_timeout(timeout).await.map(|r| r.packet)
    }

    /// Receives the next authenticated [`SemanticPacket`] together with receiver-side erasure,
    /// prefix-boundary, and FEC recovery [`DeliveryMeta`].
    pub async fn recv_with_meta(&mut self) -> Option<ReceivedPacket> {
        self.inbound_rx.recv().await
    }

    /// Receives the next authenticated [`ReceivedPacket`] (packet + [`DeliveryMeta`]) within
    /// `timeout`.
    pub async fn recv_with_meta_timeout(
        &mut self,
        timeout: Duration,
    ) -> HermesResult<ReceivedPacket> {
        match tokio::time::timeout(timeout, self.inbound_rx.recv()).await {
            Ok(Some(received)) => Ok(received),
            Ok(None) => Err(HermesError::ChannelClosed),
            Err(_) => Err(HermesError::Timeout),
        }
    }

    /// Receives the next authenticated opaque [`ControlMessage`] (`FLAG_CONTROL_PLANE`).
    ///
    /// Returns `None` if the port closed or [`Self::take_control_rx`] was previously called.
    pub async fn recv_control(&mut self) -> Option<ControlMessage> {
        match &mut self.control_rx {
            Some(rx) => rx.recv().await,
            None => None,
        }
    }

    /// Receives the next authenticated opaque [`ControlMessage`] within `timeout`.
    pub async fn recv_control_timeout(
        &mut self,
        timeout: Duration,
    ) -> HermesResult<ControlMessage> {
        let Some(rx) = self.control_rx.as_mut() else {
            return Err(HermesError::ChannelClosed);
        };
        match tokio::time::timeout(timeout, rx.recv()).await {
            Ok(Some(msg)) => Ok(msg),
            Ok(None) => Err(HermesError::ChannelClosed),
            Err(_) => Err(HermesError::Timeout),
        }
    }

    /// Non-blocking poll for the next authenticated opaque [`ControlMessage`].
    pub fn try_recv_control(&mut self) -> Result<ControlMessage, mpsc::error::TryRecvError> {
        match self.control_rx.as_mut() {
            Some(rx) => rx.try_recv(),
            None => Err(mpsc::error::TryRecvError::Disconnected),
        }
    }

    /// Transfers ownership of the bounded opaque control-message receiver out of [`HermesPort`],
    /// allowing an independent controller task to consume [`ControlMessage`]s concurrently with
    /// data-plane [`Self::recv`] loops.
    pub fn take_control_rx(&mut self) -> Option<mpsc::Receiver<ControlMessage>> {
        self.control_rx.take()
    }
}
