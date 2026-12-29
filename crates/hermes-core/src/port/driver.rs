//! Internal full-duplex asynchronous event-loop driver (`PortDriver`) backing [`super::HermesPort`].
//!
//! Concurrency & transmission control architecture:
//! - `PortDriver` owns all mutable per-peer cryptographic state (`PeerSession`, `ReplayFilter`,
//!   `send_seq`, `ReassemblyBuffer`, `PeerTelemetryTracker`) in a single lock-free Actor task.
//! - Pre-encryption outbound scheduling is delegated to [`super::scheduler::OutboundScheduler`],
//!   so stale updates under `FreshnessLatestPerTask` are overwritten **before** `send_seq`
//!   allocation and AEAD sealing.
//! - Outbound physical `Transport::send_packet` I/O runs concurrently in a dedicated writer task
//!   connected via a high-priority control lane (handshakes & encrypted telemetry) and a bounded
//!   `WireBatch` data lane, preserving compile-time [`GuardedPacket<Encrypted>`] typestate.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::ChaCha20Poly1305;
use hermes_net_guard::{
    cipher_from_key, AlignmentStatus, GuardError, GuardedPacket, HandshakeSession, NodeIdentity,
    ReplayFilter, SealedWireFrame, SemanticProfile, SignedHandshakeMessage, HANDSHAKE_EXT_MSG_LEN,
    HANDSHAKE_MSG_LEN,
};
use hermes_net_transport::Transport;
use tokio::sync::{broadcast, mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{debug, trace, warn};

use crate::aois::OutboundQueuePolicy;
use crate::control::{ControlFrame, ControlMessage, MAX_SUBSCRIBED_TASKS};
use crate::error::HermesResult;
use crate::fec::generate_prefix_fec_shards;
use crate::fragment::{
    split_payload_into_fragments, DeliveryPolicy, ReassembledPacket, ReassemblyBuffer,
};
use crate::observability::{
    monotonic_now_us, RecvStageTimestamps, SendStageHook, SendStageRecord,
};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, FLAG_COMPRESSED, FLAG_CONTROL_PLANE,
    FLAG_CRITICAL_CONTROL, FLAG_FEC_PARITY, FLAG_FRAGMENTED, FLAG_HANDSHAKE, FLAG_TELEMETRY,
    PACKET_HEADER_SIZE,
};
use crate::policy::{
    BurstPacingPolicy, FecDecisionContext, PacingContext, PacingPolicy, PortPolicies,
};
use crate::port::scheduler::OutboundScheduler;
use crate::port::{
    DeliveryMeta, FragmentPacingConfig, HermesPortConfig, HermesPortStats, OutboundRequest,
    PeerEvent, PeerViewSlot, ReceivedPacket, RoutingPolicy, RuntimeCommand, SendTarget,
};
use crate::telemetry::{LinkMetrics, PeerTelemetryTracker, TelemetryFrame};
use crate::HermesError;

/// Exact wire size of a legacy v1 handshake frame (`56B header + 105B signed key share`).
const HANDSHAKE_WIRE_LEN: usize = PACKET_HEADER_SIZE + HANDSHAKE_MSG_LEN;
/// Exact wire size of an extended v2 handshake frame (`56B header + 147B signed key share + profile`).
const HANDSHAKE_EXT_WIRE_LEN: usize = PACKET_HEADER_SIZE + HANDSHAKE_EXT_MSG_LEN;
/// Number of staggered fast-convergence `SubscriptionSync` retries after handshake or subscription change.
const SUBSCRIPTION_SYNC_BURST_RETRIES: u8 = 2;
/// Interval between staggered fast-convergence `SubscriptionSync` retries (spans typical WLAN/GSM bursts).
const SUBSCRIPTION_SYNC_RETRY_INTERVAL: Duration = Duration::from_millis(150);
/// Upper cap for exponential backoff between unanswered `FLAG_HANDSHAKE` dial retries.
const HANDSHAKE_RETRY_MAX_INTERVAL: Duration = Duration::from_millis(500);
/// Hitless key-rotation receive grace window (WireGuard-style): allows in-flight packets encrypted
/// under the immediately preceding epoch(s) to decrypt cleanly while outbound traffic switches to
/// the new forward-secret key immediately. Expired entries are actively dropped to preserve PFS.
const KEY_ROTATION_GRACE_WINDOW: Duration = Duration::from_secs(5);
/// Maximum number of preceding receive epochs retained during simultaneous crossing re-handshakes.
const MAX_PREVIOUS_RECV_EPOCHS: usize = 2;
/// Maximum simultaneous unanswered outbound dials retained in `pending_dials` (anti-OOM bound).
const MAX_PENDING_DIALS: usize = 1024;

struct TaskAbortGuard(JoinHandle<()>);

impl Drop for TaskAbortGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

enum WireFrame {
    EncryptedData {
        peer_addr: String,
        packet: SealedWireFrame,
        count_message: bool,
        is_control: bool,
        count_control_frame: bool,
    },
    SignedHandshake {
        peer_addr: String,
        frame: Bytes,
    },
}

enum WireBatch {
    Single(WireFrame),
    Many(Vec<WireFrame>),
    /// Outbound data frames accompanied by optional deadline context (for custom [`PacingPolicy`])
    /// and per-peer [`SendStageRecord`] metadata (for [`SendStageHook`]).
    Tracked {
        frames: Vec<WireFrame>,
        deadline: Option<Instant>,
        /// `(frame_count, partial_record)` slices aligned in exact order with `frames`.
        stage_records: Vec<(usize, SendStageRecord)>,
    },
}

struct PreviousRecvEpoch {
    recv_cipher: ChaCha20Poly1305,
    replay_filter: ReplayFilter,
    expires_at: Instant,
}

struct PeerSession {
    peer_addr: String,
    peer_node_id: [u8; 32],
    peer_ephemeral_pubkey: [u8; 32],
    peer_handshake_timestamp_ms: u64,
    established_at_ms: u64,
    established_instant: Instant,
    last_seen_ms: Arc<AtomicU64>,
    last_reply_sent_at: Instant,
    semantic_profile: Option<SemanticProfile>,
    alignment: AlignmentStatus,
    /// Synchronized semantic task subscriptions advertised by this peer (`None` = legacy peer).
    subscribed_tasks: Option<HashSet<u32>>,
    /// Task domain ID used when this peer session originally handshook (reused on hot re-handshake).
    handshake_task_id: u32,
    /// Remaining fast-convergence `SubscriptionSync` retries to survive initial UDP burst loss.
    pending_sub_sync_retries: u8,
    /// Optional `"relay://<64-hex>"` fallback address retained after upgrading to direct P2P.
    relay_fallback_addr: Option<String>,
    /// Direct-routable `"IP:port"` candidates advertised by this peer via `EndpointOffer`.
    direct_candidates: Vec<String>,
    /// Timestamp when we last sent an `EndpointOffer` to this peer (prevents offer ping-pong).
    last_offer_sent_at: Option<Instant>,
    cached_reply_handshake: Bytes,
    send_cipher: ChaCha20Poly1305,
    recv_cipher: ChaCha20Poly1305,
    /// Short-lived receive-only fallback epochs kept during hitless PFS rotation / codebook updates.
    previous_recvs: Vec<PreviousRecvEpoch>,
    send_seq: u64,
    replay_filter: ReplayFilter,
    reassembler: ReassemblyBuffer,
    telemetry: PeerTelemetryTracker,
}

impl PeerSession {
    /// Allocates the next monotonic AEAD nonce sequence number, refusing wrap-around.
    #[inline]
    fn next_send_seq(&mut self) -> Option<u64> {
        let current = self.send_seq;
        self.send_seq = current.checked_add(1)?;
        Some(current)
    }

    /// Encrypts a [`TelemetryFrame`] under this peer's forward-secret AEAD session key.
    fn seal_telemetry_frame(
        &mut self,
        my_node_id: [u8; 32],
        task_id: u32,
        now: u64,
        frame: &TelemetryFrame,
    ) -> Option<WireFrame> {
        let seq = self.next_send_seq()?;
        let hdr = PacketHeader::new(FLAG_TELEMETRY, task_id, seq, now, my_node_id);
        let body = frame.encode();
        let packet =
            GuardedPacket::seal_aad_to_wire(&hdr.to_bytes(), &body, &self.send_cipher, seq).ok()?;
        Some(WireFrame::EncryptedData {
            peer_addr: self.peer_addr.clone(),
            packet,
            count_message: false,
            is_control: true,
            count_control_frame: false,
        })
    }

    /// Encrypts an encoded [`ControlFrame`] body under `FLAG_CONTROL_PLANE`.
    fn seal_control_plane_body(
        &mut self,
        my_node_id: [u8; 32],
        task_id: u32,
        now: u64,
        encoded_body: Bytes,
    ) -> Option<WireFrame> {
        let dest = self.peer_addr.clone();
        self.seal_control_plane_to_addr(dest, my_node_id, task_id, now, encoded_body)
    }

    /// Encrypts an encoded [`ControlFrame`] body targeted at an explicit transport address
    /// (used to fire direct UDP hole-punching probes while `self.peer_addr` is still relayed).
    fn seal_control_plane_to_addr(
        &mut self,
        dest_addr: String,
        my_node_id: [u8; 32],
        task_id: u32,
        now: u64,
        encoded_body: Bytes,
    ) -> Option<WireFrame> {
        let seq = self.next_send_seq()?;
        let hdr = PacketHeader::new(FLAG_CONTROL_PLANE, task_id, seq, now, my_node_id);
        let packet =
            GuardedPacket::seal_aad_to_wire(&hdr.to_bytes(), &encoded_body, &self.send_cipher, seq)
                .ok()?;
        Some(WireFrame::EncryptedData {
            peer_addr: dest_addr,
            packet,
            count_message: false,
            is_control: true,
            count_control_frame: true,
        })
    }

    fn sorted_subscribed_tasks(&self) -> Vec<u32> {
        let mut list: Vec<u32> = self
            .subscribed_tasks
            .as_ref()
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        list.sort_unstable();
        list
    }
}

struct PendingHandshake {
    session: HandshakeSession,
    task_id: u32,
    is_initiator_hint: bool,
    signed_at_ms: u64,
    cached_frame: Bytes,
    created_at: Instant,
    next_retry_at: Instant,
    current_backoff: Duration,
}

impl PendingHandshake {
    fn build_wire_frame(
        session: &HandshakeSession,
        identity: &NodeIdentity,
        task_id: u32,
        now: u64,
        is_initiator_hint: bool,
        semantic_profile: Option<SemanticProfile>,
    ) -> Bytes {
        let signed = session.create_signed_message_with_profile(
            identity,
            now,
            is_initiator_hint,
            semantic_profile,
        );
        let header = PacketHeader::new(FLAG_HANDSHAKE, task_id, 0, now, identity.node_id());
        let encoded_msg = signed.encode();

        let mut buf = BytesMut::with_capacity(PACKET_HEADER_SIZE + encoded_msg.len());
        buf.put_slice(&header.to_bytes());
        buf.put_slice(&encoded_msg);
        buf.freeze()
    }

    fn create(
        identity: &NodeIdentity,
        task_id: u32,
        is_initiator_hint: bool,
        semantic_profile: Option<SemanticProfile>,
        initial_backoff: Duration,
    ) -> Self {
        let session = HandshakeSession::new();
        let signed_at_ms = now_ms();
        let cached_frame = Self::build_wire_frame(
            &session,
            identity,
            task_id,
            signed_at_ms,
            is_initiator_hint,
            semantic_profile,
        );
        let created_at = Instant::now();
        let current_backoff = initial_backoff.max(Duration::from_millis(5));

        Self {
            session,
            task_id,
            is_initiator_hint,
            signed_at_ms,
            cached_frame,
            created_at,
            next_retry_at: created_at + current_backoff,
            current_backoff,
        }
    }

    /// Re-signs the cached handshake frame with a fresh UNIX timestamp if it has aged past half
    /// of `max_time_drift_ms`, preventing backed-off retries to late-starting peers from hitting
    /// `TimeDriftExceeded`.
    fn refresh_timestamp_if_stale(
        &mut self,
        identity: &NodeIdentity,
        semantic_profile: Option<SemanticProfile>,
        max_time_drift_ms: u64,
    ) {
        let now = now_ms();
        if now.saturating_sub(self.signed_at_ms) >= (max_time_drift_ms / 2).max(1) {
            self.signed_at_ms = now;
            self.cached_frame = Self::build_wire_frame(
                &self.session,
                identity,
                self.task_id,
                now,
                self.is_initiator_hint,
                semantic_profile,
            );
        }
    }
}

/// Prepared outbound transmission unit computed ONCE before multi-peer fan-out, avoiding
/// redundant serialization, LZ4 compression, fragmentation, and GF(2⁸) Reed-Solomon encoding
/// across every destination peer in a broadcast mesh.
enum PreparedPayload {
    /// Fits within a single UDP datagram (already LZ4-compressed if `flags & FLAG_COMPRESSED != 0`).
    Single {
        flags: u8,
        body: Bytes,
        payload_bytes: usize,
        fragment_us: u64,
    },
    /// Pre-split fragments and optional GF(2⁸) Prefix UEP-FEC parity shards ready for per-peer AEAD.
    Fragmented {
        msg_id: u32,
        flags: u8,
        frags: Vec<Bytes>,
        parity_shards: Vec<Bytes>,
        payload_bytes: usize,
        fragment_us: u64,
    },
}

/// Compile-time Typestate boundary: only [`SealedWireFrame`] (produced exclusively by
/// [`GuardedPacket::seal_aad_to_wire`]) can be emitted as data or encrypted control frames.
async fn transmit_encrypted<T: Transport>(
    transport: &T,
    peer_addr: &str,
    encrypted: SealedWireFrame,
) -> HermesResult<usize> {
    let wire = encrypted.into_bytes();
    let wire_len = wire.len();
    transport.send_packet(peer_addr, wire).await?;
    Ok(wire_len)
}

async fn emit_wire_frame<T: Transport>(
    transport: &T,
    frame: WireFrame,
    stats: &HermesPortStats,
) -> (usize, bool) {
    match frame {
        WireFrame::EncryptedData {
            peer_addr,
            packet,
            count_message,
            is_control,
            count_control_frame,
        } => match transmit_encrypted(transport, &peer_addr, packet).await {
            Err(err) => {
                warn!(peer = %peer_addr, %err, "failed sending encrypted packet");
                (0, is_control)
            }
            Ok(wire_len) => {
                if is_control {
                    stats
                        .control_bytes_sent
                        .fetch_add(wire_len as u64, Ordering::Relaxed);
                    if count_control_frame {
                        stats.control_frames_sent.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    stats
                        .data_bytes_sent
                        .fetch_add(wire_len as u64, Ordering::Relaxed);
                    if count_message {
                        stats.packets_sent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (wire_len, is_control)
            }
        },
        WireFrame::SignedHandshake { peer_addr, frame } => {
            let wire_len = frame.len();
            if let Err(err) = transport.send_packet(&peer_addr, frame).await {
                trace!(peer = %peer_addr, %err, "handshake wire send failed");
                (0, true)
            } else {
                stats
                    .control_bytes_sent
                    .fetch_add(wire_len as u64, Ordering::Relaxed);
                (wire_len, true)
            }
        }
    }
}

/// Dedicated outbound wire writer task running concurrently with inbound `recv_packet()`.
///
/// Uses fair `tokio::select!` polling across the control lane (signed handshakes and encrypted
/// telemetry probes/echoes) and the data lane so neither control traffic nor data bursts can
/// starve the other under slow/high-delay transports.
async fn run_wire_writer<T: Transport>(
    transport: Arc<T>,
    mut ctrl_rx: mpsc::Receiver<WireFrame>,
    mut data_rx: mpsc::Receiver<WireBatch>,
    fragment_pacing: Option<FragmentPacingConfig>,
    pacing_policy: Option<Arc<dyn PacingPolicy>>,
    send_stage_hook: Option<Arc<dyn SendStageHook>>,
    stats: Arc<HermesPortStats>,
) {
    let default_pacing = BurstPacingPolicy(fragment_pacing);
    loop {
        // Prefer `ctrl_rx` first (`SignedHandshake` and saturated-backpressure keepalives) so a
        // handshake reply always hits the wire ahead of an immediately following `SubscriptionSync`
        // or data batch in `data_rx`, while keeping encrypted control/data frames strictly ordered
        // inside `data_rx` under normal load.
        tokio::select! {
            biased;

            maybe_ctrl = ctrl_rx.recv() => {
                match maybe_ctrl {
                    Some(frame) => {
                        let _ = emit_wire_frame(transport.as_ref(), frame, &stats).await;
                    }
                    None => break,
                }
            }

            maybe_batch = data_rx.recv() => {
                match maybe_batch {
                    Some(WireBatch::Single(frame)) => {
                        let _ = emit_wire_frame(transport.as_ref(), frame, &stats).await;
                    }
                    Some(WireBatch::Many(frames)) => {
                        let total = frames.len();
                        let pacing = fragment_pacing
                            .filter(|p| p.burst_fragments > 0 && !p.pace_delay.is_zero() && total > p.burst_fragments);
                        for (idx, frame) in frames.into_iter().enumerate() {
                            let (wire_len, is_control) =
                                emit_wire_frame(transport.as_ref(), frame, &stats).await;
                            let delay = if let Some(custom) = &pacing_policy {
                                custom.delay_after_send(&PacingContext {
                                    batch_len: total,
                                    fragment_index: idx,
                                    datagram_bytes: wire_len,
                                    is_control,
                                    remaining_budget: None,
                                })
                            } else if let Some(p) = pacing {
                                if (idx + 1) % p.burst_fragments == 0 && idx + 1 < total {
                                    p.pace_delay
                                } else {
                                    Duration::ZERO
                                }
                            } else {
                                Duration::ZERO
                            };
                            if !delay.is_zero() {
                                tokio::time::sleep(delay).await;
                            }
                        }
                    }
                    Some(WireBatch::Tracked {
                        frames,
                        deadline,
                        stage_records,
                    }) => {
                        let total = frames.len();
                        let mut frame_iter = frames.into_iter();
                        let mut global_idx = 0usize;
                        for (count, mut record) in stage_records {
                            let mut wire_bytes_sum = 0usize;
                            let tx_start = monotonic_now_us();
                            for _ in 0..count {
                                let Some(frame) = frame_iter.next() else {
                                    break;
                                };
                                let (wire_len, is_control) =
                                    emit_wire_frame(transport.as_ref(), frame, &stats).await;
                                wire_bytes_sum = wire_bytes_sum.saturating_add(wire_len);
                                let remaining_budget =
                                    deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
                                let pctx = PacingContext {
                                    batch_len: total,
                                    fragment_index: global_idx,
                                    datagram_bytes: wire_len,
                                    is_control,
                                    remaining_budget,
                                };
                                let delay = match &pacing_policy {
                                    Some(custom) => custom.delay_after_send(&pctx),
                                    None => default_pacing.delay_after_send(&pctx),
                                };
                                global_idx += 1;
                                if !delay.is_zero() {
                                    tokio::time::sleep(delay).await;
                                }
                            }
                            let tx_end = monotonic_now_us();
                            if let Some(hook) = &send_stage_hook {
                                record.wire_bytes = wire_bytes_sum;
                                record.wire_tx_start_us = tx_start;
                                record.wire_tx_end_us = tx_end;
                                hook.on_send_complete(record);
                            }
                        }
                    }
                    None => break,
                }
            }
        }
    }
}

/// Self-contained background driver owning transport recv I/O, multi-peer cryptographic sessions,
/// pre-encryption scheduling, Prefix UEP-FEC, encrypted telemetry, and reassembly timers.
pub(super) struct PortDriver<T: Transport> {
    transport: Arc<T>,
    ctrl_wire_tx: mpsc::Sender<WireFrame>,
    data_wire_tx: mpsc::Sender<WireBatch>,
    _writer_guard: TaskAbortGuard,
    local_addr: String,
    config: HermesPortConfig,
    policies: PortPolicies,
    my_node_id: [u8; 32],
    next_msg_id: u32,
    subscribed_tasks: HashSet<u32>,
    pending_dials: HashMap<String, PendingHandshake>,
    peers: HashMap<[u8; 32], PeerSession>,
    scheduler: OutboundScheduler,
    cmd_rx: mpsc::Receiver<RuntimeCommand>,
    inbound_tx: mpsc::Sender<ReceivedPacket>,
    control_tx: mpsc::Sender<ControlMessage>,
    event_tx: broadcast::Sender<PeerEvent>,
    ready_count_tx: watch::Sender<usize>,
    peer_list: Arc<RwLock<Vec<PeerViewSlot>>>,
    link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
    stats: Arc<HermesPortStats>,
}

impl<T: Transport> PortDriver<T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        transport: T,
        local_addr: String,
        config: HermesPortConfig,
        policies: PortPolicies,
        cmd_rx: mpsc::Receiver<RuntimeCommand>,
        inbound_tx: mpsc::Sender<ReceivedPacket>,
        control_tx: mpsc::Sender<ControlMessage>,
        event_tx: broadcast::Sender<PeerEvent>,
        ready_count_tx: watch::Sender<usize>,
        peer_list: Arc<RwLock<Vec<PeerViewSlot>>>,
        link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
        stats: Arc<HermesPortStats>,
    ) -> Self {
        let my_node_id = config.identity.node_id();
        let scheduler = OutboundScheduler::new(config.queue_policy, config.channel_capacity);
        let mut subscribed_tasks = HashSet::new();
        subscribed_tasks.insert(config.task_id);
        subscribed_tasks.extend(config.extra_task_ids.iter().copied());

        let transport = Arc::new(transport);
        let (ctrl_wire_tx, ctrl_wire_rx) = mpsc::channel(256);
        let data_writer_capacity = match config.queue_policy {
            OutboundQueuePolicy::Fifo => config.channel_capacity.max(256),
            OutboundQueuePolicy::FreshnessLatestPerTask => 2,
        };
        let (data_wire_tx, data_wire_rx) = mpsc::channel(data_writer_capacity);
        let writer_handle = tokio::spawn(run_wire_writer(
            Arc::clone(&transport),
            ctrl_wire_rx,
            data_wire_rx,
            config.fragment_pacing,
            policies.pacing_policy.clone(),
            policies.send_stage_hook.clone(),
            Arc::clone(&stats),
        ));

        Self {
            transport,
            ctrl_wire_tx,
            data_wire_tx,
            _writer_guard: TaskAbortGuard(writer_handle),
            local_addr,
            config,
            policies,
            my_node_id,
            next_msg_id: 1,
            subscribed_tasks,
            pending_dials: HashMap::new(),
            peers: HashMap::new(),
            scheduler,
            cmd_rx,
            inbound_tx,
            control_tx,
            event_tx,
            ready_count_tx,
            peer_list,
            link_metrics,
            stats,
        }
    }

    pub(super) async fn run(mut self) {
        let initial_peers = self.config.peer_addrs.clone();
        for peer_addr in initial_peers {
            self.start_dial(peer_addr);
        }

        let mut retry_tick = tokio::time::interval(self.config.handshake_retry_interval);
        retry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut reassembly_tick = tokio::time::interval(Duration::from_millis(10));
        reassembly_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let telemetry_enabled = self.config.telemetry_interval.is_some();
        let telemetry_dur = self
            .config
            .telemetry_interval
            .unwrap_or(Duration::from_secs(60))
            .max(Duration::from_millis(20));
        let mut telemetry_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + telemetry_dur,
            telemetry_dur,
        );
        telemetry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Heartbeat interval: explicit, or auto-derived when peer_timeout is enabled and
        // telemetry is disabled or slower than half the timeout window (avoiding false eviction).
        let effective_heartbeat = self.config.heartbeat_interval.or_else(|| {
            let timeout = self.config.peer_timeout?;
            let telemetry_too_slow = match self.config.telemetry_interval {
                None => true,
                Some(tel) => tel >= timeout / 2,
            };
            telemetry_too_slow
                .then(|| (timeout / 3).clamp(Duration::from_millis(15), Duration::from_secs(5)))
        });
        let heartbeat_enabled = effective_heartbeat.is_some();
        let heartbeat_dur = effective_heartbeat
            .unwrap_or(Duration::from_secs(60))
            .max(Duration::from_millis(15));
        let mut heartbeat_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + heartbeat_dur,
            heartbeat_dur,
        );
        heartbeat_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Liveness sweep interval when peer_timeout is enabled.
        let liveness_enabled = self.config.peer_timeout.is_some();
        let liveness_dur = self
            .config
            .peer_timeout
            .map(|t| (t / 4).clamp(Duration::from_millis(15), Duration::from_secs(1)))
            .unwrap_or(Duration::from_secs(60));
        let mut liveness_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + liveness_dur,
            liveness_dur,
        );
        liveness_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Staggered fast-convergence SubscriptionSync retry timer (armed only when retries remain).
        let mut sub_sync_retry_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + SUBSCRIPTION_SYNC_RETRY_INTERVAL,
            SUBSCRIPTION_SYNC_RETRY_INTERVAL,
        );
        sub_sync_retry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Periodic soft-state SubscriptionSync anti-entropy refresh timer.
        let sub_sync_periodic_enabled = self.config.subscription_sync_interval.is_some();
        let sub_sync_periodic_dur = self
            .config
            .subscription_sync_interval
            .unwrap_or(Duration::from_secs(60))
            .max(Duration::from_millis(50));
        let mut sub_sync_periodic_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + sub_sync_periodic_dur,
            sub_sync_periodic_dur,
        );
        sub_sync_periodic_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Optional automatic PFS session key rotation timer.
        let key_rotation_enabled = self
            .config
            .key_rotation
            .is_some_and(|p| p.is_enabled());
        let key_rotation_dur = self
            .config
            .key_rotation
            .and_then(|p| p.max_session_age)
            .map(|age| (age / 4).clamp(Duration::from_millis(20), Duration::from_secs(5)))
            .unwrap_or(Duration::from_millis(250));
        let mut key_rotation_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + key_rotation_dur,
            key_rotation_dur,
        );
        key_rotation_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Automatic UDP NAT hole-punching / relay-to-direct P2P upgrade & fallback timer.
        // Drive the tick at the faster of `direct_upgrade_interval` and `direct_fallback_timeout / 2`
        // so short fallback timeouts are never delayed behind a slow upgrade interval.
        let direct_upgrade_enabled = self.config.direct_upgrade_interval.is_some()
            || self.config.direct_fallback_timeout.is_some();
        let direct_tick_dur = match (
            self.config.direct_upgrade_interval,
            self.config.direct_fallback_timeout,
        ) {
            (Some(u), Some(fb)) => u.min(fb / 2),
            (Some(u), None) => u,
            (None, Some(fb)) => fb / 2,
            (None, None) => Duration::from_secs(60),
        }
        .max(Duration::from_millis(25));
        let mut direct_upgrade_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + direct_tick_dur,
            direct_tick_dur,
        );
        direct_upgrade_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_upgrade_sweep = Instant::now();

        loop {
            let has_pending_dials = !self.pending_dials.is_empty();
            let has_inflight_fragments =
                self.peers.values().any(|p| p.reassembler.inflight_len() > 0);
            let has_ready_scheduled = self.scheduler.has_ready();
            let has_pending_outbound = self.scheduler.has_pending_outbound();
            let has_active_peers = !self.peers.is_empty();
            let has_pending_sub_sync_retries = self
                .peers
                .values()
                .any(|p| p.pending_sub_sync_retries > 0);
            let has_previous_recvs = self.peers.values().any(|p| !p.previous_recvs.is_empty());

            // Fair (non-biased) select ensures a sustained inbound UDP flood cannot starve
            // outbound commands, writer backpressure relief, reassembly timers, telemetry, or liveness.
            tokio::select! {
                recv_res = self.transport.recv_packet() => {
                    match recv_res {
                        Ok((src_addr, raw)) => self.handle_datagram(&src_addr, raw),
                        Err(err) => warn!(%err, "transport recv error"),
                    }
                }

                maybe_cmd = self.cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        debug!("HermesPort command channel closed; stopping background driver");
                        break;
                    };
                    self.handle_command(cmd);
                }

                Ok(permit) = self.data_wire_tx.clone().reserve_owned(), if has_ready_scheduled => {
                    let (maybe_req, expired) = self.scheduler.pop_ready_at(Instant::now());
                    if expired > 0 {
                        self.stats
                            .packets_dropped_expired
                            .fetch_add(expired, Ordering::Relaxed);
                    }
                    self.sync_backlog();
                    if let Some(req) = maybe_req {
                        self.send_with_permit(&req, permit);
                    }
                }

                _ = retry_tick.tick(), if has_pending_dials => {
                    self.retry_pending_dials();
                }

                _ = reassembly_tick.tick(), if has_inflight_fragments || has_pending_outbound || has_previous_recvs => {
                    if has_inflight_fragments {
                        self.flush_expired_fragments();
                    }
                    if has_pending_outbound {
                        let expired = self.scheduler.purge_expired(Instant::now());
                        if expired > 0 {
                            self.stats
                                .packets_dropped_expired
                                .fetch_add(expired, Ordering::Relaxed);
                            self.sync_backlog();
                        }
                    }
                    if has_previous_recvs {
                        let now_inst = Instant::now();
                        for peer in self.peers.values_mut() {
                            peer.previous_recvs.retain(|e| e.expires_at > now_inst);
                        }
                    }
                }

                _ = telemetry_tick.tick(), if telemetry_enabled && has_active_peers => {
                    self.send_telemetry_probes();
                }

                _ = heartbeat_tick.tick(), if heartbeat_enabled && has_active_peers => {
                    self.send_peer_heartbeats();
                }

                _ = liveness_tick.tick(), if liveness_enabled && (has_active_peers || has_pending_dials) => {
                    self.sweep_expired_peers();
                }

                _ = sub_sync_retry_tick.tick(), if has_pending_sub_sync_retries => {
                    self.send_pending_subscription_sync_retries();
                }

                _ = sub_sync_periodic_tick.tick(), if sub_sync_periodic_enabled && has_active_peers => {
                    self.broadcast_subscription_sync(false);
                }

                _ = key_rotation_tick.tick(), if key_rotation_enabled && has_active_peers => {
                    self.maybe_trigger_key_rotations();
                }

                _ = direct_upgrade_tick.tick(), if direct_upgrade_enabled && has_active_peers => {
                    let run_upgrade_offers = self
                        .config
                        .direct_upgrade_interval
                        .is_some_and(|interval| last_upgrade_sweep.elapsed() >= interval);
                    if run_upgrade_offers {
                        last_upgrade_sweep = Instant::now();
                    }
                    self.tick_direct_upgrades_and_fallbacks(run_upgrade_offers);
                }
            }
        }
    }

    #[inline]
    fn record_address_migration(
        &mut self,
        node_id: [u8; 32],
        old_addr: String,
        new_addr: &str,
    ) {
        self.pending_dials.remove(&old_addr);
        self.stats.peer_migrations.fetch_add(1, Ordering::Relaxed);
        if old_addr.starts_with("relay://") && !new_addr.starts_with("relay://") {
            self.stats
                .direct_upgrades_completed
                .fetch_add(1, Ordering::Relaxed);
        }
        debug!(
            old = %old_addr,
            new = %new_addr,
            "authenticated peer migrated to new transport address"
        );
        self.emit_event(PeerEvent::AddressMigrated {
            node_id,
            old_addr,
            new_addr: new_addr.to_string(),
        });
    }

    /// Enqueues an encrypted control/telemetry frame while preserving per-peer `send_seq` wire
    /// ordering behind any already-queued data batches (preventing a higher-`seq` control frame
    /// from jumping ahead of a multi-fragment tensor and advancing the peer's 64-bit `ReplayFilter`
    /// window past in-flight fragments). Falls back to the dedicated control lane if the data lane
    /// is saturated so liveness heartbeats and telemetry are never starved under backpressure.
    #[inline]
    fn enqueue_encrypted_control(&self, wire: WireFrame) {
        if let Err(mpsc::error::TrySendError::Full(WireBatch::Single(w))) =
            self.data_wire_tx.try_send(WireBatch::Single(wire))
        {
            let _ = self.ctrl_wire_tx.try_send(w);
        }
    }

    fn send_endpoint_offer_to(&mut self, peer_node_id: [u8; 32]) {
        if self.config.direct_upgrade_interval.is_none() {
            return;
        }
        let candidates = self.transport.direct_candidates();
        if candidates.is_empty() {
            return;
        }
        let Ok(encoded) = (ControlFrame::EndpointOffer { candidates }).encode() else {
            return;
        };
        let now = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let wire = self.peers.get_mut(&peer_node_id).and_then(|peer| {
            peer.last_offer_sent_at = Some(Instant::now());
            peer.seal_control_plane_body(my_id, task_id, now, encoded)
        });
        if let Some(wire) = wire {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn send_direct_probes_to(&mut self, peer_node_id: [u8; 32]) {
        let now = now_ms();
        let Ok(encoded) = (ControlFrame::DirectProbe {
            probe_nonce: now,
            is_ack: false,
        })
        .encode() else {
            return;
        };
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::new();
        if let Some(peer) = self.peers.get_mut(&peer_node_id) {
            let targets = peer.direct_candidates.clone();
            for cand in targets {
                if cand.starts_with("relay://") {
                    continue;
                }
                if let Some(wire) =
                    peer.seal_control_plane_to_addr(cand, my_id, task_id, now, encoded.clone())
                {
                    wires.push(wire);
                }
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn tick_direct_upgrades_and_fallbacks(&mut self, run_upgrade_offers: bool) {
        let now = now_ms();
        let relay_upgrade_targets: Vec<[u8; 32]> = if run_upgrade_offers {
            self.peers
                .values()
                .filter(|p| p.peer_addr.starts_with("relay://"))
                .map(|p| p.peer_node_id)
                .collect()
        } else {
            Vec::new()
        };

        for node_id in relay_upgrade_targets {
            self.send_endpoint_offer_to(node_id);
            self.send_direct_probes_to(node_id);
        }

        // Fall back to `"relay://"` if an upgraded direct path has gone silent.
        let Some(fb_timeout) = self.config.direct_fallback_timeout else {
            return;
        };
        let fb_ms = fb_timeout.as_millis() as u64;
        let mut fallbacks: Vec<([u8; 32], String, String)> = Vec::new();
        for peer in self.peers.values_mut() {
            if peer.peer_addr.starts_with("relay://") {
                continue;
            }
            let Some(relay_addr) = peer.relay_fallback_addr.clone() else {
                continue;
            };
            let last_seen = peer.last_seen_ms.load(Ordering::Relaxed);
            if now.saturating_sub(last_seen) >= fb_ms {
                let old_addr = std::mem::replace(&mut peer.peer_addr, relay_addr.clone());
                fallbacks.push((peer.peer_node_id, old_addr, relay_addr));
            }
        }
        if !fallbacks.is_empty() {
            self.sync_peer_view();
            let hb_encoded = ControlFrame::PeerHeartbeat { sent_at_ms: now }
                .encode()
                .ok();
            for (node_id, old_addr, relay_addr) in fallbacks {
                self.record_address_migration(node_id, old_addr, &relay_addr);
                let wire = if let (Some(encoded), Some(peer)) =
                    (hb_encoded.as_ref(), self.peers.get_mut(&node_id))
                {
                    peer.seal_control_plane_body(
                        self.my_node_id,
                        self.config.task_id,
                        now,
                        encoded.clone(),
                    )
                } else {
                    None
                };
                if let Some(wire) = wire {
                    self.enqueue_encrypted_control(wire);
                }
            }
        }
    }

    fn emit_event(&self, event: PeerEvent) {
        if self.event_tx.receiver_count() > 0 {
            let _ = self.event_tx.send(event);
        }
    }

    fn maybe_trigger_key_rotations(&mut self) {
        let Some(policy) = self.config.key_rotation else {
            return;
        };
        if !policy.is_enabled() {
            return;
        }
        let now = Instant::now();
        let mut to_rotate: Vec<(String, u32)> = Vec::new();
        for peer in self.peers.values() {
            if self.pending_dials.contains_key(&peer.peer_addr) {
                continue;
            }
            let is_initiator = (self.my_node_id, self.local_addr.as_str())
                > (peer.peer_node_id, peer.peer_addr.as_str());
            let age_exceeded = policy.max_session_age.is_some_and(|max_age| {
                let threshold = if is_initiator {
                    max_age
                } else {
                    // Responder fallback avoids dual-dial collisions when both sides enable
                    // rotation while still rotating if only the responder enabled it.
                    max_age + (max_age / 4).max(Duration::from_millis(50))
                };
                now.saturating_duration_since(peer.established_instant) >= threshold
            });
            let packets_exceeded = policy
                .max_packets_per_session
                .is_some_and(|max_pkts| peer.send_seq > max_pkts);
            if age_exceeded || packets_exceeded {
                to_rotate.push((peer.peer_addr.clone(), peer.handshake_task_id));
            }
        }
        for (addr, task_id) in to_rotate {
            debug!(peer = %addr, task_id, "initiating silent PFS session key rotation");
            self.start_dial_with_task(addr, task_id);
        }
    }

    fn start_dial(&mut self, peer_addr: String) {
        self.start_dial_with_task(peer_addr, self.config.task_id);
    }

    fn start_dial_with_task(&mut self, peer_addr: String, task_id: u32) {
        if !self.pending_dials.contains_key(&peer_addr)
            && self.pending_dials.len() >= MAX_PENDING_DIALS
        {
            if let Some(oldest_addr) = self
                .pending_dials
                .iter()
                .min_by_key(|(_, pending)| pending.created_at)
                .map(|(addr, _)| addr.clone())
            {
                self.pending_dials.remove(&oldest_addr);
                debug!(peer = %oldest_addr, "evicted oldest pending dial at MAX_PENDING_DIALS cap");
            }
        }
        let hs = PendingHandshake::create(
            &self.config.identity,
            task_id,
            true,
            self.config.semantic_profile,
            self.config.handshake_retry_interval,
        );
        let frame = hs.cached_frame.clone();
        self.pending_dials.insert(peer_addr.clone(), hs);
        let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
            peer_addr,
            frame,
        });
    }

    fn retry_pending_dials(&mut self) {
        let now = Instant::now();
        if let Some(timeout) = self.config.peer_timeout {
            self.pending_dials.retain(|addr, pending| {
                let keep = now.saturating_duration_since(pending.created_at) < timeout;
                if !keep {
                    debug!(peer = %addr, "evicted unresponsive pending dial after peer_timeout");
                }
                keep
            });
        }

        let max_backoff = HANDSHAKE_RETRY_MAX_INTERVAL.max(self.config.handshake_retry_interval);
        for (peer_addr, pending) in &mut self.pending_dials {
            if now < pending.next_retry_at {
                continue;
            }
            pending.refresh_timestamp_if_stale(
                &self.config.identity,
                self.config.semantic_profile,
                self.config.max_time_drift_ms,
            );
            let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                peer_addr: peer_addr.clone(),
                frame: pending.cached_frame.clone(),
            });
            pending.current_backoff = pending
                .current_backoff
                .saturating_mul(2)
                .min(max_backoff);
            pending.next_retry_at = now + pending.current_backoff;
        }
    }

    fn handle_update_semantic_profile(&mut self, new_profile: Option<SemanticProfile>) {
        self.config.semantic_profile = new_profile;

        // Collect all known peer addresses (active + pending) along with the exact `task_id`
        // used when each session handshook so asymmetric multi-task meshes re-handshake cleanly.
        let mut target_dials: HashMap<String, u32> = self
            .peers
            .values()
            .map(|p| (p.peer_addr.clone(), p.handshake_task_id))
            .collect();
        for (addr, pending) in &self.pending_dials {
            target_dials.entry(addr.clone()).or_insert(pending.task_id);
        }

        // Immediately re-evaluate alignment on active sessions against our updated profile.
        let local_profile = self.config.semantic_profile;
        let policy = self.config.alignment_policy;
        let mut evicted_events: Vec<PeerEvent> = Vec::new();
        let mut updated_events: Vec<PeerEvent> = Vec::new();
        self.peers.retain(|_, peer| {
            let status =
                AlignmentStatus::evaluate(local_profile.as_ref(), peer.semantic_profile.as_ref());
            let prev_alignment = peer.alignment;
            peer.alignment = status;
            if !policy.allows(status) {
                evicted_events.push(PeerEvent::Removed {
                    node_id: peer.peer_node_id,
                    peer_addr: peer.peer_addr.clone(),
                });
                false
            } else {
                if status != prev_alignment {
                    updated_events.push(PeerEvent::ProfileUpdated {
                        node_id: peer.peer_node_id,
                        peer_addr: peer.peer_addr.clone(),
                        semantic_profile: peer.semantic_profile,
                        alignment: status,
                    });
                }
                true
            }
        });
        if !evicted_events.is_empty() || !self.peers.is_empty() {
            self.sync_peer_view();
            self.sync_link_metrics();
        }
        for ev in evicted_events.into_iter().chain(updated_events) {
            self.emit_event(ev);
        }

        for (addr, task_id) in target_dials {
            self.start_dial_with_task(addr, task_id);
        }
    }

    fn handle_command(&mut self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::AddPeer(new_peer) => self.start_dial(new_peer),
            RuntimeCommand::RemovePeer(node_id) => {
                if let Some(removed) = self.peers.remove(&node_id) {
                    self.pending_dials.remove(&removed.peer_addr);
                    self.sync_peer_view();
                    self.sync_link_metrics();
                    self.emit_event(PeerEvent::Removed {
                        node_id,
                        peer_addr: removed.peer_addr,
                    });
                }
            }
            RuntimeCommand::SubscribeTask(tid) => {
                if self.subscribed_tasks.insert(tid) {
                    self.broadcast_subscription_sync(true);
                }
            }
            RuntimeCommand::UnsubscribeTask(tid) => {
                if self.subscribed_tasks.remove(&tid) {
                    self.broadcast_subscription_sync(true);
                }
            }
            RuntimeCommand::UpdateSemanticProfile(profile) => {
                self.handle_update_semantic_profile(profile);
            }
            RuntimeCommand::SendControl {
                target,
                channel_id,
                payload,
            } => {
                self.send_opaque_control(target, channel_id, payload);
            }
            RuntimeCommand::SetFecConfig(fec_cfg) => {
                self.config.fec_config = fec_cfg;
            }
            RuntimeCommand::SetRoutingPolicy(policy) => {
                self.config.routing_policy = policy;
            }
            RuntimeCommand::Send(req) => self.dispatch_outbound(req),
        }
    }

    fn handle_datagram(&mut self, src_addr: &str, raw: Bytes) {
        if raw.len() < PACKET_HEADER_SIZE {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, len = raw.len(), "dropped short datagram");
            return;
        }

        let header = match PacketHeader::from_bytes(&raw) {
            Ok(h) => h,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed header");
                return;
            }
        };

        // Telemetry, encrypted control-plane frames, and hot re-handshakes from an already
        // established peer bypass primary task_id filtering so asymmetric multi-task meshes can
        // re-key without being dropped on mismatched primary task IDs.
        let is_known_peer_rehandshake =
            header.is_handshake() && self.peers.contains_key(&header.source_node);
        if !header.is_telemetry()
            && !header.is_control_plane()
            && !is_known_peer_rehandshake
            && !self.subscribed_tasks.contains(&header.task_id)
        {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, got = header.task_id, "dropped unsubscribed task_id");
            return;
        }

        if header.is_handshake() {
            self.handle_inbound_handshake(src_addr, &header, &raw);
        } else {
            self.handle_inbound_data(src_addr, &header, raw);
        }
    }

    fn handle_inbound_handshake(
        &mut self,
        src_addr: &str,
        header: &PacketHeader,
        raw: &[u8],
    ) {
        if raw.len() != HANDSHAKE_WIRE_LEN && raw.len() != HANDSHAKE_EXT_WIRE_LEN {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, len = raw.len(), "dropped invalid handshake length");
            return;
        }

        let now = now_ms();
        if now.abs_diff(header.timestamp_ms) > self.config.max_time_drift_ms {
            self.stats
                .packets_dropped_replay
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped handshake exceeding clock drift");
            return;
        }

        let signed_msg = match SignedHandshakeMessage::decode(&raw[PACKET_HEADER_SIZE..]) {
            Ok(m) => m,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed handshake payload");
                return;
            }
        };

        if signed_msg.timestamp_ms != header.timestamp_ms {
            self.stats
                .packets_dropped_crypto
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped handshake with mismatched header/body timestamp");
            return;
        }

        let peer_ephemeral = match signed_msg.verify(&header.source_node) {
            Ok(pk) => pk,
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped unauthenticated handshake");
                return;
            }
        };

        self.stats
            .control_bytes_recv
            .fetch_add(raw.len() as u64, Ordering::Relaxed);

        let alignment = AlignmentStatus::evaluate(
            self.config.semantic_profile.as_ref(),
            signed_msg.semantic_profile.as_ref(),
        );
        if !self.config.alignment_policy.allows(alignment) {
            self.stats
                .packets_dropped_alignment
                .fetch_add(1, Ordering::Relaxed);
            warn!(
                src_addr,
                ?alignment,
                policy = ?self.config.alignment_policy,
                "rejected peer handshake due to semantic alignment policy"
            );
            if let Some(removed) = self.peers.remove(&header.source_node) {
                self.sync_peer_view();
                self.sync_link_metrics();
                self.emit_event(PeerEvent::Removed {
                    node_id: removed.peer_node_id,
                    peer_addr: removed.peer_addr,
                });
            }
            return;
        }
        if !alignment.is_aligned() {
            debug!(src_addr, ?alignment, "accepted non-aligned peer under policy");
        }

        if let Some(active) = self.peers.get_mut(&header.source_node) {
            if active.peer_ephemeral_pubkey == signed_msg.ephemeral_pubkey {
                active.last_seen_ms.store(now, Ordering::Relaxed);
                let profile_changed = active.semantic_profile != signed_msg.semantic_profile
                    || active.alignment != alignment;
                let is_relay_downgrade =
                    !active.peer_addr.starts_with("relay://") && src_addr.starts_with("relay://");
                let addr_migrated =
                    if !src_addr.is_empty() && active.peer_addr != src_addr && !is_relay_downgrade {
                        let old_addr =
                            std::mem::replace(&mut active.peer_addr, src_addr.to_string());
                        Some(old_addr)
                    } else {
                        None
                    };
                let changed = addr_migrated.is_some() || profile_changed;
                if changed {
                    active.semantic_profile = signed_msg.semantic_profile;
                    active.alignment = alignment;
                }
                // If we have an active hot re-handshake pending for this peer, do NOT cancel it
                // on a delayed duplicate of the peer's previous handshake; re-send our new dial.
                if let Some(pending) = self.pending_dials.get(src_addr) {
                    let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                        peer_addr: src_addr.to_string(),
                        frame: pending.cached_frame.clone(),
                    });
                } else if signed_msg.is_initiator
                    && active.last_reply_sent_at.elapsed() >= self.config.handshake_retry_interval
                {
                    // Only reply to initiator retry requests (never ping-pong on responses),
                    // rate-limited by handshake_retry_interval for UDP loss recovery.
                    active.last_reply_sent_at = Instant::now();
                    let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                        peer_addr: src_addr.to_string(),
                        frame: active.cached_reply_handshake.clone(),
                    });
                }
                if changed {
                    self.sync_peer_view();
                }
                if let Some(old_addr) = addr_migrated {
                    self.record_address_migration(header.source_node, old_addr, src_addr);
                }
                if profile_changed {
                    self.emit_event(PeerEvent::ProfileUpdated {
                        node_id: header.source_node,
                        peer_addr: src_addr.to_string(),
                        semantic_profile: signed_msg.semantic_profile,
                        alignment,
                    });
                }
                return;
            }

            if header.timestamp_ms < active.peer_handshake_timestamp_ms {
                self.stats
                    .packets_dropped_replay
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, "dropped stale re-handshake attempt");
                return;
            }
        }

        let (hs, had_pending_dial) = match self.pending_dials.remove(src_addr) {
            Some(pending) => (pending, true),
            None => (
                PendingHandshake::create(
                    &self.config.identity,
                    header.task_id,
                    false,
                    self.config.semantic_profile,
                    self.config.handshake_retry_interval,
                ),
                false,
            ),
        };
        let reply_frame = hs.cached_frame.clone();

        // Deterministic antisymmetric initiator/responder tie-break prevents concurrent dial deadlocks.
        let is_initiator =
            (self.my_node_id, self.local_addr.as_str()) > (header.source_node, src_addr);

        let keys = match hs.session.try_derive_keys(&peer_ephemeral, is_initiator) {
            Ok(k) => k,
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped non-contributory handshake key share");
                return;
            }
        };

        // Always reply when responding to an initiator dial (`!had_pending_dial`) or concurrent
        // dual-dial (`signed_msg.is_initiator`); skip redundant echo when receiving a response
        // (`!signed_msg.is_initiator`) to our own pending dial to avoid handshake ping-pong.
        if !had_pending_dial || signed_msg.is_initiator {
            let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                peer_addr: src_addr.to_string(),
                frame: reply_frame.clone(),
            });
        }

        let established_instant = Instant::now();
        let prev_session = self.peers.remove(&header.source_node);
        let was_rehandshake = prev_session.is_some();
        let (
            prev_addr_migrated,
            prev_relay_fallback,
            prev_direct_candidates,
            prev_subscribed,
            prev_handshake_task_id,
            prev_profile_changed,
            previous_recvs,
        ) = match prev_session {
            Some(prev) => {
                let mut recvs = Vec::with_capacity(MAX_PREVIOUS_RECV_EPOCHS);
                recvs.push(PreviousRecvEpoch {
                    recv_cipher: prev.recv_cipher,
                    replay_filter: prev.replay_filter,
                    expires_at: established_instant + KEY_ROTATION_GRACE_WINDOW,
                });
                for older in prev.previous_recvs {
                    if older.expires_at > established_instant
                        && recvs.len() < MAX_PREVIOUS_RECV_EPOCHS
                    {
                        recvs.push(older);
                    }
                }
                (
                    (!src_addr.is_empty() && prev.peer_addr != src_addr).then_some(prev.peer_addr),
                    prev.relay_fallback_addr,
                    prev.direct_candidates,
                    prev.subscribed_tasks,
                    Some(prev.handshake_task_id),
                    prev.semantic_profile != signed_msg.semantic_profile
                        || prev.alignment != alignment,
                    recvs,
                )
            }
            None => (None, None, Vec::new(), None, None, false, Vec::new()),
        };
        let relay_fallback_addr = if src_addr.starts_with("relay://") {
            Some(src_addr.to_string())
        } else {
            prev_relay_fallback
        };
        let handshake_task_id = if self.subscribed_tasks.contains(&header.task_id) {
            header.task_id
        } else {
            prev_handshake_task_id.unwrap_or(header.task_id)
        };

        let session = PeerSession {
            peer_addr: src_addr.to_string(),
            peer_node_id: header.source_node,
            peer_ephemeral_pubkey: signed_msg.ephemeral_pubkey,
            peer_handshake_timestamp_ms: header.timestamp_ms,
            established_at_ms: now,
            established_instant,
            last_seen_ms: Arc::new(AtomicU64::new(now)),
            last_reply_sent_at: established_instant,
            semantic_profile: signed_msg.semantic_profile,
            alignment,
            subscribed_tasks: prev_subscribed,
            handshake_task_id,
            pending_sub_sync_retries: SUBSCRIPTION_SYNC_BURST_RETRIES,
            relay_fallback_addr,
            direct_candidates: prev_direct_candidates,
            last_offer_sent_at: None,
            cached_reply_handshake: reply_frame,
            send_cipher: cipher_from_key(&keys.send_key),
            recv_cipher: cipher_from_key(&keys.recv_key),
            previous_recvs,
            send_seq: 1,
            replay_filter: ReplayFilter::new(self.config.max_time_drift_ms),
            reassembler: ReassemblyBuffer::with_recovery_policy(
                self.config.delivery_policy,
                self.policies.recovery_policy.clone(),
                64,
            ),
            telemetry: PeerTelemetryTracker::new(),
        };

        self.peers.insert(header.source_node, session);
        self.stats
            .handshakes_completed
            .fetch_add(1, Ordering::Relaxed);
        if was_rehandshake {
            self.stats
                .key_rotations_completed
                .fetch_add(1, Ordering::Relaxed);
        }
        self.sync_peer_view();
        self.sync_link_metrics();
        if was_rehandshake {
            self.emit_event(PeerEvent::Rehandshaken {
                node_id: header.source_node,
                peer_addr: src_addr.to_string(),
                semantic_profile: signed_msg.semantic_profile,
                alignment,
            });
            if let Some(old_addr) = prev_addr_migrated {
                self.record_address_migration(header.source_node, old_addr, src_addr);
            }
            if prev_profile_changed {
                self.emit_event(PeerEvent::ProfileUpdated {
                    node_id: header.source_node,
                    peer_addr: src_addr.to_string(),
                    semantic_profile: signed_msg.semantic_profile,
                    alignment,
                });
            }
        } else {
            self.emit_event(PeerEvent::Connected {
                node_id: header.source_node,
                peer_addr: src_addr.to_string(),
                semantic_profile: signed_msg.semantic_profile,
                alignment,
            });
        }
        self.send_subscription_sync_to(header.source_node);
        if src_addr.starts_with("relay://") {
            self.send_endpoint_offer_to(header.source_node);
        }
        debug!(
            src_addr,
            is_initiator,
            active_peers = self.peers.len(),
            "HermesPort forward-secret peer session established"
        );

        self.flush_ready_outbound();
    }

    fn handle_inbound_data(&mut self, src_addr: &str, header: &PacketHeader, raw: Bytes) {
        let wire_rx_us = monotonic_now_us();
        let Some(peer) = self.peers.get_mut(&header.source_node) else {
            self.stats
                .packets_dropped_crypto
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped data packet from unknown/unauthenticated node_id");
            return;
        };

        let wire_len = raw.len() as u64;
        let now = now_ms();
        if !peer.previous_recvs.is_empty() {
            let now_inst = Instant::now();
            peer.previous_recvs.retain(|e| e.expires_at > now_inst);
        }
        let raw_fallback = (!peer.previous_recvs.is_empty()).then(|| raw.clone());
        let (verified_header, body, from_current_epoch) = match SemanticPacket::open_body_from_wire(
            raw,
            &peer.recv_cipher,
            &mut peer.replay_filter,
            now,
        ) {
            Ok((vh, b)) => (vh, b, true),
            Err(primary_err) => {
                let mut recovered = None;
                if let Some(raw_copy) = raw_fallback {
                    if matches!(
                        primary_err,
                        HermesError::Guard(
                            GuardError::CryptoError(_) | GuardError::ReplayDetected { .. }
                        )
                    ) {
                        for prev in &mut peer.previous_recvs {
                            if let Ok((vh, b)) = SemanticPacket::open_body_from_wire(
                                raw_copy.clone(),
                                &prev.recv_cipher,
                                &mut prev.replay_filter,
                                now,
                            ) {
                                recovered = Some((vh, b));
                                break;
                            }
                        }
                    }
                }
                match recovered {
                    Some((vh, b)) => (vh, b, false),
                    None => {
                        if matches!(
                            primary_err,
                            HermesError::Guard(
                                GuardError::ReplayDetected { .. }
                                    | GuardError::TimeDriftExceeded { .. }
                            )
                        ) {
                            self.stats
                                .packets_dropped_replay
                                .fetch_add(1, Ordering::Relaxed);
                            debug!(
                                src_addr,
                                seq = header.sequence_id,
                                "silently dropped replayed/drifted packet"
                            );
                        } else {
                            self.stats
                                .packets_dropped_crypto
                                .fetch_add(1, Ordering::Relaxed);
                            debug!(
                                src_addr,
                                %primary_err,
                                "silently dropped tampered/unauthenticated packet"
                            );
                        }
                        return;
                    }
                }
            }
        };

        // Refresh peer liveness atomically, observe authenticated sequence, and seamlessly
        // migrate `peer_addr` if the authenticated peer roamed to a new IP:port / direct path.
        peer.last_seen_ms.store(now, Ordering::Relaxed);
        if from_current_epoch {
            peer.telemetry
                .record_inbound_seq(verified_header.sequence_id);
        }
        // Never let a late in-flight relayed packet downgrade an already-upgraded direct P2P path;
        // direct-to-relay fallback is governed strictly by `direct_fallback_timeout`.
        let is_relay_downgrade =
            !peer.peer_addr.starts_with("relay://") && src_addr.starts_with("relay://");
        let migrated_from =
            if !src_addr.is_empty() && peer.peer_addr != src_addr && !is_relay_downgrade {
                Some(std::mem::replace(&mut peer.peer_addr, src_addr.to_string()))
            } else {
                None
            };

        if let Some(old_addr) = migrated_from {
            self.sync_peer_view();
            self.record_address_migration(header.source_node, old_addr, src_addr);
        }

        if verified_header.is_control_plane() {
            self.stats
                .control_bytes_recv
                .fetch_add(wire_len, Ordering::Relaxed);
            self.handle_inbound_control_plane(src_addr, &verified_header, body);
        } else if verified_header.is_telemetry() {
            self.stats
                .control_bytes_recv
                .fetch_add(wire_len, Ordering::Relaxed);
            self.handle_inbound_telemetry(src_addr, header.source_node, &body, now);
        } else if verified_header.is_fec_parity() {
            self.stats
                .data_bytes_recv
                .fetch_add(wire_len, Ordering::Relaxed);
            self.handle_inbound_fec_parity(src_addr, &verified_header, body, wire_rx_us);
        } else if verified_header.is_fragmented() {
            self.stats
                .data_bytes_recv
                .fetch_add(wire_len, Ordering::Relaxed);
            self.handle_inbound_fragment(src_addr, &verified_header, body, wire_rx_us);
        } else {
            self.stats
                .data_bytes_recv
                .fetch_add(wire_len, Ordering::Relaxed);
            self.handle_inbound_single_payload(src_addr, verified_header, body, wire_rx_us);
        }
    }

    fn handle_inbound_control_plane(
        &mut self,
        src_addr: &str,
        verified_header: &PacketHeader,
        body: Bytes,
    ) {
        let frame = match ControlFrame::decode(body) {
            Ok(f) => f,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed control-plane frame");
                return;
            }
        };

        self.stats
            .control_frames_recv
            .fetch_add(1, Ordering::Relaxed);

        match frame {
            ControlFrame::SubscriptionSync { task_ids } => {
                let mut changed_tasks: Option<Vec<u32>> = None;
                if let Some(peer) = self.peers.get_mut(&verified_header.source_node) {
                    let next: HashSet<u32> = task_ids.into_iter().collect();
                    if peer.subscribed_tasks.as_ref() != Some(&next) {
                        peer.subscribed_tasks = Some(next);
                        changed_tasks = Some(peer.sorted_subscribed_tasks());
                    }
                }
                if let Some(subscribed_tasks) = changed_tasks {
                    self.sync_peer_view();
                    self.emit_event(PeerEvent::SubscriptionsChanged {
                        node_id: verified_header.source_node,
                        subscribed_tasks,
                    });
                }
            }
            ControlFrame::PeerHeartbeat { .. } => {
                // `last_seen_ms` was already updated upon AEAD verification above.
            }
            ControlFrame::OpaqueControl {
                channel_id,
                payload,
            } => {
                let msg = ControlMessage {
                    source_node: verified_header.source_node,
                    channel_id,
                    timestamp_ms: verified_header.timestamp_ms,
                    payload,
                };
                if self.control_tx.try_send(msg).is_err() {
                    warn!("HermesPort control channel full or closed; dropping opaque control message");
                }
            }
            ControlFrame::EndpointOffer { candidates } => {
                if self.config.direct_upgrade_interval.is_none() {
                    return;
                }
                // Sanitize & deduplicate peer candidates: reject empty, relayed, or unspecified/port-0
                // endpoints to avoid wasted probes or amplification.
                let mut clean_candidates: Vec<String> = Vec::with_capacity(candidates.len());
                for cand in candidates {
                    if cand.is_empty() || cand.starts_with("relay://") {
                        continue;
                    }
                    if let Ok(sa) = cand.parse::<std::net::SocketAddr>() {
                        if sa.ip().is_unspecified() || sa.port() == 0 {
                            continue;
                        }
                    }
                    if !clean_candidates.contains(&cand) {
                        clean_candidates.push(cand);
                    }
                }
                let node_id = verified_header.source_node;
                let should_reply_offer = if let Some(peer) = self.peers.get_mut(&node_id) {
                    peer.direct_candidates = clean_candidates;
                    peer.last_offer_sent_at
                        .is_none_or(|t| t.elapsed() >= Duration::from_millis(500))
                } else {
                    false
                };
                if should_reply_offer {
                    self.send_endpoint_offer_to(node_id);
                }
                self.send_direct_probes_to(node_id);
            }
            ControlFrame::DirectProbe {
                probe_nonce,
                is_ack,
            } => {
                if !is_ack && !src_addr.starts_with("relay://") {
                    if let Ok(encoded) = (ControlFrame::DirectProbe {
                        probe_nonce,
                        is_ack: true,
                    })
                    .encode()
                    {
                        let now = now_ms();
                        let my_id = self.my_node_id;
                        let task_id = self.config.task_id;
                        let wire = self
                            .peers
                            .get_mut(&verified_header.source_node)
                            .and_then(|peer| {
                                peer.seal_control_plane_to_addr(
                                    src_addr.to_string(),
                                    my_id,
                                    task_id,
                                    now,
                                    encoded,
                                )
                            });
                        if let Some(wire) = wire {
                            self.enqueue_encrypted_control(wire);
                        }
                    }
                }
            }
        }
    }

    fn handle_inbound_telemetry(
        &mut self,
        src_addr: &str,
        peer_node_id: [u8; 32],
        body: &[u8],
        now: u64,
    ) {
        let frame = match TelemetryFrame::decode(body) {
            Ok(f) => f,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed telemetry frame");
                return;
            }
        };

        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let Some(peer) = self.peers.get_mut(&peer_node_id) else {
            return;
        };

        if !frame.is_echo {
            let echo = peer.telemetry.build_echo(&frame);
            let wire = peer.seal_telemetry_frame(my_id, task_id, now, &echo);
            if let Some(wire) = wire {
                self.enqueue_encrypted_control(wire);
            }
        } else {
            peer.telemetry.record_echo(&frame, now);
            self.sync_link_metrics();
        }
    }

    fn handle_inbound_fec_parity(
        &mut self,
        src_addr: &str,
        verified_header: &PacketHeader,
        body: Bytes,
        wire_rx_us: u64,
    ) {
        let Some(peer) = self.peers.get_mut(&verified_header.source_node) else {
            return;
        };
        let res = peer.reassembler.insert_fec_parity_with_stages(
            verified_header,
            body,
            Instant::now(),
            wire_rx_us,
        );
        let fec_recovered = peer.reassembler.take_newly_recovered_fec_fragments();
        if fec_recovered > 0 {
            self.stats
                .fec_fragments_recovered
                .fetch_add(fec_recovered, Ordering::Relaxed);
        }
        match res {
            Ok(Some((reassembled, stages))) => self.deliver_reassembled(reassembled, stages),
            Ok(None) => {}
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed FEC parity shard");
            }
        }
    }

    fn handle_inbound_fragment(
        &mut self,
        src_addr: &str,
        verified_header: &PacketHeader,
        body: Bytes,
        wire_rx_us: u64,
    ) {
        let Some(peer) = self.peers.get_mut(&verified_header.source_node) else {
            return;
        };
        let res = peer.reassembler.insert_with_stages(
            verified_header,
            body,
            Instant::now(),
            wire_rx_us,
        );
        let fec_recovered = peer.reassembler.take_newly_recovered_fec_fragments();
        if fec_recovered > 0 {
            self.stats
                .fec_fragments_recovered
                .fetch_add(fec_recovered, Ordering::Relaxed);
        }
        match res {
            Ok(Some((reassembled, stages))) => self.deliver_reassembled(reassembled, stages),
            Ok(None) => {}
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed fragment");
            }
        }
    }

    fn handle_inbound_single_payload(
        &self,
        src_addr: &str,
        verified_header: PacketHeader,
        body: Bytes,
        wire_rx_us: u64,
    ) {
        let body_len = body.len();
        let seq = verified_header.sequence_id;
        match SemanticPayload::decode(body) {
            Ok(payload) => {
                self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
                let deliver_us = monotonic_now_us();
                let stages = RecvStageTimestamps {
                    first_sequence_id: seq,
                    last_sequence_id: seq,
                    msg_id: None,
                    first_wire_rx_us: wire_rx_us,
                    last_wire_rx_us: wire_rx_us,
                    reassemble_done_us: deliver_us,
                    deliver_us,
                };
                let received = ReceivedPacket {
                    packet: SemanticPacket {
                        header: verified_header,
                        payload,
                    },
                    meta: DeliveryMeta::complete_single_with_stages(body_len, stages),
                };
                if self.inbound_tx.try_send(received).is_err() {
                    warn!("HermesPort inbound channel full; dropping decrypted packet");
                }
            }
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed semantic payload");
            }
        }
    }

    fn deliver_reassembled(
        &self,
        reassembled: ReassembledPacket,
        mut stages: RecvStageTimestamps,
    ) {
        self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
        if reassembled.is_partial {
            self.stats
                .partial_packets_delivered
                .fetch_add(1, Ordering::Relaxed);
        }
        stages.deliver_us = monotonic_now_us();
        let received = ReceivedPacket::from_reassembled_with_stages(reassembled, stages);
        if self.inbound_tx.try_send(received).is_err() {
            warn!("HermesPort inbound channel full; dropping reassembled packet");
        }
    }

    fn flush_expired_fragments(&mut self) {
        let now = Instant::now();
        let mut delivered_all = Vec::new();
        for peer in self.peers.values_mut() {
            delivered_all.extend(peer.reassembler.flush_expired_with_stages(now));
        }
        for (item, stages) in delivered_all {
            self.deliver_reassembled(item, stages);
        }
    }

    fn send_telemetry_probes(&mut self) {
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::with_capacity(self.peers.len());
        for peer in self.peers.values_mut() {
            let probe = peer.telemetry.build_probe(ts);
            if let Some(wire) = peer.seal_telemetry_frame(my_id, task_id, ts, &probe) {
                wires.push(wire);
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
        self.sync_link_metrics();
    }

    fn encode_local_subscription_sync(&self) -> Option<Bytes> {
        let mut task_ids: Vec<u32> = self.subscribed_tasks.iter().copied().collect();
        task_ids.sort_unstable();
        if task_ids.len() > MAX_SUBSCRIBED_TASKS {
            task_ids.truncate(MAX_SUBSCRIBED_TASKS);
        }
        ControlFrame::SubscriptionSync { task_ids }.encode().ok()
    }

    fn send_subscription_sync_to(&mut self, peer_node_id: [u8; 32]) {
        let Some(encoded) = self.encode_local_subscription_sync() else {
            return;
        };
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let wire = self
            .peers
            .get_mut(&peer_node_id)
            .and_then(|peer| peer.seal_control_plane_body(my_id, task_id, ts, encoded));
        if let Some(wire) = wire {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn broadcast_subscription_sync(&mut self, arm_retries: bool) {
        if self.peers.is_empty() {
            return;
        }
        let Some(encoded) = self.encode_local_subscription_sync() else {
            return;
        };
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::with_capacity(self.peers.len());
        for peer in self.peers.values_mut() {
            if arm_retries {
                peer.pending_sub_sync_retries = SUBSCRIPTION_SYNC_BURST_RETRIES;
            }
            if let Some(wire) = peer.seal_control_plane_body(my_id, task_id, ts, encoded.clone()) {
                wires.push(wire);
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn send_pending_subscription_sync_retries(&mut self) {
        let Some(encoded) = self.encode_local_subscription_sync() else {
            return;
        };
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::new();
        for peer in self.peers.values_mut() {
            if peer.pending_sub_sync_retries == 0 {
                continue;
            }
            peer.pending_sub_sync_retries -= 1;
            if let Some(wire) = peer.seal_control_plane_body(my_id, task_id, ts, encoded.clone()) {
                wires.push(wire);
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn send_peer_heartbeats(&mut self) {
        let ts = now_ms();
        let Ok(encoded) = ControlFrame::PeerHeartbeat { sent_at_ms: ts }.encode() else {
            return;
        };
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::with_capacity(self.peers.len());
        for peer in self.peers.values_mut() {
            if let Some(wire) = peer.seal_control_plane_body(my_id, task_id, ts, encoded.clone()) {
                wires.push(wire);
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn send_opaque_control(&mut self, target: SendTarget, channel_id: u16, payload: Bytes) {
        let encoded = match (ControlFrame::OpaqueControl {
            channel_id,
            payload,
        })
        .encode()
        {
            Ok(b) => b,
            Err(err) => {
                warn!(%err, "failed encoding OpaqueControl frame");
                return;
            }
        };
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        let mut wires = Vec::new();
        match target {
            SendTarget::Peer(node_id) => {
                if let Some(peer) = self.peers.get_mut(&node_id) {
                    if let Some(wire) = peer.seal_control_plane_body(my_id, task_id, ts, encoded) {
                        wires.push(wire);
                    }
                }
            }
            SendTarget::Broadcast => {
                for peer in self.peers.values_mut() {
                    if let Some(wire) =
                        peer.seal_control_plane_body(my_id, task_id, ts, encoded.clone())
                    {
                        wires.push(wire);
                    }
                }
            }
        }
        for wire in wires {
            self.enqueue_encrypted_control(wire);
        }
    }

    fn sweep_expired_peers(&mut self) {
        let Some(timeout) = self.config.peer_timeout else {
            return;
        };
        let timeout_ms = timeout.as_millis() as u64;
        let now = now_ms();
        let now_inst = Instant::now();
        let before = self.peers.len();
        let mut evicted_peers: Vec<([u8; 32], String)> = Vec::new();
        self.peers.retain(|_, peer| {
            let last = peer.last_seen_ms.load(Ordering::Relaxed);
            let alive = now.saturating_sub(last) <= timeout_ms;
            if !alive {
                evicted_peers.push((peer.peer_node_id, peer.peer_addr.clone()));
            }
            alive
        });
        for (_, addr) in &evicted_peers {
            self.pending_dials.remove(addr);
        }
        self.pending_dials.retain(|addr, pending| {
            let keep = now_inst.saturating_duration_since(pending.created_at) < timeout;
            if !keep {
                debug!(peer = %addr, "evicted unresponsive pending dial after peer_timeout");
            }
            keep
        });
        let evicted = before.saturating_sub(self.peers.len());
        if evicted > 0 {
            self.stats
                .peers_evicted_timeout
                .fetch_add(evicted as u64, Ordering::Relaxed);
            self.sync_peer_view();
            self.sync_link_metrics();
            for (node_id, peer_addr) in evicted_peers {
                self.emit_event(PeerEvent::EvictedTimeout { node_id, peer_addr });
            }
            debug!(evicted, remaining = self.peers.len(), "evicted timed-out peers");
        }
    }

    #[inline]
    fn sync_backlog(&self) {
        self.stats
            .queue_backlog
            .store(self.scheduler.ready_backlog(), Ordering::Relaxed);
    }

    fn can_deliver(&self, target: &SendTarget) -> bool {
        match target {
            SendTarget::Broadcast => !self.peers.is_empty(),
            SendTarget::Peer(id) => self.peers.contains_key(id),
        }
    }

    fn flush_ready_outbound(&mut self) {
        let now = Instant::now();
        let peers = &self.peers;
        let (deliverable, expired) =
            self.scheduler
                .drain_deliverable_pending_at(now, |target| match target {
                    SendTarget::Broadcast => !peers.is_empty(),
                    SendTarget::Peer(id) => peers.contains_key(id),
                });
        if expired > 0 {
            self.stats
                .packets_dropped_expired
                .fetch_add(expired, Ordering::Relaxed);
        }
        for req in deliverable {
            self.schedule_or_send_ready(req);
        }
    }

    fn dispatch_outbound(&mut self, req: OutboundRequest) {
        let now = Instant::now();
        if req.deadline.is_some_and(|dl| now >= dl) {
            self.stats
                .packets_dropped_expired
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        if !self.can_deliver(&req.target) {
            let outcome = self.scheduler.push_pending_handshake_at(req, now);
            if outcome.superseded_stale {
                self.stats
                    .packets_superseded_stale
                    .fetch_add(1, Ordering::Relaxed);
            }
            if outcome.expired_dropped > 0 {
                self.stats
                    .packets_dropped_expired
                    .fetch_add(outcome.expired_dropped, Ordering::Relaxed);
            }
            return;
        }
        self.schedule_or_send_ready(req);
    }

    fn schedule_or_send_ready(&mut self, req: OutboundRequest) {
        // Fast path: when no requests are backed up and the writer has immediate capacity,
        // encrypt and hand off directly without touching any staging queue.
        if !self.scheduler.has_ready() {
            if let Ok(permit) = self.data_wire_tx.clone().try_reserve_owned() {
                self.send_with_permit(&req, permit);
                return;
            }
        }

        let outcome = self.scheduler.push_ready_at(req, Instant::now());
        if outcome.superseded_stale {
            self.stats
                .packets_superseded_stale
                .fetch_add(1, Ordering::Relaxed);
        }
        if outcome.expired_dropped > 0 {
            self.stats
                .packets_dropped_expired
                .fetch_add(outcome.expired_dropped, Ordering::Relaxed);
        }
        self.sync_backlog();
    }

    /// Encodes, optionally LZ4-compresses, fragments, and computes GF(2⁸) Prefix UEP-FEC parity
    /// ONCE before sealing per peer (saving `N×` fragmentation & RS CPU on N-peer broadcasts).
    fn prepare_outbound(&mut self, req: &OutboundRequest) -> Option<PreparedPayload> {
        let encoded = match req.payload.encode() {
            Ok(b) => b,
            Err(err) => {
                warn!(%err, "failed encoding SemanticPayload");
                return None;
            }
        };

        let want_compress = (req.flags & FLAG_COMPRESSED) != 0;

        if encoded.len() <= self.config.max_fragment_payload {
            if want_compress {
                let compressed = lz4_flex::block::compress_prepend_size(&encoded);
                if compressed.len() < encoded.len() {
                    let payload_bytes = compressed.len();
                    return Some(PreparedPayload::Single {
                        flags: req.flags,
                        body: Bytes::from(compressed),
                        payload_bytes,
                        fragment_us: monotonic_now_us(),
                    });
                }
            }
            let payload_bytes = encoded.len();
            return Some(PreparedPayload::Single {
                flags: req.flags & !FLAG_COMPRESSED,
                body: encoded,
                payload_bytes,
                fragment_us: monotonic_now_us(),
            });
        }

        // Large payload: if CompleteOnly and compression requested, check if LZ4 fits in 1 frame.
        if want_compress
            && matches!(self.config.delivery_policy, DeliveryPolicy::CompleteOnly { .. })
        {
            let compressed = lz4_flex::block::compress_prepend_size(&encoded);
            if compressed.len() <= self.config.max_fragment_payload {
                let payload_bytes = compressed.len();
                return Some(PreparedPayload::Single {
                    flags: req.flags,
                    body: Bytes::from(compressed),
                    payload_bytes,
                    fragment_us: monotonic_now_us(),
                });
            }
        }

        let msg_id = self.next_msg_id;
        self.next_msg_id = self.next_msg_id.wrapping_add(1);
        let max_frag = self.config.max_fragment_payload;
        let frags = match split_payload_into_fragments(msg_id, &encoded, max_frag) {
            Ok(f) => f,
            Err(err) => {
                warn!(%err, "failed fragmenting large SemanticPayload");
                return None;
            }
        };

        let effective_fec = if let Some(fec_policy) = &self.policies.fec_policy {
            let backlog = self.scheduler.ready_backlog();
            let link_metrics = match req.target {
                SendTarget::Peer(id) => self
                    .peers
                    .get(&id)
                    .map(|p| p.telemetry.metrics(p.peer_node_id, backlog)),
                SendTarget::Broadcast => self
                    .peers
                    .values()
                    .map(|p| p.telemetry.metrics(p.peer_node_id, backlog))
                    .max_by(|a, b| {
                        a.loss_rate
                            .total_cmp(&b.loss_rate)
                            .then_with(|| {
                                a.rx_burst_continuation_prob
                                    .total_cmp(&b.rx_burst_continuation_prob)
                            })
                            .then_with(|| a.srtt_ms.total_cmp(&b.srtt_ms))
                    }),
            };
            let ctx = FecDecisionContext {
                task_id: req.task_id,
                frag_total: frags.len().min(u16::MAX as usize) as u16,
                payload_bytes: encoded.len(),
                is_critical: (req.flags & FLAG_CRITICAL_CONTROL) != 0,
                priority: req.priority,
                remaining_budget: req
                    .deadline
                    .map(|dl| dl.saturating_duration_since(Instant::now())),
                link_metrics,
            };
            fec_policy.decide_fec(&ctx)
        } else {
            self.config.fec_config
        };

        let parity_shards = match effective_fec {
            Some(cfg) => match generate_prefix_fec_shards(msg_id, &encoded, max_frag, cfg) {
                Ok(p) => p,
                Err(err) => {
                    warn!(%err, "failed generating Prefix UEP-FEC parity shards");
                    Vec::new()
                }
            },
            None => Vec::new(),
        };

        Some(PreparedPayload::Fragmented {
            msg_id,
            flags: (req.flags & !FLAG_COMPRESSED) | FLAG_FRAGMENTED,
            frags,
            parity_shards,
            payload_bytes: encoded.len(),
            fragment_us: monotonic_now_us(),
        })
    }

    fn send_with_permit(&mut self, req: &OutboundRequest, permit: mpsc::OwnedPermit<WireBatch>) {
        if req.deadline.is_some_and(|dl| Instant::now() >= dl) {
            self.stats
                .packets_dropped_expired
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        let routing_policy = self.config.routing_policy;
        let skip_misaligned = self.config.skip_misaligned_broadcast;

        // Short-circuit BEFORE payload serialization / LZ4 compression if no peer is eligible.
        match req.target {
            SendTarget::Peer(target_id) => {
                if !self.peers.contains_key(&target_id) {
                    return;
                }
            }
            SendTarget::Broadcast => {
                if self.peers.is_empty() {
                    return;
                }
                let any_eligible = self.peers.values().any(|peer| {
                    should_route_broadcast(peer, req.task_id, routing_policy, skip_misaligned)
                });
                if !any_eligible {
                    self.stats
                        .packets_skipped_routing
                        .fetch_add(self.peers.len() as u64, Ordering::Relaxed);
                    return;
                }
            }
        }

        // Single-allocation fast path: uncompressed single-datagram send to a single peer
        // serializes the payload directly inside the final AEAD wire buffer (zero intermediate copy).
        let want_compress = (req.flags & FLAG_COMPRESSED) != 0;
        let use_tracked =
            self.policies.send_stage_hook.is_some() || self.policies.pacing_policy.is_some();
        if !want_compress && !use_tracked {
            let single_peer_id = match req.target {
                SendTarget::Peer(target_id) => Some(target_id),
                SendTarget::Broadcast if self.peers.len() == 1 => {
                    self.peers.keys().next().copied()
                }
                SendTarget::Broadcast => None,
            };
            if let Some(peer_id) = single_peer_id {
                if let Ok(encoded_len) = req.payload.encoded_len() {
                    if encoded_len <= self.config.max_fragment_payload {
                        if let Some(peer) = self.peers.get_mut(&peer_id) {
                            let ts = now_ms();
                            let my_node_id = self.my_node_id;
                            let flags = req.flags & !FLAG_COMPRESSED;
                            if let Some(seq) = peer.next_send_seq() {
                                let header =
                                    PacketHeader::new(flags, req.task_id, seq, ts, my_node_id);
                                match GuardedPacket::seal_aad_to_wire_with(
                                    &header.to_bytes(),
                                    encoded_len,
                                    |buf| req.payload.encode_into_unchecked(buf),
                                    &peer.send_cipher,
                                    seq,
                                ) {
                                    Ok(encrypted) => {
                                        permit.send(WireBatch::Single(WireFrame::EncryptedData {
                                            peer_addr: peer.peer_addr.clone(),
                                            packet: encrypted,
                                            count_message: true,
                                            is_control: false,
                                            count_control_frame: false,
                                        }));
                                        if self
                                            .config
                                            .key_rotation
                                            .and_then(|p| p.max_packets_per_session)
                                            .is_some()
                                        {
                                            self.maybe_trigger_key_rotations();
                                        }
                                        return;
                                    }
                                    Err(err) => {
                                        warn!(%err, "failed direct-sealing SemanticPacket");
                                        return;
                                    }
                                }
                            } else {
                                warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted; re-handshake required");
                                return;
                            }
                        }
                    }
                }
            }
        }

        let Some(prepared) = self.prepare_outbound(req) else {
            return;
        };
        let ts = now_ms();
        let my_node_id = self.my_node_id;

        let batch = if use_tracked {
            let mut frames = Vec::new();
            let mut stage_records = Vec::new();
            match req.target {
                SendTarget::Peer(target_id) => {
                    if let Some(peer) = self.peers.get_mut(&target_id) {
                        if let Some((mut pframes, rec)) = build_peer_wire_frames_tracked(
                            my_node_id,
                            peer,
                            req.task_id,
                            req.enqueue_us,
                            ts,
                            &prepared,
                        ) {
                            let count = pframes.len();
                            frames.append(&mut pframes);
                            stage_records.push((count, rec));
                        }
                    }
                }
                SendTarget::Broadcast => {
                    let mut skipped = 0u64;
                    for peer in self.peers.values_mut() {
                        if !should_route_broadcast(
                            peer,
                            req.task_id,
                            routing_policy,
                            skip_misaligned,
                        ) {
                            skipped += 1;
                            continue;
                        }
                        if let Some((mut pframes, rec)) = build_peer_wire_frames_tracked(
                            my_node_id,
                            peer,
                            req.task_id,
                            req.enqueue_us,
                            ts,
                            &prepared,
                        ) {
                            let count = pframes.len();
                            frames.append(&mut pframes);
                            stage_records.push((count, rec));
                        }
                    }
                    if skipped > 0 {
                        self.stats
                            .packets_skipped_routing
                            .fetch_add(skipped, Ordering::Relaxed);
                    }
                }
            }
            (!frames.is_empty()).then_some(WireBatch::Tracked {
                frames,
                deadline: req.deadline,
                stage_records,
            })
        } else {
            match req.target {
                SendTarget::Peer(target_id) => self.peers.get_mut(&target_id).and_then(|peer| {
                    build_peer_wire_batch(my_node_id, peer, req.task_id, ts, &prepared)
                }),
                SendTarget::Broadcast if self.peers.len() == 1 => {
                    self.peers.values_mut().next().and_then(|peer| {
                        build_peer_wire_batch(my_node_id, peer, req.task_id, ts, &prepared)
                    })
                }
                SendTarget::Broadcast => {
                    let mut frames = Vec::with_capacity(self.peers.len());
                    let mut skipped = 0u64;
                    for peer in self.peers.values_mut() {
                        if !should_route_broadcast(
                            peer,
                            req.task_id,
                            routing_policy,
                            skip_misaligned,
                        ) {
                            skipped += 1;
                            continue;
                        }
                        if let Some(peer_batch) =
                            build_peer_wire_batch(my_node_id, peer, req.task_id, ts, &prepared)
                        {
                            match peer_batch {
                                WireBatch::Single(f) => frames.push(f),
                                WireBatch::Many(mut v) => frames.append(&mut v),
                                WireBatch::Tracked {
                                    frames: mut v, ..
                                } => frames.append(&mut v),
                            }
                        }
                    }
                    if skipped > 0 {
                        self.stats
                            .packets_skipped_routing
                            .fetch_add(skipped, Ordering::Relaxed);
                    }
                    (!frames.is_empty()).then_some(WireBatch::Many(frames))
                }
            }
        };

        if let Some(batch) = batch {
            permit.send(batch);
            if self
                .config
                .key_rotation
                .and_then(|p| p.max_packets_per_session)
                .is_some()
            {
                self.maybe_trigger_key_rotations();
            }
        }
    }

    fn sync_peer_view(&self) {
        let snapshot: Vec<PeerViewSlot> = self
            .peers
            .values()
            .map(|p| PeerViewSlot {
                node_id: p.peer_node_id,
                peer_addr: p.peer_addr.clone(),
                established_at_ms: p.established_at_ms,
                last_seen_ms: Arc::clone(&p.last_seen_ms),
                semantic_profile: p.semantic_profile,
                alignment: p.alignment,
                subscribed_tasks: p.sorted_subscribed_tasks(),
            })
            .collect();
        let count = snapshot.len();
        if let Ok(mut guard) = self.peer_list.write() {
            *guard = snapshot;
        }
        self.stats
            .active_peers
            .store(count as u64, Ordering::Relaxed);
        let _ = self.ready_count_tx.send(count);
    }

    fn sync_link_metrics(&self) {
        let backlog = self.scheduler.ready_backlog();
        let snapshot: Vec<LinkMetrics> = self
            .peers
            .values()
            .map(|p| p.telemetry.metrics(p.peer_node_id, backlog))
            .collect();
        if let Ok(mut guard) = self.link_metrics.write() {
            *guard = snapshot;
        }
    }
}

#[inline]
fn should_route_broadcast(
    peer: &PeerSession,
    task_id: u32,
    routing_policy: RoutingPolicy,
    skip_misaligned: bool,
) -> bool {
    if skip_misaligned && !peer.alignment.is_aligned() {
        return false;
    }
    match routing_policy {
        RoutingPolicy::BroadcastAll => true,
        RoutingPolicy::SubscriptionAware {
            include_legacy_peers,
        } => match &peer.subscribed_tasks {
            Some(tasks) => tasks.contains(&task_id),
            None => include_legacy_peers,
        },
    }
}

fn build_peer_wire_batch(
    my_node_id: [u8; 32],
    peer: &mut PeerSession,
    task_id: u32,
    ts: u64,
    prepared: &PreparedPayload,
) -> Option<WireBatch> {
    match prepared {
        PreparedPayload::Single { flags, body, .. } => {
            let Some(seq) = peer.next_send_seq() else {
                warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted; re-handshake required");
                return None;
            };
            let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
            match GuardedPacket::seal_aad_to_wire(&header.to_bytes(), body, &peer.send_cipher, seq)
            {
                Ok(encrypted) => Some(WireBatch::Single(WireFrame::EncryptedData {
                    peer_addr: peer.peer_addr.clone(),
                    packet: encrypted,
                    count_message: true,
                    is_control: false,
                    count_control_frame: false,
                })),
                Err(err) => {
                    warn!(%err, "failed encrypting SemanticPacket");
                    None
                }
            }
        }
        PreparedPayload::Fragmented {
            flags,
            frags,
            parity_shards,
            ..
        } => {
            let mut frames = Vec::with_capacity(frags.len() + parity_shards.len());
            let last_idx = frags.len().saturating_sub(1);

            for (idx, frag_chunk) in frags.iter().enumerate() {
                let Some(seq) = peer.next_send_seq() else {
                    warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted during fragmentation");
                    return None;
                };
                let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
                match GuardedPacket::seal_aad_to_wire(
                    &header.to_bytes(),
                    frag_chunk,
                    &peer.send_cipher,
                    seq,
                ) {
                    Ok(encrypted) => frames.push(WireFrame::EncryptedData {
                        peer_addr: peer.peer_addr.clone(),
                        packet: encrypted,
                        count_message: idx == last_idx,
                        is_control: false,
                        count_control_frame: false,
                    }),
                    Err(err) => {
                        warn!(%err, "failed encrypting fragment");
                        return None;
                    }
                }
            }

            let parity_flags = (*flags & !FLAG_FRAGMENTED) | FLAG_FEC_PARITY;
            for parity_chunk in parity_shards {
                let Some(seq) = peer.next_send_seq() else {
                    warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted during FEC parity");
                    return None;
                };
                let header = PacketHeader::new(parity_flags, task_id, seq, ts, my_node_id);
                match GuardedPacket::seal_aad_to_wire(
                    &header.to_bytes(),
                    parity_chunk,
                    &peer.send_cipher,
                    seq,
                ) {
                    Ok(encrypted) => frames.push(WireFrame::EncryptedData {
                        peer_addr: peer.peer_addr.clone(),
                        packet: encrypted,
                        count_message: false,
                        is_control: false,
                        count_control_frame: false,
                    }),
                    Err(err) => {
                        warn!(%err, "failed encrypting FEC parity shard");
                        return None;
                    }
                }
            }

            (!frames.is_empty()).then_some(WireBatch::Many(frames))
        }
    }
}

fn build_peer_wire_frames_tracked(
    my_node_id: [u8; 32],
    peer: &mut PeerSession,
    task_id: u32,
    enqueue_us: u64,
    ts: u64,
    prepared: &PreparedPayload,
) -> Option<(Vec<WireFrame>, SendStageRecord)> {
    let first_seq = peer.send_seq;
    let batch = build_peer_wire_batch(my_node_id, peer, task_id, ts, prepared)?;
    let frames = match batch {
        WireBatch::Single(f) => vec![f],
        WireBatch::Many(v) => v,
        WireBatch::Tracked { frames, .. } => frames,
    };
    let (msg_id, data_fragments, fec_parity_shards, payload_bytes, fragment_us) = match prepared {
        PreparedPayload::Single {
            payload_bytes,
            fragment_us,
            ..
        } => (None, 1u16, 0u16, *payload_bytes, *fragment_us),
        PreparedPayload::Fragmented {
            msg_id,
            frags,
            parity_shards,
            payload_bytes,
            fragment_us,
            ..
        } => (
            Some(*msg_id),
            frags.len().min(u16::MAX as usize) as u16,
            parity_shards.len().min(u16::MAX as usize) as u16,
            *payload_bytes,
            *fragment_us,
        ),
    };
    let rec = SendStageRecord {
        target_node: peer.peer_node_id,
        task_id,
        sequence_id: first_seq,
        msg_id,
        data_fragments,
        fec_parity_shards,
        payload_bytes,
        wire_bytes: 0,
        enqueue_us,
        fragment_us,
        wire_tx_start_us: 0,
        wire_tx_end_us: 0,
    };
    Some((frames, rec))
}

#[inline]
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
