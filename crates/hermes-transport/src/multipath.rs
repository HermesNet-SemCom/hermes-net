//! Composable multi-path transport with automatic failover and selective critical-control
//! redundancy (`MultiPathTransport`).
//!
//! Inspired by **LLM-MHPSC** (*arXiv:2607.15297*, selective parallel link activation) and
//! **DuoMind** (*arXiv:2610.02161*, safety-critical multi-robot coordination messages),
//! `MultiPathTransport` aggregates multiple independent [`Transport`] links (e.g., Wi-Fi + 5G
//! UDP, Direct + Relay, or dual simulated wireless channels):
//!
//! - **Bulk Semantic Streams**: Routed over the highest-priority healthy path (`ActiveStandby`)
//!   or distributed across healthy paths (`RoundRobin`), failing over immediately when consecutive
//!   send errors exceed [`MultiPathConfig::failover_error_threshold`] or when a path is marked
//!   unhealthy.
//! - **Critical Control Redundancy**: When [`MultiPathConfig::duplicate_critical_control`] is
//!   enabled (default `true`), Hermes-Net frames carrying `FLAG_CRITICAL_CONTROL` (header byte 3,
//!   bit `0x02`) are concurrently transmitted across up to [`MultiPathConfig::max_critical_redundancy`]
//!   healthy paths. Because Hermes-Net's receiver enforces per-peer 64-bit `ReplayFilter`
//!   deduplication over AEAD-authenticated sequence IDs, the fastest copy is delivered immediately
//!   and duplicates are silently discarded at zero application cost.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use bytes::Bytes;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, trace};

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Hermes-Net wire magic bytes (`"HN"`).
const HERMES_MAGIC_HI: u8 = 0x48;
const HERMES_MAGIC_LO: u8 = 0x4E;
/// Wire header bit 1 (`FLAG_CRITICAL_CONTROL`) in plaintext AAD byte 3.
const HERMES_FLAG_CRITICAL_CONTROL: u8 = 0x02;

/// Scheduling policy governing how [`MultiPathTransport`] selects paths for non-critical traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MultiPathPolicy {
    /// Route standard packets to the highest-priority healthy path; fail over automatically on
    /// errors or explicit health downgrades.
    #[default]
    ActiveStandby,
    /// Spread standard packets across all currently healthy paths in round-robin order.
    RoundRobin,
}

/// Configuration for [`MultiPathTransport`].
#[derive(Debug, Clone)]
pub struct MultiPathConfig {
    /// Scheduling policy for normal (non-critical) frames (`ActiveStandby` default).
    pub policy: MultiPathPolicy,
    /// When `true` (default), concurrently duplicate `FLAG_CRITICAL_CONTROL` frames across up to
    /// `max_critical_redundancy` healthy paths.
    pub duplicate_critical_control: bool,
    /// Maximum number of healthy paths used simultaneously for a duplicated critical frame (`2` default).
    pub max_critical_redundancy: usize,
    /// Number of consecutive `send_packet` errors before automatically marking a path unhealthy (`2` default).
    pub failover_error_threshold: u32,
    /// Bounded inbound channel capacity multiplexing received datagrams from all paths (`1024` default).
    pub inbound_channel_capacity: usize,
}

impl Default for MultiPathConfig {
    fn default() -> Self {
        Self {
            policy: MultiPathPolicy::ActiveStandby,
            duplicate_critical_control: true,
            max_critical_redundancy: 2,
            failover_error_threshold: 2,
            inbound_channel_capacity: 1024,
        }
    }
}

/// Per-path runtime telemetry snapshot exported by [`MultiPathTransport::stats`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PathStats {
    /// Human-readable path identifier (e.g. `"wifi"`, `"5g"`, `"relay"`).
    pub name: String,
    /// Path priority (lower index / higher priority preferred first under `ActiveStandby`).
    pub priority: u8,
    /// Whether this path is currently considered healthy for outbound transmission.
    pub healthy: bool,
    /// Total datagrams successfully sent over this path.
    pub packets_sent: u64,
    /// Total datagram send errors observed on this path.
    pub send_errors: u64,
    /// Total datagrams received from this path.
    pub packets_received: u64,
}

/// Aggregate multi-path telemetry snapshot exported by [`MultiPathTransport::stats`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct MultiPathStats {
    /// Per-path counters in priority order.
    pub paths: Vec<PathStats>,
    /// Total critical control frames duplicated across `>= 2` paths.
    pub critical_duplications: u64,
    /// Total automatic failovers triggered after a primary path failed or was marked unhealthy.
    pub failovers_triggered: u64,
}

/// Specification for a single transport path passed to [`MultiPathTransport::new`].
pub struct PathSpec {
    /// Human-readable label for observability (e.g. `"wifi"`, `"5g"`).
    pub name: String,
    /// Priority rank (higher value = higher preference under [`MultiPathPolicy::ActiveStandby`]).
    pub priority: u8,
    /// Underlying async [`Transport`] driver.
    pub transport: Arc<dyn Transport>,
}

impl PathSpec {
    /// Creates a new [`PathSpec`] with the given name, priority, and underlying transport.
    pub fn new(name: impl Into<String>, priority: u8, transport: Arc<dyn Transport>) -> Self {
        Self {
            name: name.into(),
            priority,
            transport,
        }
    }
}

struct PathSlot {
    name: String,
    priority: u8,
    transport: Arc<dyn Transport>,
    healthy: AtomicBool,
    consecutive_errors: AtomicU32,
    packets_sent: AtomicU64,
    send_errors: AtomicU64,
    packets_received: AtomicU64,
    /// Fast-path flag avoiding `RwLock` acquisition when no peer address overrides are configured.
    has_addr_overrides: AtomicBool,
    /// Optional per-path peer address rewrite table (`canonical_peer_addr -> path_peer_addr`).
    peer_addr_map: RwLock<HashMap<String, String>>,
}

impl PathSlot {
    #[inline]
    fn resolve_addr<'a>(&self, canonical: &'a str) -> Cow<'a, str> {
        if !self.has_addr_overrides.load(Ordering::Relaxed) {
            return Cow::Borrowed(canonical);
        }
        if let Ok(guard) = self.peer_addr_map.read() {
            if let Some(mapped) = guard.get(canonical) {
                return Cow::Owned(mapped.clone());
            }
        }
        Cow::Borrowed(canonical)
    }

    fn record_send_ok(&self) {
        self.packets_sent.fetch_add(1, Ordering::Relaxed);
        self.consecutive_errors.store(0, Ordering::Relaxed);
    }

    fn record_send_err(&self, threshold: u32) -> bool {
        self.send_errors.fetch_add(1, Ordering::Relaxed);
        let errs = self.consecutive_errors.fetch_add(1, Ordering::Relaxed) + 1;
        if errs >= threshold.max(1) {
            self.healthy.swap(false, Ordering::AcqRel)
        } else {
            false
        }
    }
}

struct ReaderGuard(Vec<JoinHandle<()>>);

impl Drop for ReaderGuard {
    fn drop(&mut self) {
        for h in &self.0 {
            h.abort();
        }
    }
}

/// Composable multi-path [`Transport`] aggregating multiple physical or overlay links with
/// automatic failover and selective `FLAG_CRITICAL_CONTROL` duplication.
#[derive(Clone)]
pub struct MultiPathTransport {
    paths: Arc<Vec<Arc<PathSlot>>>,
    config: MultiPathConfig,
    local_addr: String,
    rr_cursor: Arc<AtomicUsize>,
    critical_duplications: Arc<AtomicU64>,
    failovers_triggered: Arc<AtomicU64>,
    inbound_rx: Arc<tokio::sync::Mutex<mpsc::Receiver<(String, Bytes)>>>,
    _readers: Arc<ReaderGuard>,
}

impl std::fmt::Debug for MultiPathTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiPathTransport")
            .field("local_addr", &self.local_addr)
            .field("num_paths", &self.paths.len())
            .field("policy", &self.config.policy)
            .finish()
    }
}

impl MultiPathTransport {
    /// Creates a [`MultiPathTransport`] from one or more [`PathSpec`]s sorted by descending
    /// priority and launches background reader tasks multiplexing all paths into one stream.
    pub fn new(mut specs: Vec<PathSpec>, config: MultiPathConfig) -> TransportResult<Self> {
        if specs.is_empty() {
            return Err(TransportError::InvalidAddress {
                addr: "multipath".to_string(),
                reason: "MultiPathTransport requires at least one underlying path".to_string(),
            });
        }
        // Higher priority comes first; preserve caller order on ties.
        specs.sort_by_key(|a| std::cmp::Reverse(a.priority));

        let local_addr = specs[0].transport.local_addr()?;
        let cap = config.inbound_channel_capacity.max(16);
        let (inbound_tx, inbound_rx) = mpsc::channel(cap);

        let mut slots = Vec::with_capacity(specs.len());
        let mut handles = Vec::with_capacity(specs.len());

        for spec in specs {
            let slot = Arc::new(PathSlot {
                name: spec.name,
                priority: spec.priority,
                transport: spec.transport,
                healthy: AtomicBool::new(true),
                consecutive_errors: AtomicU32::new(0),
                packets_sent: AtomicU64::new(0),
                send_errors: AtomicU64::new(0),
                packets_received: AtomicU64::new(0),
                has_addr_overrides: AtomicBool::new(false),
                peer_addr_map: RwLock::new(HashMap::new()),
            });
            let reader_slot = Arc::clone(&slot);
            let tx = inbound_tx.clone();
            let handle = tokio::spawn(async move {
                loop {
                    match reader_slot.transport.recv_packet().await {
                        Ok((src, data)) => {
                            reader_slot.packets_received.fetch_add(1, Ordering::Relaxed);
                            reader_slot.consecutive_errors.store(0, Ordering::Relaxed);
                            reader_slot.healthy.store(true, Ordering::Release);
                            if tx.send((src, data)).await.is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            debug!(path = %reader_slot.name, %err, "MultiPathTransport path recv error");
                            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        }
                    }
                }
            });
            slots.push(slot);
            handles.push(handle);
        }

        Ok(Self {
            paths: Arc::new(slots),
            config,
            local_addr,
            rr_cursor: Arc::new(AtomicUsize::new(0)),
            critical_duplications: Arc::new(AtomicU64::new(0)),
            failovers_triggered: Arc::new(AtomicU64::new(0)),
            inbound_rx: Arc::new(tokio::sync::Mutex::new(inbound_rx)),
            _readers: Arc::new(ReaderGuard(handles)),
        })
    }

    /// Manually sets the health state of the path named `path_name` (e.g., from an external link
    /// monitor or handover controller). Returns `true` if a matching path was found.
    pub fn set_path_healthy(&self, path_name: &str, healthy: bool) -> bool {
        for slot in self.paths.iter() {
            if slot.name == path_name {
                let prev = slot.healthy.swap(healthy, Ordering::AcqRel);
                if healthy {
                    slot.consecutive_errors.store(0, Ordering::Relaxed);
                } else if prev {
                    self.failovers_triggered.fetch_add(1, Ordering::Relaxed);
                }
                return true;
            }
        }
        false
    }

    /// Registers a per-path destination address override so sending to `canonical_peer_addr` over
    /// `path_name` routes to `path_peer_addr` (e.g. mapping a Wi-Fi IP to a secondary 5G IP).
    pub fn set_peer_path_addr(
        &self,
        path_name: &str,
        canonical_peer_addr: impl Into<String>,
        path_peer_addr: impl Into<String>,
    ) -> bool {
        for slot in self.paths.iter() {
            if slot.name == path_name {
                if let Ok(mut guard) = slot.peer_addr_map.write() {
                    guard.insert(canonical_peer_addr.into(), path_peer_addr.into());
                    slot.has_addr_overrides.store(true, Ordering::Release);
                    return true;
                }
            }
        }
        false
    }

    /// Returns a live snapshot of per-path health, packet counts, failovers, and critical
    /// duplications.
    pub fn stats(&self) -> MultiPathStats {
        let paths = self
            .paths
            .iter()
            .map(|slot| PathStats {
                name: slot.name.clone(),
                priority: slot.priority,
                healthy: slot.healthy.load(Ordering::Acquire),
                packets_sent: slot.packets_sent.load(Ordering::Relaxed),
                send_errors: slot.send_errors.load(Ordering::Relaxed),
                packets_received: slot.packets_received.load(Ordering::Relaxed),
            })
            .collect();
        MultiPathStats {
            paths,
            critical_duplications: self.critical_duplications.load(Ordering::Relaxed),
            failovers_triggered: self.failovers_triggered.load(Ordering::Relaxed),
        }
    }

    /// Renders multi-path counters and per-path health gauges in zero-dependency Prometheus /
    /// OpenMetrics 1.0 text exposition format.
    pub fn render_openmetrics(&self) -> String {
        use std::fmt::Write;
        let s = self.stats();
        let mut out = String::with_capacity(512 + s.paths.len() * 192);
        let _ = writeln!(
            out,
            "# HELP hermes_multipath_critical_duplications_total Critical control frames duplicated across parallel paths.\n\
             # TYPE hermes_multipath_critical_duplications_total counter\n\
             hermes_multipath_critical_duplications_total {}\n\
             # HELP hermes_multipath_failovers_total Automatic or manual path failovers triggered.\n\
             # TYPE hermes_multipath_failovers_total counter\n\
             hermes_multipath_failovers_total {}",
            s.critical_duplications, s.failovers_triggered
        );
        let _ = writeln!(
            out,
            "# HELP hermes_multipath_path_healthy Current path health state (1=healthy, 0=unhealthy).\n\
             # TYPE hermes_multipath_path_healthy gauge"
        );
        for p in &s.paths {
            let _ = writeln!(
                out,
                "hermes_multipath_path_healthy{{path=\"{}\"}} {}",
                p.name,
                u8::from(p.healthy)
            );
        }
        let _ = writeln!(
            out,
            "# HELP hermes_multipath_packets_sent_total Datagrams sent per path.\n\
             # TYPE hermes_multipath_packets_sent_total counter"
        );
        for p in &s.paths {
            let _ = writeln!(
                out,
                "hermes_multipath_packets_sent_total{{path=\"{}\"}} {}",
                p.name, p.packets_sent
            );
        }
        let _ = writeln!(
            out,
            "# HELP hermes_multipath_send_errors_total Datagram send errors per path.\n\
             # TYPE hermes_multipath_send_errors_total counter"
        );
        for p in &s.paths {
            let _ = writeln!(
                out,
                "hermes_multipath_send_errors_total{{path=\"{}\"}} {}",
                p.name, p.send_errors
            );
        }
        let _ = writeln!(
            out,
            "# HELP hermes_multipath_packets_received_total Datagrams received per path.\n\
             # TYPE hermes_multipath_packets_received_total counter"
        );
        for p in &s.paths {
            let _ = writeln!(
                out,
                "hermes_multipath_packets_received_total{{path=\"{}\"}} {}",
                p.name, p.packets_received
            );
        }
        out
    }

    /// Populates a stack-resident index list (`[usize; 8]`) of healthy path indices with zero
    /// heap allocation on the common `<= 8` path case; falls back to all paths if none are healthy.
    #[inline]
    fn collect_candidate_paths(&self) -> ([usize; 8], usize) {
        let mut buf = [0usize; 8];
        let mut len = 0usize;
        for (i, s) in self.paths.iter().enumerate() {
            if s.healthy.load(Ordering::Acquire) && len < buf.len() {
                buf[len] = i;
                len += 1;
            }
        }
        if len == 0 {
            let n = self.paths.len().min(buf.len());
            for (i, slot) in buf.iter_mut().take(n).enumerate() {
                *slot = i;
            }
            len = n;
        }
        (buf, len)
    }

    async fn send_on_slot(&self, slot: &PathSlot, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        let dest = slot.resolve_addr(peer_addr);
        match slot.transport.send_packet(&dest, data).await {
            Ok(()) => {
                slot.record_send_ok();
                Ok(())
            }
            Err(err) => {
                if slot.record_send_err(self.config.failover_error_threshold) {
                    self.failovers_triggered.fetch_add(1, Ordering::Relaxed);
                }
                Err(err)
            }
        }
    }

    #[inline]
    fn is_critical_control_frame(data: &[u8]) -> bool {
        data.len() >= 4
            && data[0] == HERMES_MAGIC_HI
            && data[1] == HERMES_MAGIC_LO
            && (data[3] & HERMES_FLAG_CRITICAL_CONTROL) != 0
    }
}

#[async_trait]
impl Transport for MultiPathTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        let (candidates, cand_len) = self.collect_candidate_paths();

        // Selective redundant transmission for `FLAG_CRITICAL_CONTROL` frames across up to
        // `max_critical_redundancy` healthy paths (deduplicated zero-cost by receiver ReplayFilter).
        if self.config.duplicate_critical_control
            && Self::is_critical_control_frame(&data)
            && cand_len >= 2
            && self.config.max_critical_redundancy >= 2
        {
            let count = cand_len.min(self.config.max_critical_redundancy);
            let mut successes = 0usize;
            let mut last_err: Option<TransportError> = None;

            // Fire the primary + secondary paths truly concurrently via `tokio::join!` so a
            // stalled primary link can never delay the redundant backup copy.
            let (r0, r1) = tokio::join!(
                self.send_on_slot(&self.paths[candidates[0]], peer_addr, data.clone()),
                self.send_on_slot(&self.paths[candidates[1]], peer_addr, data.clone()),
            );
            for res in [r0, r1] {
                match res {
                    Ok(()) => successes += 1,
                    Err(err) => last_err = Some(err),
                }
            }
            for &idx in &candidates[2..count] {
                match self
                    .send_on_slot(&self.paths[idx], peer_addr, data.clone())
                    .await
                {
                    Ok(()) => successes += 1,
                    Err(err) => last_err = Some(err),
                }
            }

            if successes >= 2 {
                self.critical_duplications.fetch_add(1, Ordering::Relaxed);
            }
            return if successes > 0 {
                Ok(())
            } else {
                Err(last_err.expect("at least one error when successes == 0"))
            };
        }

        // Standard packet path selection with zero-allocation failover across remaining paths.
        let start = match self.config.policy {
            MultiPathPolicy::ActiveStandby => 0,
            MultiPathPolicy::RoundRobin => {
                self.rr_cursor.fetch_add(1, Ordering::Relaxed) % cand_len
            }
        };

        let mut last_err: Option<TransportError> = None;
        for step in 0..cand_len {
            let idx = candidates[(start + step) % cand_len];
            let slot = &self.paths[idx];
            match self.send_on_slot(slot, peer_addr, data.clone()).await {
                Ok(()) => {
                    if step > 0 {
                        trace!(path = %slot.name, "MultiPathTransport delivered via failover path");
                    }
                    return Ok(());
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.expect("at least one path attempted"))
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut rx = self.inbound_rx.lock().await;
        rx.recv().await.ok_or_else(|| {
            TransportError::RecvFailed(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "MultiPathTransport inbound channel closed",
            ))
        })
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_addr.clone())
    }

    fn direct_candidates(&self) -> Vec<String> {
        let mut out = Vec::new();
        for slot in self.paths.iter() {
            for cand in slot.transport.direct_candidates() {
                if !out.contains(&cand) {
                    out.push(cand);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inproc::LocalBus;

    #[tokio::test]
    async fn multipath_failover_and_critical_duplication() {
        let bus = LocalBus::new();
        let a_wifi = Arc::new(bus.bind("inproc://mp-a-wifi").expect("a wifi"));
        let a_5g = Arc::new(bus.bind("inproc://mp-a-5g").expect("a 5g"));
        let b_wifi = bus.bind("inproc://mp-b-wifi").expect("b wifi");
        let b_5g = bus.bind("inproc://mp-b-5g").expect("b 5g");

        let mp = MultiPathTransport::new(
            vec![
                PathSpec::new("wifi", 10, a_wifi),
                PathSpec::new("5g", 5, a_5g),
            ],
            MultiPathConfig::default(),
        )
        .expect("create multipath");
        assert!(mp.set_peer_path_addr("5g", "inproc://mp-b-wifi", "inproc://mp-b-5g"));

        // 1. Normal frame uses primary ("wifi") only.
        let normal = Bytes::from_static(b"HN\x01\x00normal-payload");
        mp.send_packet("inproc://mp-b-wifi", normal.clone())
            .await
            .expect("send normal");
        let (_, got) = b_wifi.recv_packet().await.expect("b_wifi recv");
        assert_eq!(got, normal);
        assert_eq!(mp.stats().paths[0].packets_sent, 1);
        assert_eq!(mp.stats().paths[1].packets_sent, 0);

        // 2. Critical control frame (`FLAG_CRITICAL_CONTROL = 0x02`) duplicates across BOTH paths!
        let critical = Bytes::from_static(b"HN\x01\x02critical-cmd");
        mp.send_packet("inproc://mp-b-wifi", critical.clone())
            .await
            .expect("send critical");
        let (_, g1) = b_wifi.recv_packet().await.expect("b_wifi critical");
        let (_, g2) = b_5g.recv_packet().await.expect("b_5g critical");
        assert_eq!(g1, critical);
        assert_eq!(g2, critical);
        assert_eq!(mp.stats().critical_duplications, 1);

        // 3. Marking primary unhealthy triggers instant failover to "5g".
        assert!(mp.set_path_healthy("wifi", false));
        let failover_pkt = Bytes::from_static(b"HN\x01\x00after-failover");
        mp.send_packet("inproc://mp-b-wifi", failover_pkt.clone())
            .await
            .expect("send failover");
        let (_, g3) = b_5g.recv_packet().await.expect("b_5g failover");
        assert_eq!(g3, failover_pkt);
        assert!(mp.stats().failovers_triggered >= 1);
    }
}
