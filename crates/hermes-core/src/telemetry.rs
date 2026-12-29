//! Encrypted cross-layer link telemetry and Semantic Adaptive Bitrate (ABR) advice.
//!
//! Inspired by **GoAgentNet** (*arXiv:2512.01035*, Chen et al., 2025), this module exposes
//! real-time network observations (EWMA RTT, jitter, peer-observed loss rate, and outbound
//! queue backlog) upward to semantic encoders via [`LinkMetrics`] and [`LinkAdvice`].
//!
//! All [`TelemetryFrame`] probes and echoes travel inside AEAD-encrypted [`crate::FLAG_TELEMETRY`]
//! frames (`GuardedPacket<Encrypted>`), preventing unauthenticated downgrade attacks.
//!
//! # Example
//!
//! ```rust
//! use hermes_net_core::{compute_link_advice, RecommendedQuantize, TelemetryFrame};
//!
//! let probe = TelemetryFrame {
//!     is_echo: false,
//!     probe_id: 1,
//!     echo_ts_ms: 1_700_000_000_000,
//!     rx_loss_ppm: 0,
//!     rx_packets_delta: 0,
//! };
//! let bytes = probe.encode();
//! assert_eq!(TelemetryFrame::decode(&bytes).expect("decode"), probe);
//! ```

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};

/// Fixed big-endian wire length in bytes of a decrypted [`TelemetryFrame`].
pub const TELEMETRY_FRAME_LEN: usize = 24;

/// BBR-style windowed baseline horizon (milliseconds) before refreshing `min_rtt_ms`.
const MIN_RTT_WINDOW_MS: u64 = 10_000;

/// Default packet reordering tolerance horizon for [`BurstLossEstimator`] before committing a
/// sequence slot as erased.
pub const DEFAULT_BURST_REORDER_HORIZON: u8 = 8;

/// Default exponential forgetting factor per observed sequence slot in [`BurstLossEstimator`].
pub const DEFAULT_BURST_DECAY: f64 = 0.995;

/// Online burst-loss & temporal correlation snapshot produced by [`BurstLossEstimator`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct BurstLossSnapshot {
    /// Observed marginal packet loss rate $\hat{p}_{\text{loss}} \in [0, 1]$.
    pub loss_rate: f32,
    /// Conditional burst-continuation probability $\hat{p}_{B \mid B} = P(X_{t+1}=1 \mid X_t=1)$.
    pub p_bad_given_bad: f32,
    /// Conditional loss-entry probability $\hat{p}_{B \mid G} = P(X_{t+1}=1 \mid X_t=0)$.
    pub p_bad_given_good: f32,
    /// Online estimated mean consecutive loss burst length $\hat{L}_{\text{burst}}$.
    pub mean_burst_len: f32,
    /// Online lag-1 loss autocorrelation $\hat{\rho}_1 = \hat{p}_{B \mid B} - \hat{p}_{B \mid G} \in [-1, 1]$.
    pub lag1_autocorr: f32,
    /// Longest consecutive loss burst length observed since creation/reset.
    pub max_burst_len: u32,
    /// Total committed packet sequence slots observed.
    pub observed_packets: u64,
}

/// Online reorder-tolerant estimator of correlated burst packet loss.
///
/// Distinguishes i.i.d. random erasures ($\hat{\rho}_1 \approx 0, \hat{p}_{B\mid B} \approx \hat{p}_{\text{loss}}$)
/// from correlated wireless bursts ($\hat{\rho}_1 \gg 0, \hat{p}_{B\mid B} \gg \hat{p}_{\text{loss}}$),
/// enabling RS-FEC and ABR policies to react to burst structure rather than average loss alone.
#[derive(Debug, Clone)]
pub struct BurstLossEstimator {
    reorder_horizon: u8,
    decay: f64,
    initialized: bool,
    highest_seq: u64,
    next_commit_seq: u64,
    bitmap: u64,
    has_prev: bool,
    prev_lost: bool,
    n00: f64,
    n01: f64,
    n10: f64,
    n11: f64,
    current_burst: u32,
    max_burst_len: u32,
    observed_packets: u64,
    observed_losses: u64,
}

impl Default for BurstLossEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl BurstLossEstimator {
    /// Creates an online [`BurstLossEstimator`] with default reorder tolerance (`8` packets) and
    /// exponential forgetting factor (`0.995`).
    pub fn new() -> Self {
        Self::with_config(DEFAULT_BURST_REORDER_HORIZON, DEFAULT_BURST_DECAY)
    }

    /// Creates an online [`BurstLossEstimator`] with explicit `reorder_horizon` (`0..=48`) and
    /// per-slot exponential decay factor `decay` in `(0.5, 1.0]`.
    pub fn with_config(reorder_horizon: u8, decay: f64) -> Self {
        Self {
            reorder_horizon: reorder_horizon.min(48),
            decay: if decay.is_finite() {
                decay.clamp(0.5, 1.0)
            } else {
                DEFAULT_BURST_DECAY
            },
            initialized: false,
            highest_seq: 0,
            next_commit_seq: 0,
            bitmap: 0,
            has_prev: false,
            prev_lost: false,
            n00: 0.0,
            n01: 0.0,
            n10: 0.0,
            n11: 0.0,
            current_burst: 0,
            max_burst_len: 0,
            observed_packets: 0,
            observed_losses: 0,
        }
    }

    /// Directly incorporates one ordered slot outcome (`lost == true` means erased).
    pub fn record_outcome(&mut self, lost: bool) {
        self.observed_packets = self.observed_packets.saturating_add(1);
        if lost {
            self.observed_losses = self.observed_losses.saturating_add(1);
            self.current_burst = self.current_burst.saturating_add(1);
            if self.current_burst > self.max_burst_len {
                self.max_burst_len = self.current_burst;
            }
        } else {
            self.current_burst = 0;
        }

        if self.has_prev {
            if self.decay < 1.0 {
                self.n00 *= self.decay;
                self.n01 *= self.decay;
                self.n10 *= self.decay;
                self.n11 *= self.decay;
            }
            match (self.prev_lost, lost) {
                (false, false) => self.n00 += 1.0,
                (false, true) => self.n01 += 1.0,
                (true, false) => self.n10 += 1.0,
                (true, true) => self.n11 += 1.0,
            }
        }
        self.prev_lost = lost;
        self.has_prev = true;
    }

    /// Incorporates an authenticated monotonic inbound wire sequence number, tolerating packet
    /// reordering up to `reorder_horizon` slots before declaring an unreceived sequence lost.
    pub fn record_seq(&mut self, seq: u64) {
        if !self.initialized {
            self.initialized = true;
            self.highest_seq = seq;
            self.next_commit_seq = seq;
            self.bitmap = 1;
            return;
        }

        if seq > self.highest_seq {
            let shift = seq - self.highest_seq;
            let horizon = u64::from(self.reorder_horizon);
            if shift >= 64 {
                // Commit all buffered slots in the old window first.
                while self.next_commit_seq <= self.highest_seq {
                    let offset = self.highest_seq - self.next_commit_seq;
                    let received = offset < 64 && ((self.bitmap >> offset) & 1) == 1;
                    self.record_outcome(!received);
                    self.next_commit_seq += 1;
                }
                // Fill the unreceived gap up to `seq - horizon` (bounded to protect CPU on huge jumps).
                let target_commit = seq.saturating_sub(horizon);
                let gap = target_commit.saturating_sub(self.next_commit_seq).min(1024);
                for _ in 0..gap {
                    self.record_outcome(true);
                }
                self.highest_seq = seq;
                self.next_commit_seq = target_commit;
                self.bitmap = 1;
            } else {
                self.highest_seq = seq;
                self.bitmap = (self.bitmap << shift) | 1;
                let commit_limit = self.highest_seq.saturating_sub(horizon);
                while self.next_commit_seq < commit_limit {
                    let offset = self.highest_seq - self.next_commit_seq;
                    let received = offset < 64 && ((self.bitmap >> offset) & 1) == 1;
                    self.record_outcome(!received);
                    self.next_commit_seq += 1;
                }
            }
        } else if seq >= self.next_commit_seq {
            let offset = self.highest_seq - seq;
            if offset < 64 {
                self.bitmap |= 1u64 << offset;
            }
        }
    }

    /// Commits all remaining buffered sequence slots up to `highest_seq` (useful at stream end or
    /// in offline unit tests).
    pub fn flush_horizon(&mut self) {
        if !self.initialized {
            return;
        }
        while self.next_commit_seq <= self.highest_seq {
            let offset = self.highest_seq - self.next_commit_seq;
            let received = offset < 64 && ((self.bitmap >> offset) & 1) == 1;
            self.record_outcome(!received);
            self.next_commit_seq += 1;
        }
    }

    /// Computes a [`BurstLossSnapshot`] from the currently committed transition counts.
    pub fn snapshot(&self) -> BurstLossSnapshot {
        let total_trans = self.n00 + self.n01 + self.n10 + self.n11;
        let from_good = self.n00 + self.n01;
        let from_bad = self.n10 + self.n11;

        let p_bb = if from_bad > 1e-9 {
            (self.n11 / from_bad).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p_bg = if from_good > 1e-9 {
            (self.n01 / from_good).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let loss_rate = if total_trans > 1e-9 {
            ((self.n01 + self.n11) / total_trans).clamp(0.0, 1.0)
        } else if self.observed_packets > 0 {
            (self.observed_losses as f64 / self.observed_packets as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_burst_len = if from_bad > 1e-9 {
            if p_bb >= 0.999 {
                self.max_burst_len.max(1) as f64
            } else {
                1.0 / (1.0 - p_bb)
            }
        } else if self.observed_losses > 0 {
            self.max_burst_len.max(1) as f64
        } else {
            0.0
        };
        let lag1_autocorr = if from_bad > 1e-9 && from_good > 1e-9 {
            (p_bb - p_bg).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        BurstLossSnapshot {
            loss_rate: loss_rate as f32,
            p_bad_given_bad: p_bb as f32,
            p_bad_given_good: p_bg as f32,
            mean_burst_len: mean_burst_len as f32,
            lag1_autocorr: lag1_autocorr as f32,
            max_burst_len: self.max_burst_len,
            observed_packets: self.observed_packets,
        }
    }
}

/// Compact 24-byte big-endian control frame carried inside AEAD-encrypted `FLAG_TELEMETRY` packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetryFrame {
    /// `false` for an outbound probe, `true` for the peer's encrypted echo reply.
    pub is_echo: bool,
    /// Monotonic per-peer probe identifier.
    pub probe_id: u32,
    /// Sender UNIX timestamp in milliseconds echoed verbatim to compute round-trip latency.
    pub echo_ts_ms: u64,
    /// Receiver's observed inbound packet loss rate from this peer in parts-per-million (`0..=1_000_000`).
    pub rx_loss_ppm: u32,
    /// Number of authenticated inbound packets observed by the receiver during the loss window.
    pub rx_packets_delta: u32,
}

impl TelemetryFrame {
    /// Serializes the telemetry frame into its exact 24-byte big-endian wire body.
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(TELEMETRY_FRAME_LEN);
        buf.put_u8(u8::from(self.is_echo));
        buf.put_slice(&[0u8; 3]);
        buf.put_u32(self.probe_id);
        buf.put_u64(self.echo_ts_ms);
        buf.put_u32(self.rx_loss_ppm.min(1_000_000));
        buf.put_u32(self.rx_packets_delta);
        buf.freeze()
    }

    /// Decodes a 24-byte big-endian telemetry frame from an AEAD-decrypted body.
    pub fn decode(body: &[u8]) -> HermesResult<Self> {
        if body.len() != TELEMETRY_FRAME_LEN {
            return Err(HermesError::MalformedPacket(format!(
                "invalid telemetry frame length: expected {TELEMETRY_FRAME_LEN}, got {}",
                body.len()
            )));
        }
        let is_echo = match body[0] {
            0 => false,
            1 => true,
            other => {
                return Err(HermesError::MalformedPacket(format!(
                    "invalid telemetry frame flag byte {other}"
                )));
            }
        };
        let probe_id = u32::from_be_bytes(body[4..8].try_into().expect("4 bytes"));
        let echo_ts_ms = u64::from_be_bytes(body[8..16].try_into().expect("8 bytes"));
        let rx_loss_ppm = u32::from_be_bytes(body[16..20].try_into().expect("4 bytes")).min(1_000_000);
        let rx_packets_delta = u32::from_be_bytes(body[20..24].try_into().expect("4 bytes"));

        Ok(Self {
            is_echo,
            probe_id,
            echo_ts_ms,
            rx_loss_ppm,
            rx_packets_delta,
        })
    }
}

/// Real-time per-peer network telemetry snapshot exported upward from [`crate::HermesPort`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LinkMetrics {
    /// Authenticated 32-byte Ed25519 Node ID of the peer.
    pub peer_node_id: [u8; 32],
    /// Smoothed round-trip time in milliseconds (EWMA).
    pub srtt_ms: f32,
    /// Windowed minimum observed RTT baseline in milliseconds (propagation floor estimate).
    pub min_rtt_ms: f32,
    /// Estimated queueing delay in milliseconds (`(srtt_ms - min_rtt_ms).max(0.0)`).
    pub queueing_delay_ms: f32,
    /// Smoothed round-trip jitter in milliseconds (EWMA absolute deviation).
    pub jitter_ms: f32,
    /// Peer-reported inbound packet loss fraction (`0.0..=1.0`).
    pub loss_rate: f32,
    /// Online estimated mean consecutive loss burst length on inbound traffic from this peer.
    pub rx_mean_burst_len: f32,
    /// Online estimated conditional burst continuation probability $\hat{p}_{B\mid B} \in [0, 1]$
    /// on inbound traffic from this peer.
    pub rx_burst_continuation_prob: f32,
    /// Online estimated lag-1 loss autocorrelation $\hat{\rho}_1 \in [-1, 1]$ on inbound traffic.
    pub rx_lag1_autocorr: f32,
    /// Current number of outbound messages waiting in the local scheduler.
    pub outbound_backlog: usize,
    /// Total number of authenticated telemetry echo samples incorporated so far.
    pub samples: u64,
}

impl LinkMetrics {
    /// Constructs a [`LinkMetrics`] snapshot (useful for offline ABR testing and simulations).
    #[inline]
    pub fn new(
        peer_node_id: [u8; 32],
        srtt_ms: f32,
        jitter_ms: f32,
        loss_rate: f32,
        outbound_backlog: usize,
        samples: u64,
    ) -> Self {
        Self {
            peer_node_id,
            srtt_ms,
            min_rtt_ms: srtt_ms,
            queueing_delay_ms: 0.0,
            jitter_ms,
            loss_rate,
            rx_mean_burst_len: 0.0,
            rx_burst_continuation_prob: 0.0,
            rx_lag1_autocorr: 0.0,
            outbound_backlog,
            samples,
        }
    }

    /// Enriches a [`LinkMetrics`] snapshot with `min_rtt_ms` baseline and online burst-loss
    /// telemetry (useful for offline FEC/ABR policy evaluation).
    #[inline]
    pub fn with_queue_and_burst(
        mut self,
        min_rtt_ms: f32,
        rx_mean_burst_len: f32,
        rx_burst_continuation_prob: f32,
        rx_lag1_autocorr: f32,
    ) -> Self {
        self.min_rtt_ms = min_rtt_ms.max(0.0);
        self.queueing_delay_ms = (self.srtt_ms - self.min_rtt_ms).max(0.0);
        self.rx_mean_burst_len = rx_mean_burst_len.max(0.0);
        self.rx_burst_continuation_prob = rx_burst_continuation_prob.clamp(0.0, 1.0);
        self.rx_lag1_autocorr = rx_lag1_autocorr.clamp(-1.0, 1.0);
        self
    }
}

/// Recommended tensor quantization tier computed by [`LinkAdvice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RecommendedQuantize {
    /// Full-precision 32-bit floating point (healthy low-loss link).
    Fp32,
    /// Half-precision IEEE 754 `FP16` (2× bandwidth reduction for moderate loss/congestion).
    Fp16,
    /// Symmetric per-tensor `QINT8` (~4× bandwidth reduction for degraded/lossy links).
    QInt8,
}

impl RecommendedQuantize {
    /// Returns the canonical string identifier compatible with `hermes-py` (`"fp32"`, `"fp16"`, `"int8"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::QInt8 => "int8",
        }
    }
}

/// Configurable thresholds and weights for queue- and congestion-aware Semantic ABR.
///
/// Inspired by **Queue-Aware SemCom** (*arXiv:2605.05514*, Sagduyu & Erpek, 2026), combining
/// local outbound scheduler backlog (`Q_k`) with RTT/jitter and peer-reported packet loss lets
/// semantic encoders downshift representation cost *before* queue buildup causes delay blow-up.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QueueAwareAbrConfig {
    /// Loss rate fraction triggering moderate compression (`FP16`, default `0.02`).
    pub moderate_loss: f32,
    /// Loss rate fraction triggering aggressive compression (`QINT8`, default `0.10`).
    pub severe_loss: f32,
    /// EWMA RTT in ms triggering moderate compression (default `50.0`).
    pub moderate_rtt_ms: f32,
    /// EWMA RTT in ms triggering aggressive compression (default `150.0`).
    pub severe_rtt_ms: f32,
    /// Outbound scheduler backlog triggering moderate compression (default `4`).
    pub moderate_backlog: usize,
    /// Outbound scheduler backlog triggering aggressive compression (default `16`).
    pub severe_backlog: usize,
    /// Relative weight assigned to normalized outbound backlog pressure (default `0.45`).
    pub backlog_weight: f32,
    /// Relative weight assigned to normalized loss-rate pressure (default `0.35`).
    pub loss_weight: f32,
    /// Relative weight assigned to normalized RTT+jitter pressure (default `0.20`).
    pub rtt_weight: f32,
}

impl Default for QueueAwareAbrConfig {
    fn default() -> Self {
        Self {
            moderate_loss: 0.02,
            severe_loss: 0.10,
            moderate_rtt_ms: 50.0,
            severe_rtt_ms: 150.0,
            moderate_backlog: 4,
            severe_backlog: 16,
            backlog_weight: 0.45,
            loss_weight: 0.35,
            rtt_weight: 0.20,
        }
    }
}

/// Actionable cross-layer Semantic Adaptive Bitrate (ABR) recommendation for upper neural encoders.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LinkAdvice {
    /// Authenticated 32-byte Ed25519 Node ID of the peer this recommendation targets.
    pub peer_node_id: [u8; 32],
    /// Recommended online quantization tier (`Fp32`, `Fp16`, or `QInt8`).
    pub quantize: RecommendedQuantize,
    /// Recommended ISFR leading feature prefix retention ratio (`0.25..=1.0`).
    pub prefix_ratio: f32,
    /// Recommended Prefix UEP-FEC parity ratio (`0.0..=0.5`).
    pub fec_parity_ratio: f32,
    /// Continuous normalized congestion pressure score in `[0.0, 1.0]` combining outbound queue
    /// backlog, packet loss, and RTT/jitter.
    pub congestion_score: f32,
    /// Underlying measured [`LinkMetrics`] snapshot backing this recommendation.
    pub metrics: LinkMetrics,
}

/// Computes actionable [`LinkAdvice`] from a [`LinkMetrics`] snapshot using default
/// [`QueueAwareAbrConfig`] thresholds.
pub fn compute_link_advice(metrics: LinkMetrics) -> LinkAdvice {
    compute_link_advice_with_config(metrics, QueueAwareAbrConfig::default())
}

/// Computes actionable queue- and congestion-aware [`LinkAdvice`] using explicit
/// [`QueueAwareAbrConfig`] thresholds and weights.
pub fn compute_link_advice_with_config(
    metrics: LinkMetrics,
    config: QueueAwareAbrConfig,
) -> LinkAdvice {
    let loss_rate = if metrics.loss_rate.is_finite() {
        metrics.loss_rate.max(0.0)
    } else {
        0.0
    };
    let srtt_ms = if metrics.srtt_ms.is_finite() {
        metrics.srtt_ms.max(0.0)
    } else {
        0.0
    };
    let jitter_ms = if metrics.jitter_ms.is_finite() {
        metrics.jitter_ms.max(0.0)
    } else {
        0.0
    };

    let loss_p = (loss_rate / config.severe_loss.max(1e-4)).clamp(0.0, 1.0);
    let backlog_p =
        (metrics.outbound_backlog as f32 / config.severe_backlog.max(1) as f32).clamp(0.0, 1.0);
    let rtt_p = ((srtt_ms + 0.5 * jitter_ms) / config.severe_rtt_ms.max(1.0)).clamp(0.0, 1.0);

    let bw = config.backlog_weight.max(0.0);
    let lw = config.loss_weight.max(0.0);
    let rw = config.rtt_weight.max(0.0);
    let w_sum = (bw + lw + rw).max(1e-4);
    let congestion_score = ((bw * backlog_p + lw * loss_p + rw * rtt_p) / w_sum).clamp(0.0, 1.0);

    let (quantize, prefix_ratio, fec_parity_ratio) = if loss_rate >= config.severe_loss
        || metrics.outbound_backlog >= config.severe_backlog
        || srtt_ms >= config.severe_rtt_ms
        || congestion_score >= 0.70
    {
        (RecommendedQuantize::QInt8, 0.50, 0.50)
    } else if loss_rate >= config.moderate_loss
        || metrics.outbound_backlog >= config.moderate_backlog
        || srtt_ms >= config.moderate_rtt_ms
        || congestion_score >= 0.30
    {
        (RecommendedQuantize::Fp16, 0.75, 0.25)
    } else {
        (RecommendedQuantize::Fp32, 1.0, 0.0)
    };

    LinkAdvice {
        peer_node_id: metrics.peer_node_id,
        quantize,
        prefix_ratio,
        fec_parity_ratio,
        congestion_score,
        metrics,
    }
}

/// Aggregates per-peer [`LinkMetrics`] into a single multicast [`LinkAdvice`] targeting the
/// **RQ-NAC** (*arXiv:2610.10886*) receiver coverage quantile `coverage_quantile` in `(0.0, 1.0]`.
///
/// Uses linear-time `O(N)` selection (`select_nth_unstable_by`) to pick the
/// `ceil(coverage_quantile * N)`-th peer ranked from healthiest to most congested, preventing a
/// single extreme outlier from throttling the entire multicast group while protecting the target
/// coverage ratio.
pub fn compute_multicast_link_advice(
    metrics: &[LinkMetrics],
    coverage_quantile: f32,
    config: QueueAwareAbrConfig,
) -> Option<LinkAdvice> {
    if metrics.is_empty() {
        return None;
    }
    let mut advices: Vec<LinkAdvice> = metrics
        .iter()
        .copied()
        .map(|m| compute_link_advice_with_config(m, config))
        .collect();
    let q = if coverage_quantile.is_finite() {
        coverage_quantile.clamp(0.01, 1.0)
    } else {
        1.0
    };
    let idx = (((q * advices.len() as f32).ceil() as usize).saturating_sub(1))
        .min(advices.len() - 1);
    let (_, chosen, _) = advices.select_nth_unstable_by(idx, |a, b| {
        a.congestion_score
            .total_cmp(&b.congestion_score)
            .then_with(|| a.metrics.loss_rate.total_cmp(&b.metrics.loss_rate))
            .then_with(|| a.metrics.srtt_ms.total_cmp(&b.metrics.srtt_ms))
    });
    Some(*chosen)
}

/// Per-peer passive sequence-loss, online burst-loss & active EWMA/min-RTT tracker owned by `PortDriver`.
#[derive(Debug, Default)]
pub(crate) struct PeerTelemetryTracker {
    // Passive inbound sequence tracking (measuring peer -> local link loss & burst structure).
    rx_window_base_seq: Option<u64>,
    rx_highest_seq: u64,
    rx_window_received: u64,
    last_rx_loss_ppm: u32,
    burst_estimator: BurstLossEstimator,

    // Active probe / echo state (measuring local <-> peer RTT, queueing delay, and local -> peer loss).
    next_probe_id: u32,
    srtt_ms: f32,
    min_rtt_ms: f32,
    min_rtt_updated_ms: u64,
    jitter_ms: f32,
    peer_loss_rate: f32,
    samples: u64,
}

impl PeerTelemetryTracker {
    pub(crate) fn new() -> Self {
        Self {
            next_probe_id: 1,
            burst_estimator: BurstLossEstimator::new(),
            ..Self::default()
        }
    }

    /// Records an authenticated, replay-verified inbound packet sequence number.
    pub(crate) fn record_inbound_seq(&mut self, seq: u64) {
        self.burst_estimator.record_seq(seq);
        match self.rx_window_base_seq {
            None => {
                self.rx_window_base_seq = Some(seq);
                self.rx_highest_seq = seq;
                self.rx_window_received = 1;
            }
            Some(_) => {
                if seq > self.rx_highest_seq {
                    self.rx_highest_seq = seq;
                }
                self.rx_window_received = self.rx_window_received.saturating_add(1);
            }
        }
    }

    /// Computes and rolls over the passive inbound loss window `(loss_ppm, packets_received)`.
    fn sample_rx_loss_window(&mut self) -> (u32, u32) {
        let Some(base) = self.rx_window_base_seq else {
            return (self.last_rx_loss_ppm, 0);
        };
        let expected = self.rx_highest_seq.saturating_sub(base).saturating_add(1);
        if expected == 0 {
            return (self.last_rx_loss_ppm, 0);
        }
        let received = self.rx_window_received.min(expected);
        let lost = expected.saturating_sub(received);
        let loss_ppm = ((lost.saturating_mul(1_000_000)) / expected).min(1_000_000) as u32;
        self.last_rx_loss_ppm = loss_ppm;

        // Roll window forward once enough packets have been observed so recovery is visible promptly.
        let delta = self.rx_window_received.min(u32::MAX as u64) as u32;
        if expected >= 8 {
            self.rx_window_base_seq = Some(self.rx_highest_seq.saturating_add(1));
            self.rx_window_received = 0;
        }
        (loss_ppm, delta)
    }

    /// Creates an outbound encrypted telemetry probe for this peer without consuming the local
    /// inbound loss window (only echo replies report and roll the RX loss window).
    pub(crate) fn build_probe(&mut self, now_ms: u64) -> TelemetryFrame {
        let probe_id = self.next_probe_id;
        self.next_probe_id = self.next_probe_id.wrapping_add(1);
        TelemetryFrame {
            is_echo: false,
            probe_id,
            echo_ts_ms: now_ms,
            rx_loss_ppm: self.last_rx_loss_ppm,
            rx_packets_delta: 0,
        }
    }

    /// Creates an encrypted echo reply carrying the peer's probe timestamp and our observed loss.
    pub(crate) fn build_echo(&mut self, probe: &TelemetryFrame) -> TelemetryFrame {
        let (rx_loss_ppm, rx_packets_delta) = self.sample_rx_loss_window();
        TelemetryFrame {
            is_echo: true,
            probe_id: probe.probe_id,
            echo_ts_ms: probe.echo_ts_ms,
            rx_loss_ppm,
            rx_packets_delta,
        }
    }

    /// Incorporates an authenticated echo reply to update EWMA RTT, windowed `min_rtt`, queueing
    /// delay, jitter, and peer loss rate.
    pub(crate) fn record_echo(&mut self, echo: &TelemetryFrame, now_ms: u64) {
        let sample_rtt = now_ms.saturating_sub(echo.echo_ts_ms) as f32;
        let sample_loss = (echo.rx_loss_ppm as f32) / 1_000_000.0;

        if self.samples == 0 {
            self.srtt_ms = sample_rtt;
            self.min_rtt_ms = sample_rtt;
            self.min_rtt_updated_ms = now_ms;
            self.jitter_ms = 0.0;
            self.peer_loss_rate = sample_loss;
        } else {
            let err = (sample_rtt - self.srtt_ms).abs();
            self.jitter_ms = 0.75 * self.jitter_ms + 0.25 * err;
            self.srtt_ms = 0.80 * self.srtt_ms + 0.20 * sample_rtt;
            if sample_rtt <= self.min_rtt_ms
                || now_ms.saturating_sub(self.min_rtt_updated_ms) >= MIN_RTT_WINDOW_MS
            {
                self.min_rtt_ms = sample_rtt;
                self.min_rtt_updated_ms = now_ms;
            }
            if echo.rx_packets_delta > 0 || sample_loss > 0.0 {
                self.peer_loss_rate = 0.70 * self.peer_loss_rate + 0.30 * sample_loss;
            }
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Produces an immutable [`LinkMetrics`] snapshot for this peer.
    pub(crate) fn metrics(&self, peer_node_id: [u8; 32], outbound_backlog: usize) -> LinkMetrics {
        let burst = self.burst_estimator.snapshot();
        let queueing_delay_ms = if self.samples > 0 {
            (self.srtt_ms - self.min_rtt_ms).max(0.0)
        } else {
            0.0
        };
        LinkMetrics {
            peer_node_id,
            srtt_ms: self.srtt_ms,
            min_rtt_ms: self.min_rtt_ms,
            queueing_delay_ms,
            jitter_ms: self.jitter_ms,
            loss_rate: self.peer_loss_rate,
            rx_mean_burst_len: burst.mean_burst_len,
            rx_burst_continuation_prob: burst.p_bad_given_bad,
            rx_lag1_autocorr: burst.lag1_autocorr,
            outbound_backlog,
            samples: self.samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_frame_roundtrip_and_malformed_rejection() {
        let frame = TelemetryFrame {
            is_echo: true,
            probe_id: 99,
            echo_ts_ms: 1_700_000_123_456,
            rx_loss_ppm: 125_000,
            rx_packets_delta: 64,
        };
        let encoded = frame.encode();
        assert_eq!(encoded.len(), TELEMETRY_FRAME_LEN);
        let decoded = TelemetryFrame::decode(&encoded).expect("decode");
        assert_eq!(decoded, frame);

        assert!(TelemetryFrame::decode(&encoded[..10]).is_err());
    }

    #[test]
    fn passive_loss_tracker_and_abr_advice_tiers() {
        let mut rx = PeerTelemetryTracker::new();
        // Receive 80 out of 100 sequence numbers (20% loss).
        for seq in 1..=100u64 {
            if !seq.is_multiple_of(5) {
                rx.record_inbound_seq(seq);
            }
        }

        let mut tx = PeerTelemetryTracker::new();
        let probe = tx.build_probe(1_000);
        let echo = rx.build_echo(&probe);
        assert!((echo.rx_loss_ppm as f32 / 1_000_000.0 - 0.20).abs() < 0.02);

        tx.record_echo(&echo, 1_045); // 45 ms RTT, ~20% loss
        let metrics = tx.metrics([0xAA; 32], 0);
        assert_eq!(metrics.samples, 1);
        assert!((metrics.srtt_ms - 45.0).abs() < 0.1);
        assert!((metrics.loss_rate - 0.20).abs() < 0.02);

        let advice = compute_link_advice(metrics);
        assert_eq!(advice.quantize, RecommendedQuantize::QInt8);
        assert_eq!(advice.prefix_ratio, 0.50);
        assert_eq!(advice.fec_parity_ratio, 0.50);
    }

    #[test]
    fn outbound_probe_does_not_clobber_inbound_loss_window_before_echo() {
        let mut peer_b = PeerTelemetryTracker::new();
        // Drop seq 4, 8, 12, 16, 20 -> 5 lost out of 21 observed span (23.8% loss).
        for seq in 1..=21u64 {
            if !seq.is_multiple_of(4) {
                peer_b.record_inbound_seq(seq);
            }
        }
        // Peer B emits its own outbound probe before echoing Peer A's probe.
        let _b_probe = peer_b.build_probe(2_000);

        let a_probe = TelemetryFrame {
            is_echo: false,
            probe_id: 7,
            echo_ts_ms: 2_005,
            rx_loss_ppm: 0,
            rx_packets_delta: 0,
        };
        let echo = peer_b.build_echo(&a_probe);
        assert_eq!(echo.rx_packets_delta, 16);
        assert!((echo.rx_loss_ppm as f32 / 1_000_000.0 - (5.0 / 21.0)).abs() < 0.005);
    }

    #[test]
    fn burst_loss_estimator_distinguishes_iid_vs_burst_and_tolerates_reorder() {
        // 1. Reorder tolerance: swapping adjacent packets produces zero phantom loss.
        let mut reorder_est = BurstLossEstimator::with_config(4, 1.0);
        for seq in [1, 2, 3, 5, 4, 6, 8, 7, 9, 10, 11, 12] {
            reorder_est.record_seq(seq);
        }
        reorder_est.flush_horizon();
        let rs = reorder_est.snapshot();
        assert_eq!(rs.loss_rate, 0.0);
        assert_eq!(rs.max_burst_len, 0);

        // 2. Correlated burst loss (4-packet bursts every 40 packets -> 10% loss, mean_burst = 4.0, p_bb = 0.75).
        let mut burst_est = BurstLossEstimator::with_config(4, 1.0);
        for seq in 1..=400u64 {
            let phase = (seq - 1) % 40;
            if !(10..14).contains(&phase) {
                burst_est.record_seq(seq);
            }
        }
        burst_est.flush_horizon();
        let bs = burst_est.snapshot();
        assert!((bs.loss_rate - 0.10).abs() < 0.01, "got {}", bs.loss_rate);
        assert!((bs.p_bad_given_bad - 0.75).abs() < 0.02, "got {}", bs.p_bad_given_bad);
        assert!((bs.mean_burst_len - 4.0).abs() < 0.15, "got {}", bs.mean_burst_len);
        assert!(bs.lag1_autocorr > 0.65, "expected high autocorr, got {}", bs.lag1_autocorr);
        assert_eq!(bs.max_burst_len, 4);

        // 3. Isolated 1-packet drops every 10 packets -> same 10% loss, but mean_burst = 1.0, p_bb = 0.0!
        let mut iso_est = BurstLossEstimator::with_config(4, 1.0);
        for seq in 1..=400u64 {
            if !seq.is_multiple_of(10) {
                iso_est.record_seq(seq);
            }
        }
        iso_est.flush_horizon();
        let is = iso_est.snapshot();
        assert!((is.loss_rate - 0.10).abs() < 0.01);
        assert_eq!(is.p_bad_given_bad, 0.0);
        assert!((is.mean_burst_len - 1.0).abs() < 0.05);
        assert!(is.lag1_autocorr <= 0.0);
    }

    #[test]
    fn min_rtt_and_queueing_delay_track_congestion_and_window_refresh() {
        let mut tx = PeerTelemetryTracker::new();
        // Baseline propagation RTT = 20ms
        let e1 = TelemetryFrame {
            is_echo: true,
            probe_id: 1,
            echo_ts_ms: 1_000,
            rx_loss_ppm: 0,
            rx_packets_delta: 10,
        };
        tx.record_echo(&e1, 1_020);
        let m1 = tx.metrics([1u8; 32], 0);
        assert!((m1.min_rtt_ms - 20.0).abs() < 0.1);
        assert_eq!(m1.queueing_delay_ms, 0.0);

        // Congestion spikes RTT to 70ms -> srtt rises while min_rtt remains 20ms.
        for i in 2..=6u32 {
            let e = TelemetryFrame {
                is_echo: true,
                probe_id: i,
                echo_ts_ms: 1_000 + u64::from(i) * 100,
                rx_loss_ppm: 0,
                rx_packets_delta: 10,
            };
            tx.record_echo(&e, 1_000 + u64::from(i) * 100 + 70);
        }
        let m2 = tx.metrics([1u8; 32], 4);
        assert!((m2.min_rtt_ms - 20.0).abs() < 0.1);
        assert!(
            m2.queueing_delay_ms > 25.0,
            "expected queueing_delay > 25ms, got {}",
            m2.queueing_delay_ms
        );

        // After MIN_RTT_WINDOW_MS elapses on a permanently longer path (45ms), min_rtt refreshes.
        let e_late = TelemetryFrame {
            is_echo: true,
            probe_id: 7,
            echo_ts_ms: 20_000,
            rx_loss_ppm: 0,
            rx_packets_delta: 10,
        };
        tx.record_echo(&e_late, 20_045);
        let m3 = tx.metrics([1u8; 32], 0);
        assert!((m3.min_rtt_ms - 45.0).abs() < 0.1);
    }
}
