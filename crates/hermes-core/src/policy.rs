//! Pluggable transmission, FEC, pacing, and fragment recovery policy traits for [`crate::HermesPort`].
//!
//! Inspired by Linux `tcp_congestion_ops`, this module decouples core protocol **mechanisms**
//! (AEAD sealing, replay defense, GF(2⁸) Cauchy RS coding, bounded reassembly) from research or
//! deployment **policies** (adaptive burst-aware FEC, custom fragment pacing, deadline-aware
//! partial recovery).
//!
//! Every trait ships with a zero-overhead default implementation matching `v1.0.0` behavior,
//! allowing upper-layer applications and academic studies to hot-swap policies via
//! [`PortPolicies`] and [`crate::HermesPort::spawn_with_policies`] without forking `hermes-net-core`.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::fec::FecConfig;
use crate::fragment::DeliveryPolicy;
use crate::observability::SendStageHook;
use crate::port::FragmentPacingConfig;
use crate::telemetry::LinkMetrics;

/// Contextual inputs supplied to [`FecPolicy::decide_fec`] before encoding a fragmented message.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FecDecisionContext {
    /// Target semantic task domain identifier.
    pub task_id: u32,
    /// Number of data fragments comprising this message (`>= 2`).
    pub frag_total: u16,
    /// Serialized (and optionally compressed) payload byte length.
    pub payload_bytes: usize,
    /// `true` if `FLAG_CRITICAL_CONTROL` is set.
    pub is_critical: bool,
    /// Numeric scheduling priority (`0..=255`).
    pub priority: u8,
    /// Remaining monotonic deadline budget before expiration (`None` if no deadline set).
    pub remaining_budget: Option<Duration>,
    /// Representative peer [`LinkMetrics`] snapshot (includes `loss_rate`, `queueing_delay_ms`,
    /// `rx_mean_burst_len`, and `rx_burst_continuation_prob` when available).
    pub link_metrics: Option<LinkMetrics>,
}

/// Pluggable Prefix UEP-FEC selection policy invoked per fragmented outbound message.
pub trait FecPolicy: Send + Sync {
    /// Returns the [`FecConfig`] to apply for this fragmented message, or `None` to bypass FEC.
    fn decide_fec(&self, ctx: &FecDecisionContext) -> Option<FecConfig>;
}

/// Default static [`FecPolicy`] reproducing `HermesPortConfig::fec_config` behavior.
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticFecPolicy(pub Option<FecConfig>);

impl FecPolicy for StaticFecPolicy {
    fn decide_fec(&self, _ctx: &FecDecisionContext) -> Option<FecConfig> {
        self.0
    }
}

/// Contextual inputs supplied to [`PacingPolicy::delay_after_send`] after each outbound datagram.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct PacingContext {
    /// Total datagrams (data fragments + FEC parity shards) in the current outbound batch.
    pub batch_len: usize,
    /// Zero-based index of the datagram just transmitted within the batch (`0..batch_len`).
    pub fragment_index: usize,
    /// Wire byte length of the datagram just transmitted.
    pub datagram_bytes: usize,
    /// `true` if this datagram belongs to the control/telemetry plane.
    pub is_control: bool,
    /// Remaining monotonic deadline budget (`None` if no deadline set).
    pub remaining_budget: Option<Duration>,
}

/// Pluggable outbound fragment pacing policy invoked by the dedicated wire-writer task.
pub trait PacingPolicy: Send + Sync {
    /// Returns the inter-datagram pause to sleep after transmitting `ctx.fragment_index`, or
    /// [`Duration::ZERO`] for unthrottled transmission.
    fn delay_after_send(&self, ctx: &PacingContext) -> Duration;
}

/// Default cooperative burst [`PacingPolicy`] matching [`FragmentPacingConfig`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BurstPacingPolicy(pub Option<FragmentPacingConfig>);

impl PacingPolicy for BurstPacingPolicy {
    fn delay_after_send(&self, ctx: &PacingContext) -> Duration {
        let Some(cfg) = self.0 else {
            return Duration::ZERO;
        };
        let sent = ctx.fragment_index + 1;
        if sent < ctx.batch_len
            && cfg.burst_fragments > 0
            && sent.is_multiple_of(cfg.burst_fragments)
        {
            cfg.pace_delay
        } else {
            Duration::ZERO
        }
    }
}

/// Contextual state supplied to [`RecoveryPolicy::decide_recovery`] for an incomplete fragmented
/// message in [`crate::ReassemblyBuffer`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RecoveryContext {
    /// Semantic task domain carried in the first fragment header.
    pub task_id: u32,
    /// `true` if `FLAG_CRITICAL_CONTROL` is set (critical frames must never be partially delivered).
    pub is_critical: bool,
    /// Distinct data fragments currently available (received + FEC recovered).
    pub received_fragments: u16,
    /// Total data fragments comprising the complete message.
    pub total_fragments: u16,
    /// Length of the intact contiguous leading fragment prefix (`0..k`).
    pub contiguous_prefix_fragments: u16,
    /// Number of fragments reconstructed zero-RTT via Prefix UEP-FEC.
    pub fec_recovered_fragments: u16,
    /// Contiguous prefix length of the last partial snapshot emitted (`0` if none yet).
    pub last_emitted_prefix_fragments: u16,
    /// Elapsed time since the first fragment or FEC parity shard of this message arrived.
    pub elapsed: Duration,
    /// `true` when invoked from `flush_expired` after the configured `assembly_timeout` elapsed.
    pub timed_out: bool,
}

/// Decision returned by [`RecoveryPolicy::decide_recovery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecoveryAction {
    /// Keep waiting for additional fragments or FEC parity shards without emitting yet.
    Wait,
    /// Emit an intermediate partial `LatentTensor` snapshot (`is_partial = true`) while retaining
    /// the in-flight entry for future refinements or complete delivery.
    EmitPartialKeep,
    /// Emit a final partial `LatentTensor` snapshot (`is_partial = true`) and evict the entry.
    EmitPartialAndEvict,
    /// Drop and evict the incomplete entry without delivering.
    DropEvict,
}

/// Pluggable receiver-side fragment recovery / partial-delivery policy.
///
/// Critical control frames (`ctx.is_critical == true`) are always enforced complete-only by the
/// runtime regardless of the policy return value.
pub trait RecoveryPolicy: Send + Sync {
    /// Evaluates whether an incomplete fragmented message should wait, emit a partial prefix
    /// snapshot, or be evicted.
    fn decide_recovery(&self, ctx: &RecoveryContext) -> RecoveryAction;
}

/// Default [`RecoveryPolicy`] reproducing standard [`DeliveryPolicy`] (`CompleteOnly`,
/// `PrefixPartial`, `ProgressivePrefix`) behavior identically.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultRecoveryPolicy(pub DeliveryPolicy);

impl RecoveryPolicy for DefaultRecoveryPolicy {
    fn decide_recovery(&self, ctx: &RecoveryContext) -> RecoveryAction {
        if ctx.is_critical {
            return if ctx.timed_out {
                RecoveryAction::DropEvict
            } else {
                RecoveryAction::Wait
            };
        }
        let total = ctx.total_fragments.max(1) as f32;
        let prefix = ctx.contiguous_prefix_fragments;
        let ratio = (prefix as f32) / total;

        match self.0 {
            DeliveryPolicy::CompleteOnly { .. } => {
                if ctx.timed_out {
                    RecoveryAction::DropEvict
                } else {
                    RecoveryAction::Wait
                }
            }
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio, ..
            } => {
                if !ctx.timed_out {
                    return RecoveryAction::Wait;
                }
                let min_r = if min_prefix_ratio.is_finite() {
                    min_prefix_ratio.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if prefix >= 1 && prefix > ctx.last_emitted_prefix_fragments && ratio >= min_r {
                    RecoveryAction::EmitPartialAndEvict
                } else {
                    RecoveryAction::DropEvict
                }
            }
            DeliveryPolicy::ProgressivePrefix {
                min_prefix_ratio,
                step_ratio,
                ..
            } => {
                let min_r = if min_prefix_ratio.is_finite() {
                    min_prefix_ratio.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if ctx.timed_out {
                    if prefix >= 1 && prefix > ctx.last_emitted_prefix_fragments && ratio >= min_r {
                        RecoveryAction::EmitPartialAndEvict
                    } else {
                        RecoveryAction::DropEvict
                    }
                } else {
                    if prefix == 0
                        || prefix >= ctx.total_fragments
                        || prefix <= ctx.last_emitted_prefix_fragments
                        || ratio < min_r
                    {
                        return RecoveryAction::Wait;
                    }
                    if ctx.last_emitted_prefix_fragments > 0 {
                        let step_r = if step_ratio.is_finite() {
                            step_ratio.clamp(0.0, 1.0)
                        } else {
                            0.25
                        };
                        let delta_ratio =
                            ((prefix - ctx.last_emitted_prefix_fragments) as f32) / total;
                        if delta_ratio < step_r {
                            return RecoveryAction::Wait;
                        }
                    }
                    RecoveryAction::EmitPartialKeep
                }
            }
        }
    }
}

/// Optional bundle of pluggable policy traits and observability hooks passed to
/// [`crate::HermesPort::spawn_with_policies`].
///
/// Leaving any field as `None` preserves the exact zero-overhead `v1.0.0` runtime defaults.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct PortPolicies {
    /// Custom per-message Prefix UEP-FEC selection policy (`None` = use `config.fec_config`).
    pub fec_policy: Option<Arc<dyn FecPolicy>>,
    /// Custom outbound fragment pacing policy (`None` = use `config.fragment_pacing`).
    pub pacing_policy: Option<Arc<dyn PacingPolicy>>,
    /// Custom receiver-side partial/progressive recovery policy (`None` = use `config.delivery_policy`).
    pub recovery_policy: Option<Arc<dyn RecoveryPolicy>>,
    /// Optional send-side stage-timestamp recording hook (`enqueue -> fragment -> wire_tx`).
    pub send_stage_hook: Option<Arc<dyn SendStageHook>>,
}

impl fmt::Debug for PortPolicies {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PortPolicies")
            .field("fec_policy", &self.fec_policy.is_some())
            .field("pacing_policy", &self.pacing_policy.is_some())
            .field("recovery_policy", &self.recovery_policy.is_some())
            .field("send_stage_hook", &self.send_stage_hook.is_some())
            .finish()
    }
}

impl PortPolicies {
    /// Creates an empty [`PortPolicies`] bundle (all defaults active, zero overhead).
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs a custom [`FecPolicy`].
    pub fn with_fec_policy(mut self, policy: Arc<dyn FecPolicy>) -> Self {
        self.fec_policy = Some(policy);
        self
    }

    /// Installs a custom [`PacingPolicy`].
    pub fn with_pacing_policy(mut self, policy: Arc<dyn PacingPolicy>) -> Self {
        self.pacing_policy = Some(policy);
        self
    }

    /// Installs a custom [`RecoveryPolicy`].
    pub fn with_recovery_policy(mut self, policy: Arc<dyn RecoveryPolicy>) -> Self {
        self.recovery_policy = Some(policy);
        self
    }

    /// Installs a send-side [`SendStageHook`] for end-to-end monotonic stage attribution.
    pub fn with_send_stage_hook(mut self, hook: Arc<dyn SendStageHook>) -> Self {
        self.send_stage_hook = Some(hook);
        self
    }
}
