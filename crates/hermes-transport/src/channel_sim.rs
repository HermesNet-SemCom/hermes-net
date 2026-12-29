//! Reproducible, seeded wireless packet-loss and bandwidth-shaping channel simulator.
//!
//! [`ChannelSimTransport`] and [`ExogenousChannelTransport`] wrap any [`Transport`] to emulate
//! realistic correlated wireless links with publication-grade statistical reproducibility:
//!
//! - **2-state Gilbert-Elliott burst loss** (`LossModel::GilbertElliott`).
//! - **3-state Markov burst packet-loss channel** (`LossModel::ThreeStateMarkov`) with exact
//!   published wireless presets from **ResiGLC** (Yao et al., *IEEE TMC* 2026, Table I;
//!   Yajnik et al., *IEEE INFOCOM* 1999; COST278): `EP1_WLAN`, `EP2_GSM`, and `EP3_GSM`.
//! - **Analytical stationary & lag-1 autocorrelation self-check** (`LossModel::analytics` and
//!   `LossModel::self_check`) backed by a single unified `MarkovKernel` transition implementation.
//! - **Exogenous time-indexed channel replay** (`ExogenousChannelTransport` with
//!   `iid_packet_v2`, `iid_slot_v2`, and `markov_v1`) plus collision-resistant domain-separated
//!   seed derivation ([`derive_channel_seed`]) so competing protocols share identical fading traces.
//! - **Token-bucket bandwidth shaping** (`BandwidthMode::DropTail` or `BandwidthMode::Pace`),
//!   propagation latency, and decoupled uniform jitter.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tracing::trace;

use crate::error::TransportResult;
use crate::traits::Transport;

/// Default token-bucket burst allowance in bytes when bandwidth shaping is enabled.
pub const DEFAULT_BUCKET_BURST_BYTES: usize = 8 * 1024;

/// SplitMix64 bijection used for collision-resistant seed mixing and stateless uniform draws.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derives an independent 64-bit PRNG seed from `(base_seed, namespace, stream_id)` with full
/// 64-bit avalanche mixing, preventing naive linear seed-shift collisions such as
/// `(seed=100, stream=1)` vs `(seed=101, stream=0)`.
pub fn derive_channel_seed(base_seed: u64, namespace: &str, stream_id: u64) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ splitmix64(base_seed);
    for &b in namespace.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h = splitmix64(h ^ (namespace.len() as u64));
    splitmix64(h ^ splitmix64(stream_id.wrapping_add(0xD1B5_4A32_D192_ED03)))
}

/// Computes a stateless uniform `f64` in `[0.0, 1.0)` with full 53-bit mantissa precision for a
/// given `(seed, index)` pair.
#[inline]
fn stateless_unit_f64(seed: u64, index: u64) -> f64 {
    let bits = splitmix64(seed ^ splitmix64(index));
    ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Closed-form theoretical statistics for a [`LossModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct LossModelAnalytics {
    /// Stationary marginal packet loss probability $\pi_L \in [0, 1]$.
    pub stationary_loss_rate: f64,
    /// Conditional burst-continuation probability $P(X_{t+1}=1 \mid X_t=1) \in [0, 1]$.
    pub burst_continuation_prob: f64,
    /// Analytical mean consecutive loss burst length $E[L_{\text{burst}}]$.
    pub mean_burst_len: f64,
    /// Analytical lag-1 autocorrelation $\rho_1 = \mathrm{Corr}(X_t, X_{t+1}) \in [-1, 1]$.
    pub lag1_autocorr: f64,
}

/// Empirical-vs-theoretical verification report returned by [`LossModel::self_check`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ChannelSelfCheckReport {
    /// Theoretical closed-form statistics for the evaluated [`LossModel`].
    pub theoretical: LossModelAnalytics,
    /// Observed empirical marginal loss rate over the simulated trace.
    pub empirical_loss_rate: f64,
    /// Observed empirical conditional burst continuation probability $\hat{p}_{B\mid B}$.
    pub empirical_burst_continuation_prob: f64,
    /// Observed empirical mean consecutive loss burst length.
    pub empirical_mean_burst_len: f64,
    /// Observed empirical lag-1 loss autocorrelation $\hat{\rho}_1$.
    pub empirical_lag1_autocorr: f64,
    /// Number of post-burn-in steps evaluated.
    pub samples: usize,
}

/// Correlated or memoryless packet-erasure model driving [`ChannelSimTransport`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LossModel {
    /// Lossless channel (no stochastic packet erasure; delay and bandwidth shaping still apply).
    None,
    /// Memoryless i.i.d. Bernoulli packet drops with probability `drop_rate` in `[0.0, 1.0]`.
    Memoryless {
        /// Independent per-datagram drop probability in `[0.0, 1.0]`.
        drop_rate: f64,
    },
    /// Classic 2-state Gilbert-Elliott correlated burst-loss channel.
    GilbertElliott {
        /// Transition probability from `Good` to `Bad` per transmitted packet.
        p_good_to_bad: f64,
        /// Transition probability from `Bad` to `Good` per transmitted packet.
        p_bad_to_good: f64,
        /// Packet drop probability while in the `Good` state.
        loss_in_good: f64,
        /// Packet drop probability while in the `Bad` (burst) state.
        loss_in_bad: f64,
    },
    /// Standardized 3-state Markov wireless burst packet-loss channel (ResiGLC / COST278).
    ///
    /// States:
    /// - `LongGood` ($S_{C_1}$): loss-free state with self-loop `q_1` and transition `1 - q_1` to `Loss`.
    /// - `ShortGood` ($S_{C_2}$): loss-free state with self-loop `q_2` and transition `1 - q_2` to `Loss`.
    /// - `Loss` ($S_L$): burst-loss state with self-loop `q_c`, recovery `q_recover` to `LongGood`,
    ///   and recovery `1 - q_c - q_recover` to `ShortGood`.
    ThreeStateMarkov {
        /// Burst-continuation self-loop probability $q_C = P(S_L \to S_L)$.
        q_c: f64,
        /// Long-good-run self-loop probability $q_1 = P(S_{C_1} \to S_{C_1})$.
        q_1: f64,
        /// Short-good-run self-loop probability $q_2 = P(S_{C_2} \to S_{C_2})$.
        q_2: f64,
        /// Recovery probability $Q = P(S_L \to S_{C_1})$ (remaining $1 - q_C - Q$ enters $S_{C_2}$).
        q_recover: f64,
    },
}

impl LossModel {
    /// Computes exact closed-form stationary loss rate, conditional burst-continuation
    /// probability $P(X_{t+1}=1 \mid X_t=1)$, mean burst length, and lag-1 autocorrelation
    /// $\rho_1$ for this [`LossModel`].
    pub fn analytics(&self) -> LossModelAnalytics {
        match *self {
            LossModel::None => LossModelAnalytics {
                stationary_loss_rate: 0.0,
                burst_continuation_prob: 0.0,
                mean_burst_len: 0.0,
                lag1_autocorr: 0.0,
            },
            LossModel::Memoryless { drop_rate } => {
                let p = drop_rate.clamp(0.0, 1.0);
                let mean_burst = if p <= 0.0 {
                    0.0
                } else if p >= 1.0 {
                    f64::INFINITY
                } else {
                    1.0 / (1.0 - p)
                };
                LossModelAnalytics {
                    stationary_loss_rate: p,
                    burst_continuation_prob: p,
                    mean_burst_len: mean_burst,
                    lag1_autocorr: 0.0,
                }
            }
            LossModel::GilbertElliott {
                p_good_to_bad,
                p_bad_to_good,
                loss_in_good,
                loss_in_bad,
            } => {
                let p = p_good_to_bad.clamp(0.0, 1.0);
                let r = p_bad_to_good.clamp(0.0, 1.0);
                let hg = loss_in_good.clamp(0.0, 1.0);
                let hb = loss_in_bad.clamp(0.0, 1.0);
                let (pi_g, pi_b) = if p + r <= 0.0 {
                    (1.0, 0.0)
                } else {
                    (r / (p + r), p / (p + r))
                };
                let pi_l = pi_g * hg + pi_b * hb;
                let p11 = pi_g * hg * ((1.0 - p) * hg + p * hb)
                    + pi_b * hb * (r * hg + (1.0 - r) * hb);
                let p_b_given_b = if pi_l > 0.0 {
                    (p11 / pi_l).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mean_burst = if pi_l <= 0.0 {
                    0.0
                } else if p_b_given_b >= 1.0 {
                    f64::INFINITY
                } else {
                    1.0 / (1.0 - p_b_given_b)
                };
                let denom = pi_l * (1.0 - pi_l);
                let rho1 = if denom > 1e-12 {
                    ((p11 - pi_l * pi_l) / denom).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                LossModelAnalytics {
                    stationary_loss_rate: pi_l,
                    burst_continuation_prob: p_b_given_b,
                    mean_burst_len: mean_burst,
                    lag1_autocorr: rho1,
                }
            }
            LossModel::ThreeStateMarkov {
                q_c,
                q_1,
                q_2,
                q_recover,
            } => {
                let qc = q_c.clamp(0.0, 1.0);
                let q1 = q_1.clamp(0.0, 1.0);
                let q2 = q_2.clamp(0.0, 1.0);
                let q_rec = q_recover.clamp(0.0, (1.0 - qc).max(0.0));
                let q_to_short = (1.0 - qc - q_rec).max(0.0);

                let pi_l = if qc >= 1.0 {
                    1.0
                } else if (q_rec > 0.0 && q1 >= 1.0) || (q_to_short > 0.0 && q2 >= 1.0) {
                    0.0
                } else {
                    let c1_ratio = if q_rec > 0.0 { q_rec / (1.0 - q1) } else { 0.0 };
                    let c2_ratio = if q_to_short > 0.0 {
                        q_to_short / (1.0 - q2)
                    } else {
                        0.0
                    };
                    1.0 / (1.0 + c1_ratio + c2_ratio)
                };
                let mean_burst = if pi_l <= 0.0 {
                    0.0
                } else if qc >= 1.0 {
                    f64::INFINITY
                } else {
                    1.0 / (1.0 - qc)
                };
                let rho1 = if pi_l > 1e-12 && pi_l < 1.0 - 1e-12 {
                    ((qc - pi_l) / (1.0 - pi_l)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                LossModelAnalytics {
                    stationary_loss_rate: pi_l,
                    burst_continuation_prob: if pi_l > 0.0 { qc } else { 0.0 },
                    mean_burst_len: mean_burst,
                    lag1_autocorr: rho1,
                }
            }
        }
    }

    /// Runs a built-in Monte Carlo mathematical self-check against [`Self::analytics`] using the
    /// exact unified `MarkovKernel` state-transition engine.
    ///
    /// Returns `Ok(report)` if both `|empirical_loss - theoretical_loss| <= tolerance` and
    /// `|empirical_lag1_autocorr - theoretical_lag1_autocorr| <= tolerance`, or `Err(reason)`.
    pub fn self_check(
        &self,
        seed: u64,
        samples: usize,
        tolerance: f64,
    ) -> Result<ChannelSelfCheckReport, String> {
        let samples = samples.max(100);
        let tol = tolerance.abs();
        let theoretical = self.analytics();
        let mut kernel = MarkovKernel::new(derive_channel_seed(seed, "self_check", 0));

        // Short burn-in so the Markov chain begins near its stationary distribution.
        for _ in 0..256 {
            let _ = kernel.step(*self);
        }

        let mut drops = 0u64;
        let mut n11 = 0u64;
        let mut n10 = 0u64;
        let mut prev_drop = false;
        let mut has_prev = false;
        let mut bursts = 0u64;

        for _ in 0..samples {
            let d = kernel.step(*self);
            if d {
                drops += 1;
                if !has_prev || !prev_drop {
                    bursts += 1;
                }
            }
            if has_prev && prev_drop {
                if d {
                    n11 += 1;
                } else {
                    n10 += 1;
                }
            }
            prev_drop = d;
            has_prev = true;
        }

        let n = samples as f64;
        let emp_loss = (drops as f64) / n;
        let emp_p_bb = if n11 + n10 > 0 {
            (n11 as f64) / ((n11 + n10) as f64)
        } else {
            0.0
        };
        let emp_mean_burst = if bursts > 0 {
            (drops as f64) / (bursts as f64)
        } else {
            0.0
        };
        let denom = emp_loss * (1.0 - emp_loss);
        let emp_p11 = if samples > 1 {
            (n11 as f64) / ((samples - 1) as f64)
        } else {
            0.0
        };
        let emp_rho1 = if denom > 1e-12 {
            ((emp_p11 - emp_loss * emp_loss) / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let report = ChannelSelfCheckReport {
            theoretical,
            empirical_loss_rate: emp_loss,
            empirical_burst_continuation_prob: emp_p_bb,
            empirical_mean_burst_len: emp_mean_burst,
            empirical_lag1_autocorr: emp_rho1,
            samples,
        };

        let loss_err = (emp_loss - theoretical.stationary_loss_rate).abs();
        let rho_err = (emp_rho1 - theoretical.lag1_autocorr).abs();
        if loss_err > tol || rho_err > tol {
            return Err(format!(
                "channel self-check failed (tol={tol:.4}): loss emp={emp_loss:.5} vs theo={:.5} (err={loss_err:.5}); \
                 lag1_autocorr emp={emp_rho1:.5} vs theo={:.5} (err={rho_err:.5})",
                theoretical.stationary_loss_rate, theoretical.lag1_autocorr
            ));
        }
        Ok(report)
    }
}

/// Behavior when a transmitted datagram exceeds the configured token-bucket bandwidth cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BandwidthMode {
    /// Drop the datagram immediately when insufficient tokens are available (models bottleneck
    /// UDP / wireless MAC queue overflow).
    #[default]
    DropTail,
    /// Sleep until enough tokens replenish to serialize the datagram onto the simulated link.
    Pace,
}

/// Configuration for [`ChannelSimTransport`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelSimConfig {
    /// Deterministic PRNG seed for reproducible packet-loss and jitter sequences.
    pub seed: u64,
    /// Stochastic packet-loss model.
    pub loss_model: LossModel,
    /// Minimum one-way propagation delay added to forwarded datagrams.
    pub base_delay: Duration,
    /// Maximum additional uniform random jitter in `[0, jitter]`.
    pub jitter: Duration,
    /// Optional link bandwidth cap in bytes per second (`None` = unlimited).
    pub bandwidth_bytes_per_sec: Option<u64>,
    /// Maximum token-bucket burst capacity in bytes.
    pub bucket_burst_bytes: usize,
    /// Queue overflow policy when `bandwidth_bytes_per_sec` is `Some(...)`.
    pub bandwidth_mode: BandwidthMode,
}

impl ChannelSimConfig {
    /// Creates a lossless channel configuration with deterministic `seed`.
    pub const fn lossless(seed: u64) -> Self {
        Self {
            seed,
            loss_model: LossModel::None,
            base_delay: Duration::ZERO,
            jitter: Duration::ZERO,
            bandwidth_bytes_per_sec: None,
            bucket_burst_bytes: DEFAULT_BUCKET_BURST_BYTES,
            bandwidth_mode: BandwidthMode::DropTail,
        }
    }

    /// Creates a memoryless i.i.d. Bernoulli drop channel with deterministic `seed`.
    pub fn memoryless(seed: u64, drop_rate: f64) -> Self {
        Self {
            loss_model: LossModel::Memoryless {
                drop_rate: drop_rate.clamp(0.0, 1.0),
            },
            ..Self::lossless(seed)
        }
    }

    /// Creates a 2-state Gilbert-Elliott burst-loss channel configuration.
    pub fn gilbert_elliott(
        seed: u64,
        p_good_to_bad: f64,
        p_bad_to_good: f64,
        loss_in_good: f64,
        loss_in_bad: f64,
    ) -> Self {
        Self {
            loss_model: LossModel::GilbertElliott {
                p_good_to_bad: p_good_to_bad.clamp(0.0, 1.0),
                p_bad_to_good: p_bad_to_good.clamp(0.0, 1.0),
                loss_in_good: loss_in_good.clamp(0.0, 1.0),
                loss_in_bad: loss_in_bad.clamp(0.0, 1.0),
            },
            ..Self::lossless(seed)
        }
    }

    /// Creates a custom 3-state Markov burst packet-loss channel configuration, clamping
    /// probabilities into valid `[0.0, 1.0]` bounds (`q_c + q_recover <= 1.0`).
    pub fn three_state_markov(
        seed: u64,
        q_c: f64,
        q_1: f64,
        q_2: f64,
        q_recover: f64,
    ) -> Self {
        let q_c = q_c.clamp(0.0, 1.0);
        let q_recover = q_recover.clamp(0.0, (1.0 - q_c).max(0.0));
        Self {
            loss_model: LossModel::ThreeStateMarkov {
                q_c,
                q_1: q_1.clamp(0.0, 1.0),
                q_2: q_2.clamp(0.0, 1.0),
                q_recover,
            },
            ..Self::lossless(seed)
        }
    }

    /// Exact **ResiGLC `EP1 (WLAN)`** 3-state Markov bursty Wi-Fi channel preset
    /// (`q_c = 0.4072, q_1 = 0.9363, q_2 = 0.5652, Q = 0.3631`; ~13.9% stationary burst loss).
    pub const fn ep1_wlan(seed: u64) -> Self {
        Self {
            loss_model: LossModel::ThreeStateMarkov {
                q_c: 0.4072,
                q_1: 0.9363,
                q_2: 0.5652,
                q_recover: 0.3631,
            },
            ..Self::lossless(seed)
        }
    }

    /// Exact **ResiGLC `EP2 (GSM)`** 3-state Markov moderate cellular channel preset
    /// (`q_c = 0.2742, q_1 = 0.9400, q_2 = 0.5821, Q = 0.6977`; ~7.9% stationary burst loss).
    pub const fn ep2_gsm(seed: u64) -> Self {
        Self {
            loss_model: LossModel::ThreeStateMarkov {
                q_c: 0.2742,
                q_1: 0.9400,
                q_2: 0.5821,
                q_recover: 0.6977,
            },
            ..Self::lossless(seed)
        }
    }

    /// Exact **ResiGLC `EP3 (GSM)`** 3-state Markov harsh bursty cellular channel preset
    /// (`q_c = 0.6305, q_1 = 0.8508, q_2 = 0.2000, Q = 0.2982`; ~32.4% stationary burst loss).
    pub const fn ep3_gsm(seed: u64) -> Self {
        Self {
            loss_model: LossModel::ThreeStateMarkov {
                q_c: 0.6305,
                q_1: 0.8508,
                q_2: 0.2000,
                q_recover: 0.2982,
            },
            ..Self::lossless(seed)
        }
    }

    /// Configures propagation latency (`base_delay`) and uniform random `jitter`.
    pub const fn with_delay(mut self, base_delay: Duration, jitter: Duration) -> Self {
        self.base_delay = base_delay;
        self.jitter = jitter;
        self
    }

    /// Configures a token-bucket link bandwidth cap in bytes per second.
    pub fn with_bandwidth(
        mut self,
        bytes_per_sec: u64,
        burst_bytes: usize,
        mode: BandwidthMode,
    ) -> Self {
        self.bandwidth_bytes_per_sec = Some(bytes_per_sec.max(1));
        self.bucket_burst_bytes = burst_bytes.max(1);
        self.bandwidth_mode = mode;
        self
    }
}

/// Cumulative runtime telemetry captured by [`ChannelSimTransport`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ChannelSimStats {
    /// Total outbound datagrams submitted to `send_packet`.
    pub packets_attempted: u64,
    /// Total outbound datagrams forwarded to the underlying transport.
    pub packets_forwarded: u64,
    /// Total datagrams erased by the stochastic [`LossModel`].
    pub packets_dropped_loss: u64,
    /// Total datagrams dropped by token-bucket overflow (`BandwidthMode::DropTail`).
    pub packets_dropped_bandwidth: u64,
    /// Total wire bytes forwarded to the underlying transport.
    pub bytes_forwarded: u64,
    /// Longest consecutive packet-erasure burst observed so far.
    pub max_burst_loss_observed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeState {
    Good,
    Bad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThreeState {
    LongGood,
    ShortGood,
    Loss,
}

/// Unified stochastic Markov/Bernoulli state-transition kernel shared by [`ChannelSimTransport`],
/// [`ExogenousChannelTransport`] (`markov_v1`), and [`LossModel::self_check`], guaranteeing
/// bit-exact identical state-transition semantics across all simulation modes.
struct MarkovKernel {
    rng: StdRng,
    ge_state: GeState,
    three_state: ThreeState,
}

impl MarkovKernel {
    fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            ge_state: GeState::Good,
            three_state: ThreeState::LongGood,
        }
    }

    fn step(&mut self, model: LossModel) -> bool {
        match model {
            LossModel::None => false,
            LossModel::Memoryless { drop_rate } => self.rng.gen::<f64>() < drop_rate,
            LossModel::GilbertElliott {
                p_good_to_bad,
                p_bad_to_good,
                loss_in_good,
                loss_in_bad,
            } => {
                let u_trans: f64 = self.rng.gen();
                self.ge_state = match self.ge_state {
                    GeState::Good => {
                        if u_trans < p_good_to_bad {
                            GeState::Bad
                        } else {
                            GeState::Good
                        }
                    }
                    GeState::Bad => {
                        if u_trans < p_bad_to_good {
                            GeState::Good
                        } else {
                            GeState::Bad
                        }
                    }
                };
                let p_loss = match self.ge_state {
                    GeState::Good => loss_in_good,
                    GeState::Bad => loss_in_bad,
                };
                self.rng.gen::<f64>() < p_loss
            }
            LossModel::ThreeStateMarkov {
                q_c,
                q_1,
                q_2,
                q_recover,
            } => {
                let u: f64 = self.rng.gen();
                self.three_state = match self.three_state {
                    ThreeState::LongGood => {
                        if u < q_1 {
                            ThreeState::LongGood
                        } else {
                            ThreeState::Loss
                        }
                    }
                    ThreeState::ShortGood => {
                        if u < q_2 {
                            ThreeState::ShortGood
                        } else {
                            ThreeState::Loss
                        }
                    }
                    ThreeState::Loss => {
                        if u < q_c {
                            ThreeState::Loss
                        } else if u < q_c + q_recover {
                            ThreeState::LongGood
                        } else {
                            ThreeState::ShortGood
                        }
                    }
                };
                self.three_state == ThreeState::Loss
            }
        }
    }
}

struct SimState {
    kernel: MarkovKernel,
    jitter_rng: StdRng,
    tokens: f64,
    last_refill: Instant,
    current_burst_loss: u64,
    stats: ChannelSimStats,
}

impl SimState {
    fn new(config: &ChannelSimConfig) -> Self {
        Self {
            kernel: MarkovKernel::new(config.seed),
            jitter_rng: StdRng::seed_from_u64(derive_channel_seed(
                config.seed,
                "channel_sim_jitter",
                0,
            )),
            tokens: config.bucket_burst_bytes as f64,
            last_refill: Instant::now(),
            current_burst_loss: 0,
            stats: ChannelSimStats::default(),
        }
    }

    /// Advances the stochastic loss model by one packet and returns `true` if the packet is dropped.
    fn step_loss(&mut self, model: LossModel) -> bool {
        let dropped = self.kernel.step(model);

        if dropped {
            self.current_burst_loss += 1;
            if self.current_burst_loss > self.stats.max_burst_loss_observed {
                self.stats.max_burst_loss_observed = self.current_burst_loss;
            }
        } else {
            self.current_burst_loss = 0;
        }
        dropped
    }

    fn sample_delay(&mut self, base: Duration, jitter: Duration) -> Duration {
        if jitter.is_zero() {
            return base;
        }
        let jitter_ns = jitter.as_nanos().min(u64::MAX as u128) as u64;
        let extra = Duration::from_nanos(self.jitter_rng.gen_range(0..=jitter_ns));
        base + extra
    }

    /// Evaluates token-bucket admission for `packet_len` bytes.
    ///
    /// Returns `Ok(wait_duration)` if admitted (possibly after pacing sleep) or `Err(())` if dropped.
    fn check_bandwidth(
        &mut self,
        packet_len: usize,
        config: &ChannelSimConfig,
        now: Instant,
    ) -> Result<Duration, ()> {
        let Some(rate_bps) = config.bandwidth_bytes_per_sec else {
            return Ok(Duration::ZERO);
        };
        let rate = rate_bps as f64;
        let elapsed = now.saturating_duration_since(self.last_refill).as_secs_f64();
        let cap = (config.bucket_burst_bytes.max(packet_len)) as f64;
        self.tokens = (self.tokens + elapsed * rate).min(cap);
        self.last_refill = now;

        let cost = packet_len as f64;
        if self.tokens >= cost {
            self.tokens -= cost;
            return Ok(Duration::ZERO);
        }

        match config.bandwidth_mode {
            BandwidthMode::DropTail => Err(()),
            BandwidthMode::Pace => {
                let deficit = cost - self.tokens;
                self.tokens = 0.0;
                let wait_secs = (deficit / rate).clamp(0.0, 60.0);
                Ok(Duration::from_secs_f64(wait_secs))
            }
        }
    }
}

/// Cloneable read-only handle for inspecting live [`ChannelSimStats`] even after
/// [`ChannelSimTransport`] has been moved into a higher-level runtime such as `HermesPort`.
#[derive(Clone)]
pub struct ChannelSimStatsHandle {
    state: Arc<Mutex<SimState>>,
}

impl ChannelSimStatsHandle {
    /// Returns a snapshot of cumulative packet-loss, burst, and bandwidth counters.
    pub fn snapshot(&self) -> ChannelSimStats {
        let guard = self.state.lock().expect("channel sim mutex");
        guard.stats
    }
}

/// Seeded, reproducible wireless channel simulator implementing [`Transport`].
pub struct ChannelSimTransport<T: Transport> {
    inner: T,
    config: ChannelSimConfig,
    state: Arc<Mutex<SimState>>,
}

impl<T: Transport> ChannelSimTransport<T> {
    /// Wraps `inner` with the given deterministic [`ChannelSimConfig`].
    pub fn new(inner: T, config: ChannelSimConfig) -> Self {
        let state = SimState::new(&config);
        Self {
            inner,
            config,
            state: Arc::new(Mutex::new(state)),
        }
    }

    /// Returns an immutable reference to the simulator configuration.
    pub fn config(&self) -> &ChannelSimConfig {
        &self.config
    }

    /// Returns a reference to the underlying [`Transport`].
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// Returns a snapshot of cumulative packet-loss, burst, and bandwidth counters.
    pub fn stats_snapshot(&self) -> ChannelSimStats {
        let guard = self.state.lock().expect("channel sim mutex");
        guard.stats
    }

    /// Returns a cloneable [`ChannelSimStatsHandle`] that remains usable after moving this
    /// transport into a runtime driver.
    pub fn stats_handle(&self) -> ChannelSimStatsHandle {
        ChannelSimStatsHandle {
            state: Arc::clone(&self.state),
        }
    }
}

#[async_trait]
impl<T: Transport> Transport for ChannelSimTransport<T> {
    async fn send_packet(&self, target_addr: &str, payload: Bytes) -> TransportResult<()> {
        let payload_len = payload.len();
        let (dropped, total_delay) = {
            let mut st = self.state.lock().expect("channel sim mutex");
            st.stats.packets_attempted += 1;

            // 1. Bandwidth admission (token bucket)
            let pace_delay = match st.check_bandwidth(payload_len, &self.config, Instant::now()) {
                Ok(wait) => wait,
                Err(()) => {
                    st.stats.packets_dropped_bandwidth += 1;
                    return Ok(());
                }
            };

            // 2. Stochastic correlated / memoryless erasure model
            if st.step_loss(self.config.loss_model) {
                st.stats.packets_dropped_loss += 1;
                (true, Duration::ZERO)
            } else {
                let prop_delay = st.sample_delay(self.config.base_delay, self.config.jitter);
                st.stats.packets_forwarded += 1;
                st.stats.bytes_forwarded += payload_len as u64;
                (false, pace_delay + prop_delay)
            }
        };

        if dropped {
            trace!(target = target_addr, bytes = payload_len, "ChannelSimTransport dropped datagram");
            return Ok(());
        }

        if !total_delay.is_zero() {
            tokio::time::sleep(total_delay).await;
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

/// Exogenous deterministic channel replay mode decoupling channel fading realizations from
/// protocol-dependent packet counts and jitter PRNG draws.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ExogenousChannelMode {
    /// Stateless hash-indexed per-packet Bernoulli erasure (`iid_packet_v2`): packet `k` draws
    /// strictly from `(derived_seed, k)`, completely isolated from jitter or other RNG state.
    IidPacketV2 {
        /// Independent packet drop probability in `[0.0, 1.0]`.
        drop_rate: f64,
    },
    /// Exogenous time-slotted stateless Bernoulli erasure (`iid_slot_v2`): all packets sent during
    /// slot `floor((now - t0) / slot_duration)` observe the exact same deterministic erasure state.
    IidSlotV2 {
        /// Per-slot fade/drop probability in `[0.0, 1.0]`.
        drop_rate: f64,
        /// Duration of each exogenous channel time slot (minimum `1 µs`).
        slot_duration: Duration,
    },
    /// Exogenous time-slotted Markov chain (`markov_v1`): advances the unified [`LossModel`]
    /// kernel strictly once per elapsed time slot from `t0`, so competing protocols with different
    /// packet rates experience the exact same burst-loss trace over wall/monotonic time.
    MarkovV1 {
        /// Underlying Markov / Bernoulli [`LossModel`] stepped once per time slot.
        loss_model: LossModel,
        /// Duration of each exogenous channel time slot (minimum `1 µs`).
        slot_duration: Duration,
    },
}

/// Configuration for [`ExogenousChannelTransport`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ExogenousChannelConfig {
    /// Base experiment seed (mixed via [`derive_channel_seed`] to prevent seed-shift collisions).
    pub base_seed: u64,
    /// Domain-separation namespace string (e.g. `"uplink"`, `"downlink"`, `"ep1"`).
    pub namespace: String,
    /// Logical link/agent stream index mixed independently of `base_seed`.
    pub stream_id: u64,
    /// Exogenous erasure replay mode (`iid_packet_v2`, `iid_slot_v2`, or `markov_v1`).
    pub mode: ExogenousChannelMode,
    /// Shared monotonic epoch anchor `t0` for time-indexed modes (defaults to construction time).
    pub anchor: Option<Instant>,
    /// Minimum one-way propagation delay added to forwarded datagrams.
    pub base_delay: Duration,
    /// Maximum additional uniform random jitter in `[0, jitter]` (drawn from an isolated seed).
    pub jitter: Duration,
    /// Optional token-bucket link bandwidth cap in bytes per second.
    pub bandwidth_bytes_per_sec: Option<u64>,
    /// Maximum token-bucket burst capacity in bytes.
    pub bucket_burst_bytes: usize,
    /// Queue overflow policy when `bandwidth_bytes_per_sec` is `Some(...)`.
    pub bandwidth_mode: BandwidthMode,
}

impl ExogenousChannelConfig {
    fn base(
        base_seed: u64,
        namespace: impl Into<String>,
        stream_id: u64,
        mode: ExogenousChannelMode,
    ) -> Self {
        Self {
            base_seed,
            namespace: namespace.into(),
            stream_id,
            mode,
            anchor: None,
            base_delay: Duration::ZERO,
            jitter: Duration::ZERO,
            bandwidth_bytes_per_sec: None,
            bucket_burst_bytes: DEFAULT_BUCKET_BURST_BYTES,
            bandwidth_mode: BandwidthMode::DropTail,
        }
    }

    /// Creates an `iid_packet_v2` stateless packet-indexed Bernoulli channel config.
    pub fn iid_packet_v2(
        base_seed: u64,
        namespace: impl Into<String>,
        stream_id: u64,
        drop_rate: f64,
    ) -> Self {
        Self::base(
            base_seed,
            namespace,
            stream_id,
            ExogenousChannelMode::IidPacketV2 {
                drop_rate: drop_rate.clamp(0.0, 1.0),
            },
        )
    }

    /// Creates an `iid_slot_v2` exogenous time-slotted Bernoulli channel config.
    pub fn iid_slot_v2(
        base_seed: u64,
        namespace: impl Into<String>,
        stream_id: u64,
        drop_rate: f64,
        slot_duration: Duration,
    ) -> Self {
        Self::base(
            base_seed,
            namespace,
            stream_id,
            ExogenousChannelMode::IidSlotV2 {
                drop_rate: drop_rate.clamp(0.0, 1.0),
                slot_duration: slot_duration.max(Duration::from_micros(1)),
            },
        )
    }

    /// Creates a `markov_v1` exogenous time-slotted correlated Markov channel config.
    pub fn markov_v1(
        base_seed: u64,
        namespace: impl Into<String>,
        stream_id: u64,
        loss_model: LossModel,
        slot_duration: Duration,
    ) -> Self {
        Self::base(
            base_seed,
            namespace,
            stream_id,
            ExogenousChannelMode::MarkovV1 {
                loss_model,
                slot_duration: slot_duration.max(Duration::from_micros(1)),
            },
        )
    }

    /// Sets an explicit shared monotonic `t0` anchor so multiple links/protocols align identically
    /// onto the same exogenous time-slot grid.
    pub fn with_anchor(mut self, anchor: Instant) -> Self {
        self.anchor = Some(anchor);
        self
    }

    /// Configures propagation latency (`base_delay`) and isolated uniform `jitter`.
    pub fn with_delay(mut self, base_delay: Duration, jitter: Duration) -> Self {
        self.base_delay = base_delay;
        self.jitter = jitter;
        self
    }

    /// Configures a token-bucket link bandwidth cap in bytes per second.
    pub fn with_bandwidth(
        mut self,
        bytes_per_sec: u64,
        burst_bytes: usize,
        mode: BandwidthMode,
    ) -> Self {
        self.bandwidth_bytes_per_sec = Some(bytes_per_sec.max(1));
        self.bucket_burst_bytes = burst_bytes.max(1);
        self.bandwidth_mode = mode;
        self
    }

    /// Returns the collision-resistant derived erasure seed for this channel configuration.
    pub fn derived_erasure_seed(&self) -> u64 {
        derive_channel_seed(self.base_seed, &self.namespace, self.stream_id)
    }
}

struct ExogenousState {
    erasure_seed: u64,
    jitter_rng: StdRng,
    anchor: Instant,
    packet_index: u64,
    markov_kernel: MarkovKernel,
    markov_cursor_slot: Option<u64>,
    markov_current_dropped: bool,
    tokens: f64,
    last_refill: Instant,
    current_burst_loss: u64,
    stats: ChannelSimStats,
}

impl ExogenousState {
    fn new(config: &ExogenousChannelConfig) -> Self {
        let erasure_seed = config.derived_erasure_seed();
        let jitter_seed = derive_channel_seed(
            config.base_seed,
            &format!("{}:jitter", config.namespace),
            config.stream_id,
        );
        let now = Instant::now();
        Self {
            erasure_seed,
            jitter_rng: StdRng::seed_from_u64(jitter_seed),
            anchor: config.anchor.unwrap_or(now),
            packet_index: 0,
            markov_kernel: MarkovKernel::new(erasure_seed),
            markov_cursor_slot: None,
            markov_current_dropped: false,
            tokens: config.bucket_burst_bytes as f64,
            last_refill: now,
            current_burst_loss: 0,
            stats: ChannelSimStats::default(),
        }
    }

    fn eval_slot(&mut self, mode: ExogenousChannelMode, slot_idx: u64) -> bool {
        /// Upper bound on synchronous per-call Markov slot catch-up steps before deterministically
        /// jumping straight to a stationary burn-in at `(erasure_seed, slot_idx)` (prevents long-idle
        /// async executor stalls while keeping `(seed, slot_idx)` 100% reproducible).
        const MAX_MARKOV_SLOT_CATCHUP: u64 = 250_000;

        match mode {
            ExogenousChannelMode::IidPacketV2 { drop_rate } => {
                stateless_unit_f64(self.erasure_seed, slot_idx) < drop_rate
            }
            ExogenousChannelMode::IidSlotV2 { drop_rate, .. } => {
                stateless_unit_f64(self.erasure_seed, slot_idx) < drop_rate
            }
            ExogenousChannelMode::MarkovV1 { loss_model, .. } => {
                match self.markov_cursor_slot {
                    None => {
                        if slot_idx <= MAX_MARKOV_SLOT_CATCHUP {
                            for _ in 0..=slot_idx {
                                self.markov_current_dropped = self.markov_kernel.step(loss_model);
                            }
                        } else {
                            let jump_seed =
                                derive_channel_seed(self.erasure_seed, "markov_jump", slot_idx);
                            self.markov_kernel = MarkovKernel::new(jump_seed);
                            for _ in 0..64 {
                                self.markov_current_dropped = self.markov_kernel.step(loss_model);
                            }
                        }
                        self.markov_cursor_slot = Some(slot_idx);
                    }
                    Some(cur) if slot_idx > cur => {
                        let delta = slot_idx - cur;
                        if delta <= MAX_MARKOV_SLOT_CATCHUP {
                            for _ in 0..delta {
                                self.markov_current_dropped = self.markov_kernel.step(loss_model);
                            }
                        } else {
                            let jump_seed =
                                derive_channel_seed(self.erasure_seed, "markov_jump", slot_idx);
                            self.markov_kernel = MarkovKernel::new(jump_seed);
                            for _ in 0..64 {
                                self.markov_current_dropped = self.markov_kernel.step(loss_model);
                            }
                        }
                        self.markov_cursor_slot = Some(slot_idx);
                    }
                    Some(_) => {}
                }
                self.markov_current_dropped
            }
        }
    }

    fn eval_at_instant(&mut self, mode: ExogenousChannelMode, now: Instant) -> bool {
        let dropped = match mode {
            ExogenousChannelMode::IidPacketV2 { drop_rate } => {
                let idx = self.packet_index;
                self.packet_index = self.packet_index.wrapping_add(1);
                stateless_unit_f64(self.erasure_seed, idx) < drop_rate
            }
            ExogenousChannelMode::IidSlotV2 {
                drop_rate,
                slot_duration,
            } => {
                let slot_ns = slot_duration.as_nanos().max(1);
                let elapsed_ns = now.saturating_duration_since(self.anchor).as_nanos();
                let slot_idx = (elapsed_ns / slot_ns) as u64;
                stateless_unit_f64(self.erasure_seed, slot_idx) < drop_rate
            }
            ExogenousChannelMode::MarkovV1 { slot_duration, .. } => {
                let slot_ns = slot_duration.as_nanos().max(1);
                let elapsed_ns = now.saturating_duration_since(self.anchor).as_nanos();
                let slot_idx = (elapsed_ns / slot_ns) as u64;
                self.eval_slot(mode, slot_idx)
            }
        };

        if dropped {
            self.current_burst_loss += 1;
            if self.current_burst_loss > self.stats.max_burst_loss_observed {
                self.stats.max_burst_loss_observed = self.current_burst_loss;
            }
        } else {
            self.current_burst_loss = 0;
        }
        dropped
    }

    fn sample_delay(&mut self, base: Duration, jitter: Duration) -> Duration {
        if jitter.is_zero() {
            return base;
        }
        let jitter_ns = jitter.as_nanos().min(u64::MAX as u128) as u64;
        let extra = Duration::from_nanos(self.jitter_rng.gen_range(0..=jitter_ns));
        base + extra
    }

    fn check_bandwidth(
        &mut self,
        packet_len: usize,
        config: &ExogenousChannelConfig,
        now: Instant,
    ) -> Result<Duration, ()> {
        let Some(rate_bps) = config.bandwidth_bytes_per_sec else {
            return Ok(Duration::ZERO);
        };
        let rate = rate_bps as f64;
        let elapsed = now.saturating_duration_since(self.last_refill).as_secs_f64();
        let cap = (config.bucket_burst_bytes.max(packet_len)) as f64;
        self.tokens = (self.tokens + elapsed * rate).min(cap);
        self.last_refill = now;

        let cost = packet_len as f64;
        if self.tokens >= cost {
            self.tokens -= cost;
            return Ok(Duration::ZERO);
        }

        match config.bandwidth_mode {
            BandwidthMode::DropTail => Err(()),
            BandwidthMode::Pace => {
                let deficit = cost - self.tokens;
                self.tokens = 0.0;
                let wait_secs = (deficit / rate).clamp(0.0, 60.0);
                Ok(Duration::from_secs_f64(wait_secs))
            }
        }
    }
}

/// Cloneable read-only statistics handle for [`ExogenousChannelTransport`].
#[derive(Clone)]
pub struct ExogenousChannelStatsHandle {
    state: Arc<Mutex<ExogenousState>>,
}

impl ExogenousChannelStatsHandle {
    /// Returns a snapshot of cumulative packet-loss, burst, and bandwidth counters.
    pub fn snapshot(&self) -> ChannelSimStats {
        let guard = self.state.lock().expect("exogenous channel mutex");
        guard.stats
    }
}

/// Deterministic exogenous time-indexed wireless channel wrapper implementing [`Transport`].
///
/// Unlike packet-indexed simulators where changing FEC redundancy or packet rates alters which
/// future packets experience fades, [`ExogenousChannelTransport`] evaluates channel erasures
/// strictly from `(derived_seed, slot_idx)` (or isolated `(derived_seed, packet_index)` for
/// `iid_packet_v2`), ensuring fair A/B protocol comparisons over identical channel realizations.
pub struct ExogenousChannelTransport<T: Transport> {
    inner: T,
    config: ExogenousChannelConfig,
    state: Arc<Mutex<ExogenousState>>,
}

impl<T: Transport> ExogenousChannelTransport<T> {
    /// Wraps `inner` with an [`ExogenousChannelConfig`].
    pub fn new(inner: T, config: ExogenousChannelConfig) -> Self {
        let state = ExogenousState::new(&config);
        Self {
            inner,
            config,
            state: Arc::new(Mutex::new(state)),
        }
    }

    /// Returns an immutable reference to this transport's configuration.
    pub fn config(&self) -> &ExogenousChannelConfig {
        &self.config
    }

    /// Returns a reference to the underlying [`Transport`].
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// Evaluates the deterministic erasure outcome (`true` = dropped) at an explicit monotonic
    /// slot/packet index (useful for offline trace audits and A/B parity tests).
    pub fn eval_at_slot(&self, slot_idx: u64) -> bool {
        let mut st = self.state.lock().expect("exogenous channel mutex");
        st.eval_slot(self.config.mode, slot_idx)
    }

    /// Returns a snapshot of cumulative packet-loss, burst, and bandwidth counters.
    pub fn stats_snapshot(&self) -> ChannelSimStats {
        let guard = self.state.lock().expect("exogenous channel mutex");
        guard.stats
    }

    /// Returns a cloneable [`ExogenousChannelStatsHandle`] that remains usable after moving this
    /// transport into a runtime driver.
    pub fn stats_handle(&self) -> ExogenousChannelStatsHandle {
        ExogenousChannelStatsHandle {
            state: Arc::clone(&self.state),
        }
    }
}

#[async_trait]
impl<T: Transport> Transport for ExogenousChannelTransport<T> {
    async fn send_packet(&self, target_addr: &str, payload: Bytes) -> TransportResult<()> {
        let payload_len = payload.len();
        let now = Instant::now();
        let (dropped, total_delay) = {
            let mut st = self.state.lock().expect("exogenous channel mutex");
            st.stats.packets_attempted += 1;

            let pace_delay = match st.check_bandwidth(payload_len, &self.config, now) {
                Ok(wait) => wait,
                Err(()) => {
                    st.stats.packets_dropped_bandwidth += 1;
                    return Ok(());
                }
            };

            if st.eval_at_instant(self.config.mode, now) {
                st.stats.packets_dropped_loss += 1;
                (true, Duration::ZERO)
            } else {
                let prop_delay = st.sample_delay(self.config.base_delay, self.config.jitter);
                st.stats.packets_forwarded += 1;
                st.stats.bytes_forwarded += payload_len as u64;
                (false, pace_delay + prop_delay)
            }
        };

        if dropped {
            trace!(
                target = target_addr,
                bytes = payload_len,
                "ExogenousChannelTransport dropped datagram"
            );
            return Ok(());
        }

        if !total_delay.is_zero() {
            tokio::time::sleep(total_delay).await;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn simulate_loss_stats(config: ChannelSimConfig, n: usize) -> (f64, u64) {
        let mut st = SimState::new(&config);
        let mut drops = 0usize;
        for _ in 0..n {
            if st.step_loss(config.loss_model) {
                drops += 1;
            }
        }
        (drops as f64 / n as f64, st.stats.max_burst_loss_observed)
    }

    #[test]
    fn resiglc_three_state_markov_presets_match_theoretical_stationary_loss() {
        // Analytical stationary loss rates for Table I presets:
        // EP1 (WLAN): ~13.9%, EP2 (GSM): ~7.9%, EP3 (GSM): ~32.4%
        let (ep1_rate, ep1_burst) = simulate_loss_stats(ChannelSimConfig::ep1_wlan(42), 100_000);
        let (ep2_rate, ep2_burst) = simulate_loss_stats(ChannelSimConfig::ep2_gsm(42), 100_000);
        let (ep3_rate, ep3_burst) = simulate_loss_stats(ChannelSimConfig::ep3_gsm(42), 100_000);

        assert!(
            (0.12..=0.16).contains(&ep1_rate),
            "EP1 WLAN stationary loss expected ~13.9%, got {:.2}%",
            ep1_rate * 100.0
        );
        assert!(
            (0.06..=0.10).contains(&ep2_rate),
            "EP2 GSM stationary loss expected ~7.9%, got {:.2}%",
            ep2_rate * 100.0
        );
        assert!(
            (0.30..=0.35).contains(&ep3_rate),
            "EP3 GSM stationary loss expected ~32.4%, got {:.2}%",
            ep3_rate * 100.0
        );
        // Harsh EP3 has much longer correlated bursts (q_c = 0.6305) than moderate EP2 (q_c = 0.2742)
        assert!(ep3_burst > ep2_burst);
        assert!(ep1_burst >= 4);
    }

    #[test]
    fn deterministic_seed_produces_identical_drop_traces() {
        let cfg_a = ChannelSimConfig::ep3_gsm(2026);
        let cfg_b = ChannelSimConfig::ep3_gsm(2026);
        let mut st_a = SimState::new(&cfg_a);
        let mut st_b = SimState::new(&cfg_b);

        for _ in 0..1_000 {
            assert_eq!(
                st_a.step_loss(cfg_a.loss_model),
                st_b.step_loss(cfg_b.loss_model)
            );
        }
    }

    #[test]
    fn gilbert_elliott_exhibits_burst_correlation() {
        let cfg = ChannelSimConfig::gilbert_elliott(7, 0.05, 0.20, 0.0, 0.90);
        // Stationary P(Bad) = 0.05 / (0.05 + 0.20) = 0.20 -> overall loss ~18%
        let (rate, max_burst) = simulate_loss_stats(cfg, 50_000);
        assert!((0.15..=0.21).contains(&rate), "got {:.2}%", rate * 100.0);
        assert!(max_burst >= 8, "expected correlated bursts, got {max_burst}");
    }

    #[test]
    fn token_bucket_drop_tail_and_pace_behave_as_configured() {
        let now = Instant::now();

        let drop_cfg =
            ChannelSimConfig::lossless(1).with_bandwidth(1_000, 1_000, BandwidthMode::DropTail);
        let mut st_drop = SimState::new(&drop_cfg);
        assert_eq!(st_drop.check_bandwidth(1_000, &drop_cfg, now), Ok(Duration::ZERO));
        assert_eq!(st_drop.check_bandwidth(500, &drop_cfg, now), Err(()));
        // After 500ms at 1000 B/s, 500 bytes replenished
        assert_eq!(
            st_drop.check_bandwidth(500, &drop_cfg, now + Duration::from_millis(500)),
            Ok(Duration::ZERO)
        );

        let pace_cfg =
            ChannelSimConfig::lossless(1).with_bandwidth(1_000, 1_000, BandwidthMode::Pace);
        let mut st_pace = SimState::new(&pace_cfg);
        assert_eq!(st_pace.check_bandwidth(1_000, &pace_cfg, now), Ok(Duration::ZERO));
        let wait = st_pace.check_bandwidth(500, &pace_cfg, now).expect("paced");
        assert!((wait.as_millis() as i64 - 500).abs() <= 5, "wait={wait:?}");
    }

    #[test]
    fn loss_model_analytical_self_check_passes_for_all_models() {
        let ep1 = ChannelSimConfig::ep1_wlan(1).loss_model;
        let ep2 = ChannelSimConfig::ep2_gsm(1).loss_model;
        let ep3 = ChannelSimConfig::ep3_gsm(1).loss_model;
        let ge = ChannelSimConfig::gilbert_elliott(1, 0.05, 0.20, 0.0, 1.0).loss_model;
        let iid = LossModel::Memoryless { drop_rate: 0.15 };

        for model in [ep1, ep2, ep3, ge, iid, LossModel::None] {
            let report = model
                .self_check(2026, 200_000, 0.015)
                .expect("self-check must match closed-form stationary loss & lag-1 autocorr");
            if matches!(model, LossModel::Memoryless { .. }) {
                assert!(report.empirical_lag1_autocorr.abs() < 0.015);
            }
        }
        assert!(ep3.analytics().lag1_autocorr > ep1.analytics().lag1_autocorr);
        assert!(ep1.analytics().lag1_autocorr > ep2.analytics().lag1_autocorr);
    }

    #[test]
    fn derive_channel_seed_prevents_linear_shift_collisions() {
        use std::collections::HashSet;
        assert_ne!(
            derive_channel_seed(100, "link", 1),
            derive_channel_seed(101, "link", 0)
        );
        assert_ne!(
            derive_channel_seed(100, "uplink", 0),
            derive_channel_seed(100, "downlink", 0)
        );
        let mut seen = HashSet::with_capacity(10_000);
        for base in 0..100u64 {
            for stream in 0..100u64 {
                assert!(seen.insert(derive_channel_seed(base, "ep1", stream)));
            }
        }
    }

    #[test]
    fn exogenous_replay_modes_are_bit_exact_and_jitter_isolated() {
        use crate::inproc::LocalBus;
        let bus = LocalBus::new();
        let anchor = Instant::now();

        // Two markov_v1 channels sharing (seed, namespace, stream_id, anchor) must produce
        // identical slot erasures even if one has non-zero jitter.
        let cfg_a = ExogenousChannelConfig::markov_v1(
            777,
            "v2x",
            3,
            ChannelSimConfig::ep1_wlan(0).loss_model,
            Duration::from_millis(5),
        )
        .with_anchor(anchor);
        let cfg_b = cfg_a
            .clone()
            .with_delay(Duration::from_millis(2), Duration::from_millis(10));

        let tx_a = ExogenousChannelTransport::new(bus.bind("exo-a").unwrap(), cfg_a);
        let tx_b = ExogenousChannelTransport::new(bus.bind("exo-b").unwrap(), cfg_b);
        for slot in 0..500u64 {
            assert_eq!(tx_a.eval_at_slot(slot), tx_b.eval_at_slot(slot));
        }

        // iid_slot_v2 and iid_packet_v2 deterministic parity checks
        let slot_cfg = ExogenousChannelConfig::iid_slot_v2(
            42,
            "slot",
            1,
            0.25,
            Duration::from_millis(10),
        );
        let s1 = ExogenousChannelTransport::new(bus.bind("exo-s1").unwrap(), slot_cfg.clone());
        let s2 = ExogenousChannelTransport::new(bus.bind("exo-s2").unwrap(), slot_cfg);
        let mut drops = 0usize;
        for slot in 0..2000u64 {
            let d1 = s1.eval_at_slot(slot);
            assert_eq!(d1, s2.eval_at_slot(slot));
            drops += usize::from(d1);
        }
        let rate = drops as f64 / 2000.0;
        assert!((0.20..=0.30).contains(&rate), "got {rate:.3}");

        let pkt_cfg = ExogenousChannelConfig::iid_packet_v2(42, "pkt", 1, 0.20);
        let p1 = ExogenousChannelTransport::new(bus.bind("exo-p1").unwrap(), pkt_cfg.clone());
        let p2 = ExogenousChannelTransport::new(bus.bind("exo-p2").unwrap(), pkt_cfg);
        for idx in 0..500u64 {
            assert_eq!(p1.eval_at_slot(idx), p2.eval_at_slot(idx));
        }
    }
}
