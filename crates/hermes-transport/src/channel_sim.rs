//! Reproducible, seeded wireless packet-loss and bandwidth-shaping channel simulator.
//!
//! [`ChannelSimTransport`] wraps any [`Transport`] to emulate realistic correlated wireless
//! links beyond naive i.i.d. Bernoulli drops:
//!
//! - **2-state Gilbert-Elliott burst loss** (`LossModel::GilbertElliott`).
//! - **3-state Markov burst packet-loss channel** (`LossModel::ThreeStateMarkov`) with exact
//!   published wireless presets from **ResiGLC** (Yao et al., *IEEE TMC* 2026, Table I;
//!   Yajnik et al., *IEEE INFOCOM* 1999; COST278): `EP1_WLAN`, `EP2_GSM`, and `EP3_GSM`.
//! - **Token-bucket bandwidth shaping** (`BandwidthMode::DropTail` or `BandwidthMode::Pace`).
//! - **Propagation latency and uniform jitter** (`base_delay` + `[0, jitter]`).
//! - **Deterministic seeding** (`StdRng::seed_from_u64`) for repeatable academic ablation studies.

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

struct SimState {
    rng: StdRng,
    ge_state: GeState,
    three_state: ThreeState,
    tokens: f64,
    last_refill: Instant,
    current_burst_loss: u64,
    stats: ChannelSimStats,
}

impl SimState {
    fn new(config: &ChannelSimConfig) -> Self {
        Self {
            rng: StdRng::seed_from_u64(config.seed),
            ge_state: GeState::Good,
            three_state: ThreeState::LongGood,
            tokens: config.bucket_burst_bytes as f64,
            last_refill: Instant::now(),
            current_burst_loss: 0,
            stats: ChannelSimStats::default(),
        }
    }

    /// Advances the stochastic loss model by one packet and returns `true` if the packet is dropped.
    fn step_loss(&mut self, model: LossModel) -> bool {
        let dropped = match model {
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
        let extra = Duration::from_nanos(self.rng.gen_range(0..=jitter_ns));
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
}
