//! v1.1.0 end-to-end tests:
//! 1. Unified process-wide monotonic stage timestamps (`enqueue -> fragment -> wire_tx ->
//!    wire_rx -> reassemble -> deliver`) + exact sequence/msg_id correlation.
//! 2. Online `BurstLossEstimator` + `min_rtt` queueing delay exposed via `LinkMetrics` and OpenMetrics.
//! 3. Theory-verified deterministic channel library (`LossModel::self_check`, `derive_channel_seed`,
//!    and live `ExogenousChannelTransport` `markov_v1` / `iid_slot_v2` / `iid_packet_v2`).
//! 4. Pluggable `FecPolicy`, `PacingPolicy`, and `RecoveryPolicy` via `PortPolicies` &
//!    `HermesPort::spawn_with_policies`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{
    DeliveryPolicy, FecConfig, FecDecisionContext, FecPolicy, HermesPort, HermesPortConfig,
    PacingContext, PacingPolicy, PortPolicies, RecoveryAction, RecoveryContext, RecoveryPolicy,
    RingSendStageRecorder, SemanticPayload, SendOptions, DTYPE_FP32,
};
use hermes_net::transport::{
    derive_channel_seed, ChannelSimConfig, ChannelSimTransport, ExogenousChannelConfig,
    ExogenousChannelTransport, LocalBus, LossModel,
};

#[tokio::test]
async fn end_to_end_monotonic_stage_timestamps_correlate_send_and_recv() {
    let bus = LocalBus::new();
    let recorder = Arc::new(RingSendStageRecorder::new(64));

    let mut rx = HermesPort::spawn(
        bus.bind("v110-stage-rx").expect("bind rx"),
        HermesPortConfig::new(110)
            .with_max_fragment_payload(300)
            .with_fragment_pacing(None),
    )
    .expect("spawn rx");

    let tx = HermesPort::spawn_with_policies(
        bus.bind("v110-stage-tx").expect("bind tx"),
        HermesPortConfig::new(110)
            .with_peer_addr("v110-stage-rx")
            .with_max_fragment_payload(300)
            .with_fec(Some(FecConfig::new(0.5, 0.5)))
            .with_fragment_pacing(None),
        PortPolicies::new().with_send_stage_hook(recorder.clone()),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // 1. Single-datagram packet stage correlation
    tx.send_tokens(vec![11, 22, 33]).await.expect("send single");
    let single_rx = rx
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv single");
    let single_recs = recorder.drain();
    assert_eq!(single_recs.len(), 1);
    let srec = single_recs[0];
    let rstages = single_rx.meta.stages;

    assert_eq!(srec.target_node, rx.node_id());
    assert_eq!(srec.task_id, 110);
    assert_eq!(srec.data_fragments, 1);
    assert_eq!(srec.fec_parity_shards, 0);
    assert_eq!(srec.msg_id, None);
    assert_eq!(rstages.msg_id, None);
    assert_eq!(srec.sequence_id, rstages.first_sequence_id);
    assert_eq!(rstages.first_sequence_id, rstages.last_sequence_id);
    assert!(srec.enqueue_us <= srec.fragment_us);
    assert!(srec.fragment_us <= srec.wire_tx_start_us);
    assert!(srec.wire_tx_start_us <= srec.wire_tx_end_us);
    assert!(srec.wire_tx_start_us <= rstages.first_wire_rx_us);
    assert!(rstages.first_wire_rx_us <= rstages.reassemble_done_us);
    assert!(rstages.reassemble_done_us <= rstages.deliver_us);
    assert!(srec.wire_bytes > srec.payload_bytes);

    // 2. Fragmented + Prefix UEP-FEC tensor stage correlation
    let tensor_bytes = Bytes::from(vec![0x3Fu8; 2048]);
    tx.send_latent([16, 32, 0, 0], DTYPE_FP32, tensor_bytes)
        .await
        .expect("send fragmented");
    let frag_rx = rx
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv fragmented");
    let frag_recs = recorder.drain();
    assert_eq!(frag_recs.len(), 1);
    let frec = frag_recs[0];
    let fstages = frag_rx.meta.stages;

    assert!(frec.data_fragments >= 6);
    assert!(frec.fec_parity_shards >= 2);
    assert!(frec.msg_id.is_some());
    assert_eq!(frec.msg_id, fstages.msg_id);
    assert_eq!(frec.sequence_id, fstages.first_sequence_id);
    assert!(fstages.last_sequence_id > fstages.first_sequence_id);
    assert!(frec.enqueue_us <= frec.fragment_us);
    assert!(frec.fragment_us <= frec.wire_tx_start_us);
    assert!(frec.wire_tx_start_us <= frec.wire_tx_end_us);
    assert!(frec.wire_tx_start_us <= fstages.first_wire_rx_us);
    assert!(fstages.first_wire_rx_us <= fstages.last_wire_rx_us);
    assert!(fstages.last_wire_rx_us <= fstages.reassemble_done_us);
    assert!(fstages.reassemble_done_us <= fstages.deliver_us);
}

#[tokio::test]
async fn online_burst_loss_and_queueing_delay_exposed_in_link_metrics_and_openmetrics() {
    let bus = LocalBus::new();

    // Receiver observes deterministic ResiGLC EP3 bursty wireless traffic on tx -> rx.
    let rx = HermesPort::spawn(
        ChannelSimTransport::new(
            bus.bind_with_capacity("v110-burst-rx", 512)
                .expect("bind rx"),
            ChannelSimConfig::lossless(1101).with_delay(Duration::from_millis(12), Duration::ZERO),
        ),
        HermesPortConfig::new(111)
            .with_telemetry_interval(Some(Duration::from_millis(40)))
            .with_fragment_pacing(None),
    )
    .expect("spawn rx");

    let tx = HermesPort::spawn(
        ChannelSimTransport::new(
            bus.bind_with_capacity("v110-burst-tx", 512)
                .expect("bind tx"),
            ChannelSimConfig::ep3_gsm(1102).with_delay(Duration::from_millis(12), Duration::ZERO),
        ),
        HermesPortConfig::new(111)
            .with_peer_addr("v110-burst-rx")
            .with_telemetry_interval(Some(Duration::from_millis(40)))
            .with_fragment_pacing(None),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(3)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(3)).await.expect("rx ready");

    // Stream 220 packets over EP3 (q_c = 0.6305, ~32.4% correlated burst loss).
    for i in 0..220u32 {
        tx.send_tokens(vec![i]).await.expect("send");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let rx_m = rx.link_metrics();
        if rx_m.len() == 1
            && rx_m[0].samples >= 2
            && rx_m[0].rx_burst_continuation_prob > 0.25
            && rx_m[0].rx_mean_burst_len > 1.3
            && rx_m[0].rx_lag1_autocorr > 0.05
        {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let rx_metrics = rx.link_metrics();
    assert_eq!(rx_metrics.len(), 1);
    let m = rx_metrics[0];
    assert!(m.samples >= 1, "expected telemetry samples on rx");
    assert!(
        m.min_rtt_ms >= 15.0,
        "expected min_rtt baseline >= 15ms, got {}",
        m.min_rtt_ms
    );
    assert!(m.queueing_delay_ms >= 0.0);
    assert!(
        m.rx_mean_burst_len > 1.3,
        "expected EP3 burst mean len > 1.3, got {}",
        m.rx_mean_burst_len
    );
    assert!(
        m.rx_burst_continuation_prob > 0.25,
        "expected EP3 p(B|B) > 0.25, got {}",
        m.rx_burst_continuation_prob
    );
    assert!(
        m.rx_lag1_autocorr > 0.05,
        "expected positive lag-1 autocorrelation on EP3 burst channel, got {}",
        m.rx_lag1_autocorr
    );

    let om = rx.render_openmetrics();
    assert!(om.contains("hermes_peer_min_rtt_ms{peer=\""));
    assert!(om.contains("hermes_peer_queueing_delay_ms{peer=\""));
    assert!(om.contains("hermes_peer_rx_mean_burst_len{peer=\""));
    assert!(om.contains("hermes_peer_rx_burst_continuation_prob{peer=\""));
}

#[tokio::test]
async fn exogenous_time_indexed_channel_replay_and_markov_self_check_e2e() {
    // 1. Mathematical self-check verifies unified 3-state Markov kernel matches closed-form
    //    stationary loss and lag-1 autocorrelation.
    let ep1 = ChannelSimConfig::ep1_wlan(0).loss_model;
    let report = ep1
        .self_check(4242, 150_000, 0.015)
        .expect("EP1 self-check");
    assert!((report.theoretical.stationary_loss_rate - 0.1389).abs() < 0.002);
    assert!((report.theoretical.burst_continuation_prob - 0.4072).abs() < 1e-6);
    assert!(report.theoretical.lag1_autocorr > 0.25);

    // 2. Collision-resistant seed derivation prevents shift collisions across runs & links.
    assert_ne!(
        derive_channel_seed(10, "ep1", 1),
        derive_channel_seed(11, "ep1", 0)
    );

    // 3. Live HermesPort traffic over ExogenousChannelTransport::markov_v1 + iid_slot_v2.
    let bus = LocalBus::new();
    let anchor = Instant::now();
    let rx_cfg = ExogenousChannelConfig::iid_slot_v2(
        99,
        "downlink",
        0,
        0.0,
        Duration::from_millis(10),
    )
    .with_anchor(anchor);
    let tx_cfg = ExogenousChannelConfig::markov_v1(
        99,
        "uplink",
        0,
        LossModel::Memoryless { drop_rate: 0.10 },
        Duration::from_millis(5),
    )
    .with_anchor(anchor);

    let mut rx = HermesPort::spawn(
        ExogenousChannelTransport::new(bus.bind("v110-exo-rx").unwrap(), rx_cfg),
        HermesPortConfig::new(112).with_fragment_pacing(None),
    )
    .expect("spawn rx");

    let exo_tx = ExogenousChannelTransport::new(bus.bind("v110-exo-tx").unwrap(), tx_cfg);
    let exo_stats = exo_tx.stats_handle();
    let tx = HermesPort::spawn(
        exo_tx,
        HermesPortConfig::new(112)
            .with_peer_addr("v110-exo-rx")
            .with_fragment_pacing(None),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(3)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(3)).await.expect("rx ready");

    for i in 0..30u32 {
        tx.send_tokens(vec![i]).await.expect("send");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    let mut got = 0usize;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && got < 20 {
        if rx.recv_timeout(Duration::from_millis(80)).await.is_ok() {
            got += 1;
        } else {
            break;
        }
    }
    assert!(got >= 15, "expected majority delivery over 10% exogenous loss, got {got}");
    assert!(exo_stats.snapshot().packets_attempted >= 30);
}

struct TaskSelectiveFecPolicy {
    invocations: Arc<AtomicUsize>,
}

impl FecPolicy for TaskSelectiveFecPolicy {
    fn decide_fec(&self, ctx: &FecDecisionContext) -> Option<FecConfig> {
        self.invocations.fetch_add(1, Ordering::Relaxed);
        if ctx.task_id == 501 {
            Some(FecConfig::new(0.5, 0.5))
        } else {
            None
        }
    }
}

struct CountingPacingPolicy {
    calls: Arc<AtomicUsize>,
}

impl PacingPolicy for CountingPacingPolicy {
    fn delay_after_send(&self, _ctx: &PacingContext) -> Duration {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Duration::ZERO
    }
}

/// Custom recovery policy emitting a partial snapshot immediately upon reaching 2 contiguous
/// leading fragments (and evicting), while Hermes-Net still enforces complete-only for criticals.
struct EagerTwoFragRecoveryPolicy {
    decisions: Arc<AtomicUsize>,
}

impl RecoveryPolicy for EagerTwoFragRecoveryPolicy {
    fn decide_recovery(&self, ctx: &RecoveryContext) -> RecoveryAction {
        self.decisions.fetch_add(1, Ordering::Relaxed);
        if ctx.contiguous_prefix_fragments >= 2 && ctx.received_fragments < ctx.total_fragments {
            RecoveryAction::EmitPartialAndEvict
        } else if ctx.timed_out {
            RecoveryAction::DropEvict
        } else {
            RecoveryAction::Wait
        }
    }
}

#[tokio::test]
async fn pluggable_fec_pacing_and_recovery_policies_work_live_without_forking_core() {
    let bus = LocalBus::new();
    let fec_calls = Arc::new(AtomicUsize::new(0));
    let pacing_calls = Arc::new(AtomicUsize::new(0));
    let recovery_calls = Arc::new(AtomicUsize::new(0));
    let recorder = Arc::new(RingSendStageRecorder::new(32));

    let mut rx = HermesPort::spawn_with_policies(
        bus.bind("v110-pol-rx").expect("bind rx"),
        HermesPortConfig::new(501)
            .with_extra_tasks([502])
            .with_max_fragment_payload(300)
            .with_delivery_policy(DeliveryPolicy::CompleteOnly {
                assembly_timeout: Duration::from_millis(200),
            })
            .with_fragment_pacing(None),
        PortPolicies::new().with_recovery_policy(Arc::new(EagerTwoFragRecoveryPolicy {
            decisions: Arc::clone(&recovery_calls),
        })),
    )
    .expect("spawn rx");

    let tx = HermesPort::spawn_with_policies(
        bus.bind("v110-pol-tx").expect("bind tx"),
        HermesPortConfig::new(501)
            .with_extra_tasks([502])
            .with_peer_addr("v110-pol-rx")
            .with_max_fragment_payload(300)
            .with_fragment_pacing(None),
        PortPolicies::new()
            .with_fec_policy(Arc::new(TaskSelectiveFecPolicy {
                invocations: Arc::clone(&fec_calls),
            }))
            .with_pacing_policy(Arc::new(CountingPacingPolicy {
                calls: Arc::clone(&pacing_calls),
            }))
            .with_send_stage_hook(recorder.clone()),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    let raw_tensor = Bytes::from(vec![0x40u8; 2048]); // ~8 fragments at 300B MTU

    // 1. Task 501 (non-critical): custom FecPolicy enables parity, custom RecoveryPolicy emits
    //    partial snapshot immediately at 2 contiguous fragments!
    tx.send_latent_with_options(
        [16, 32, 0, 0],
        DTYPE_FP32,
        raw_tensor.clone(),
        SendOptions::new().with_task_id(501),
    )
    .await
    .expect("send task 501");

    let pkt_501 = rx
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv task 501");
    assert!(pkt_501.meta.is_partial);
    assert_eq!(pkt_501.meta.contiguous_prefix_fragments, 2);
    assert!(matches!(
        pkt_501.packet.payload,
        SemanticPayload::LatentTensor { .. }
    ));

    // 2. Task 502 (critical): custom FecPolicy disables parity; runtime overrides custom
    //    RecoveryPolicy to enforce complete-only delivery for FLAG_CRITICAL_CONTROL!
    tx.send_latent_with_options(
        [16, 32, 0, 0],
        DTYPE_FP32,
        raw_tensor.clone(),
        SendOptions::new().with_task_id(502).with_critical(true),
    )
    .await
    .expect("send task 502 critical");

    let pkt_502 = rx
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv task 502 critical");
    assert!(!pkt_502.meta.is_partial, "critical frame must never emit partial");
    assert_eq!(
        pkt_502.packet.payload,
        SemanticPayload::LatentTensor {
            dims: [16, 32, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: raw_tensor,
        }
    );

    let rec_deadline = Instant::now() + Duration::from_secs(1);
    while recorder.len() < 2 && Instant::now() < rec_deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let recs = recorder.drain();
    assert_eq!(recs.len(), 2);
    assert!(recs[0].fec_parity_shards > 0, "task 501 must have FEC enabled by FecPolicy");
    assert_eq!(recs[1].fec_parity_shards, 0, "task 502 must have FEC disabled by FecPolicy");
    assert_eq!(fec_calls.load(Ordering::Relaxed), 2);
    assert!(pacing_calls.load(Ordering::Relaxed) >= 16);
    assert!(recovery_calls.load(Ordering::Relaxed) >= 2);
}

#[cfg(feature = "serde")]
#[test]
fn optional_serde_feature_covers_new_v110_dtos() {
    use hermes_net::core::{BurstLossSnapshot, RecvStageTimestamps, SendStageRecord};
    use hermes_net::transport::{ChannelSelfCheckReport, ExogenousChannelMode, LossModelAnalytics};

    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

    assert_serde::<BurstLossSnapshot>();
    assert_serde::<SendStageRecord>();
    assert_serde::<RecvStageTimestamps>();
    assert_serde::<LossModelAnalytics>();
    assert_serde::<ChannelSelfCheckReport>();
    assert_serde::<ExogenousChannelMode>();
}

#[test]
fn v111_hardening_regressions_qint8_nan_fragment_offsets_and_markov_slot_jump() {
    use hermes_net::core::{
        dequantize_qint8_to_fp32, quantize_fp32_to_qint8, FragmentHeader,
    };

    // 1. QINT8 safely sanitizes NaN / ±Inf inputs without poisoning scale, and rejects non-finite scale on decode.
    let nasty: Vec<u8> = [1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let q8 = quantize_fp32_to_qint8(&nasty).expect("quantize non-finite");
    let decoded = dequantize_qint8_to_fp32(&q8).expect("dequantize sanitized");
    let vals: Vec<f32> = decoded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!(vals.iter().all(|v| v.is_finite()));
    assert_eq!(vals[1], 0.0, "NaN must quantize to 0.0");

    let mut bad_scale = vec![0u8; 8];
    bad_scale[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(
        dequantize_qint8_to_fp32(&bad_scale).is_err(),
        "non-finite QINT8 scale header must be rejected"
    );

    // 2. FragmentHeader rejects spoofed offset-0 mismatch (frag_idx==0 with offset>0, or frag_idx>0 with offset==0).
    let bad_f0 = FragmentHeader {
        msg_id: 1,
        frag_idx: 0,
        frag_total: 2,
        total_payload_len: 200,
        frag_offset: 64,
    }
    .encode_chunk(&[0u8; 64]);
    assert!(FragmentHeader::decode_chunk(bad_f0).is_err());

    let bad_f1 = FragmentHeader {
        msg_id: 1,
        frag_idx: 1,
        frag_total: 2,
        total_payload_len: 200,
        frag_offset: 0,
    }
    .encode_chunk(&[0u8; 64]);
    assert!(FragmentHeader::decode_chunk(bad_f1).is_err());

    // 3. ExogenousChannelTransport MarkovV1 handles huge idle slot jumps deterministically in O(1) time.
    let bus = LocalBus::new();
    let cfg = ExogenousChannelConfig::markov_v1(
        111,
        "jump",
        0,
        ChannelSimConfig::ep1_wlan(0).loss_model,
        Duration::from_millis(1),
    );
    let a = ExogenousChannelTransport::new(bus.bind("jump-a").unwrap(), cfg.clone());
    let b = ExogenousChannelTransport::new(bus.bind("jump-b").unwrap(), cfg);
    let t0 = Instant::now();
    let d_a = a.eval_at_slot(10_000_000);
    let d_b = b.eval_at_slot(10_000_000);
    assert_eq!(d_a, d_b, "huge slot jump must remain 100% deterministic");
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "huge slot jump must execute in O(1) time, took {:?}",
        t0.elapsed()
    );
}
