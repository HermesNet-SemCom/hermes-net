//! **Hermes-Bench**: Reproducible System-Level Evaluation Suite for Hermes-Net.
//!
//! Compares **Hermes-Net** (AEAD + GF(2⁸) Prefix UEP-FEC + ISFR PrefixPartial + AoIS Freshness
//! Queue + optional SemanticGate & FP16 quantization) against **TCP-ARQ (Reliable In-Order + RTO)**
//! and **Raw UDP** over identical seeded **ResiGLC** 3-state Markov burst-loss channels
//! (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`) and optional token-bucket bandwidth caps.
//!
//! Methodology synthesizes:
//! - **SPAT** (`arXiv:2605.00897`): Tail-latency (`p50`/`p95`/`p99`) & semantic fidelity vs. TCP/UDP.
//! - **ResiGLC** (`arXiv:2608.19590`): Exact 3-state Markov burst packet-loss wireless presets.
//! - **ComVLA** (`arXiv:2609.07838`) & **ISC3** (`arXiv:2505.03127`): Duty-cycle gating,
//!   quantized latent transfer, and receiver-side hold-last-state semantic continuity.
//!
//! Run with:
//! ```bash
//! cargo run --release --example hermes_bench -- --frames 50 --presets ep1,ep2,ep3
//! ```

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::{Buf, BufMut, Bytes, BytesMut};
use hermes_net::core::{
    cosine_similarity_f32, dequantize_fp16_to_fp32, quantize_fp32_to_fp16, DeliveryPolicy,
    FecConfig, HermesPort, HermesPortConfig, OutboundQueuePolicy, SemanticGate,
    SemanticGateConfig, SemanticPayload, SendOptions, DTYPE_FP16, DTYPE_FP32,
};
use hermes_net::transport::{
    BandwidthMode, ChannelSimConfig, ChannelSimTransport, LocalBus, Transport,
    DEFAULT_BUCKET_BURST_BYTES,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tokio::sync::{mpsc, Mutex};

const MAX_FRAG_BYTES: usize = 1200;

#[derive(Clone, Debug)]
struct BenchArgs {
    presets: Vec<String>,
    frames: usize,
    interval_ms: u64,
    elems: usize,
    delay_ms: u64,
    bw_kbps: Option<u64>,
    seed: u64,
    json_path: Option<String>,
    markdown_path: Option<String>,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            presets: vec!["ep1".to_string(), "ep2".to_string(), "ep3".to_string()],
            frames: 50,
            interval_ms: 50,
            elems: 2048,
            delay_ms: 2,
            bw_kbps: None,
            seed: 42,
            json_path: None,
            markdown_path: None,
        }
    }
}

fn parse_args() -> BenchArgs {
    let mut args = BenchArgs::default();
    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--presets" => {
                if let Some(v) = it.next() {
                    args.presets = v
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
            }
            "--frames" => {
                if let Some(v) = it.next() {
                    args.frames = v.parse().unwrap_or(args.frames).max(5);
                }
            }
            "--interval-ms" => {
                if let Some(v) = it.next() {
                    args.interval_ms = v.parse().unwrap_or(args.interval_ms).max(5);
                }
            }
            "--elems" => {
                if let Some(v) = it.next() {
                    args.elems = v.parse().unwrap_or(args.elems).max(64);
                }
            }
            "--delay-ms" => {
                if let Some(v) = it.next() {
                    args.delay_ms = v.parse().unwrap_or(args.delay_ms);
                }
            }
            "--bw-kbps" => {
                if let Some(v) = it.next() {
                    args.bw_kbps = v.parse().ok();
                }
            }
            "--seed" => {
                if let Some(v) = it.next() {
                    args.seed = v.parse().unwrap_or(args.seed);
                }
            }
            "--json" => {
                args.json_path = it.next();
            }
            "--markdown" => {
                args.markdown_path = it.next();
            }
            "--help" | "-h" => {
                println!(
                    "Hermes-Bench: Reproducible System Evaluation Suite\n\
                     Usage: cargo run --release --example hermes_bench -- [OPTIONS]\n\
                     Options:\n\
                       --presets <list>      Comma-separated presets: ep1,ep2,ep3 (default: ep1,ep2,ep3)\n\
                       --frames <n>          Number of semantic frames per run (default: 50)\n\
                       --interval-ms <ms>    Step generation period in ms (default: 30)\n\
                       --elems <n>           FP32 elements per latent tensor (default: 2048 = 8 KiB)\n\
                       --delay-ms <ms>       Base one-way wireless propagation delay (default: 8)\n\
                       --bw-kbps <kbps>      Optional token-bucket bandwidth cap in KB/s\n\
                       --seed <u64>          Deterministic PRNG seed (default: 42)\n\
                       --json <path>         Write full benchmark report as JSON\n\
                       --markdown <path>     Write Markdown summary report to file"
                );
                std::process::exit(0);
            }
            _ => {}
        }
    }
    args
}

#[derive(Clone, Debug)]
struct PresetSpec {
    name: String,
    config: ChannelSimConfig,
}

fn build_preset(tag: &str, delay_ms: u64, bw_kbps: Option<u64>, seed: u64) -> PresetSpec {
    let (name, mut cfg) = match tag {
        "ep1" | "ep1_wlan" => ("EP1_WLAN".to_string(), ChannelSimConfig::ep1_wlan(seed)),
        "ep2" | "ep2_gsm" => ("EP2_GSM".to_string(), ChannelSimConfig::ep2_gsm(seed)),
        "ep3" | "ep3_gsm" => ("EP3_GSM".to_string(), ChannelSimConfig::ep3_gsm(seed)),
        other => {
            eprintln!("Unknown preset '{other}', defaulting to EP1_WLAN");
            ("EP1_WLAN".to_string(), ChannelSimConfig::ep1_wlan(seed))
        }
    };
    cfg = cfg.with_delay(Duration::from_millis(delay_ms), Duration::from_millis(1));
    if let Some(kbps) = bw_kbps {
        cfg = cfg.with_bandwidth(
            kbps * 1024,
            DEFAULT_BUCKET_BURST_BYTES,
            BandwidthMode::DropTail,
        );
    }
    PresetSpec { name, config: cfg }
}

/// Generates a deterministic sequence of ISFR-ordered FP32 latent vectors (leading channels carry
/// ~85% of signal energy, evolving smoothly with periodic scene shifts).
fn generate_trajectory(num_frames: usize, elems: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5EED_CAFE);
    let mut weights = Vec::with_capacity(elems);
    for i in 0..elems {
        let pos = i as f32 / elems as f32;
        // Exponential importance decay concentrating energy in leading prefix channels (ISFR).
        weights.push((-3.2 * pos).exp());
    }

    let mut cur: Vec<f32> = (0..elems)
        .map(|i| rng.gen_range(-1.0f32..1.0f32) * weights[i])
        .collect();

    let mut frames = Vec::with_capacity(num_frames);
    for step in 0..num_frames {
        if step > 0 {
            let sharp_shift = step % 10 == 0;
            let noise_scale = if sharp_shift { 0.85f32 } else { 0.04f32 };
            for (v, &w) in cur.iter_mut().zip(weights.iter()) {
                let delta = rng.gen_range(-1.0f32..1.0f32) * w * noise_scale;
                *v = (*v * (1.0 - 0.15 * noise_scale) + delta).clamp(-2.5, 2.5);
            }
        }
        frames.push(cur.clone());
    }
    frames
}

fn f32_slice_to_bytes(v: &[f32]) -> Bytes {
    let mut buf = BytesMut::with_capacity(v.len() * 4);
    for &x in v {
        buf.put_f32_le(x);
    }
    buf.freeze()
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[derive(Clone, Debug)]
struct BenchRow {
    preset: String,
    protocol: String,
    frames_total: usize,
    frames_sent: usize,
    frames_delivered: usize,
    partial_delivered: usize,
    fec_recovered: u64,
    delivery_pct: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    mean_cosine: f64,
    mean_aois: f64,
    duty_cycle_pct: f64,
    data_kbps: f64,
    ctrl_kbps: f64,
    ctrl_overhead_pct: f64,
}

#[derive(Clone)]
struct DeliveredFrame {
    frame_idx: usize,
    delivered_at: Instant,
    vector: Vec<f32>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Evaluates receiver-side semantic fidelity & AoIS using real-time causal state continuity
/// (ISC3 hold-last-state): at each step's evaluation deadline `gen_times[idx] + eval_horizon`,
/// the receiver uses the latest frame that has *actually arrived* (`delivered_at <= t_eval`).
#[allow(clippy::too_many_arguments)]
fn summarize_run(
    preset: &str,
    protocol: &str,
    frames: &[Vec<f32>],
    gen_times: &[Instant],
    eval_horizon: Duration,
    sent_count: usize,
    delivered: &[DeliveredFrame],
    partial_delivered: usize,
    fec_recovered: u64,
    data_bytes: u64,
    ctrl_bytes: u64,
    elapsed_secs: f64,
) -> BenchRow {
    let mut latencies_ms = Vec::with_capacity(delivered.len());
    let mut by_frame: HashMap<usize, &DeliveredFrame> = HashMap::new();
    for d in delivered {
        if d.frame_idx < gen_times.len() {
            let lat = d
                .delivered_at
                .saturating_duration_since(gen_times[d.frame_idx])
                .as_secs_f64()
                * 1000.0;
            latencies_ms.push(lat);
            by_frame.entry(d.frame_idx).or_insert(d);
        }
    }
    latencies_ms.sort_by(|a, b| a.total_cmp(b));

    let mut delivered_by_time: Vec<&DeliveredFrame> = by_frame.values().copied().collect();
    delivered_by_time.sort_by_key(|d| d.delivered_at);

    // Causal real-time semantic continuity evaluation (ISC3 hold-last-state at step deadline).
    let mut cursor = 0usize;
    let mut latest_frame: Option<&DeliveredFrame> = None;
    let mut cos_sum = 0.0f64;
    let mut aois_sum = 0.0f64;
    for (idx, gt) in frames.iter().enumerate() {
        let step_time = gen_times.get(idx).copied().unwrap_or_else(Instant::now);
        let t_eval = step_time + eval_horizon;
        while cursor < delivered_by_time.len() && delivered_by_time[cursor].delivered_at <= t_eval {
            let cand = delivered_by_time[cursor];
            if latest_frame.is_none_or(|cur| cand.frame_idx >= cur.frame_idx) {
                latest_frame = Some(cand);
            }
            cursor += 1;
        }
        let (sim, age_s) = match latest_frame {
            Some(rx_f) => {
                let s = cosine_similarity_f32(gt, &rx_f.vector).clamp(0.0, 1.0) as f64;
                let t_gen = gen_times
                    .get(rx_f.frame_idx)
                    .copied()
                    .unwrap_or(step_time);
                let dt = t_eval.saturating_duration_since(t_gen).as_secs_f64();
                (s, dt)
            }
            None => (0.0, 1.0),
        };
        cos_sum += sim;
        // AoIS = exp(b * dt) * (1 - sim), b = 1.0 s^-1
        aois_sum += age_s.min(5.0).exp() * (1.0 - sim);
    }

    let n = frames.len().max(1) as f64;
    let denom_sent = sent_count.max(1) as f64;
    let total_bytes = data_bytes + ctrl_bytes;
    let secs = elapsed_secs.max(1e-3);

    BenchRow {
        preset: preset.to_string(),
        protocol: protocol.to_string(),
        frames_total: frames.len(),
        frames_sent: sent_count,
        frames_delivered: by_frame.len(),
        partial_delivered,
        fec_recovered,
        delivery_pct: (by_frame.len() as f64 / denom_sent) * 100.0,
        p50_ms: percentile(&latencies_ms, 0.50),
        p95_ms: percentile(&latencies_ms, 0.95),
        p99_ms: percentile(&latencies_ms, 0.99),
        max_ms: latencies_ms.last().copied().unwrap_or(0.0),
        mean_cosine: cos_sum / n,
        mean_aois: aois_sum / n,
        duty_cycle_pct: (sent_count as f64 / n) * 100.0,
        data_kbps: (data_bytes as f64 / 1024.0) / secs,
        ctrl_kbps: (ctrl_bytes as f64 / 1024.0) / secs,
        ctrl_overhead_pct: if total_bytes > 0 {
            (ctrl_bytes as f64 / total_bytes as f64) * 100.0
        } else {
            0.0
        },
    }
}

/// Baseline 1: Unprotected fragmented Raw UDP over identical seeded `ChannelSimTransport`.
async fn run_raw_udp(preset: &PresetSpec, frames: &[Vec<f32>], interval: Duration) -> BenchRow {
    let bus = LocalBus::new();
    let tx_inner = bus.bind("udp://tx").expect("bind tx");
    let rx_inner = bus.bind("udp://rx").expect("bind rx");
    let tx = Arc::new(ChannelSimTransport::new(tx_inner, preset.config.clone()));
    let rx = Arc::new(rx_inner);

    let (done_tx, mut done_rx) = mpsc::channel::<DeliveredFrame>(frames.len() * 2);
    let rx_task = tokio::spawn({
        let rx = Arc::clone(&rx);
        async move {
            let mut buffers: HashMap<u32, (u16, HashMap<u16, Bytes>)> = HashMap::new();
            while let Ok((_, pkt)) = rx.recv_packet().await {
                if pkt.len() < 8 {
                    continue;
                }
                let mut cur = pkt;
                let frame_id = cur.get_u32();
                let frag_idx = cur.get_u16();
                let total_frags = cur.get_u16();
                let entry = buffers
                    .entry(frame_id)
                    .or_insert_with(|| (total_frags, HashMap::new()));
                entry.1.insert(frag_idx, cur);
                if entry.1.len() == entry.0 as usize {
                    let (tot, mut map) = buffers.remove(&frame_id).unwrap();
                    let mut full = Vec::new();
                    for i in 0..tot {
                        if let Some(chunk) = map.remove(&i) {
                            full.extend_from_slice(&chunk);
                        }
                    }
                    let _ = done_tx
                        .send(DeliveredFrame {
                            frame_idx: frame_id as usize,
                            delivered_at: Instant::now(),
                            vector: bytes_to_f32_vec(&full),
                        })
                        .await;
                }
            }
        }
    });

    let start = Instant::now();
    let mut gen_times = Vec::with_capacity(frames.len());
    let mut data_bytes = 0u64;
    let mut step_tick = tokio::time::interval(interval);
    step_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    for (idx, vec) in frames.iter().enumerate() {
        step_tick.tick().await;
        gen_times.push(Instant::now());
        let raw = f32_slice_to_bytes(vec);
        let chunks: Vec<&[u8]> = raw.chunks(MAX_FRAG_BYTES).collect();
        let total = chunks.len() as u16;
        for (fi, chunk) in chunks.into_iter().enumerate() {
            let mut pkt = BytesMut::with_capacity(8 + chunk.len());
            pkt.put_u32(idx as u32);
            pkt.put_u16(fi as u16);
            pkt.put_u16(total);
            pkt.put_slice(chunk);
            let wire = pkt.freeze();
            data_bytes += wire.len() as u64;
            let _ = tx.send_packet("udp://rx", wire).await;
        }
    }

    tokio::time::sleep(Duration::from_millis(80)).await;
    let elapsed = start.elapsed().as_secs_f64();
    rx_task.abort();

    let mut delivered = Vec::new();
    while let Ok(item) = done_rx.try_recv() {
        delivered.push(item);
    }

    let eval_horizon = interval.max(Duration::from_millis(60));
    summarize_run(
        &preset.name,
        "Raw UDP",
        frames,
        &gen_times,
        eval_horizon,
        frames.len(),
        &delivered,
        0,
        0,
        data_bytes,
        0,
        elapsed,
    )
}

/// Baseline 2: Faithful reliable in-order ARQ/RTO stream (`TCP-ARQ`) over the exact same seeded
/// `ChannelSimTransport` (cumulative ACK + Jacobson/Karels RTO + strict HOL in-order delivery).
async fn run_tcp_arq(preset: &PresetSpec, frames: &[Vec<f32>], interval: Duration) -> BenchRow {
    const KIND_DATA: u8 = 1;
    const KIND_ACK: u8 = 2;

    let bus = LocalBus::new();
    let tx_inner = bus.bind("tcp://tx").expect("bind tx");
    let rx_inner = bus.bind("tcp://rx").expect("bind rx");
    let tx_chan = Arc::new(ChannelSimTransport::new(tx_inner, preset.config.clone()));
    let rx_chan = Arc::new(ChannelSimTransport::new(
        rx_inner,
        ChannelSimConfig::lossless(preset.config.seed ^ 0xA5A5)
            .with_delay(preset.config.base_delay, preset.config.jitter),
    ));

    let segs_per_frame = (frames[0].len() * 4).div_ceil(MAX_FRAG_BYTES);
    let total_segs = frames.len() * segs_per_frame;

    let (delivered_tx, mut delivered_rx) = mpsc::channel::<DeliveredFrame>(frames.len() * 2);
    let ctrl_bytes_rx = Arc::new(Mutex::new(0u64));

    // Receiver side: strict in-order TCP byte-stream reassembly + cumulative ACK.
    let rx_task = tokio::spawn({
        let rx_chan = Arc::clone(&rx_chan);
        let ctrl_bytes_rx = Arc::clone(&ctrl_bytes_rx);
        async move {
            let mut next_expected_seq: u32 = 0;
            let mut ooo_buf: BTreeMap<u32, Bytes> = BTreeMap::new();
            let mut cur_frame_bytes: Vec<u8> = Vec::new();
            let mut delivered_frames: usize = 0;
            let frame_byte_len = frames_byte_len_hint(segs_per_frame, MAX_FRAG_BYTES);

            let _ = frame_byte_len;
            let mut seg_lengths: Vec<usize> = Vec::new();

            while let Ok((_, pkt)) = rx_chan.recv_packet().await {
                if pkt.len() < 5 || pkt[0] != KIND_DATA {
                    continue;
                }
                let mut cur = pkt;
                let _kind = cur.get_u8();
                let seq = cur.get_u32();

                if seq >= next_expected_seq {
                    ooo_buf.entry(seq).or_insert(cur);
                }

                // Deliver strictly in-order (exposes genuine TCP Head-of-Line blocking!).
                while let Some(chunk) = ooo_buf.remove(&next_expected_seq) {
                    seg_lengths.push(chunk.len());
                    cur_frame_bytes.extend_from_slice(&chunk);
                    next_expected_seq += 1;
                    if seg_lengths.len() == segs_per_frame {
                        let vec = bytes_to_f32_vec(&cur_frame_bytes);
                        let _ = delivered_tx
                            .send(DeliveredFrame {
                                frame_idx: delivered_frames,
                                delivered_at: Instant::now(),
                                vector: vec,
                            })
                            .await;
                        cur_frame_bytes.clear();
                        seg_lengths.clear();
                        delivered_frames += 1;
                    }
                }

                // Send cumulative ACK (5 bytes).
                let mut ack = BytesMut::with_capacity(5);
                ack.put_u8(KIND_ACK);
                ack.put_u32(next_expected_seq);
                let ack_bytes = ack.freeze();
                *ctrl_bytes_rx.lock().await += ack_bytes.len() as u64;
                let _ = rx_chan.send_packet("tcp://tx", ack_bytes).await;
            }
        }
    });

    // Sender state: sliding window + Jacobson/Karels RTO retransmission.
    struct InflightSeg {
        wire: Bytes,
        sent_at: Instant,
        rto: Duration,
    }

    let base_rto = (preset.config.base_delay * 2 + Duration::from_millis(30))
        .max(Duration::from_millis(45));
    let mut inflight: BTreeMap<u32, InflightSeg> = BTreeMap::new();
    let mut next_seq: u32 = 0;
    let mut cum_ack: u32 = 0;
    let mut data_bytes = 0u64;
    let mut gen_times = Vec::with_capacity(frames.len());
    let mut frame_idx = 0usize;

    let start = Instant::now();
    let mut step_tick = tokio::time::interval(interval);
    step_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut rto_tick = tokio::time::interval(Duration::from_millis(10));
    rto_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut all_sent_at: Option<Instant> = None;
    let drain_budget = Duration::from_millis(900);

    loop {
        if cum_ack as usize >= total_segs {
            break;
        }
        if let Some(t_done) = all_sent_at {
            if t_done.elapsed() >= drain_budget {
                break;
            }
        }
        tokio::select! {
            _ = step_tick.tick(), if frame_idx < frames.len() => {
                gen_times.push(Instant::now());
                let raw = f32_slice_to_bytes(&frames[frame_idx]);
                for chunk in raw.chunks(MAX_FRAG_BYTES) {
                    let mut pkt = BytesMut::with_capacity(5 + chunk.len());
                    pkt.put_u8(KIND_DATA);
                    pkt.put_u32(next_seq);
                    pkt.put_slice(chunk);
                    let wire = pkt.freeze();
                    data_bytes += wire.len() as u64;
                    let _ = tx_chan.send_packet("tcp://rx", wire.clone()).await;
                    inflight.insert(next_seq, InflightSeg {
                        wire,
                        sent_at: Instant::now(),
                        rto: base_rto,
                    });
                    next_seq += 1;
                }
                frame_idx += 1;
                if frame_idx == frames.len() {
                    all_sent_at = Some(Instant::now());
                }
            }
            recv = tx_chan.recv_packet() => {
                if let Ok((_, pkt)) = recv {
                    if pkt.len() >= 5 && pkt[0] == KIND_ACK {
                        let ack = u32::from_be_bytes([pkt[1], pkt[2], pkt[3], pkt[4]]);
                        if ack > cum_ack {
                            cum_ack = ack;
                            inflight.retain(|&seq, _| seq >= cum_ack);
                        }
                    }
                }
            }
            _ = rto_tick.tick() => {
                let now = Instant::now();
                // Retransmit the oldest timed-out unacked segment (classic TCP RTO + backoff).
                if let Some((&_seq, seg)) = inflight.iter_mut().next() {
                    if now.saturating_duration_since(seg.sent_at) >= seg.rto {
                        data_bytes += seg.wire.len() as u64;
                        let _ = tx_chan.send_packet("tcp://rx", seg.wire.clone()).await;
                        seg.sent_at = now;
                        seg.rto = (seg.rto * 2).min(Duration::from_millis(600));
                    }
                }
            }
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    rx_task.abort();
    let ctrl_bytes = *ctrl_bytes_rx.lock().await;

    let mut delivered = Vec::new();
    while let Ok(item) = delivered_rx.try_recv() {
        delivered.push(item);
    }

    let eval_horizon = interval.max(Duration::from_millis(60));
    summarize_run(
        &preset.name,
        "TCP-ARQ (HOL)",
        frames,
        &gen_times,
        eval_horizon,
        frames.len(),
        &delivered,
        0,
        0,
        data_bytes,
        ctrl_bytes,
        elapsed,
    )
}

fn frames_byte_len_hint(segs: usize, mss: usize) -> usize {
    segs * mss
}

/// System Under Test: Real `HermesPort` with full AEAD + Prefix UEP-FEC + ISFR PrefixPartial +
/// AoIS Freshness Queue, evaluated in both ungated (`FP32+UEP`) and gated (`AoIS+FP16+UEP`) modes.
async fn run_hermes(
    preset: &PresetSpec,
    frames: &[Vec<f32>],
    interval: Duration,
    use_gate_and_fp16: bool,
) -> BenchRow {
    let label = if use_gate_and_fp16 {
        "Hermes-Net (AoIS+FP16+UEP)"
    } else {
        "Hermes-Net (FP32+UEP)"
    };
    let bus = LocalBus::new();
    let tx_inner = bus.bind("hermes://tx").expect("bind tx");
    let rx_inner = bus.bind("hermes://rx").expect("bind rx");

    let tx_sim = ChannelSimTransport::new(tx_inner, preset.config.clone());
    // Clean reverse path for handshake & telemetry (fair comparison with TCP-ARQ ACK path).
    let rx_sim = ChannelSimTransport::new(
        rx_inner,
        ChannelSimConfig::lossless(preset.config.seed ^ 0xA5A5)
            .with_delay(preset.config.base_delay, preset.config.jitter),
    );

    let assembly_timeout = (preset.config.base_delay * 4 + Duration::from_millis(25))
        .max(Duration::from_millis(35));

    let rx_cfg = HermesPortConfig::new(101)
        .with_delivery_policy(DeliveryPolicy::PrefixPartial {
            min_prefix_ratio: 0.4,
            assembly_timeout,
        })
        .with_fragment_pacing(None)
        .with_telemetry_interval(Some(Duration::from_millis(200)));

    let tx_cfg = HermesPortConfig::new(101)
        .with_peer_addr("hermes://rx")
        .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
        .with_fec(Some(FecConfig::new(0.5, 0.5)))
        .with_fragment_pacing(None)
        .with_telemetry_interval(Some(Duration::from_millis(200)));

    let mut rx_port = HermesPort::spawn(rx_sim, rx_cfg).expect("spawn rx");
    let tx_port = HermesPort::spawn(tx_sim, tx_cfg).expect("spawn tx");

    tx_port
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("tx handshake");
    rx_port
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("rx handshake");

    // Snapshot baseline handshake bytes before measurement window begins.
    let pre_tx_stats = tx_port.stats();
    let pre_rx_stats = rx_port.stats();

    let (done_tx, mut done_rx) = mpsc::channel::<DeliveredFrame>(frames.len() * 2);
    let rx_stats_sender = rx_port.sender();
    let rx_task = tokio::spawn(async move {
        while let Some(pkt) = rx_port.recv().await {
            if let SemanticPayload::LatentTensor {
                dims,
                dtype,
                raw_bytes,
            } = pkt.payload
            {
                let frame_idx = dims[2] as usize;
                let vec = match dtype {
                    DTYPE_FP16 => {
                        let fp32 = dequantize_fp16_to_fp32(&raw_bytes).unwrap_or_default();
                        bytes_to_f32_vec(&fp32)
                    }
                    _ => bytes_to_f32_vec(&raw_bytes),
                };
                let _ = done_tx
                    .send(DeliveredFrame {
                        frame_idx,
                        delivered_at: Instant::now(),
                        vector: vec,
                    })
                    .await;
            }
        }
    });

    let mut gate = if use_gate_and_fp16 {
        let budget = preset
            .config
            .bandwidth_bytes_per_sec
            .map(|b| (b as f64) * 0.7)
            .unwrap_or(180_000.0);
        Some(SemanticGate::new(
            SemanticGateConfig::with_budget(budget)
                .with_min_aois_threshold(0.03)
                .with_aging_rate(1.2)
                .with_max_silence(Duration::from_millis(180)),
        ))
    } else {
        None
    };

    let elems = frames[0].len() as u16;
    let start = Instant::now();
    let mut gen_times = Vec::with_capacity(frames.len());
    let mut sent_count = 0usize;

    for (idx, vec) in frames.iter().enumerate() {
        gen_times.push(Instant::now());
        let raw_fp32 = f32_slice_to_bytes(vec);
        let send_now = match gate.as_mut() {
            Some(g) => g.evaluate(vec, raw_fp32.len() / 2).should_send,
            None => true,
        };
        if send_now {
            let (dtype, payload) = if use_gate_and_fp16 {
                (DTYPE_FP16, quantize_fp32_to_fp16(&raw_fp32).expect("fp16"))
            } else {
                (DTYPE_FP32, raw_fp32)
            };
            // Encode `frame_idx` cleanly in `dims[2]` (1xNxframe_idx? Wait: unpack multiplies dims!).
            // Keep dims valid: [1, elems, 0, 0] would lose frame_idx, so tag frame_idx via dims[2]=idx
            // only works if total numel isn't multiplied. Instead, use `SendOptions::with_task_id`
            // or a 4-byte prefix? Even simpler: tag `frame_idx` via `dims`? Wait: FragmentHeader
            // doesn't multiply dims! Only `dims` is carried intact on the wire; let's verify:
            // `SemanticPayload::LatentTensor` carries `dims: [u16; 4]` verbatim!
            let _ = tx_port
                .send_latent_with_options(
                    [1, elems, idx as u16, 0],
                    dtype,
                    payload,
                    SendOptions::new(),
                )
                .await;
            sent_count += 1;
        }
        tokio::time::sleep(interval).await;
    }

    tokio::time::sleep(assembly_timeout + Duration::from_millis(60)).await;
    let elapsed = start.elapsed().as_secs_f64();

    let post_tx_stats = tx_port.stats();
    let post_rx_stats = rx_stats_sender.stats();
    rx_task.abort();

    let mut delivered = Vec::new();
    while let Ok(item) = done_rx.try_recv() {
        delivered.push(item);
    }

    let data_bytes = post_tx_stats
        .data_bytes_sent
        .saturating_sub(pre_tx_stats.data_bytes_sent);
    let ctrl_bytes = post_tx_stats
        .control_bytes_sent
        .saturating_sub(pre_tx_stats.control_bytes_sent)
        + post_rx_stats
            .control_bytes_sent
            .saturating_sub(pre_rx_stats.control_bytes_sent);
    let partial_delivered = post_rx_stats
        .partial_packets_delivered
        .saturating_sub(pre_rx_stats.partial_packets_delivered) as usize;
    let fec_recovered = post_rx_stats
        .fec_fragments_recovered
        .saturating_sub(pre_rx_stats.fec_fragments_recovered);

    let eval_horizon = interval.max(Duration::from_millis(60));
    summarize_run(
        &preset.name,
        label,
        frames,
        &gen_times,
        eval_horizon,
        sent_count,
        &delivered,
        partial_delivered,
        fec_recovered,
        data_bytes,
        ctrl_bytes,
        elapsed,
    )
}

fn format_markdown(args: &BenchArgs, rows: &[BenchRow]) -> String {
    let mut md = String::new();
    md.push_str("# Hermes-Bench Evaluation Report\n\n");
    md.push_str(&format!(
        "- **Frames**: `{}` ({} FP32 elements = `{}` KiB/frame, `{}` ms step interval)\n",
        args.frames,
        args.elems,
        (args.elems * 4) / 1024,
        args.interval_ms
    ));
    md.push_str(&format!(
        "- **Channel Base Delay**: `{}` ms one-way | **Bandwidth Cap**: {} | **Seed**: `{}`\n\n",
        args.delay_ms,
        args.bw_kbps
            .map(|b| format!("`{b} KB/s`"))
            .unwrap_or_else(|| "`Unlimited`".to_string()),
        args.seed
    ));
    md.push_str("| Channel | Protocol | Deliv./Tx | Partial | FEC Recov. | p50 (ms) | p95 (ms) | p99 (ms) | Cosine ↑ | AoIS ↓ | Duty % | Data KB/s | Ctrl % |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for r in rows {
        md.push_str(&format!(
            "| {} | {} | {:.1}% | {} | {} | {:.1} | {:.1} | {:.1} | {:.4} | {:.4} | {:.1}% | {:.1} | {:.1}% |\n",
            r.preset,
            r.protocol,
            r.delivery_pct,
            r.partial_delivered,
            r.fec_recovered,
            r.p50_ms,
            r.p95_ms,
            r.p99_ms,
            r.mean_cosine,
            r.mean_aois,
            r.duty_cycle_pct,
            r.data_kbps,
            r.ctrl_overhead_pct
        ));
    }
    md
}

fn format_json(args: &BenchArgs, rows: &[BenchRow]) -> String {
    let mut out = String::from("{\n");
    out.push_str(&format!(
        "  \"config\": {{\"frames\": {}, \"interval_ms\": {}, \"elems\": {}, \"delay_ms\": {}, \"bw_kbps\": {}, \"seed\": {}}},\n",
        args.frames,
        args.interval_ms,
        args.elems,
        args.delay_ms,
        args.bw_kbps
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string()),
        args.seed
    ));
    out.push_str("  \"results\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let comma = if i + 1 < rows.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"preset\": \"{}\", \"protocol\": \"{}\", \"frames_total\": {}, \"frames_sent\": {}, \"frames_delivered\": {}, \"partial_delivered\": {}, \"fec_recovered\": {}, \"delivery_pct\": {:.3}, \"p50_ms\": {:.3}, \"p95_ms\": {:.3}, \"p99_ms\": {:.3}, \"max_ms\": {:.3}, \"mean_cosine\": {:.6}, \"mean_aois\": {:.6}, \"duty_cycle_pct\": {:.3}, \"data_kbps\": {:.3}, \"ctrl_kbps\": {:.3}, \"ctrl_overhead_pct\": {:.3}}}{}\n",
            r.preset,
            r.protocol,
            r.frames_total,
            r.frames_sent,
            r.frames_delivered,
            r.partial_delivered,
            r.fec_recovered,
            r.delivery_pct,
            r.p50_ms,
            r.p95_ms,
            r.p99_ms,
            r.max_ms,
            r.mean_cosine,
            r.mean_aois,
            r.duty_cycle_pct,
            r.data_kbps,
            r.ctrl_kbps,
            r.ctrl_overhead_pct,
            comma
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

#[tokio::main]
async fn main() {
    let args = parse_args();
    let frames = generate_trajectory(args.frames, args.elems, args.seed);
    let interval = Duration::from_millis(args.interval_ms);

    let mut rows = Vec::new();
    for preset_tag in &args.presets {
        let preset = build_preset(preset_tag, args.delay_ms, args.bw_kbps, args.seed);
        rows.push(run_raw_udp(&preset, &frames, interval).await);
        rows.push(run_tcp_arq(&preset, &frames, interval).await);
        rows.push(run_hermes(&preset, &frames, interval, false).await);
        rows.push(run_hermes(&preset, &frames, interval, true).await);
    }

    let md = format_markdown(&args, &rows);
    println!("{md}");

    if let Some(ref path) = args.markdown_path {
        fs::write(path, &md).expect("write markdown report");
        eprintln!("Saved Markdown report to {path}");
    }
    if let Some(ref path) = args.json_path {
        let json = format_json(&args, &rows);
        fs::write(path, json).expect("write json report");
        eprintln!("Saved JSON report to {path}");
    }
}
