//! Hermes-Net v0.4.0 Reproducible Burst-Channel Ablation Study.
//!
//! Compares **Baseline (FP32, CompleteOnly, No FEC)** against **Hermes v0.4.0 (FP16 + Prefix
//! UEP-FEC + ISFR PrefixPartial)** over exact **ResiGLC (IEEE TMC 2026, Table I)** 3-state
//! Markov burst wireless channels (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`) via `ChannelSimTransport`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example v040_burst_channel_ablation
//! ```

use std::time::Duration;

use bytes::Bytes;
use hermes_net::core::{
    quantize_fp32_to_fp16, DeliveryPolicy, FecConfig, HermesPort, HermesPortConfig, DTYPE_FP16,
    DTYPE_FP32,
};
use hermes_net::transport::{ChannelSimConfig, ChannelSimTransport, Transport, UdpTransport};

struct AblationResult {
    delivered: usize,
    partial: u64,
    fec_recovered: u64,
    empirical_loss_pct: f64,
    max_burst: u64,
}

async fn run_scenario(
    sim_cfg: ChannelSimConfig,
    use_hermes_v04: bool,
    messages: usize,
) -> AblationResult {
    let rx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind rx");
    let rx_addr = rx_udp.local_addr().unwrap();

    let tx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind tx");
    let tx_sim = ChannelSimTransport::new(tx_udp, sim_cfg);
    let sim_stats = tx_sim.stats_handle();

    let delivery = if use_hermes_v04 {
        DeliveryPolicy::PrefixPartial {
            min_prefix_ratio: 0.5,
            assembly_timeout: Duration::from_millis(60),
        }
    } else {
        DeliveryPolicy::CompleteOnly {
            assembly_timeout: Duration::from_millis(60),
        }
    };

    let mut rx_port = HermesPort::spawn(
        rx_udp,
        HermesPortConfig::new(4040)
            .with_delivery_policy(delivery)
            .with_telemetry_interval(None),
    )
    .expect("spawn rx");

    let fec = use_hermes_v04.then(|| FecConfig::new(0.5, 0.75));
    let tx_port = HermesPort::spawn(
        tx_sim,
        HermesPortConfig::new(4040)
            .with_peer_addr(rx_addr)
            .with_fec(fec)
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    tx_port.wait_ready(Duration::from_secs(3)).await.expect("tx ready");
    rx_port.wait_ready(Duration::from_secs(3)).await.expect("rx ready");

    // 4096-dim latent embedding: 16 KiB FP32 (14 frags) vs 8 KiB FP16 (7 frags)
    let fp32: Vec<u8> = (0..4096)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let payload: Bytes = if use_hermes_v04 {
        quantize_fp32_to_fp16(&fp32).expect("fp16")
    } else {
        Bytes::from(fp32)
    };
    let dtype = if use_hermes_v04 { DTYPE_FP16 } else { DTYPE_FP32 };

    for _ in 0..messages {
        tx_port
            .send_latent([1, 4096, 0, 0], dtype, payload.clone())
            .await
            .expect("send");
        tokio::time::sleep(Duration::from_millis(6)).await;
    }

    let mut delivered = 0usize;
    while rx_port.recv_timeout(Duration::from_millis(200)).await.is_ok() {
        delivered += 1;
        if delivered >= messages {
            break;
        }
    }

    let rx_stats = rx_port.stats();
    let ch_stats = sim_stats.snapshot();
    let empirical_loss_pct = if ch_stats.packets_attempted > 0 {
        (ch_stats.packets_dropped_loss as f64 / ch_stats.packets_attempted as f64) * 100.0
    } else {
        0.0
    };
    AblationResult {
        delivered,
        partial: rx_stats.partial_packets_delivered,
        fec_recovered: rx_stats.fec_fragments_recovered,
        empirical_loss_pct,
        max_burst: ch_stats.max_burst_loss_observed,
    }
}

#[tokio::main]
async fn main() {
    let messages = 30usize;
    let seed = 2026u64;

    println!("=== Hermes-Net v0.4.0 Burst-Channel Ablation (ResiGLC 3-State Markov, seed={seed}) ===");
    println!(
        "{:<16} | {:<24} | {:>10} | {:>7} | {:>9} | {:>10} | {:>9}",
        "Channel", "Mode", "Delivered", "Partial", "FEC Recov", "Emp. Loss", "Max Burst"
    );
    println!("{}", "-".repeat(102));

    let presets: [(&str, ChannelSimConfig); 3] = [
        ("EP2 (GSM ~8%)", ChannelSimConfig::ep2_gsm(seed)),
        ("EP1 (WLAN ~14%)", ChannelSimConfig::ep1_wlan(seed)),
        ("EP3 (GSM ~32%)", ChannelSimConfig::ep3_gsm(seed)),
    ];

    for (name, cfg) in presets {
        let base = run_scenario(cfg.clone(), false, messages).await;
        let hermes = run_scenario(cfg, true, messages).await;

        println!(
            "{:<16} | {:<24} | {:>4}/{:<5} | {:>7} | {:>9} | {:>8.1}% | {:>9}",
            name,
            "Baseline (FP32, No FEC)",
            base.delivered,
            messages,
            base.partial,
            base.fec_recovered,
            base.empirical_loss_pct,
            base.max_burst
        );
        println!(
            "{:<16} | {:<24} | {:>4}/{:<5} | {:>7} | {:>9} | {:>8.1}% | {:>9}",
            name,
            "Hermes v0.4 (FP16+UEP)",
            hermes.delivered,
            messages,
            hermes.partial,
            hermes.fec_recovered,
            hermes.empirical_loss_pct,
            hermes.max_burst
        );
        println!("{}", "-".repeat(102));
    }
}
