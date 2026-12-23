//! v0.9.0 16-Node Mixed Mesh Chaos, Deadline TTL & Progressive Prefix Delivery Benchmark.
//!
//! Run with:
//! ```bash
//! cargo run --release --example v090_chaos_mesh_bench
//! ```

use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{
    DeliveryPolicy, HermesPort, HermesPortConfig, OutboundQueuePolicy, RoutingPolicy, SendOptions,
    DTYPE_FP32,
};
use hermes_net::guard::{AlignmentPolicy, NodeIdentity, SemanticProfile};
use hermes_net::transport::{ChannelSimConfig, ChannelSimTransport, LocalBus, UdpTransport};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Hermes-Net v0.9.0: Progressive Prefix + Deadline TTL + 16-Node Chaos Bench ===\n");

    // Part 1: Progressive Prefix Delivery latency-to-first-usable-prefix vs. CompleteOnly
    let mut rx_prog = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await?,
        HermesPortConfig::new(101)
            .with_max_fragment_payload(300)
            .with_delivery_policy(DeliveryPolicy::ProgressivePrefix {
                min_prefix_ratio: 0.25,
                step_ratio: 0.25,
                assembly_timeout: Duration::from_millis(120),
            })
            .with_fragment_pacing(None),
    )?;
    let tx_prog = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await?,
        HermesPortConfig::new(101)
            .with_peer_addr(rx_prog.local_addr())
            .with_max_fragment_payload(300)
            .with_fragment_pacing(None),
    )?;
    tx_prog.wait_ready(Duration::from_secs(3)).await?;
    rx_prog.wait_ready(Duration::from_secs(3)).await?;

    let tensor_bytes: Vec<u8> = (0..1024u32)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect();
    let t0 = Instant::now();
    tx_prog
        .send_latent_with_options(
            [16, 64, 0, 0],
            DTYPE_FP32,
            Bytes::from(tensor_bytes),
            SendOptions::new().with_ttl(Duration::from_secs(2)),
        )
        .await?;

    let mut stage = 0usize;
    loop {
        let pkt = rx_prog.recv_with_meta_timeout(Duration::from_secs(2)).await?;
        stage += 1;
        println!(
            "  [Progressive Stage {stage}] elapsed={:.2} ms | partial={} | prefix={}/{} frags ({:.0}%)",
            t0.elapsed().as_secs_f64() * 1000.0,
            pkt.meta.is_partial,
            pkt.meta.contiguous_prefix_fragments,
            pkt.meta.total_fragments,
            pkt.meta.received_prefix_ratio() * 100.0
        );
        if !pkt.meta.is_partial {
            break;
        }
    }

    // Part 2: 16-Node Mixed Mesh Chaos & Codebook Evolution Stress
    println!("\n--- Launching 16-Node Mixed Mesh (4 EP1-lossy + 11 clean workers + 1 coordinator) ---");
    let bus = LocalBus::new();
    let kb_v1 = SemanticProfile::from_codebook_bytes(b"bench-kb-v1", 1, 777, 128);
    let kb_v2 = SemanticProfile::from_codebook_bytes(b"bench-kb-v2", 2, 777, 128);

    let coord = HermesPort::spawn(
        bus.bind_with_capacity("coord", 512)?,
        HermesPortConfig::new(100)
            .with_extra_tasks([101, 102])
            .with_identity(NodeIdentity::generate())
            .with_semantic_profile(Some(kb_v1))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly)
            .with_routing_policy(RoutingPolicy::SubscriptionAware {
                include_legacy_peers: false,
            })
            .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
            .with_peer_timeout(Some(Duration::from_millis(600)))
            .with_heartbeat_interval(Some(Duration::from_millis(120)))
            .with_fragment_pacing(None),
    )?;

    let mut workers = Vec::with_capacity(15);
    for idx in 0..15usize {
        let cfg = HermesPortConfig::new(100)
            .with_extra_tasks([if idx % 2 == 0 { 101 } else { 102 }])
            .with_peer_addr("coord")
            .with_identity(NodeIdentity::generate())
            .with_semantic_profile(Some(kb_v1))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly)
            .with_peer_timeout(Some(Duration::from_millis(600)))
            .with_heartbeat_interval(Some(Duration::from_millis(120)))
            .with_fragment_pacing(None);
        let addr = format!("w-{idx}");
        let port = if idx < 4 {
            HermesPort::spawn(
                ChannelSimTransport::new(
                    bus.bind_with_capacity(&addr, 256)?,
                    ChannelSimConfig::ep1_wlan(42 + idx as u64),
                ),
                cfg,
            )?
        } else {
            HermesPort::spawn(bus.bind_with_capacity(&addr, 256)?, cfg)?
        };
        workers.push(port);
    }

    let mesh_t0 = Instant::now();
    coord.wait_peers(15, Duration::from_secs(5)).await?;
    println!(
        "  16-node authenticated handshake converged in {:.2} ms",
        mesh_t0.elapsed().as_secs_f64() * 1000.0
    );
    // Allow encrypted SubscriptionSync frames to converge across the 16-node mesh.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let expired_dl = Instant::now() - Duration::from_millis(1);
    for i in 0..25u32 {
        coord
            .send_tokens_with_options(
                vec![i],
                SendOptions::new().with_task_id(101).with_deadline(expired_dl),
            )
            .await?;
        coord
            .send_tokens_with_options(
                vec![100 + i],
                SendOptions::new()
                    .with_task_id(101)
                    .with_ttl(Duration::from_secs(2)),
            )
            .await?;
    }

    coord.update_semantic_profile(Some(kb_v2)).await?;
    for w in &workers {
        w.update_semantic_profile(Some(kb_v2)).await?;
    }
    tokio::time::sleep(Duration::from_millis(250)).await;

    let stats = coord.stats();
    println!(
        "  Chaos summary: active_peers={} sent={} expired_pruned={} key_rotations={} skipped_routing={} dropped_crypto={}",
        stats.active_peers,
        stats.packets_sent,
        stats.packets_dropped_expired,
        stats.key_rotations_completed,
        stats.packets_skipped_routing,
        stats.packets_dropped_crypto
    );
    Ok(())
}
