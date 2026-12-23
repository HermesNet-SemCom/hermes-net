//! Zero-dependency Prometheus / OpenMetrics 1.0 text exposition renderer for [`crate::HermesPort`].
//!
//! Inspired by **Embodied Semantic Communication (ESC)** (*arXiv:2609.35936*, Section VI-A:
//! *Measurable Semantic Reliability Under Dynamic Environments*), this module exposes live,
//! online-measurable transport, cryptographic, FEC, AoIS, alignment, and per-peer ABR telemetry
//! in standard Prometheus / OpenMetrics format with zero external crate dependencies.

use std::collections::HashMap;
use std::fmt::Write;

use crate::port::{HermesPortStatsSnapshot, PeerInfo};
use crate::telemetry::{LinkAdvice, RecommendedQuantize};

#[inline]
fn short_node_hex_bytes(node_id: &[u8; 32]) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, &b) in node_id[..8].iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    out
}

#[inline]
fn finite_non_neg(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn quantize_tier_code(q: RecommendedQuantize) -> u8 {
    match q {
        RecommendedQuantize::Fp32 => 0,
        RecommendedQuantize::Fp16 => 1,
        RecommendedQuantize::QInt8 => 2,
    }
}

/// Renders a [`HermesPortStatsSnapshot`], outbound queue backlog, peer roster, and per-peer
/// [`LinkAdvice`] list in standard Prometheus / OpenMetrics 1.0 text exposition format.
pub fn render_port_openmetrics(
    stats: &HermesPortStatsSnapshot,
    outbound_queue_backlog: usize,
    peers: &[PeerInfo],
    advices: &[LinkAdvice],
) -> String {
    let mut out = String::with_capacity(2048 + peers.len() * 256);

    let _ = writeln!(
        out,
        "# HELP hermes_packets_sent_total Total authenticated packets sent.\n\
         # TYPE hermes_packets_sent_total counter\n\
         hermes_packets_sent_total {}\n\
         # HELP hermes_packets_received_total Total authenticated packets delivered upstream.\n\
         # TYPE hermes_packets_received_total counter\n\
         hermes_packets_received_total {}\n\
         # HELP hermes_packets_dropped_total Total packets dropped or skipped by reason.\n\
         # TYPE hermes_packets_dropped_total counter\n\
         hermes_packets_dropped_total{{reason=\"crypto\"}} {}\n\
         hermes_packets_dropped_total{{reason=\"replay\"}} {}\n\
         hermes_packets_dropped_total{{reason=\"malformed\"}} {}\n\
         hermes_packets_dropped_total{{reason=\"alignment\"}} {}\n\
         hermes_packets_dropped_total{{reason=\"routing\"}} {}\n\
         hermes_packets_dropped_total{{reason=\"expired\"}} {}\n\
         # HELP hermes_bytes_sent_total Total wire bytes transmitted by plane.\n\
         # TYPE hermes_bytes_sent_total counter\n\
         hermes_bytes_sent_total{{plane=\"data\"}} {}\n\
         hermes_bytes_sent_total{{plane=\"control\"}} {}\n\
         # HELP hermes_bytes_recv_total Total wire bytes received by plane.\n\
         # TYPE hermes_bytes_recv_total counter\n\
         hermes_bytes_recv_total{{plane=\"data\"}} {}\n\
         hermes_bytes_recv_total{{plane=\"control\"}} {}\n\
         # HELP hermes_handshakes_completed_total Total forward-secret handshakes completed.\n\
         # TYPE hermes_handshakes_completed_total counter\n\
         hermes_handshakes_completed_total {}\n\
         # HELP hermes_key_rotations_completed_total Total hot re-handshakes and PFS key rotations.\n\
         # TYPE hermes_key_rotations_completed_total counter\n\
         hermes_key_rotations_completed_total {}\n\
         # HELP hermes_fec_fragments_recovered_total Leading fragments recovered zero-RTT via Prefix UEP-FEC.\n\
         # TYPE hermes_fec_fragments_recovered_total counter\n\
         hermes_fec_fragments_recovered_total {}\n\
         # HELP hermes_partial_packets_delivered_total Packets delivered via ISFR prefix-partial mode.\n\
         # TYPE hermes_partial_packets_delivered_total counter\n\
         hermes_partial_packets_delivered_total {}\n\
         # HELP hermes_packets_superseded_stale_total Stale outbound updates overwritten by AoIS freshness queue.\n\
         # TYPE hermes_packets_superseded_stale_total counter\n\
         hermes_packets_superseded_stale_total {}\n\
         # HELP hermes_peer_migrations_total Authenticated peer address migrations.\n\
         # TYPE hermes_peer_migrations_total counter\n\
         hermes_peer_migrations_total {}\n\
         # HELP hermes_direct_upgrades_completed_total Automatic relay-to-direct P2P upgrades completed.\n\
         # TYPE hermes_direct_upgrades_completed_total counter\n\
         hermes_direct_upgrades_completed_total {}\n\
         # HELP hermes_peers_evicted_timeout_total Silent peers evicted due to peer_timeout.\n\
         # TYPE hermes_peers_evicted_timeout_total counter\n\
         hermes_peers_evicted_timeout_total {}\n\
         # HELP hermes_active_peers Currently connected authenticated peers.\n\
         # TYPE hermes_active_peers gauge\n\
         hermes_active_peers {}\n\
         # HELP hermes_outbound_queue_backlog Current outbound scheduler backlog depth.\n\
         # TYPE hermes_outbound_queue_backlog gauge\n\
         hermes_outbound_queue_backlog {}",
        stats.packets_sent,
        stats.packets_received,
        stats.packets_dropped_crypto,
        stats.packets_dropped_replay,
        stats.packets_dropped_malformed,
        stats.packets_dropped_alignment,
        stats.packets_skipped_routing,
        stats.packets_dropped_expired,
        stats.data_bytes_sent,
        stats.control_bytes_sent,
        stats.data_bytes_recv,
        stats.control_bytes_recv,
        stats.handshakes_completed,
        stats.key_rotations_completed,
        stats.fec_fragments_recovered,
        stats.partial_packets_delivered,
        stats.packets_superseded_stale,
        stats.peer_migrations,
        stats.direct_upgrades_completed,
        stats.peers_evicted_timeout,
        stats.active_peers,
        outbound_queue_backlog,
    );

    if !peers.is_empty() {
        let advice_map: HashMap<[u8; 32], LinkAdvice> =
            advices.iter().copied().map(|a| (a.peer_node_id, a)).collect();
        // Pre-encode stack 16-byte ASCII hex peer labels once (zero per-series String allocs).
        let peer_labels: Vec<(&PeerInfo, [u8; 16])> = peers
            .iter()
            .map(|p| (p, short_node_hex_bytes(&p.node_id)))
            .collect();

        let _ = writeln!(
            out,
            "# HELP hermes_peer_aligned Semantic KB/codebook alignment indicator per peer (1=aligned, 0=misaligned).\n\
             # TYPE hermes_peer_aligned gauge"
        );
        for (p, label_bytes) in &peer_labels {
            let label = std::str::from_utf8(label_bytes).expect("ascii hex");
            let aligned = u8::from(p.alignment.is_aligned());
            let _ = writeln!(out, "hermes_peer_aligned{{peer=\"{label}\"}} {aligned}");
        }

        if !advice_map.is_empty() {
            let _ = writeln!(
                out,
                "# HELP hermes_peer_srtt_ms Smoothed RTT in milliseconds per peer.\n\
                 # TYPE hermes_peer_srtt_ms gauge"
            );
            for (p, label_bytes) in &peer_labels {
                if let Some(a) = advice_map.get(&p.node_id) {
                    let label = std::str::from_utf8(label_bytes).expect("ascii hex");
                    let _ = writeln!(
                        out,
                        "hermes_peer_srtt_ms{{peer=\"{label}\"}} {:.3}",
                        finite_non_neg(a.metrics.srtt_ms)
                    );
                }
            }
            let _ = writeln!(
                out,
                "# HELP hermes_peer_jitter_ms Smoothed RTT jitter in milliseconds per peer.\n\
                 # TYPE hermes_peer_jitter_ms gauge"
            );
            for (p, label_bytes) in &peer_labels {
                if let Some(a) = advice_map.get(&p.node_id) {
                    let label = std::str::from_utf8(label_bytes).expect("ascii hex");
                    let _ = writeln!(
                        out,
                        "hermes_peer_jitter_ms{{peer=\"{label}\"}} {:.3}",
                        finite_non_neg(a.metrics.jitter_ms)
                    );
                }
            }
            let _ = writeln!(
                out,
                "# HELP hermes_peer_loss_rate Peer-observed inbound packet loss fraction (0..1).\n\
                 # TYPE hermes_peer_loss_rate gauge"
            );
            for (p, label_bytes) in &peer_labels {
                if let Some(a) = advice_map.get(&p.node_id) {
                    let label = std::str::from_utf8(label_bytes).expect("ascii hex");
                    let _ = writeln!(
                        out,
                        "hermes_peer_loss_rate{{peer=\"{label}\"}} {:.5}",
                        finite_non_neg(a.metrics.loss_rate).min(1.0)
                    );
                }
            }
            let _ = writeln!(
                out,
                "# HELP hermes_peer_congestion_score Continuous queue-aware ABR congestion pressure (0..1).\n\
                 # TYPE hermes_peer_congestion_score gauge"
            );
            for (p, label_bytes) in &peer_labels {
                if let Some(a) = advice_map.get(&p.node_id) {
                    let label = std::str::from_utf8(label_bytes).expect("ascii hex");
                    let _ = writeln!(
                        out,
                        "hermes_peer_congestion_score{{peer=\"{label}\"}} {:.4}",
                        finite_non_neg(a.congestion_score).min(1.0)
                    );
                }
            }
            let _ = writeln!(
                out,
                "# HELP hermes_peer_abr_tier Recommended quantization tier (0=fp32, 1=fp16, 2=int8).\n\
                 # TYPE hermes_peer_abr_tier gauge"
            );
            for (p, label_bytes) in &peer_labels {
                if let Some(a) = advice_map.get(&p.node_id) {
                    let label = std::str::from_utf8(label_bytes).expect("ascii hex");
                    let _ = writeln!(
                        out,
                        "hermes_peer_abr_tier{{peer=\"{label}\"}} {}",
                        quantize_tier_code(a.quantize)
                    );
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{compute_link_advice, LinkMetrics};
    use hermes_net_guard::AlignmentStatus;

    #[test]
    fn openmetrics_renders_global_and_per_peer_series() {
        let stats = HermesPortStatsSnapshot {
            packets_sent: 42,
            packets_dropped_expired: 5,
            fec_fragments_recovered: 7,
            direct_upgrades_completed: 1,
            active_peers: 1,
            ..Default::default()
        };

        let node_id = [0xAB; 32];
        let peers = vec![PeerInfo {
            node_id,
            peer_addr: "127.0.0.1:9001".to_string(),
            established_at_ms: 1000,
            last_seen_ms: 1050,
            semantic_profile: None,
            alignment: AlignmentStatus::Aligned,
            subscribed_tasks: vec![101],
        }];
        let advice = compute_link_advice(LinkMetrics::new(node_id, 12.5, 1.2, 0.05, 3, 10));

        let text = render_port_openmetrics(&stats, 3, &peers, &[advice]);
        assert!(text.contains("hermes_packets_sent_total 42"));
        assert!(text.contains("hermes_packets_dropped_total{reason=\"expired\"} 5"));
        assert!(text.contains("hermes_fec_fragments_recovered_total 7"));
        assert!(text.contains("hermes_direct_upgrades_completed_total 1"));
        assert!(text.contains("hermes_outbound_queue_backlog 3"));
        assert!(text.contains("hermes_peer_aligned{peer=\"abababababababab\"} 1"));
        assert!(text.contains("hermes_peer_srtt_ms{peer=\"abababababababab\"} 12.500"));
        assert!(text.contains("hermes_peer_abr_tier{peer=\"abababababababab\"} 1"));
    }
}
