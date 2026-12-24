//! v0.9.0 end-to-end tests:
//! 1. Deadline-aware pre-encryption outbound eviction (`SendOptions::with_ttl` / `with_deadline`)
//!    + OpenMetrics `reason="expired"` verification.
//! 2. ProSemComVLM-inspired `DeliveryPolicy::ProgressivePrefix` monotonic incremental delivery
//!    + critical-control non-partial guarantee.
//! 3. Deterministic 12,000-iteration adversarial parser fuzzing across all wire & SHM decoders
//!    (zero panics, zero OOB, bounded memory).
//! 4. 16-node mixed mesh chaos stress test (burst loss, peer churn, TTL eviction, codebook update).

use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{
    ControlFrame, DeliveryPolicy, DiscoveryBeacon, FecParityHeader, FragmentHeader, HermesPort,
    HermesPortConfig, OutboundQueuePolicy, PacketHeader, ReassemblyBuffer, RoutingPolicy,
    SemanticPayload, SendOptions, TelemetryFrame, DTYPE_FP32, FLAG_FRAGMENTED,
};
use hermes_net::guard::{AlignmentPolicy, NodeIdentity, SemanticProfile, SignedHandshakeMessage};
use hermes_net::transport::{
    parse_relay_addr, ChannelSimConfig, ChannelSimTransport, LocalBus, UdpTransport,
};

#[tokio::test]
async fn deadline_ttl_evicts_expired_packets_before_encryption_and_reports_openmetrics() {
    // Bind receiver first, but do NOT connect sender yet so queued outbound requests wait
    // in `pending_handshake` where TTL pruning can cleanly intercept them pre-encryption.
    let mut receiver = HermesPort::bind_udp("127.0.0.1:0", 101, None)
        .await
        .expect("bind receiver");
    let sender = HermesPort::bind_udp("127.0.0.1:0", 101, None)
        .await
        .expect("bind sender");

    // 1. Already-expired deadline must be dropped immediately on dispatch.
    let past = Instant::now() - Duration::from_millis(5);
    sender
        .send_tokens_with_options(vec![111], SendOptions::new().with_deadline(past))
        .await
        .expect("enqueue past");

    // 2. Short 25ms TTL queued while pre-handshake; will expire before peer connects.
    sender
        .send_tokens_with_options(
            vec![222],
            SendOptions::new().with_ttl(Duration::from_millis(25)),
        )
        .await
        .expect("enqueue short ttl");

    // 3. Generous 5s TTL queued while pre-handshake; must survive and be delivered after handshake.
    sender
        .send_tokens_with_options(
            vec![333],
            SendOptions::new().with_ttl(Duration::from_secs(5)),
        )
        .await
        .expect("enqueue valid ttl");

    // Wait for the 25ms TTL frame to expire while no peer is connected yet.
    tokio::time::sleep(Duration::from_millis(70)).await;

    // Now establish encrypted session.
    sender
        .add_peer(receiver.local_addr())
        .await
        .expect("add peer");
    sender
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("sender ready");
    receiver
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("receiver ready");

    // Only the surviving non-expired frame (333) should arrive!
    let pkt = receiver
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv surviving frame");
    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![333]));

    // Ensure no expired frames leaked onto the wire.
    assert!(
        receiver
            .recv_timeout(Duration::from_millis(120))
            .await
            .is_err(),
        "expired frames must never be transmitted"
    );

    let stats = sender.stats();
    assert_eq!(
        stats.packets_dropped_expired, 2,
        "expected exactly 2 pre-encryption TTL drops (past + 25ms), got {}",
        stats.packets_dropped_expired
    );
    assert_eq!(stats.packets_sent, 1, "only 1 surviving packet encrypted");

    let metrics = sender.render_openmetrics();
    assert!(
        metrics.contains("hermes_packets_dropped_total{reason=\"expired\"} 2"),
        "OpenMetrics missing expired drop counter:\n{metrics}"
    );
}

#[tokio::test]
async fn progressive_prefix_delivery_streams_monotonic_refinements_over_udp() {
    let recv_cfg = HermesPortConfig::new(202)
        .with_max_fragment_payload(300)
        .with_delivery_policy(DeliveryPolicy::ProgressivePrefix {
            min_prefix_ratio: 0.25,
            step_ratio: 0.25,
            assembly_timeout: Duration::from_millis(150),
        })
        .with_fragment_pacing(None);

    let mut receiver = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        recv_cfg,
    )
    .expect("spawn rx");

    let send_cfg = HermesPortConfig::new(202)
        .with_peer_addr(receiver.local_addr())
        .with_max_fragment_payload(300)
        .with_fragment_pacing(None);
    let sender = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        send_cfg,
    )
    .expect("spawn tx");

    sender
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("tx ready");
    receiver
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("rx ready");

    // 1024 FP32 = 4096 bytes -> ~15 fragments at 300B MTU.
    let raw_tensor: Vec<u8> = (1..=1024u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    sender
        .send_latent_with_options(
            [16, 64, 0, 0],
            DTYPE_FP32,
            Bytes::from(raw_tensor.clone()),
            SendOptions::new(),
        )
        .await
        .expect("send large latent");

    let mut received_seq = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        let pkt = receiver
            .recv_with_meta_timeout(Duration::from_secs(2))
            .await
            .expect("recv progressive snapshot");
        let is_complete = !pkt.meta.is_partial;
        received_seq.push(pkt);
        if is_complete {
            break;
        }
    }

    assert!(
        received_seq.len() >= 3,
        "expected >=2 intermediate progressive snapshots + 1 final complete packet, got {}",
        received_seq.len()
    );
    for pair in received_seq.windows(2) {
        assert!(pair[0].meta.is_partial);
        assert!(
            pair[1].meta.contiguous_prefix_fragments > pair[0].meta.contiguous_prefix_fragments
        );
        assert!(pair[1].meta.received_prefix_bytes > pair[0].meta.received_prefix_bytes);
    }

    // Verify first partial snapshot's leading bytes match ground-truth tensor.
    if let SemanticPayload::LatentTensor { raw_bytes, .. } = &received_seq[0].packet.payload {
        assert_eq!(&raw_bytes[..256], &raw_tensor[..256]);
    } else {
        panic!("expected LatentTensor");
    }

    // Final snapshot must be complete & bit-exact.
    let final_pkt = received_seq.last().expect("final");
    assert!(!final_pkt.meta.is_partial);
    assert_eq!(
        final_pkt.packet.payload,
        SemanticPayload::LatentTensor {
            dims: [16, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        }
    );

    // Critical control frame must NEVER emit partial snapshots even under ProgressivePrefix.
    sender
        .send_latent_with_options(
            [16, 64, 0, 0],
            DTYPE_FP32,
            Bytes::from(raw_tensor),
            SendOptions::new().with_critical(true),
        )
        .await
        .expect("send critical latent");
    let crit = receiver
        .recv_with_meta_timeout(Duration::from_secs(2))
        .await
        .expect("recv critical");
    assert!(!crit.meta.is_partial, "critical frame must deliver complete only");
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

#[test]
fn adversarial_parser_fuzz_12000_malformed_inputs_zero_panics() {
    let mut rng = XorShift64(0x2026_0900_CAFE_BABE);
    let mut reasm = ReassemblyBuffer::new(
        DeliveryPolicy::ProgressivePrefix {
            min_prefix_ratio: 0.25,
            step_ratio: 0.25,
            assembly_timeout: Duration::from_millis(10),
        },
        16,
    );
    let dummy_hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0x42; 32]);
    let now = Instant::now();

    // Structured boundary cases + 12,000 pseudo-random mutated / magic-prefixed buffers.
    let mut scratch = vec![0u8; 2048];
    for iter in 0..12_000usize {
        let len = match iter {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 15,
            4 => 16,
            5 => 55,
            6 => 56,
            _ => (rng.next_u64() as usize) % 512,
        };
        let slice = &mut scratch[..len];
        rng.fill_bytes(slice);

        // Inject valid protocol magic / tags on ~30% of iterations to penetrate deep into parsers.
        if len >= 4 && iter % 3 == 0 {
            slice[0] = 0x48; // 'H'
            slice[1] = 0x4E; // 'N'
            slice[2] = 1; // CURRENT_VERSION
        }
        if len >= 2 && iter % 5 == 0 {
            slice[0] = (iter % 6) as u8; // SemanticPayload / ControlFrame tag space
        }

        let bytes = Bytes::copy_from_slice(slice);

        // 1. PacketHeader parser
        let _ = PacketHeader::from_bytes(slice);

        // 2. SemanticPayload decoder (LatentTensor / DiscreteTokens / RawBytes)
        let _ = SemanticPayload::decode(bytes.clone());

        // 3. FragmentHeader decoder + ReassemblyBuffer bounded memory guard
        let _ = FragmentHeader::decode_chunk(bytes.clone());
        let _ = reasm.insert(&dummy_hdr, bytes.clone(), now);

        // 4. FecParityHeader decoder + FEC reassembly path
        let _ = FecParityHeader::decode_shard(bytes.clone());
        let _ = reasm.insert_fec_parity(&dummy_hdr, bytes.clone(), now);

        // 5. TelemetryFrame decoder
        let _ = TelemetryFrame::decode(slice);

        // 6. ControlFrame decoder
        let _ = ControlFrame::decode(bytes.clone());

        // 7. SignedHandshakeMessage decoder + verify
        if let Ok(hs) = SignedHandshakeMessage::decode(slice) {
            let fake_node = [0x11u8; 32];
            let _ = hs.verify(&fake_node);
        }

        // 8. DiscoveryBeacon decoder + signature verification
        let _ = DiscoveryBeacon::decode_and_verify(slice, 1_700_000_000_000, 5_000);

        // 9. Relay URI parser
        if let Ok(s) = std::str::from_utf8(slice) {
            let _ = parse_relay_addr(s);
            let prefixed = format!("relay://{s}");
            let _ = parse_relay_addr(&prefixed);
        }

        // Assert ReassemblyBuffer strictly respects its max_inflight bound at all times.
        assert!(
            reasm.inflight_len() <= 16,
            "reassembler exceeded max_inflight bound: {}",
            reasm.inflight_len()
        );
    }

    // Flush expired entries and verify complete reclamation.
    let _ = reasm.flush_expired(now + Duration::from_secs(1));
    assert_eq!(reasm.inflight_len(), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn corrupted_shm_ring_file_never_panics_or_reads_oob() {
    use std::io::Write;
    use hermes_net::transport::{ShmTransport, Transport};

    let sender_path = std::env::temp_dir().join(format!(
        "hermes_v090_fuzz_sender_{}.shm",
        std::process::id()
    ));
    let corrupt_path = std::env::temp_dir().join(format!(
        "hermes_v090_fuzz_corrupt_{}.shm",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&corrupt_path);

    let sender = ShmTransport::bind_with_capacity(&sender_path, 65536, true).expect("bind sender");
    let corrupt_addr = corrupt_path.display().to_string();

    // Case 1: Truncated garbage file.
    {
        let mut f = std::fs::File::create(&corrupt_path).expect("create corrupt shm");
        f.write_all(&[0xFF; 37]).expect("write garbage");
    }
    assert!(
        sender
            .send_packet(&corrupt_addr, Bytes::from_static(b"probe"))
            .await
            .is_err(),
        "truncated SHM file must be rejected cleanly"
    );

    // Case 2: Valid size (>= header + 64KiB), corrupted magic.
    {
        let mut f = std::fs::File::create(&corrupt_path).expect("create bad-magic shm");
        let mut junk = vec![0xAAu8; 192 + 65536];
        junk[0..8].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
        f.write_all(&junk).expect("write junk");
    }
    assert!(
        sender
            .send_packet(&corrupt_addr, Bytes::from_static(b"probe"))
            .await
            .is_err(),
        "bad-magic SHM file must be rejected cleanly without panicking"
    );

    // Case 3: Valid SHM magic + version, malicious non-power-of-two / oversized capacity.
    {
        let mut f = std::fs::File::create(&corrupt_path).expect("create bad-cap shm");
        let mut junk = vec![0u8; 192 + 65536];
        junk[0..8].copy_from_slice(&0x4853_484D_5249_4E47u64.to_le_bytes()); // SHM_MAGIC
        junk[8..12].copy_from_slice(&1u32.to_le_bytes()); // SHM_VERSION
        junk[12..16].copy_from_slice(&u32::MAX.to_le_bytes()); // absurd capacity
        f.write_all(&junk).expect("write bad cap");
    }
    assert!(
        sender
            .send_packet(&corrupt_addr, Bytes::from_static(b"probe"))
            .await
            .is_err(),
        "oversized-capacity SHM header must be rejected cleanly without OOB mmap"
    );

    let _ = std::fs::remove_file(&corrupt_path);
}

#[tokio::test]
async fn sixteen_node_mixed_mesh_chaos_churn_ttl_and_codebook_evolution() {
    // 16-node mesh: 1 coordinator + 15 workers running over deterministic LocalBus +
    // ChannelSimTransport burst loss on 4 workers, with SubscriptionAware routing,
    // FreshnessLatestPerTask, TTL deadlines, mid-flight peer churn, and codebook evolution.
    let bus = LocalBus::new();
    let kb_v1 = SemanticProfile::from_codebook_bytes(b"v090-chaos-kb-v1", 1, 9001, 64);
    let kb_v2 = SemanticProfile::from_codebook_bytes(b"v090-chaos-kb-v2", 2, 9001, 64);

    let coord_addr = "coord-0";
    let coord_cfg = HermesPortConfig::new(100)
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
        .with_telemetry_interval(Some(Duration::from_millis(150)))
        .with_subscription_sync_interval(Some(Duration::from_millis(200)))
        .with_fragment_pacing(None);

    let mut coord = HermesPort::spawn(
        bus.bind_with_capacity(coord_addr, 512).expect("bind coord"),
        coord_cfg,
    )
    .expect("coord");

    // Spawn 15 workers (total 16 nodes); workers 0..4 traverse lossy ChannelSimTransport.
    let mut workers = Vec::with_capacity(15);
    for idx in 0..15usize {
        let task_id = if idx % 2 == 0 { 101 } else { 102 };
        let w_addr = format!("worker-{idx}");
        let w_cfg = HermesPortConfig::new(100)
            .with_extra_tasks([task_id])
            .with_peer_addr(coord_addr)
            .with_identity(NodeIdentity::generate())
            .with_semantic_profile(Some(kb_v1))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly)
            .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
            .with_peer_timeout(Some(Duration::from_millis(600)))
            .with_heartbeat_interval(Some(Duration::from_millis(120)))
            .with_telemetry_interval(Some(Duration::from_millis(150)))
            .with_subscription_sync_interval(Some(Duration::from_millis(200)))
            .with_fragment_pacing(None);

        let port = if idx < 4 {
            let sim = ChannelSimTransport::new(
                bus.bind_with_capacity(&w_addr, 256).expect("bind lossy"),
                ChannelSimConfig::memoryless(9000 + idx as u64, 0.08),
            );
            HermesPort::spawn(sim, w_cfg).expect("spawn lossy worker")
        } else {
            HermesPort::spawn(
                bus.bind_with_capacity(&w_addr, 256).expect("bind clean"),
                w_cfg,
            )
            .expect("spawn clean worker")
        };
        workers.push(port);
    }

    // All 15 workers connect to coordinator (16-node mesh operational).
    coord
        .wait_peers(15, Duration::from_secs(5))
        .await
        .expect("coordinator reached 15 peers");

    // Allow subscription tables to synchronize across the 16-node mesh.
    tokio::time::sleep(Duration::from_millis(220)).await;

    // Phase 1: Broadcast task-101 and task-102 bursts with mixed TTLs (some pre-expired, some live).
    let past_dl = Instant::now() - Duration::from_millis(1);
    for step in 0..10u32 {
        coord
            .send_tokens_with_options(
                vec![step],
                SendOptions::new().with_task_id(101).with_deadline(past_dl),
            )
            .await
            .expect("expired broadcast");
        coord
            .send_tokens_with_options(
                vec![1000 + step],
                SendOptions::new()
                    .with_task_id(101)
                    .with_ttl(Duration::from_secs(2)),
            )
            .await
            .expect("live broadcast 101");
        coord
            .send_tokens_with_options(
                vec![2000 + step],
                SendOptions::new()
                    .with_task_id(102)
                    .with_ttl(Duration::from_secs(2)),
            )
            .await
            .expect("live broadcast 102");
    }

    // Phase 2: Mid-flight churn — drop 2 workers and let peer_timeout evict them while evolving KB v1 -> v2.
    let dropped_a = workers.pop().expect("worker 14");
    let dropped_b = workers.pop().expect("worker 13");
    drop(dropped_a);
    drop(dropped_b);

    // Hot codebook evolution on coordinator + surviving workers.
    coord
        .update_semantic_profile(Some(kb_v2))
        .await
        .expect("coord kb v2");
    for w in &workers {
        w.update_semantic_profile(Some(kb_v2))
            .await
            .expect("worker kb v2");
    }

    // Spawn 2 fresh replacement workers directly on KB v2 (keeping 15 active workers / 16 total nodes).
    for repl in 0..2usize {
        let w_addr = format!("worker-repl-{repl}");
        let w_cfg = HermesPortConfig::new(100)
            .with_extra_tasks([101])
            .with_peer_addr(coord_addr)
            .with_identity(NodeIdentity::generate())
            .with_semantic_profile(Some(kb_v2))
            .with_alignment_policy(AlignmentPolicy::OntologyMatchOnly)
            .with_peer_timeout(Some(Duration::from_millis(600)))
            .with_heartbeat_interval(Some(Duration::from_millis(120)))
            .with_fragment_pacing(None);
        workers.push(
            HermesPort::spawn(
                bus.bind_with_capacity(&w_addr, 256).expect("bind repl"),
                w_cfg,
            )
            .expect("repl worker"),
        );
    }

    // Wait past peer_timeout (600ms) so the 2 dropped workers are evicted and 2 replacements are active.
    let converge_deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < converge_deadline {
        let s = coord.stats();
        if s.peers_evicted_timeout >= 2 && s.active_peers == 15 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    let c_stats = coord.stats();
    assert!(
        c_stats.peers_evicted_timeout >= 2,
        "expected >=2 churned peers evicted by peer_timeout, got {}",
        c_stats.peers_evicted_timeout
    );
    assert_eq!(
        c_stats.active_peers, 15,
        "mesh must reconverge to 15 active workers (16 nodes total)"
    );
    assert_eq!(c_stats.packets_dropped_expired, 10);
    assert_eq!(c_stats.packets_dropped_crypto, 0);
    assert!(
        c_stats.key_rotations_completed >= 10,
        "expected hot codebook evolution re-handshakes across surviving workers, got {}",
        c_stats.key_rotations_completed
    );
    assert!(
        coord.queue_backlog() <= 64,
        "scheduler backlog must stay strictly bounded"
    );

    // Every surviving worker can send an authenticated v2 packet to coordinator.
    for (idx, w) in workers.iter().enumerate() {
        w.send_tokens_with_options(
            vec![9000 + idx as u32],
            SendOptions::new().with_task_id(100),
        )
        .await
        .expect("worker uplink");
    }
    let mut uplinks = 0usize;
    let uplink_deadline = Instant::now() + Duration::from_secs(3);
    while uplinks < 12 {
        let Some(remaining) = uplink_deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if coord.recv_timeout(remaining).await.is_ok() {
            uplinks += 1;
        } else {
            break;
        }
    }
    assert!(
        uplinks >= 10,
        "expected majority of 15 workers (including lossy links) to deliver v2 uplinks, got {uplinks} (coord stats: {:?})",
        coord.stats()
    );

    // OpenMetrics output on coordinator is well-formed and includes expired + timeout series.
    let om = coord.render_openmetrics();
    assert!(om.contains("hermes_active_peers 15"));
    assert!(om.contains("hermes_packets_dropped_total{reason=\"expired\"} 10"));
    assert!(om.contains("hermes_peers_evicted_timeout_total"));
}
