//! Hermes-Net `v1.0.0` Frozen Wire Protocol (`SPEC-v1`) Conformance Vector Verification Suite.
//!
//! Verifies byte-for-byte determinism against `docs/conformance/v1_test_vectors.json` across:
//! - Ed25519 deterministic `NodeIdentity` & `SemanticProfile::from_codebook_bytes` (`kb_hash`)
//! - Domain-separated v1 (`105 B`) & v2 (`147 B`) `SignedHandshakeMessage` wire encodings
//! - `PacketHeader` (`56 B`) & ChaCha20-Poly1305 `GuardedPacket<Encrypted>` wire bytes
//! - `SemanticPayload` (`LatentTensor`, `DiscreteTokens`, `RawBytes`) & `FP16`/`QINT8` codecs
//! - `FragmentHeader`, `FecParityHeader`, and GF(2⁸) Cauchy RS parity shard generation
//! - `TelemetryFrame`, all 5 `ControlFrame` subtypes, `DiscoveryBeacon`, and `relay://` URI format

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use bytes::Bytes;
use hermes_net::core::{
    quantize_fp32_to_fp16, quantize_fp32_to_qint8, rs_encode_parity, ControlFrame,
    DiscoveryBeacon, FecParityHeader, FragmentHeader, PacketHeader, SemanticPacket,
    SemanticPayload, TelemetryFrame, CURRENT_VERSION, DTYPE_FP32, FLAG_CRITICAL_CONTROL,
    HERMES_MAGIC, PACKET_HEADER_SIZE,
};
use hermes_net::guard::{
    cipher_from_key, make_nonce, AlignmentPolicy, AlignmentStatus, NodeIdentity, ReplayFilter,
    SemanticProfile, SignedHandshakeMessage, HANDSHAKE_EXT_MSG_LEN, HANDSHAKE_MSG_LEN,
};
use hermes_net::transport::{format_relay_addr, parse_relay_addr};

const VECTORS_JSON: &str = include_str!("../docs/conformance/v1_test_vectors.json");

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Minimal zero-dependency parser extracting `"key": "value"` string fields from the flat
/// `v1_test_vectors.json` conformance vector catalog.
fn parse_string_fields(json: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in json.lines() {
        let trimmed = line.trim().trim_end_matches(',');
        let Some((lhs, rhs)) = trimmed.split_once(':') else {
            continue;
        };
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        if lhs.starts_with('"') && lhs.ends_with('"') && rhs.starts_with('"') && rhs.ends_with('"')
        {
            let k = &lhs[1..lhs.len() - 1];
            let v = &rhs[1..rhs.len() - 1];
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn compute_all_v1_vectors() -> Vec<(&'static str, String)> {
    let secret = [0x11u8; 32];
    let identity = NodeIdentity::from_secret_bytes(&secret);
    let node_id = identity.node_id();

    let codebook = b"hermes-net-v1-conformance-codebook";
    let profile = SemanticProfile::from_codebook_bytes(codebook, 3, 7001, 128);
    let profile_bytes = profile.encode();

    let eph_pub = [0x22u8; 32];
    let ts_ms = 1_700_000_000_000u64;
    let hs_v1 = SignedHandshakeMessage::sign(&identity, eph_pub, ts_ms, true);
    let hs_v1_bytes = hs_v1.encode();
    assert_eq!(hs_v1_bytes.len(), HANDSHAKE_MSG_LEN);

    let hs_v2 = SignedHandshakeMessage::sign_with_profile(
        &identity,
        eph_pub,
        ts_ms,
        true,
        Some(profile),
    );
    let hs_v2_bytes = hs_v2.encode();
    assert_eq!(hs_v2_bytes.len(), HANDSHAKE_EXT_MSG_LEN);

    let header = PacketHeader::new(FLAG_CRITICAL_CONTROL, 101, 7, ts_ms, node_id);
    let header_bytes = header.to_bytes();
    assert_eq!(header_bytes.len(), PACKET_HEADER_SIZE);
    let nonce = make_nonce(7);

    let fp32_vals: [f32; 4] = [1.0, -2.5, 0.25, 4.0];
    let fp32_raw: Vec<u8> = fp32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fp16_raw = quantize_fp32_to_fp16(&fp32_raw).expect("fp16");
    let qint8_raw = quantize_fp32_to_qint8(&fp32_raw).expect("qint8");

    let latent_payload = SemanticPayload::LatentTensor {
        dims: [1, 4, 0, 0],
        dtype: DTYPE_FP32,
        raw_bytes: Bytes::from(fp32_raw),
    };
    let latent_encoded = latent_payload.encode().expect("encode latent");
    let tokens_encoded = SemanticPayload::DiscreteTokens(vec![10, 2048, 65535])
        .encode()
        .expect("encode tokens");
    let raw_encoded = SemanticPayload::RawBytes(Bytes::from_static(b"hermes-v1"))
        .encode()
        .expect("encode raw");

    let aead_key = [0x42u8; 32];
    let cipher = cipher_from_key(&aead_key);
    let pkt = SemanticPacket {
        header: header.clone(),
        payload: latent_payload,
    };
    let sealed_wire = pkt.seal_to_wire(&cipher).expect("seal");

    let frag_hdr = FragmentHeader {
        msg_id: 0x0102_0304,
        frag_idx: 1,
        frag_total: 4,
        total_payload_len: 1024,
        frag_offset: 256,
    };
    let frag_chunk = frag_hdr.encode_chunk(b"ABCD");

    let d0 = [0x01u8, 0x02, 0x03, 0x04];
    let d1 = [0x10u8, 0x20, 0x30, 0x40];
    let d2 = [0xAAu8, 0xBB, 0xCC, 0xDD];
    let rs_parities = rs_encode_parity(&[&d0, &d1, &d2], 2, 4).expect("rs encode");
    let fec_hdr = FecParityHeader {
        msg_id: 0x0102_0304,
        parity_idx: 0,
        parity_shards: 2,
        protected_data_shards: 3,
        frag_total: 6,
        total_payload_len: 24,
    };
    let fec_encoded = fec_hdr.encode_shard(&rs_parities[0]);

    let telemetry = TelemetryFrame {
        is_echo: true,
        probe_id: 9,
        echo_ts_ms: ts_ms,
        rx_loss_ppm: 12_500,
        rx_packets_delta: 80,
    }
    .encode();

    let ctrl_sub = ControlFrame::SubscriptionSync {
        task_ids: vec![101, 202],
    }
    .encode()
    .expect("sub");
    let ctrl_hb = ControlFrame::PeerHeartbeat { sent_at_ms: ts_ms }
        .encode()
        .expect("hb");
    let ctrl_opaque = ControlFrame::OpaqueControl {
        channel_id: 7,
        payload: Bytes::from_static(b"ping"),
    }
    .encode()
    .expect("opaque");
    let ctrl_offer = ControlFrame::EndpointOffer {
        candidates: vec!["203.0.113.10:9001".to_string()],
    }
    .encode()
    .expect("offer");
    let ctrl_probe = ControlFrame::DirectProbe {
        probe_nonce: 0x1122_3344_5566_7788,
        is_ack: true,
    }
    .encode()
    .expect("probe");

    let beacon_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)), 8001);
    let beacon = DiscoveryBeacon::sign_and_encode(&identity, beacon_addr, 101, ts_ms, Some(profile));
    let relay_uri = format_relay_addr(&node_id);

    vec![
        ("node_id_hex", to_hex(&node_id)),
        ("kb_hash_hex", to_hex(&profile.kb_hash)),
        ("semantic_profile_hex", to_hex(&profile_bytes)),
        ("handshake_v1_hex", to_hex(&hs_v1_bytes)),
        ("handshake_v2_hex", to_hex(&hs_v2_bytes)),
        ("packet_header_hex", to_hex(&header_bytes)),
        ("aead_nonce_seq7_hex", to_hex(&nonce)),
        ("payload_latent_fp32_hex", to_hex(&latent_encoded)),
        ("quantize_fp16_hex", to_hex(&fp16_raw)),
        ("quantize_qint8_hex", to_hex(&qint8_raw)),
        ("payload_tokens_hex", to_hex(&tokens_encoded)),
        ("payload_raw_hex", to_hex(&raw_encoded)),
        ("sealed_packet_wire_hex", to_hex(&sealed_wire)),
        ("fragment_chunk_hex", to_hex(&frag_chunk)),
        ("rs_parity_0_hex", to_hex(&rs_parities[0])),
        ("rs_parity_1_hex", to_hex(&rs_parities[1])),
        ("fec_shard_frame_hex", to_hex(&fec_encoded)),
        ("telemetry_frame_hex", to_hex(&telemetry)),
        ("control_sub_sync_hex", to_hex(&ctrl_sub)),
        ("control_heartbeat_hex", to_hex(&ctrl_hb)),
        ("control_opaque_hex", to_hex(&ctrl_opaque)),
        ("control_endpoint_offer_hex", to_hex(&ctrl_offer)),
        ("control_direct_probe_hex", to_hex(&ctrl_probe)),
        ("discovery_beacon_v2_hex", to_hex(&beacon)),
        ("relay_uri", relay_uri),
    ]
}

#[test]
fn frozen_v1_wire_conformance_vectors_match_byte_for_byte() {
    assert_eq!(HERMES_MAGIC, 0x484E);
    assert_eq!(CURRENT_VERSION, 1);

    let expected = parse_string_fields(VECTORS_JSON);
    let actual = compute_all_v1_vectors();
    assert!(!expected.is_empty(), "conformance JSON must not be empty");

    for (key, value) in &actual {
        let exp = expected
            .get(*key)
            .unwrap_or_else(|| panic!("missing conformance vector key '{key}' in JSON"));
        assert_eq!(
            value, exp,
            "SPEC-v1 wire conformance mismatch for vector '{key}'"
        );
    }

    // Also verify full round-trip decode & cryptographic verification of the golden vectors.
    let secret = [0x11u8; 32];
    let identity = NodeIdentity::from_secret_bytes(&secret);
    let aead_key = [0x42u8; 32];
    let cipher = cipher_from_key(&aead_key);
    let mut replay = ReplayFilter::new(5_000);
    let ts_ms = 1_700_000_000_000u64;

    let sealed_hex = expected.get("sealed_packet_wire_hex").expect("sealed");
    let sealed_bytes = hex_to_bytes(sealed_hex);
    let opened =
        SemanticPacket::open_from_wire(Bytes::from(sealed_bytes), &cipher, &mut replay, ts_ms)
            .expect("open golden sealed packet");
    assert_eq!(opened.header.sequence_id, 7);
    assert_eq!(opened.header.source_node, identity.node_id());

    let hs2_bytes = hex_to_bytes(expected.get("handshake_v2_hex").expect("hs2"));
    let hs2 = SignedHandshakeMessage::decode(&hs2_bytes).expect("decode hs2");
    hs2.verify(&identity.node_id()).expect("verify hs2");
    assert_eq!(
        AlignmentStatus::evaluate(hs2.semantic_profile.as_ref(), hs2.semantic_profile.as_ref()),
        AlignmentStatus::Aligned
    );
    assert!(AlignmentPolicy::StrictMatch.allows(AlignmentStatus::Aligned));

    let relay_uri = expected.get("relay_uri").expect("relay_uri");
    assert_eq!(parse_relay_addr(relay_uri), Some(identity.node_id()));
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).expect("ascii");
        out.push(u8::from_str_radix(s, 16).expect("hex"));
    }
    out
}

#[test]
fn semver_v1_frozen_constants_and_non_exhaustive_api_surface() {
    use hermes_net::core::{
        DEFAULT_DISCOVERY_PORT, DEFAULT_MAX_FRAGMENT_PAYLOAD, DEFAULT_MAX_INFLIGHT_BYTES,
        FEC_PARITY_HEADER_LEN, FRAGMENT_HEADER_LEN, MAX_DECOMPRESSED_PAYLOAD_LEN,
        MAX_FRAGMENTED_PAYLOAD_LEN, MAX_FRAGMENTS_PER_MESSAGE, TELEMETRY_FRAME_LEN,
    };
    use hermes_net::guard::{
        MIN_ENCRYPTED_WIRE_LEN, NONCE_LEN, SEMANTIC_PROFILE_LEN, TAG_LEN, WIRE_HEADER_LEN,
    };
    use hermes_net::transport::{
        MultiPathPolicy, RELAY_ENVELOPE_HEADER_LEN, RELAY_MAGIC, RELAY_REGISTER_ACK_LEN,
        RELAY_REGISTER_ACK_V2_LEN, RELAY_REGISTER_LEN, RELAY_VERSION,
    };

    // Frozen SPEC-v1 constants
    assert_eq!(WIRE_HEADER_LEN, 56);
    assert_eq!(NONCE_LEN, 12);
    assert_eq!(TAG_LEN, 16);
    assert_eq!(MIN_ENCRYPTED_WIRE_LEN, 84);
    assert_eq!(SEMANTIC_PROFILE_LEN, 42);
    assert_eq!(HANDSHAKE_MSG_LEN, 105);
    assert_eq!(HANDSHAKE_EXT_MSG_LEN, 147);
    assert_eq!(FRAGMENT_HEADER_LEN, 16);
    assert_eq!(FEC_PARITY_HEADER_LEN, 16);
    assert_eq!(TELEMETRY_FRAME_LEN, 24);
    assert_eq!(DEFAULT_MAX_FRAGMENT_PAYLOAD, 1200);
    assert_eq!(MAX_FRAGMENTS_PER_MESSAGE, 4096);
    assert_eq!(MAX_DECOMPRESSED_PAYLOAD_LEN, 16 * 1024 * 1024);
    assert_eq!(MAX_FRAGMENTED_PAYLOAD_LEN, MAX_DECOMPRESSED_PAYLOAD_LEN);
    assert_eq!(DEFAULT_MAX_INFLIGHT_BYTES, 32 * 1024 * 1024);
    assert_eq!(DEFAULT_DISCOVERY_PORT, 48480);
    assert_eq!(RELAY_MAGIC, 0x4852);
    assert_eq!(RELAY_VERSION, 1);
    assert_eq!(RELAY_REGISTER_LEN, 112);
    assert_eq!(RELAY_REGISTER_ACK_LEN, 40);
    assert_eq!(RELAY_REGISTER_ACK_V2_LEN, 56);
    assert_eq!(RELAY_ENVELOPE_HEADER_LEN, 36);

    // Verify MultiPathPolicy supports wildcard match (non_exhaustive SemVer 1.x guarantee).
    let policy = MultiPathPolicy::default();
    let label = match policy {
        MultiPathPolicy::ActiveStandby => "active_standby",
        MultiPathPolicy::RoundRobin => "round_robin",
        _ => "future_1x_policy",
    };
    assert_eq!(label, "active_standby");
}

#[cfg(feature = "serde")]
#[test]
fn optional_serde_feature_derives_cover_all_public_dtos() {
    use hermes_net::core::{
        ControlSubType, DeliveryMeta, DiscoveredPeer, FecConfig, HermesPortStatsSnapshot,
        LanDiscoveryStats, LinkAdvice, LinkMetrics, OutboundQueuePolicy, PeerEvent, PeerInfo,
        QueueAwareAbrConfig, RecommendedQuantize, RoutingPolicy,
    };
    use hermes_net::transport::{
        BandwidthMode, ChannelSimStats, LossModel, MultiPathPolicy, MultiPathStats, PathStats,
        RelayServerStats,
    };

    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

    // hermes-net-guard
    assert_serde::<SemanticProfile>();
    assert_serde::<AlignmentStatus>();
    assert_serde::<AlignmentPolicy>();
    // hermes-net-transport
    assert_serde::<LossModel>();
    assert_serde::<BandwidthMode>();
    assert_serde::<ChannelSimStats>();
    assert_serde::<RelayServerStats>();
    assert_serde::<MultiPathPolicy>();
    assert_serde::<PathStats>();
    assert_serde::<MultiPathStats>();
    // hermes-net-core
    assert_serde::<OutboundQueuePolicy>();
    assert_serde::<FecConfig>();
    assert_serde::<ControlSubType>();
    assert_serde::<LinkMetrics>();
    assert_serde::<RecommendedQuantize>();
    assert_serde::<QueueAwareAbrConfig>();
    assert_serde::<LinkAdvice>();
    assert_serde::<DiscoveredPeer>();
    assert_serde::<LanDiscoveryStats>();
    assert_serde::<PeerEvent>();
    assert_serde::<DeliveryMeta>();
    assert_serde::<RoutingPolicy>();
    assert_serde::<PeerInfo>();
    assert_serde::<HermesPortStatsSnapshot>();
}
