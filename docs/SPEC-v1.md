# Hermes-Net Wire Protocol Specification — Version 1 (`SPEC-v1`)

**Status**: Frozen (`v1.0.0`, `CURRENT_VERSION = 1`)  
**Scope**: Normative binary wire formats, cryptographic primitives, security invariants, relay envelopes, LAN discovery beacons, and shared-memory ring IPC layouts for Hermes-Net `1.x`.  
**Conformance Vectors**: [`docs/conformance/v1_test_vectors.json`](conformance/v1_test_vectors.json)

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**, and **MAY** in this document are to be interpreted as described in RFC 2119.

---

## 1. Versioning, Byte Order & 1.x Compatibility Policy

1. **Network Byte Order**: All multi-byte integer fields on the network wire (Sections 2–9) **MUST** be encoded in **big-endian** byte order, except IEEE-754 tensor element payloads (`FP32` / `FP16` / `QINT8` scale) which **MUST** use **little-endian** byte order matching host CPU/DLPack buffers, and shared-memory ring headers (Section 10) which use native host endianness on a single machine.
2. **Protocol Version (`CURRENT_VERSION = 1`)**: Implementations claiming `v1.x` compatibility **MUST** set `PacketHeader.version = 1` and **MUST** reject unknown protocol versions.
3. **1.x Compatibility Guarantee**:
   - All `1.x` releases **MUST** preserve byte-for-byte wire interoperability with `SPEC-v1`.
   - Reserved flag bits (`PacketHeader.flags` bit 7) **MUST** be zero on send and ignored or rejected only per explicit extension rules.
   - New optional `ControlFrame` subtypes (`>= 0x06`) or `AlignmentStatus` / policy variants may be introduced in `1.x` minor releases without breaking existing `v1` handshakes or data frames.
4. **Zero-Plaintext Security Invariant**: Every non-handshake data, fragment, FEC parity, telemetry, and control-plane frame **MUST** be authenticated and encrypted with ChaCha20-Poly1305 AEAD prior to entering any transport, and **MUST** pass AEAD + sliding-window replay verification before decompression or upper-layer state mutation.

---

## 2. Cryptographic Primitives & Key Derivation

| Function | Algorithm | Parameters / Labels |
| :--- | :--- | :--- |
| Node Identity & Signatures | **Ed25519** (RFC 8032) | 32-byte public key = globally unique `node_id`; 64-byte signature |
| Ephemeral Key Agreement | **X25519** (RFC 7748) | Fresh ephemeral scalar per session/re-handshake; non-contributory low-order points **MUST** be rejected |
| Key Derivation | **HKDF-SHA256** (RFC 5869) | `salt = None` (32 zero bytes per RFC 5869), `IKM = X25519(my_eph, peer_eph)` |
| Directional Key Info | ASCII domain labels | Initiator send / Responder recv: `"hermes-send-key"` (32 B)<br>Responder send / Initiator recv: `"hermes-recv-key"` (32 B) |
| Authenticated Encryption | **ChaCha20-Poly1305** (RFC 8439) | 256-bit directional key, 96-bit nonce, 128-bit detached tag, 56-byte `PacketHeader` as AAD |
| Knowledge-Base Hashing | **SHA-256** (FIPS 180-4) | `kb_hash = SHA256(codebook_bytes)` |

### 2.1 Nonce Construction (`12 bytes`)

For any monotonic `sequence_id: u64` (starting at `1`; `0` reserved for handshakes):

```text
nonce[0..4]  = 0x00, 0x00, 0x00, 0x00
nonce[4..12] = big_endian_u64(sequence_id)
```

Implementations **MUST** enforce strictly checked monotonic increments of `sequence_id` per session key and **MUST NOT** wrap `u64::MAX` under the same session key.

### 2.2 Antisymmetric Role Tie-Break

When two peers dial concurrently, each side deterministically selects its HKDF direction role using lexicographic comparison of `(node_id, local_addr_utf8)`:

```text
is_initiator = (my_node_id, my_local_addr) > (peer_node_id, peer_src_addr)
```

---

## 3. Core Wire Frame Layout (`"HN"`)

### 3.1 `PacketHeader` (`56 bytes`, Plaintext AAD)

| Offset | Field | Type | Size | Normative Value / Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `magic` | `u16` | 2 B | Fixed `0x484E` (ASCII `"HN"`). Receivers **MUST** reject other values. |
| `2..3` | `version` | `u8` | 1 B | Fixed `1` (`CURRENT_VERSION`). |
| `3..4` | `flags` | `u8` | 1 B | Bitmask (see Section 3.2). |
| `4..8` | `task_id` | `u32` | 4 B | Semantic task domain identifier. |
| `8..16` | `sequence_id` | `u64` | 8 B | Per-peer monotonic sequence (`0` for handshakes; `>= 1` for encrypted frames). |
| `16..24` | `timestamp_ms` | `u64` | 8 B | Sender UNIX epoch time in milliseconds. |
| `24..56` | `source_node` | `[u8; 32]` | 32 B | Sender Ed25519 verifying key (`node_id`). |

### 3.2 `PacketHeader.flags` Bitmask

| Bit | Mask | Constant | Semantics |
| :--- | :--- | :--- | :--- |
| 0 | `0x01` | `FLAG_COMPRESSED` | Decrypted body is LZ4 block with 4-byte little-endian uncompressed-size prefix (`lz4_flex::block::compress_prepend_size`). Decompressed length **MUST NOT** exceed `16 MiB` (`16,777,216` bytes). |
| 1 | `0x02` | `FLAG_CRITICAL_CONTROL` | Disables partial delivery & AoIS staleness eviction; enables selective multi-path duplication. |
| 2 | `0x04` | `FLAG_HANDSHAKE` | Frame carries a `SignedHandshakeMessage` (Section 4) instead of AEAD ciphertext. |
| 3 | `0x08` | `FLAG_FRAGMENTED` | Decrypted body starts with 16-byte `FragmentHeader` (Section 6.1). |
| 4 | `0x10` | `FLAG_FEC_PARITY` | Decrypted body starts with 16-byte `FecParityHeader` (Section 6.2). |
| 5 | `0x20` | `FLAG_TELEMETRY` | Decrypted body is a 24-byte `TelemetryFrame` (Section 7.1). |
| 6 | `0x40` | `FLAG_CONTROL_PLANE` | Decrypted body is a `ControlFrame` (Section 7.2). |
| 7 | `0x80` | *(Reserved)* | **MUST** be `0` in `v1.0.0`. |

### 3.3 Encrypted Wire Frame (`>= 84 bytes`)

| Offset | Field | Size | Description |
| :--- | :--- | :--- | :--- |
| `0..56` | `header` | 56 B | `PacketHeader` (passed verbatim as ChaCha20-Poly1305 AAD) |
| `56..68` | `nonce` | 12 B | **MUST** equal `make_nonce(header.sequence_id)` |
| `68..84` | `tag` | 16 B | Detached Poly1305 authentication tag |
| `84..N` | `ciphertext` | `N - 84` B | Encrypted payload body |

### 3.4 Replay Defense & Clock Drift

Receivers **MUST** validate per-peer frames in the following order:
1. Verify `header.magic == 0x484E`, `header.version == 1`, and `wire_nonce == make_nonce(header.sequence_id)`.
2. Verify `|local_now_ms - header.timestamp_ms| <= max_time_drift_ms` (default `5,000 ms`).
3. Verify `sequence_id` against a 64-bit sliding-window bitmap (`max_seq`, rejecting `sequence_id == 0`, duplicates inside `[max_seq - 63, max_seq]`, and frames older than `max_seq - 63`) **without mutating** the window yet.
4. Verify Poly1305 tag & decrypt with `recv_cipher`.
5. **Only after** step 4 succeeds, commit `sequence_id` into the sliding-window bitmap (preventing forged packets from poisoning replay state).

---

## 4. Authenticated Handshake (`FLAG_HANDSHAKE`)

Handshake frames consist of `PacketHeader` (`56 B`, `flags = FLAG_HANDSHAKE`, `sequence_id = 0`) concatenated with a `SignedHandshakeMessage`:

### 4.1 Legacy v1 Handshake (`105 B` body; `161 B` total wire)

| Offset (body) | Field | Size | Description |
| :--- | :--- | :--- | :--- |
| `0..32` | `ephemeral_pubkey` | 32 B | X25519 ephemeral public key |
| `32..40` | `timestamp_ms` | 8 B | Big-endian UNIX ms (**MUST** equal `PacketHeader.timestamp_ms`) |
| `40..41` | `is_initiator` | 1 B | `0x00` = responder, `0x01` = initiator (other values **MUST** be rejected) |
| `41..105` | `signature` | 64 B | Ed25519 signature over `"hermes-net-handshake-v1" \|\| source_node (32) \|\| ephemeral_pubkey (32) \|\| timestamp_ms (8 BE) \|\| is_initiator (1)` |

### 4.2 Extended v2 Handshake with `SemanticProfile` (`147 B` body; `203 B` total wire)

| Offset (body) | Field | Size | Description |
| :--- | :--- | :--- | :--- |
| `0..32` | `ephemeral_pubkey` | 32 B | X25519 ephemeral public key |
| `32..40` | `timestamp_ms` | 8 B | Big-endian UNIX ms (**MUST** equal `PacketHeader.timestamp_ms`) |
| `40..41` | `is_initiator` | 1 B | `0x00` or `0x01` |
| `41..83` | `semantic_profile` | 42 B | `kb_hash (32) \|\| codebook_version (4 BE) \|\| ontology_id (4 BE) \|\| feature_dim (2 BE)` |
| `83..147` | `signature` | 64 B | Ed25519 signature over `"hermes-net-handshake-v2" \|\| source_node (32) \|\| ephemeral_pubkey (32) \|\| timestamp_ms (8 BE) \|\| is_initiator (1) \|\| semantic_profile (42)` |

---

## 5. `SemanticPayload` Binary Encoding

All decrypted data payloads begin with a 1-byte discriminant tag:

### 5.1 `LatentTensor` (`tag = 0x00`)

```text
[0]      : 0x00
[1..9]   : dims[0..4] (4 × u16 BE; unused trailing axes = 0)
[9]      : dtype (u8)
[10..14] : byte_len (u32 BE)
[14..14+byte_len] : raw_bytes (little-endian tensor buffer)
```

| `dtype` | Constant | Element Width / Layout |
| :--- | :--- | :--- |
| `0` | `DTYPE_FP32` | 4 B IEEE-754 little-endian `f32` |
| `1` | `DTYPE_FP16` | 2 B IEEE-754 little-endian `f16` |
| `2` | `DTYPE_INT8` | 1 B signed `i8` |
| `3` | `DTYPE_QINT8_SYM` | `4 B LE f32 scale \|\| N × i8` symmetric per-tensor quantized values |
| `4` | `DTYPE_FP32_PREFIX` | Leading prefix of `f32` elements; receiver zero-fills tail up to `product(dims)` |
| `5` | `DTYPE_FP16_PREFIX` | Leading prefix of `f16` elements; receiver dequantizes & zero-fills tail up to `product(dims)` |

### 5.2 `DiscreteTokens` (`tag = 0x01`)

```text
[0]      : 0x01
[1..5]   : count (u32 BE)
[5..5+4*count] : count × u32 BE token IDs
```

### 5.3 `RawBytes` (`tag = 0x02`)

```text
[0]      : 0x02
[1..5]   : byte_len (u32 BE)
[5..5+byte_len] : opaque binary bytes
```

Receivers **MUST** verify that the buffer length matches the exact declared length (no trailing garbage).

---

## 6. Fragmentation & Prefix UEP-FEC

### 6.1 `FragmentHeader` (`16 bytes`, inside `FLAG_FRAGMENTED` AEAD body)

| Offset | Field | Type | Constraints |
| :--- | :--- | :--- | :--- |
| `0..4` | `msg_id` | `u32` BE | Per-sender message identifier |
| `4..6` | `frag_idx` | `u16` BE | `0 <= frag_idx < frag_total` |
| `6..8` | `frag_total` | `u16` BE | `1 <= frag_total <= 4096` (`MAX_FRAGMENTS_PER_MESSAGE`) |
| `8..12` | `total_payload_len` | `u32` BE | `1 <= total_payload_len <= 16,777,216` (`MAX_FRAGMENTED_PAYLOAD_LEN`) |
| `12..16` | `frag_offset` | `u32` BE | `frag_offset + chunk.len() <= total_payload_len` |
| `16..` | `chunk` | `[u8]` | Fragment slice of serialized `SemanticPayload` |

### 6.2 `FecParityHeader` (`16 bytes`, inside `FLAG_FEC_PARITY` AEAD body)

| Offset | Field | Type | Constraints |
| :--- | :--- | :--- | :--- |
| `0..4` | `msg_id` | `u32` BE | Matches `FragmentHeader.msg_id` |
| `4..6` | `parity_idx` | `u16` BE | `0 <= parity_idx < parity_shards` |
| `6..8` | `parity_shards` | `u16` BE | `>= 1`, `protected_data_shards + parity_shards <= 255` |
| `8..10` | `protected_data_shards` | `u16` BE | `1 <= k <= frag_total` (protects fragments `0..k`) |
| `10..12` | `frag_total` | `u16` BE | `1 <= frag_total <= 4096` |
| `12..16` | `total_payload_len` | `u32` BE | `1 <= total_payload_len <= 16,777,216`; compatible with `shard.len()` |
| `16..` | `parity_shard` | `[u8]` | Non-empty GF(2⁸) Reed-Solomon parity shard |

**GF(2⁸) Cauchy Generator**: Primitive polynomial $p(x) = x^8 + x^4 + x^3 + x^2 + 1$ (`0x11D`). For data index $j \in [0, k)$ and parity index $i \in [0, m)$, matrix entry $G_{i,j} = ((k + i) \oplus j)^{-1}$ in $\mathrm{GF}(2^8)$. Shorter trailing data shards are zero-padded to `chunk_size` during encoding/recovery.

---

## 7. Encrypted Telemetry & Control Plane

### 7.1 `TelemetryFrame` (`24 bytes`, inside `FLAG_TELEMETRY` AEAD body)

| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..1` | `is_echo` | `u8` | `0x00` = probe, `0x01` = echo (other values **MUST** be rejected) |
| `1..4` | `reserved` | `[u8; 3]` | Zero bytes |
| `4..8` | `probe_id` | `u32` BE | Monotonic per-peer probe ID |
| `8..16` | `echo_ts_ms` | `u64` BE | Sender timestamp echoed verbatim for RTT estimation |
| `16..20` | `rx_loss_ppm` | `u32` BE | Receiver observed inbound loss rate (`0..=1_000_000`) |
| `20..24` | `rx_packets_delta` | `u32` BE | Authenticated packets received in the measurement window |

### 7.2 `ControlFrame` (inside `FLAG_CONTROL_PLANE` AEAD body)

| Subtype (`byte 0`) | Variant | Wire Layout | Caps |
| :--- | :--- | :--- | :--- |
| `0x01` | `SubscriptionSync` | `0x01 \|\| count (u16 BE) \|\| count × task_id (u32 BE)` | `count <= 256` |
| `0x02` | `PeerHeartbeat` | `0x02 \|\| sent_at_ms (u64 BE)` | Exact `9 B` |
| `0x03` | `OpaqueControl` | `0x03 \|\| channel_id (u16 BE) \|\| len (u16 BE) \|\| payload` | `len <= 1152 B` |
| `0x04` | `EndpointOffer` | `0x04 \|\| count (u8) \|\| count × (len (u8) \|\| utf8_addr)` | `count <= 8`, `len in 1..=96` |
| `0x05` | `DirectProbe` | `0x05 \|\| is_ack (u8: 0\|1) \|\| probe_nonce (u64 BE)` | Exact `10 B` |

---

## 8. Signed LAN Peer Discovery (`"HDSC"`)

Default IPv4 multicast group: `239.255.72.78:48480`.

```text
[0..4]   : "HDSC" (0x48, 0x44, 0x53, 0x43)
[4]      : version = 1
[5]      : flags (bit 0 = FLAG_HAS_PROFILE)
[6]      : addr_kind (4 = IPv4 [6B: 4B IP + 2B port BE], 6 = IPv6 [18B: 16B IP + 2B port BE])
[7]      : reserved (0x00)
[8..A]   : ip || port (6 B for IPv4, 18 B for IPv6)
[A..A+4] : task_id (u32 BE)
[A+4..A+12]  : timestamp_ms (u64 BE)
[A+12..A+44] : node_id (32 B Ed25519 verifying key)
[optional 42 B if flags & 0x01] : SemanticProfile
[last 64 B]  : Ed25519 signature over ("hermes-net-discovery-v1" || preceding_body_bytes)
```

---

## 9. Zero-Knowledge UDP Relay Envelopes (`"HR"`)

Canonical relay transport URI: `"relay://<64-lowercase-hex-node-id>"`.

All relay envelopes start with `[0..2] = 0x4852 ("HR")`, `[2] = 1 (version)`, `[3] = kind`:

| Kind | Name | Layout | Notes |
| :--- | :--- | :--- | :--- |
| `0x01` | `Register` (`112 B`) | `hdr (4) \|\| node_id (32) \|\| timestamp_ms (8 BE) \|\| nonce (4 BE) \|\| ed25519_sig (64)` | Signature covers `bytes[0..48]` directly; relay rejects forged/replayed/drifted registrations |
| `0x02` | `RegisterAck` (`40 B` v1 / `56 B` v2) | `hdr (4) \|\| node_id (32) \|\| port (2 BE) \|\| family (1: 4\|6\|0) \|\| pad (1) [\|\| ip (16: 4B v4 zero-padded or 16B v6)]` | Reflexive public `SocketAddr` enables automatic NAT hole-punching |
| `0x03` | `Forward` (`36 + N B`) | `hdr (4) \|\| dest_node_id (32) \|\| opaque_hermes_frame (N)` | Client → Relay |
| `0x04` | `Deliver` (`36 + N B`) | `hdr (4) \|\| src_node_id (32) \|\| opaque_hermes_frame (N)` | Relay → Destination Client |

---

## 10. Multi-Process Shared-Memory Ring IPC (`ShmTransport`, Unix `MAP_SHARED`)

File layout: `ShmRingHeader (192 B, 3 × 64 B cache lines) || DataRing (power-of-two capacity >= 64 KiB)`.

- **Cache Line 0 (`0..64`)**: `magic: u64 = 0x4853_484D_5249_4E47 ("HSHMRING")`, `version: u32 = 1`, `capacity: u32` (power of two), `closed: AtomicU32` (`0` active, `1` closed).
- **Cache Line 1 (`64..128`)**: `write_reserve: AtomicU64` (producer MPSC CAS cursor).
- **Cache Line 2 (`128..192`)**: `read_pos: AtomicU64` (single-consumer cursor).
- **16-Byte Aligned `RecordHeader` (`16 B`)**: `state: AtomicU32` (`0` = empty, `1` = ready, `2` = wrap-skip), `reserved_len: u32`, `src_len: u32`, `payload_len: u32`, followed by `src_addr_utf8` + `payload` bytes. Consumers **MUST** validate bounds against remaining ring tail before reading and **MUST** zero consumed bytes prior to advancing `read_pos`.
